"""Two-stage NVIDIA Earth-2 Fire-Weather Forecast & Downscaling Cascade Runner.

Executes real open-weights NVIDIA Earth-2 inference via `earth2studio`:
  - Stage A (`nvidia/fourcastnet3`, Apache-2.0, 80 GB class): Global 0.25° 6-hourly
    probabilistic rollout initialized from public Google Cloud ARCO ERA5. If run on
    a 24 GB Spot GPU (A10G/L4), OOM is caught and reported transparently without
    aborting the 24 GB regional cascade.
  - Stage B (`nvidia/corrdiff-era5-hrrr`, OpenMDW-1.1, `.with_region()` + 2-step
    distilled generator): 10-member 3 km CONUS stochastic downscaling over Northern
    California / Santa Cruz (`[-124.0, 36.0, -120.0, 39.0]` with 1° edge buffer)
    extracting 10 m winds, 2 m T, RH (from `q1hl/p1hl`), VPD, Fosberg FWI, 10-hr
    fuel drying, AND 3-D lower-boundary-layer diagnostics (`hl1..hl10` coastal
    marine-layer inversion strength & low-level jet wind shear).
  - Stage C (`nvidia/stormcast-conus`, OpenMDW-1.1, `gpu:24gb`, `.with_region()`):
    Hourly autoregressive 3 km regional forecast initialized directly from CorrDiff's
    99-variable 3 km state and conditioned on ARCO ERA5, producing a true 3 km hourly
    fire-weather & 10-hr DFMC forecast across the CZU fire siege on 24 GB VRAM!

Also supports loading a precomputed real GPU archive (`.npz`) for deterministic offline
verification, raster/vector export, and unit testing. Never fabricates Earth-2 outputs.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .fire_weather_indices import (
    KELVIN_OFFSET,
    boundary_layer_diagnostics,
    derive_hydrostatic_surface_pressure,
    fosberg_fire_weather_index,
    integrate_10hr_dfmc,
    relative_humidity_from_dewpoint,
    relative_humidity_from_specific_humidity,
    summarize_ensemble,
    vapor_pressure_deficit_kpa,
    wind_direction_from_deg,
    wind_speed_ms,
)
from .verify_hrrr_raws import normalize_iso_utc

DEFAULT_BBOX = (-124.0, 36.0, -120.0, 39.0)
DEFAULT_INIT_TIME_UTC = "2020-08-15T00:00:00Z"
DEFAULT_VERIFY_TIMESTAMPS = (
    "2020-08-16T12:00:00Z",
    "2020-08-17T00:00:00Z",
    "2020-08-18T00:00:00Z",
    "2020-08-19T00:00:00Z",
    "2020-08-19T12:00:00Z",
    "2020-08-20T00:00:00Z",
)
# Context padding around target bbox ([-124,36,-120,39] + 2 deg = [-126,34,-118,41], >16 HRRR cells)
CONTEXT_PAD_DEG = 2.0


@dataclass
class CascadeResult:
    """Structured container for multi-stage Earth-2 cascade outputs over the target bbox."""

    init_time_utc: str
    bbox: tuple[float, float, float, float]
    lat_2d: NDArray[np.float64]
    lon_2d: NDArray[np.float64]
    land_mask_2d: NDArray[np.bool_] | None = None
    era5_bilinear_baseline: dict[str, dict[str, NDArray[np.float64]]] = field(default_factory=dict)
    era5_corrdiff: dict[str, dict[str, NDArray[np.float64]]] = field(default_factory=dict)
    fcn3_corrdiff: dict[str, dict[str, NDArray[np.float64]]] = field(default_factory=dict)
    stormcast_conus: dict[str, dict[str, NDArray[np.float64]]] = field(default_factory=dict)
    dfmc_10h_era5_bilinear: dict[str, NDArray[np.float64]] = field(default_factory=dict)
    dfmc_10h_era5_corrdiff: dict[str, NDArray[np.float64]] = field(default_factory=dict)
    dfmc_10h_fcn3_corrdiff: dict[str, NDArray[np.float64]] = field(default_factory=dict)
    dfmc_10h_stormcast_conus: dict[str, NDArray[np.float64]] = field(default_factory=dict)
    fcn3_synoptic_summary: dict[str, Any] = field(default_factory=dict)
    runtime_meta: dict[str, Any] = field(default_factory=dict)


def _crop_mask_to_bbox(
    lat_2d: NDArray[np.float64],
    lon_2d: NDArray[np.float64],
    bbox: tuple[float, float, float, float],
) -> tuple[slice, slice]:
    """Return tight row/col slices of a curvilinear 2-D lat/lon grid covering ``bbox``."""
    west, south, east, north = bbox
    lon_norm = ((lon_2d + 180.0) % 360.0) - 180.0
    inside = (lat_2d >= south) & (lat_2d <= north) & (lon_norm >= west) & (lon_norm <= east)
    if not np.any(inside):
        raise ValueError(f"Output grid has no cells inside bbox {bbox}")
    rows = np.where(inside.any(axis=1))[0]
    cols = np.where(inside.any(axis=0))[0]
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)


def compute_fire_weather_fields_from_corrdiff(
    u10m: NDArray[np.float64],
    v10m: NDArray[np.float64],
    t2m_k: NDArray[np.float64],
    q1hl: NDArray[np.float64],
    p1hl: NDArray[np.float64],
    *,
    t1hl_k: NDArray[np.float64] | None = None,
    t10hl_k: NDArray[np.float64] | None = None,
    u10hl_ms: NDArray[np.float64] | None = None,
    v10hl_ms: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Derive 3 km fire-weather & boundary-layer ensemble fields from raw CorrDiff/StormCast outputs.

    All inputs have shape ``(M, H, W)`` where ``M`` is ensemble member count.
    """
    wspd = wind_speed_ms(u10m, v10m)
    wdir = wind_direction_from_deg(u10m, v10m)
    rh = relative_humidity_from_specific_humidity(t2m_k, q1hl, p1hl)
    vpd = vapor_pressure_deficit_kpa(t2m_k, rh)
    ffwi = fosberg_fire_weather_index(wspd, t2m_k, rh)
    out: dict[str, NDArray[np.float64]] = {
        "u10m": np.asarray(u10m, dtype=np.float64),
        "v10m": np.asarray(v10m, dtype=np.float64),
        "wind_ms": wspd,
        "wind_dir_deg": wdir,
        "t2m_k": np.asarray(t2m_k, dtype=np.float64),
        "t2m_c": np.asarray(t2m_k, dtype=np.float64) - KELVIN_OFFSET,
        "rh_pct": rh,
        "vpd_kpa": vpd,
        "ffwi": ffwi,
    }
    if t1hl_k is not None:
        out["rh_hl1_pct"] = relative_humidity_from_specific_humidity(t1hl_k, q1hl, p1hl)
    if t1hl_k is not None and t10hl_k is not None and u10hl_ms is not None and v10hl_ms is not None:
        bl = boundary_layer_diagnostics(t1hl_k, t10hl_k, u10m, v10m, u10hl_ms, v10hl_ms)
        out.update(bl)
    return out


def compute_fire_weather_fields_from_era5_bilinear(
    u10m: NDArray[np.float64],
    v10m: NDArray[np.float64],
    t2m_k: NDArray[np.float64],
    *,
    d2m_k: NDArray[np.float64] | None = None,
    q1000: NDArray[np.float64] | None = None,
    sp_pa: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Compute trivial 1-member bilinear coarse ERA5 fire-weather baseline on the 3 km grid."""
    u = np.asarray(u10m, dtype=np.float64)[None, :, :]
    v = np.asarray(v10m, dtype=np.float64)[None, :, :]
    t = np.asarray(t2m_k, dtype=np.float64)[None, :, :]
    wspd = wind_speed_ms(u, v)
    wdir = wind_direction_from_deg(u, v)
    if d2m_k is not None:
        rh = relative_humidity_from_dewpoint(t, np.asarray(d2m_k, dtype=np.float64)[None, :, :])
    elif q1000 is not None and sp_pa is not None:
        rh = relative_humidity_from_specific_humidity(
            t,
            np.asarray(q1000, dtype=np.float64)[None, :, :],
            np.asarray(sp_pa, dtype=np.float64)[None, :, :],
        )
    else:
        raise ValueError("ERA5 bilinear baseline requires either d2m_k or (q1000, sp_pa).")
    vpd = vapor_pressure_deficit_kpa(t, rh)
    ffwi = fosberg_fire_weather_index(wspd, t, rh)
    return {
        "u10m": u,
        "v10m": v,
        "wind_ms": wspd,
        "wind_dir_deg": wdir,
        "t2m_k": t,
        "t2m_c": t - KELVIN_OFFSET,
        "rh_pct": rh,
        "vpd_kpa": vpd,
        "ffwi": ffwi,
    }


def integrate_ensemble_dfmc_series(
    ens_by_time: dict[str, dict[str, NDArray[np.float64]]],
    *,
    initial_dfmc_pct: float | NDArray[np.float64] | None = None,
    emc_model: str = "simard",
) -> dict[str, NDArray[np.float64]]:
    """Integrate ensemble-mean 2 m T and RH over sorted timestamps into 10-hr DFMC (%)."""
    times = sorted(ens_by_time.keys())
    if not times:
        return {}
    t_series = np.stack([np.nanmean(ens_by_time[t]["t2m_k"], axis=0) for t in times], axis=0)
    rh_series = np.stack([np.nanmean(ens_by_time[t]["rh_pct"], axis=0) for t in times], axis=0)
    if len(times) == 1:
        dfmc_arr = integrate_10hr_dfmc(
            t_series, rh_series, dt_hours=6.0, initial_dfmc_pct=initial_dfmc_pct, emc_model=emc_model
        )
    else:
        dts = []
        for a, b in zip(times[:-1], times[1:]):
            dt_a = datetime.fromisoformat(a.replace("Z", "+00:00"))
            dt_b = datetime.fromisoformat(b.replace("Z", "+00:00"))
            dts.append(max((dt_b - dt_a).total_seconds() / 3600.0, 0.25))
        dfmc_arr = integrate_10hr_dfmc(
            t_series, rh_series, dt_hours=dts, initial_dfmc_pct=initial_dfmc_pct, emc_model=emc_model
        )
    return {t: dfmc_arr[i] for i, t in enumerate(times)}


def _to_numpy(da: Any, dtype: Any = np.float32) -> NDArray[Any]:
    """Explicitly export an Earth2Studio (Torch/CuPy/NumPy-backed) xarray DataArray to NumPy."""
    if hasattr(da, "e2s") and hasattr(da.e2s, "as_numpy"):
        return np.asarray(da.e2s.as_numpy().values, dtype=dtype)
    data = getattr(da, "data", da)
    if hasattr(data, "detach"):
        return np.asarray(data.detach().cpu().numpy(), dtype=dtype)
    if hasattr(data, "cpu"):
        return np.asarray(data.cpu().numpy(), dtype=dtype)
    return np.asarray(getattr(da, "values", da), dtype=dtype)


def _align_global_to_corrdiff_input(
    da_global: Any,
    era5_vars: list[str],
    target_lat: NDArray[np.float64],
    target_lon: NDArray[np.float64],
    sp_global_2d: NDArray[np.float64] | None = None,
) -> Any:
    """Slice a global 0.25° ERA5/FCN3 xarray DataArray onto CorrDiffEra5Hrrr's native input grid."""
    import xarray as xr

    src_lat = np.asarray(da_global["lat"].values, dtype=np.float64)
    src_lon = np.mod(np.asarray(da_global["lon"].values, dtype=np.float64), 360.0)
    tgt_lon_360 = np.mod(np.asarray(target_lon, dtype=np.float64), 360.0)

    lat_idx = np.array([int(np.argmin(np.abs(src_lat - v))) for v in target_lat], dtype=np.int64)
    lon_idx = np.array([int(np.argmin(np.abs(src_lon - v))) for v in tgt_lon_360], dtype=np.int64)

    if not np.allclose(src_lat[lat_idx], target_lat, atol=1e-3):
        raise ValueError("Global grid latitude cannot align cleanly to CorrDiff ERA5 input grid.")
    if not np.allclose(src_lon[lon_idx], tgt_lon_360, atol=1e-3):
        raise ValueError("Global grid longitude cannot align cleanly to CorrDiff ERA5 input grid.")

    src_vars = [str(v) for v in da_global["variable"].values]
    var_to_i = {v: i for i, v in enumerate(src_vars)}
    raw = _to_numpy(da_global, dtype=np.float32)

    out = np.empty((len(era5_vars), len(target_lat), len(target_lon)), dtype=np.float32)
    for out_i, var in enumerate(era5_vars):
        if var in var_to_i:
            slab = raw[var_to_i[var]]
        elif var == "sp" and sp_global_2d is not None:
            slab = sp_global_2d.astype(np.float32)
        else:
            raise KeyError(f"Missing required CorrDiff ERA5 conditioning variable {var!r}")
        out[out_i] = slab[np.ix_(lat_idx, lon_idx)]

    return xr.DataArray(
        out,
        dims=("variable", "lat", "lon"),
        coords={
            "variable": np.array(era5_vars),
            "lat": np.asarray(target_lat, dtype=np.float64),
            "lon": np.asarray(target_lon, dtype=np.float64),
        },
    )


_PERSIST_VARS = (
    "u10m",
    "v10m",
    "t2m_k",
    "rh_pct",
    "rh_hl1_pct",
    "vpd_kpa",
    "ffwi",
    "wind_ms",
    "marine_layer_inversion_c",
    "llj_wind_shear_ms",
)


def save_cascade_npz(result: CascadeResult, path: Path) -> Path:
    """Persist a CascadeResult into a compact compressed `.npz` archive for reproducible replay."""
    arrays: dict[str, Any] = {
        "lat_2d": result.lat_2d.astype(np.float32),
        "lon_2d": result.lon_2d.astype(np.float32),
        "meta_json": np.array(
            json.dumps(
                {
                    "init_time_utc": result.init_time_utc,
                    "bbox": list(result.bbox),
                    "era5_bilinear_times": sorted(result.era5_bilinear_baseline.keys()),
                    "era5_times": sorted(result.era5_corrdiff.keys()),
                    "fcn3_times": sorted(result.fcn3_corrdiff.keys()),
                    "stormcast_times": sorted(result.stormcast_conus.keys()),
                    "fcn3_synoptic_summary": result.fcn3_synoptic_summary,
                    "runtime_meta": result.runtime_meta,
                }
            )
        ),
    }
    if result.land_mask_2d is not None:
        arrays["land_mask_2d"] = result.land_mask_2d.astype(np.uint8)
    for prefix, bucket in (
        ("era5_bilin", result.era5_bilinear_baseline),
        ("era5", result.era5_corrdiff),
        ("fcn3", result.fcn3_corrdiff),
        ("sc", result.stormcast_conus),
    ):
        for i, ts in enumerate(sorted(bucket.keys())):
            for var in _PERSIST_VARS:
                if var in bucket[ts]:
                    arrays[f"{prefix}_{i}_{var}"] = bucket[ts][var].astype(np.float32)
    for prefix, bucket in (
        ("dfmc_era5_bilin", result.dfmc_10h_era5_bilinear),
        ("dfmc_era5", result.dfmc_10h_era5_corrdiff),
        ("dfmc_fcn3", result.dfmc_10h_fcn3_corrdiff),
        ("dfmc_sc", result.dfmc_10h_stormcast_conus),
    ):
        for i, ts in enumerate(sorted(bucket.keys())):
            arrays[f"{prefix}_{i}"] = bucket[ts].astype(np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    # Use uncompressed np.savez so archiving 49 hourly + 21 6-hourly frames takes <1s instead of >100s zlib CPU time
    np.savez(path, **arrays)
    return path


def load_cascade_npz(path: Path) -> CascadeResult:
    """Load a previously saved CascadeResult `.npz` archive."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        lat_2d = z["lat_2d"].astype(np.float64)
        lon_2d = z["lon_2d"].astype(np.float64)
        land_mask_2d = z["land_mask_2d"].astype(bool) if "land_mask_2d" in z else None

        def _load_bucket(prefix: str, times: list[str]) -> dict[str, dict[str, NDArray[np.float64]]]:
            out: dict[str, dict[str, NDArray[np.float64]]] = {}
            for i, ts in enumerate(times):
                entry: dict[str, NDArray[np.float64]] = {}
                for var in _PERSIST_VARS:
                    k = f"{prefix}_{i}_{var}"
                    if k in z:
                        entry[var] = z[k].astype(np.float64)
                if "u10m" in entry and "v10m" in entry:
                    if "wind_ms" not in entry:
                        entry["wind_ms"] = wind_speed_ms(entry["u10m"], entry["v10m"])
                    entry["wind_dir_deg"] = wind_direction_from_deg(entry["u10m"], entry["v10m"])
                if "t2m_k" in entry:
                    entry["t2m_c"] = entry["t2m_k"] - KELVIN_OFFSET
                out[ts] = entry
            return out

        era5_bilin_times = meta.get("era5_bilinear_times", [])
        era5_times = meta.get("era5_times", [])
        fcn3_times = meta.get("fcn3_times", [])
        sc_times = meta.get("stormcast_times", [])
        era5_bilin_bucket = _load_bucket("era5_bilin", era5_bilin_times)
        era5_bucket = _load_bucket("era5", era5_times)
        fcn3_bucket = _load_bucket("fcn3", fcn3_times)
        sc_bucket = _load_bucket("sc", sc_times)

        dfmc_era5_bilin = {
            ts: z[f"dfmc_era5_bilin_{i}"].astype(np.float64)
            for i, ts in enumerate(era5_bilin_times)
            if f"dfmc_era5_bilin_{i}" in z
        }
        dfmc_era5 = {
            ts: z[f"dfmc_era5_{i}"].astype(np.float64)
            for i, ts in enumerate(era5_times)
            if f"dfmc_era5_{i}" in z
        }
        dfmc_fcn3 = {
            ts: z[f"dfmc_fcn3_{i}"].astype(np.float64)
            for i, ts in enumerate(fcn3_times)
            if f"dfmc_fcn3_{i}" in z
        }
        dfmc_sc = {
            ts: z[f"dfmc_sc_{i}"].astype(np.float64)
            for i, ts in enumerate(sc_times)
            if f"dfmc_sc_{i}" in z
        }
        if not dfmc_era5_bilin and era5_bilin_bucket:
            dfmc_era5_bilin = integrate_ensemble_dfmc_series(era5_bilin_bucket)
        if not dfmc_era5 and era5_bucket:
            dfmc_era5 = integrate_ensemble_dfmc_series(era5_bucket)
        if not dfmc_fcn3 and fcn3_bucket:
            dfmc_fcn3 = integrate_ensemble_dfmc_series(fcn3_bucket)
        if not dfmc_sc and sc_bucket:
            dfmc_sc = integrate_ensemble_dfmc_series(sc_bucket)

        return CascadeResult(
            init_time_utc=meta["init_time_utc"],
            bbox=tuple(float(v) for v in meta["bbox"]),
            lat_2d=lat_2d,
            lon_2d=lon_2d,
            land_mask_2d=land_mask_2d,
            era5_bilinear_baseline=era5_bilin_bucket,
            era5_corrdiff=era5_bucket,
            fcn3_corrdiff=fcn3_bucket,
            stormcast_conus=sc_bucket,
            dfmc_10h_era5_bilinear=dfmc_era5_bilin,
            dfmc_10h_era5_corrdiff=dfmc_era5,
            dfmc_10h_fcn3_corrdiff=dfmc_fcn3,
            dfmc_10h_stormcast_conus=dfmc_sc,
            fcn3_synoptic_summary=meta.get("fcn3_synoptic_summary", {}),
            runtime_meta=meta.get("runtime_meta", {}),
        )


def _extract_fields_from_hrrr99(
    arr_crop: NDArray[np.float64],
    var_names: list[str],
) -> dict[str, NDArray[np.float64]]:
    """Extract surface fire-weather + hl1/hl10 boundary-layer fields from 99-var CorrDiff/StormCast."""
    idx = {v: i for i, v in enumerate(var_names)}
    return compute_fire_weather_fields_from_corrdiff(
        u10m=arr_crop[:, idx["u10m"]],
        v10m=arr_crop[:, idx["v10m"]],
        t2m_k=arr_crop[:, idx["t2m"]],
        q1hl=arr_crop[:, idx["q1hl"]],
        p1hl=arr_crop[:, idx["p1hl"]],
        t1hl_k=arr_crop[:, idx["t1hl"]] if "t1hl" in idx else None,
        t10hl_k=arr_crop[:, idx["t10hl"]] if "t10hl" in idx else None,
        u10hl_ms=arr_crop[:, idx["u10hl"]] if "u10hl" in idx else None,
        v10hl_ms=arr_crop[:, idx["v10hl"]] if "v10hl" in idx else None,
    )


def run_live_earth2_cascade(
    *,
    init_time_utc: str = DEFAULT_INIT_TIME_UTC,
    lead_hours: int = 72,
    verify_timestamps_utc: list[str] | tuple[str, ...] = DEFAULT_VERIFY_TIMESTAMPS,
    bbox: tuple[float, float, float, float] = DEFAULT_BBOX,
    ensemble_members: int = 10,
    use_distilled_corrdiff: bool = True,
    run_fcn3_stage: bool = True,
    run_era5_downscale: bool = True,
    run_stormcast_stage: bool = True,
    stormcast_init_utc: str = "2020-08-18T00:00:00Z",
    stormcast_lead_hours: int = 48,
    stormcast_members: int = 4,
    era5_6h_dfmc_series: bool = True,
    seed: int = 42,
    logger: Any = None,
) -> CascadeResult:
    """Execute the live GPU Earth-2 fire-weather cascade (`FCN3` + `CorrDiffEra5Hrrr` + `StormCastCONUS`).

    Fetches public Google Cloud ARCO ERA5 directly (zero API keys) and pinned Hugging Face
    checkpoints. Gracefully records exact OOM diagnostics if 80 GB `FCN3` exceeds 24 GB VRAM.
    """
    os.environ.setdefault("EARTH2STUDIO_DISABLE_RMM", "1")
    os.environ.setdefault("EARTH2STUDIO_ARRAY_BACKEND", "torch")

    import gc
    import shutil

    import torch
    import xarray as xr
    from earth2studio.data import ARCO_ERA5
    from earth2studio.grids import BilinearRegridder, Region
    from earth2studio.models.dx import CorrDiffEra5Hrrr

    def _log(msg: str) -> None:
        if logger is not None:
            logger.info(msg)
        else:
            print(f"[earth2-cascade] {msg}", flush=True)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    _log(f"Device: {device_str} ({gpu_name}, {vram_gb} GB VRAM)")

    init_iso = normalize_iso_utc(init_time_utc)
    init_dt = datetime.fromisoformat(init_iso.replace("Z", "+00:00")).replace(tzinfo=None)
    verify_isos = sorted({normalize_iso_utc(t) for t in verify_timestamps_utc})

    t_start = time.perf_counter()
    # Disable local disk caching of multi-GB global ARCO ERA5 arrays to protect 30 GB container overlay
    arco = ARCO_ERA5(cache=False, verbose=False)

    # ------------------------------------------------------------------
    # Stage A: FourCastNet 3 (Apache-2.0) — global 6-hourly rollout
    # ------------------------------------------------------------------
    fcn3_states: dict[str, Any] = {}
    fcn3_sp0_meta: dict[str, NDArray[np.float64]] = {}
    fcn3_synoptic_summary: dict[str, Any] = {}
    fcn3_wall_s = 0.0
    fcn3_status = "skipped"
    fcn3_note = ""

    if run_fcn3_stage:
        t0 = time.perf_counter()
        try:
            from earth2studio.models.px import FCN3

            _log(f"Stage A: Loading nvidia/fourcastnet3 (Apache-2.0) for {lead_hours}h rollout from {init_iso}...")
            fcn3_pkg = FCN3.load_default_package()
            fcn3_model = FCN3.load_model(fcn3_pkg).to(device_str)
            fcn3_model.set_rng(seed, reset=True)
            fcn3_vars = list(fcn3_model.input_coords()["variable"].values)

            _log(f"Fetching ARCO ERA5 initial state ({len(fcn3_vars)} vars + sp) at {init_iso}...")
            ic_da = arco(time=[init_dt], variable=fcn3_vars)
            sp0_da = arco(time=[init_dt], variable=["sp"])

            sp0_2d = _to_numpy(sp0_da.isel(time=0, variable=0), dtype=np.float64)
            msl0_idx = fcn3_vars.index("msl")
            t2m0_idx = fcn3_vars.index("t2m")
            msl0_2d = _to_numpy(ic_da.isel(time=0, variable=msl0_idx), dtype=np.float64)
            t2m0_2d = _to_numpy(ic_da.isel(time=0, variable=t2m0_idx), dtype=np.float64)
            fcn3_sp0_meta = {"sp0": sp0_2d, "msl0": msl0_2d, "t2m0": t2m0_2d}

            x_ic = xr.DataArray(
                _to_numpy(ic_da, dtype=np.float32)[None, :, None, :, :, :],
                dims=("batch", "time", "lead_time", "variable", "lat", "lon"),
                coords={
                    "batch": np.array([0]),
                    "time": np.array([np.datetime64(init_dt)]),
                    "lead_time": np.array([np.timedelta64(0, "h")]),
                    "variable": np.array(fcn3_vars),
                    "lat": np.asarray(ic_da["lat"].values, dtype=np.float64),
                    "lon": np.asarray(ic_da["lon"].values, dtype=np.float64),
                },
            )

            n_steps = max(1, int(lead_hours) // 6)
            _log(f"Running FourCastNet 3 iterator for {n_steps} steps ({n_steps * 6}h)...")
            it = fcn3_model.create_iterator(x_ic)
            for step_idx, step_da in enumerate(it):
                valid_dt = init_dt + timedelta(hours=6 * step_idx)
                valid_iso = valid_dt.replace(tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                state_cpu = step_da.isel(batch=0, time=0, lead_time=0)
                state_np = (
                    state_cpu.data.cpu().numpy()
                    if hasattr(state_cpu.data, "cpu")
                    else np.asarray(state_cpu.values)
                )
                state_xr = xr.DataArray(
                    state_np.astype(np.float32),
                    dims=("variable", "lat", "lon"),
                    coords={
                        "variable": np.array(fcn3_vars),
                        "lat": np.asarray(ic_da["lat"].values, dtype=np.float64),
                        "lon": np.asarray(ic_da["lon"].values, dtype=np.float64),
                    },
                )
                fcn3_states[valid_iso] = state_xr
                sc_lat_i = int(np.argmin(np.abs(state_xr["lat"].values - 37.25)))
                sc_lon_i = int(np.argmin(np.abs(np.mod(state_xr["lon"].values, 360.0) - (360.0 - 122.25))))
                u10_sc = float(state_np[fcn3_vars.index("u10m"), sc_lat_i, sc_lon_i])
                v10_sc = float(state_np[fcn3_vars.index("v10m"), sc_lat_i, sc_lon_i])
                t2m_sc = float(state_np[t2m0_idx, sc_lat_i, sc_lon_i]) - KELVIN_OFFSET
                msl_sc = float(state_np[msl0_idx, sc_lat_i, sc_lon_i]) / 100.0
                fcn3_synoptic_summary[valid_iso] = {
                    "lead_hours": 6 * step_idx,
                    "santa_cruz_t2m_c": round(t2m_sc, 2),
                    "santa_cruz_wind_ms": round(float(np.hypot(u10_sc, v10_sc)), 2),
                    "santa_cruz_msl_hpa": round(msl_sc, 2),
                }
                if step_idx >= n_steps:
                    break

            fcn3_wall_s = round(time.perf_counter() - t0, 2)
            fcn3_status = "ok"
            _log(f"Stage A (FCN3) complete in {fcn3_wall_s}s ({len(fcn3_states)} 6-hourly frames).")
            del fcn3_model
        except (torch.cuda.OutOfMemoryError, RuntimeError, ImportError) as exc:
            fcn3_wall_s = round(time.perf_counter() - t0, 2)
            msg = str(exc)
            if "out of memory" in msg.lower() or isinstance(exc, torch.cuda.OutOfMemoryError):
                fcn3_status = "oom_on_gpu_requires_80gb"
            else:
                fcn3_status = "failed_nonfatal"
            fcn3_note = msg[:300]
            fcn3_states.clear()
            _log(f"Stage A (FCN3) did not fit/complete ({fcn3_status}): {fcn3_note}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for cache_env in ("EARTH2STUDIO_CACHE", "HF_HOME"):
                cdir = os.environ.get(cache_env)
                if cdir and Path(cdir).is_dir():
                    shutil.rmtree(Path(cdir), ignore_errors=True)
                    Path(cdir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage B: CorrDiff CONUS (`nvidia/corrdiff-era5-hrrr`, OpenMDW-1.1)
    # ------------------------------------------------------------------
    t_cd0 = time.perf_counter()
    _log(
        f"Stage B: Loading nvidia/corrdiff-era5-hrrr (distilled={use_distilled_corrdiff}, "
        f"members={ensemble_members})..."
    )
    cd_pkg = CorrDiffEra5Hrrr.load_default_package()
    cd_full = CorrDiffEra5Hrrr.load_model(
        cd_pkg,
        device=device_str,
        number_of_samples=int(ensemble_members),
        distilled_model=bool(use_distilled_corrdiff),
        amp=True,
    )
    cd_full.set_rng(seed, reset=True)

    west, south, east, north = bbox
    padded_region = Region.box(
        west=west - CONTEXT_PAD_DEG,
        south=south - CONTEXT_PAD_DEG,
        east=east + CONTEXT_PAD_DEG,
        north=north + CONTEXT_PAD_DEG,
    )
    cd_view = cd_full.with_region(padded_region)
    cd_view.set_rng(seed, reset=True)

    cd_era5_vars = [str(v) for v in cd_view.era5_variables]
    cd_in_lat = np.asarray(cd_view.lat_input_numpy, dtype=np.float64)
    cd_in_lon = np.asarray(cd_view.lon_input_numpy, dtype=np.float64)
    out_lat_full = np.asarray(cd_view._lat_out_cpu, dtype=np.float64)
    out_lon_full = ((np.asarray(cd_view._lon_out_cpu, dtype=np.float64) + 180.0) % 360.0) - 180.0
    row_sl, col_sl = _crop_mask_to_bbox(out_lat_full, out_lon_full, bbox)
    lat_2d = out_lat_full[row_sl, col_sl]
    lon_2d = out_lon_full[row_sl, col_sl]
    # Extract CorrDiff's own static land-sea mask invariant (`invariants[2]` = `lsm_mean`)
    inv_cpu = cd_view.invariants.detach().cpu().numpy()
    land_mask_2d = (inv_cpu[2, row_sl, col_sl] >= 0.5).astype(bool) if inv_cpu.shape[0] >= 3 else None
    _log(
        f"CorrDiff padded block={out_lat_full.shape} -> cropped bbox {bbox} grid={lat_2d.shape} "
        f"(land_frac={float(np.mean(land_mask_2d)):.3f})"
        if land_mask_2d is not None
        else f"CorrDiff padded block={out_lat_full.shape} -> cropped bbox {bbox} grid={lat_2d.shape}"
    )

    out_vars = [str(v) for v in cd_view.output_variables]
    sc_init_iso = normalize_iso_utc(stormcast_init_utc)
    stormcast_ic_99: NDArray[np.float32] | None = None
    cd_y_coords = np.asarray(cd_view.y, dtype=np.float64).copy()
    cd_x_coords = np.asarray(cd_view.x, dtype=np.float64).copy()

    def _run_corrdiff_single(
        model: Any,
        era5_3d: Any,
        valid_iso: str,
        *,
        return_full_99: bool = False,
    ) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float32] | None]:
        valid_dt = datetime.fromisoformat(valid_iso.replace("Z", "+00:00")).replace(tzinfo=None)
        x_in = xr.DataArray(
            np.asarray(era5_3d.values, dtype=np.float32)[None, None, :, :, :],
            dims=("batch", "time", "variable", "lat", "lon"),
            coords={
                "batch": np.array([0]),
                "time": np.array([np.datetime64(valid_dt)]),
                "variable": np.array(cd_era5_vars),
                "lat": cd_in_lat,
                "lon": cd_in_lon,
            },
        )
        model.set_rng(seed, reset=True)
        pred = model(x_in)  # [batch=1, sample=M, time=1, variable=99, y, x]
        raw = pred.isel(batch=0, time=0)
        arr = _to_numpy(raw, dtype=np.float32)
        arr_crop = arr[:, :, row_sl, col_sl].astype(np.float64)
        fields = _extract_fields_from_hrrr99(arr_crop, out_vars)
        return fields, (arr if return_full_99 else None)

    era5_bilinear_baseline: dict[str, dict[str, NDArray[np.float64]]] = {}
    era5_corrdiff: dict[str, dict[str, NDArray[np.float64]]] = {}
    if run_era5_downscale:
        target_era5_times = set(verify_isos)
        if era5_6h_dfmc_series:
            # Continuous 6-hourly coverage from init_time through max verify timestamp for exact 10-hr DFMC
            end_iso = max(verify_isos) if verify_isos else init_iso
            end_dt = datetime.fromisoformat(end_iso.replace("Z", "+00:00")).replace(tzinfo=None)
            cur = init_dt
            while cur <= end_dt:
                target_era5_times.add(cur.replace(tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
                cur += timedelta(hours=6)
        if run_stormcast_stage:
            target_era5_times.add(sc_init_iso)
        ordered_era5 = sorted(target_era5_times)
        _log(
            f"Stage B.1 (ERA5 -> CorrDiff 3 km + Bilinear ERA5 Baseline): "
            f"{len(ordered_era5)} timestamps (batched 7/call)..."
        )
        idx_u10_e = cd_era5_vars.index("u10m")
        idx_v10_e = cd_era5_vars.index("v10m")
        idx_t2m_e = cd_era5_vars.index("t2m")
        idx_q1000_e = cd_era5_vars.index("q1000")
        idx_sp_e = cd_era5_vars.index("sp")
        for b0 in range(0, len(ordered_era5), 7):
            batch_isos = ordered_era5[b0 : b0 + 7]
            batch_dts = [
                datetime.fromisoformat(t.replace("Z", "+00:00")).replace(tzinfo=None)
                for t in batch_isos
            ]
            era5_batch = arco(time=batch_dts, variable=cd_era5_vars)
            try:
                d2m_batch = arco(time=batch_dts, variable=["d2m"])
            except Exception:
                d2m_batch = None
            for t_i, ts_iso in enumerate(batch_isos):
                era5_da = era5_batch.isel(time=t_i)
                aligned = _align_global_to_corrdiff_input(era5_da, cd_era5_vars, cd_in_lat, cd_in_lon)
                era5_t = torch.from_numpy(np.asarray(aligned.values, dtype=np.float32)).to(
                    cd_view.lat_input_grid.device
                )
                bilin_full = cd_view._interpolate(era5_t).detach().cpu().numpy()
                bilin_crop = bilin_full[:, row_sl, col_sl].astype(np.float64)
                d2m_crop = None
                if d2m_batch is not None:
                    d2m_da = d2m_batch.isel(time=t_i)
                    d2m_aligned = _align_global_to_corrdiff_input(d2m_da, ["d2m"], cd_in_lat, cd_in_lon)
                    d2m_t = torch.from_numpy(np.asarray(d2m_aligned.values, dtype=np.float32)).to(
                        cd_view.lat_input_grid.device
                    )
                    d2m_crop = cd_view._interpolate(d2m_t).detach().cpu().numpy()[0, row_sl, col_sl].astype(np.float64)
                era5_bilinear_baseline[ts_iso] = compute_fire_weather_fields_from_era5_bilinear(
                    u10m=bilin_crop[idx_u10_e],
                    v10m=bilin_crop[idx_v10_e],
                    t2m_k=bilin_crop[idx_t2m_e],
                    d2m_k=d2m_crop,
                    q1000=bilin_crop[idx_q1000_e],
                    sp_pa=bilin_crop[idx_sp_e],
                )
                need_99 = run_stormcast_stage and ts_iso == sc_init_iso
                fields, full99 = _run_corrdiff_single(cd_view, aligned, ts_iso, return_full_99=need_99)
                era5_corrdiff[ts_iso] = fields
                if need_99 and full99 is not None:
                    stormcast_ic_99 = full99
                if ts_iso in verify_isos:
                    w_mean = float(np.nanmean(fields["wind_ms"]))
                    w_p90 = float(np.nanmean(np.nanpercentile(fields["wind_ms"], 90.0, axis=0)))
                    inv_mean = float(np.nanmean(fields.get("marine_layer_inversion_c", np.nan)))
                    _log(
                        f"  ERA5->CorrDiff {ts_iso}: wind={w_mean:.2f} m/s (p90={w_p90:.2f}), "
                        f"dT_inv={inv_mean:+.2f} C"
                    )
            del era5_batch, d2m_batch
            gc.collect()

    fcn3_corrdiff: dict[str, dict[str, NDArray[np.float64]]] = {}
    if run_fcn3_stage and fcn3_states:
        fcn3_target_times = sorted(fcn3_states.keys())
        _log(
            f"Stage B.2 (FourCastNet 3 -> CorrDiff 3 km): downscaling {len(fcn3_target_times)} "
            f"6-hourly forecast frames..."
        )
        sp0 = fcn3_sp0_meta["sp0"]
        msl0 = fcn3_sp0_meta["msl0"]
        t2m0 = fcn3_sp0_meta["t2m0"]
        for ts_iso in fcn3_target_times:
            st_da = fcn3_states[ts_iso]
            st_vars = [str(v) for v in st_da["variable"].values]
            msl_t = np.asarray(st_da.values[st_vars.index("msl")], dtype=np.float64)
            t2m_t = np.asarray(st_da.values[st_vars.index("t2m")], dtype=np.float64)
            sp_t = derive_hydrostatic_surface_pressure(msl_t, t2m_t, sp0, msl0, t2m0)
            aligned = _align_global_to_corrdiff_input(
                st_da, cd_era5_vars, cd_in_lat, cd_in_lon, sp_global_2d=sp_t
            )
            fields, _ = _run_corrdiff_single(cd_view, aligned, ts_iso, return_full_99=False)
            fcn3_corrdiff[ts_iso] = fields
            if ts_iso in verify_isos or ts_iso.endswith("T00:00:00Z"):
                w_mean = float(np.nanmean(fields["wind_ms"]))
                f_mean = float(np.nanmean(fields["ffwi"]))
                _log(f"  FCN3->CorrDiff {ts_iso}: wind={w_mean:.2f} m/s, FFWI={f_mean:.1f}")

    corrdiff_wall_s = round(time.perf_counter() - t_cd0, 2)

    # Immediate Stage B checkpoint to disk/S3 (if configured via HONUA_STAGE_B_CHECKPOINT_PUT_URL)
    # so completed CorrDiff + Bilinear ERA5 results are durable before Stage C starts.
    stage_b_put = os.environ.get("HONUA_STAGE_B_CHECKPOINT_PUT_URL", "").strip()
    if stage_b_put and (era5_corrdiff or era5_bilinear_baseline):
        try:
            import urllib.request

            tmp_ckpt = Path(os.environ.get("HONUA_CUSTOMCODE_WORKDIR", "/tmp")) / "earth2_stage_b_archive.npz"
            stage_b_res = CascadeResult(
                init_time_utc=init_iso,
                bbox=bbox,
                lat_2d=lat_2d,
                lon_2d=lon_2d,
                land_mask_2d=land_mask_2d,
                era5_bilinear_baseline=era5_bilinear_baseline,
                era5_corrdiff=era5_corrdiff,
                fcn3_corrdiff=fcn3_corrdiff,
                dfmc_10h_era5_bilinear=integrate_ensemble_dfmc_series(era5_bilinear_baseline),
                dfmc_10h_era5_corrdiff=integrate_ensemble_dfmc_series(era5_corrdiff),
                dfmc_10h_fcn3_corrdiff=integrate_ensemble_dfmc_series(fcn3_corrdiff),
                fcn3_synoptic_summary=fcn3_synoptic_summary,
                runtime_meta={
                    "device": device_str,
                    "gpu_name": gpu_name,
                    "gpu_total_vram_gb": vram_gb,
                    "corrdiff_wall_seconds": corrdiff_wall_s,
                    "ensemble_members": int(ensemble_members),
                    "use_distilled_corrdiff": bool(use_distilled_corrdiff),
                    "seed": int(seed),
                },
            )
            save_cascade_npz(stage_b_res, tmp_ckpt)
            raw_b = tmp_ckpt.read_bytes()
            req_b = urllib.request.Request(
                stage_b_put,
                data=raw_b,
                method="PUT",
                headers={"Content-Type": "application/octet-stream"},
            )
            with urllib.request.urlopen(req_b, timeout=180) as resp_b:
                _log(
                    f"Stage B checkpoint uploaded ({len(raw_b) / 1e6:.2f} MB, HTTP {resp_b.status}) "
                    f"before Stage C."
                )
            tmp_ckpt.unlink(missing_ok=True)
        except Exception as ckpt_exc:
            _log(f"Stage B checkpoint upload warning (non-fatal): {ckpt_exc}")

    # Free CorrDiff VRAM and reclaim its 2.64 GB disk cache before downloading Stage C StormCast-CONUS
    del cd_view, cd_full
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for cache_env in ("EARTH2STUDIO_CACHE", "HF_HOME"):
        cdir = os.environ.get(cache_env)
        if cdir and Path(cdir).is_dir():
            shutil.rmtree(Path(cdir), ignore_errors=True)
            Path(cdir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage C: StormCast-CONUS (`nvidia/stormcast-conus`, OpenMDW-1.1, gpu:24gb)
    # Hourly 3 km autoregressive boundary-layer forecast seeded from CorrDiff
    # ------------------------------------------------------------------
    stormcast_conus: dict[str, dict[str, NDArray[np.float64]]] = {}
    stormcast_wall_s = 0.0
    stormcast_status = "skipped"
    stormcast_note = ""

    if run_stormcast_stage and stormcast_ic_99 is not None:
        t_sc0 = time.perf_counter()
        try:
            from earth2studio.models.px import StormCastCONUS

            _log(
                f"Stage C: Loading nvidia/stormcast-conus (OpenMDW-1.1, gpu:24gb) for "
                f"{stormcast_lead_hours}h hourly 3 km forecast from {sc_init_iso}..."
            )
            sc_pkg = StormCastCONUS.load_default_package()
            sc_full = StormCastCONUS.load_model(sc_pkg, use_amp=True).to(device_str)
            sc_view = sc_full.with_region(padded_region)
            sc_view.set_rng(seed)

            sc_vars = list(sc_view.variables)
            sc_cond_vars = list(sc_view.conditioning_variables)
            sc_y = np.asarray(sc_view.grid.y, dtype=np.float64)
            sc_x = np.asarray(sc_view.grid.x, dtype=np.float64)
            sc_lat = np.asarray(sc_view.lat, dtype=np.float64)
            sc_lon = ((np.asarray(sc_view.lon, dtype=np.float64) + 180.0) % 360.0) - 180.0
            sc_row_sl, sc_col_sl = _crop_mask_to_bbox(sc_lat, sc_lon, bbox)

            # Map CorrDiff 99 vars (mslp -> msl) and align (y, x) onto StormCast view grid
            cd_var_map = {("msl" if v == "mslp" else v): i for i, v in enumerate(out_vars)}
            y_idx = np.array([int(np.argmin(np.abs(cd_y_coords - v))) for v in sc_y], dtype=np.int64)
            x_idx = np.array([int(np.argmin(np.abs(cd_x_coords - v))) for v in sc_x], dtype=np.int64)

            n_sc_mem = max(1, min(int(stormcast_members), stormcast_ic_99.shape[0]))
            ic_reordered = np.empty((n_sc_mem, len(sc_vars), len(sc_y), len(sc_x)), dtype=np.float32)
            for out_i, var in enumerate(sc_vars):
                src_i = cd_var_map[var]
                slab = stormcast_ic_99[:n_sc_mem, src_i]  # (M, Hy, Wx)
                ic_reordered[:, out_i] = slab[:, y_idx, :][:, :, x_idx]

            regridder = BilinearRegridder("latlon-0.25deg", sc_view.grid)
            sc_init_dt = datetime.fromisoformat(sc_init_iso.replace("Z", "+00:00")).replace(tzinfo=None)

            # Fetch hourly ERA5 conditioning in small 6-hour chunks & regrid immediately to keep host RAM < 1 GB
            cond_dts = [sc_init_dt + timedelta(hours=h) for h in range(1, int(stormcast_lead_hours) + 1)]
            _log(
                f"Fetching & regridding ARCO ERA5 hourly conditioning ({len(cond_dts)}h in 6h chunks) "
                f"for StormCast-CONUS..."
            )
            cond_chunks: list[NDArray[np.float32]] = []
            for c0 in range(0, len(cond_dts), 6):
                sub_dts = cond_dts[c0 : c0 + 6]
                cond_global = arco(time=sub_dts, variable=sc_cond_vars)  # (t_sub, variable, lat, lon)
                cond_regridded = regridder(cond_global)  # (t_sub, variable, y, x)
                cond_chunks.append(_to_numpy(cond_regridded, dtype=np.float32))
                del cond_global, cond_regridded
                gc.collect()
            cond_np = np.concatenate(cond_chunks, axis=0)
            del cond_chunks
            _log(f"StormCast-CONUS conditioning ready: shape={cond_np.shape}")

            # Record t=0 initial state
            stormcast_conus[sc_init_iso] = _extract_fields_from_hrrr99(
                ic_reordered[:, :, sc_row_sl, sc_col_sl].astype(np.float64), sc_vars
            )

            # Capture exact StormCastCONUS coordinate signature & CRS metadata for handshake_dataarray
            sc_sig = sc_view.input_coords()
            sc_grid_y = sc_sig.coords["y"].values
            sc_grid_x = sc_sig.coords["x"].values
            sc_grid_lat = sc_sig.coords["lat"].values
            sc_grid_lon = sc_sig.coords["lon"].values
            sc_attrs = dict(sc_sig.attrs)

            # Roll forward member-by-member (keeps peak VRAM minimal on 24 GB!)
            per_step_members: dict[str, list[NDArray[np.float32]]] = {}
            for m_idx in range(n_sc_mem):
                sc_view.set_rng(seed + m_idx)
                x_cur = xr.DataArray(
                    ic_reordered[m_idx : m_idx + 1, None, None, :, :, :],
                    dims=("batch", "time", "lead_time", "variable", "y", "x"),
                    coords={
                        "batch": np.array([0]),
                        "time": np.array([np.datetime64(sc_init_dt)]),
                        "lead_time": np.array([np.timedelta64(0, "h")]),
                        "variable": np.array(sc_vars),
                        "y": sc_grid_y,
                        "x": sc_grid_x,
                        "lat": (("y", "x"), sc_grid_lat),
                        "lon": (("y", "x"), sc_grid_lon),
                    },
                    attrs=sc_attrs,
                )
                state = None
                for h_step in range(1, int(stormcast_lead_hours) + 1):
                    valid_dt = sc_init_dt + timedelta(hours=h_step)
                    valid_iso = valid_dt.replace(tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    c_da = xr.DataArray(
                        cond_np[h_step - 1 : h_step][None, :, None, :, :, :],
                        dims=("batch", "time", "lead_time", "variable", "y", "x"),
                        coords={
                            "batch": np.array([0]),
                            "time": np.array([np.datetime64(sc_init_dt)]),
                            "lead_time": np.array([np.timedelta64(h_step, "h")]),
                            "variable": np.array(sc_cond_vars),
                            "y": sc_grid_y,
                            "x": sc_grid_x,
                            "lat": (("y", "x"), sc_grid_lat),
                            "lon": (("y", "x"), sc_grid_lon),
                        },
                        attrs=sc_attrs,
                    )
                    if state is None:
                        x_cur, state = sc_view.initialize(x_cur, c_da)
                    else:
                        x_cur, state = sc_view.step(x_cur, c_da, state)

                    step_cpu = x_cur.isel(batch=0, time=0, lead_time=0)
                    step_np = _to_numpy(step_cpu, dtype=np.float32)
                    per_step_members.setdefault(valid_iso, []).append(
                        step_np[:, sc_row_sl, sc_col_sl].astype(np.float32)
                    )
                    if h_step % 12 == 0:
                        _log(
                            f"  StormCast member {m_idx + 1}/{n_sc_mem} +{h_step}h ({valid_iso}) done"
                        )

            for valid_iso, m_list in sorted(per_step_members.items()):
                stacked = np.stack(m_list, axis=0).astype(np.float64)
                stormcast_conus[valid_iso] = _extract_fields_from_hrrr99(stacked, sc_vars)

            stormcast_wall_s = round(time.perf_counter() - t_sc0, 2)
            stormcast_status = "ok"
            _log(
                f"Stage C (StormCast-CONUS) complete in {stormcast_wall_s}s "
                f"({len(stormcast_conus)} hourly frames x {n_sc_mem} members)."
            )
            del sc_view, sc_full
        except Exception as exc:
            stormcast_wall_s = round(time.perf_counter() - t_sc0, 2)
            stormcast_status = "failed_nonfatal"
            stormcast_note = str(exc)[:300]
            stormcast_conus.clear()
            _log(f"Stage C (StormCast-CONUS) non-fatal error: {stormcast_note}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for cache_env in ("EARTH2STUDIO_CACHE", "HF_HOME"):
                cdir = os.environ.get(cache_env)
                if cdir and Path(cdir).is_dir():
                    shutil.rmtree(Path(cdir), ignore_errors=True)
                    Path(cdir).mkdir(parents=True, exist_ok=True)

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    total_wall_s = round(time.perf_counter() - t_start, 2)

    dfmc_era5_bilin = integrate_ensemble_dfmc_series(era5_bilinear_baseline)
    dfmc_era5 = integrate_ensemble_dfmc_series(era5_corrdiff)
    dfmc_fcn3 = integrate_ensemble_dfmc_series(fcn3_corrdiff)
    # Seed StormCast hourly 10-hr DFMC from ERA5->CorrDiff DFMC at StormCast init time (continuous pre-conditioning!)
    sc_init_dfmc = dfmc_era5.get(sc_init_iso)
    dfmc_sc = (
        integrate_ensemble_dfmc_series(stormcast_conus, initial_dfmc_pct=sc_init_dfmc)
        if stormcast_conus
        else {}
    )

    runtime_meta = {
        "device": device_str,
        "gpu_name": gpu_name,
        "gpu_total_vram_gb": vram_gb,
        "peak_vram_allocated_gb": peak_vram_gb,
        "fcn3_status": fcn3_status,
        "fcn3_note": fcn3_note,
        "fcn3_wall_seconds": fcn3_wall_s,
        "corrdiff_wall_seconds": corrdiff_wall_s,
        "stormcast_status": stormcast_status,
        "stormcast_note": stormcast_note,
        "stormcast_wall_seconds": stormcast_wall_s,
        "total_wall_seconds": total_wall_s,
        "ensemble_members": int(ensemble_members),
        "stormcast_members": int(stormcast_members),
        "use_distilled_corrdiff": bool(use_distilled_corrdiff),
        "corrdiff_padded_shape": list(out_lat_full.shape),
        "cropped_shape": list(lat_2d.shape),
        "seed": int(seed),
        "stormcast_boundary_condition_disclosure": (
            "ERA5-reanalysis-conditioned 3 km hindcast: Stage C conditions hourly rollout on "
            "ARCO ERA5 reanalysis lateral/large-scale forcing (perfect boundary conditions), "
            "NOT an operational forecast without future boundary conditions."
        ),
        "rh_level_disclosure": (
            "Primary RH combines 2 m temperature (t2m) with lowest hybrid model level specific "
            "humidity (q1hl) and pressure (p1hl, ~10-20 m AGL); rh_hl1_pct is additionally "
            "evaluated using t1hl to quantify coastal marine-inversion vertical mismatch."
        ),
        "models": {
            "stage_a": {
                "id": "nvidia/fourcastnet3",
                "license": "Apache-2.0",
                "revision": "76ef0c60237e458b33196ba027134e27f3fc4538",
                "status": fcn3_status,
            },
            "stage_b": {
                "id": "nvidia/corrdiff-era5-hrrr",
                "license": "OpenMDW-1.1",
                "revision": "4534aa2d3d7a32157a10a54ee540d60693fab1b0",
                "checkpoint": "corrdiff-era5-hrrr-distil.mdlus"
                if use_distilled_corrdiff
                else "corrdiff-era5-hrrr.mdlus",
                "status": "ok",
            },
            "stage_c": {
                "id": "nvidia/stormcast-conus",
                "license": "OpenMDW-1.1",
                "revision": "bc8dd783f96fe0fa75fcff5bb67f66b549a5299f",
                "status": stormcast_status,
                "regime": "era5_reanalysis_conditioned_hindcast",
            },
        },
        "data_source": "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
    }

    _log(
        f"Earth-2 Cascade complete in {total_wall_s}s "
        f"(FCN3={fcn3_status}/{fcn3_wall_s}s, CorrDiff={corrdiff_wall_s}s, "
        f"StormCast={stormcast_status}/{stormcast_wall_s}s, peak_vram={peak_vram_gb} GB)."
    )

    return CascadeResult(
        init_time_utc=init_iso,
        bbox=bbox,
        lat_2d=lat_2d,
        lon_2d=lon_2d,
        land_mask_2d=land_mask_2d,
        era5_bilinear_baseline=era5_bilinear_baseline,
        era5_corrdiff=era5_corrdiff,
        fcn3_corrdiff=fcn3_corrdiff,
        stormcast_conus=stormcast_conus,
        dfmc_10h_era5_bilinear=dfmc_era5_bilin,
        dfmc_10h_era5_corrdiff=dfmc_era5,
        dfmc_10h_fcn3_corrdiff=dfmc_fcn3,
        dfmc_10h_stormcast_conus=dfmc_sc,
        fcn3_synoptic_summary=fcn3_synoptic_summary,
        runtime_meta=runtime_meta,
    )


def summarize_peak_fire_weather(
    ens_fields: dict[str, NDArray[np.float64]],
) -> dict[str, NDArray[np.float64]]:
    """Compute publication-ready 2-D raster layers for one timestamp's ensemble fields."""
    ws_s = summarize_ensemble(ens_fields["wind_ms"], axis=0)
    t_s = summarize_ensemble(ens_fields["t2m_c"], axis=0)
    rh_s = summarize_ensemble(ens_fields["rh_pct"], axis=0)
    vpd_s = summarize_ensemble(ens_fields["vpd_kpa"], axis=0)
    fwi_s = summarize_ensemble(ens_fields["ffwi"], axis=0)
    u_mean = np.nanmean(ens_fields["u10m"], axis=0)
    v_mean = np.nanmean(ens_fields["v10m"], axis=0)
    out = {
        "u10_mean_ms": u_mean,
        "v10_mean_ms": v_mean,
        "wind_mean_ms": ws_s["mean"],
        "wind_std_ms": ws_s["std"],
        "wind_p90_ms": ws_s["p90"],
        "wind_dir_deg": wind_direction_from_deg(u_mean, v_mean),
        "t2m_mean_c": t_s["mean"],
        "rh_mean_pct": rh_s["mean"],
        "vpd_mean_kpa": vpd_s["mean"],
        "ffwi_mean": fwi_s["mean"],
        "ffwi_p90": fwi_s["p90"],
    }
    if "marine_layer_inversion_c" in ens_fields:
        out["marine_layer_inversion_c"] = np.nanmean(ens_fields["marine_layer_inversion_c"], axis=0)
    if "llj_wind_shear_ms" in ens_fields:
        out["llj_wind_shear_ms"] = np.nanmean(ens_fields["llj_wind_shear_ms"], axis=0)
    return out
