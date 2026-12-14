"""SJSU WIRC August 2020 Dead Fuel Moisture Content (DFMC) NetCDF ingestor.

Parses Adam Kochanski & SJSU WIRC's published 2 km hourly California Dead Fuel
Moisture Content dataset (``fmrp_2020_08.nc`` + ``fmrp_coordinates.nc``, CC BY 4.0,
DOI ``10.31979/data.fg9p-zqbx``) or pre-clipped CZU NetCDF subsets, extracts
pre-ignition (2020-08-15..2020-08-16) and peak-spread (2020-08-18..2020-08-20)
1-hr / 10-hr / 100-hr / 1000-hr DFMC grids, reprojects onto north-up ``EPSG:32610``
(2 km UTM 10N), and writes governed COGs (``wirc_dfmc_2km.tif``) and WGS84
GeoParquet time series (``wirc_dfmc_timeseries.parquet``).

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import Affine, from_bounds
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from shapely.geometry import box

CZU_DEFAULT_BBOX: tuple[float, float, float, float] = (-122.35, 37.02, -122.02, 37.30)
UTM10N_CRS = "EPSG:32610"
WGS84_CRS = "EPSG:4326"
WIRC_EPOCH_UTC = datetime(2000, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

WIRC_ATTRIBUTION: dict[str, str] = {
    "dataset": "SJSU WIRC High-Resolution Dead Fuel Moisture Content (FMRP) — August 2020",
    "authors": "Adam Kochanski et al., San Jose State University Wildfire Interdisciplinary Research Center (WIRC)",
    "doi": "10.31979/data.fg9p-zqbx",
    "license": "CC BY 4.0",
    "sourceUrl": "http://www.met.sjsu.edu/~012762230/datasets/fmrp/fmrp_2020_08.nc",
}

# Canonical fuel moisture variable aliases across raw WIRC and clipped subsets
FM_VAR_ALIASES: dict[str, tuple[str, ...]] = {
    "1h": ("1h_FM", "dfmc_1h", "fm_1h", "FM1H", "fmc_1h"),
    "10h": ("10h_FM", "dfmc_10h", "fm_10h", "FM10H", "fmc_10h"),
    "100h": ("100h_FM", "dfmc_100h", "fm_100h", "FM100H", "fmc_100h"),
    "1000h": ("1000h_FM", "dfmc_1000h", "fm_1000h", "FM1000H", "fmc_1000h"),
}


@dataclass
class WircDfmcBundle:
    """Ingested WIRC 2 km DFMC grids on UTM 10N (``EPSG:32610``) + hourly time series."""

    source_path: Path
    coords_path: Path | None
    backend: str
    raw_units: str
    crs: str
    transform: Affine
    shape_2km: tuple[int, int]  # (ny_2km, nx_2km)
    bbox_wgs84: tuple[float, float, float, float]
    bbox_utm10n: tuple[float, float, float, float]
    # 2D grids (ny_2km, nx_2km) in percent (%) with NaN over ocean/nodata
    dfmc_10hr_pre_ignition_pct: np.ndarray
    dfmc_10hr_peak_spread_pct: np.ndarray
    dfmc_10hr_peak_min_pct: np.ndarray
    dfmc_1hr_peak_spread_pct: np.ndarray
    dfmc_100hr_pre_ignition_pct: np.ndarray
    dfmc_100hr_peak_spread_pct: np.ndarray
    dfmc_1000hr_peak_spread_pct: np.ndarray
    # Output paths written by ingest_wirc_dfmc
    cog_path: Path | None = None
    timeseries_path: Path | None = None
    hourly_records: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _parse_time_values(
    tags: Mapping[str, Any],
    n_steps: int,
    time_vals_override: Sequence[float] | None = None,
) -> list[datetime]:
    """Decode WIRC hourly timestamps (hours since 2000-01-01T00:00:00Z or 2020-08-01)."""
    vals: list[float] = []
    if time_vals_override is not None:
        vals = [float(v) for v in time_vals_override]
    else:
        raw_vals = tags.get("NETCDF_DIM_Time_VALUES") or tags.get("NETCDF_DIM_time_VALUES")
        if isinstance(raw_vals, str) and raw_vals.strip():
            cleaned = raw_vals.strip().strip("{}")
            for tok in cleaned.split(","):
                tok = tok.strip()
                if tok:
                    try:
                        vals.append(float(tok))
                    except ValueError:
                        pass

    # Detect epoch from Time#units if present
    epoch = WIRC_EPOCH_UTC
    units_str = str(tags.get("Time#units") or tags.get("time#units") or "").strip().lower()
    if "since" in units_str:
        after = units_str.split("since", 1)[1].strip().replace(" ", "T")
        try:
            parsed = datetime.fromisoformat(after.replace("z", "+00:00"))
            epoch = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            epoch = WIRC_EPOCH_UTC

    if len(vals) == n_steps and n_steps > 0:
        # WIRC fmrp_2020_08.nc stores hours since 2000-01-01 (180432 = 2020-08-01T00:00Z)
        if vals[0] >= 100_000.0:
            return [epoch + timedelta(hours=v) for v in vals]
        # Clipped subsets may store 0..743 hours since 2020-08-01T00:00Z
        if epoch == WIRC_EPOCH_UTC and vals[0] < 10_000.0:
            base = datetime(2020, 8, 1, 0, 0, 0, tzinfo=timezone.utc)
            return [base + timedelta(hours=v) for v in vals]
        return [epoch + timedelta(hours=v) for v in vals]

    # Default fallback: August 2020 hourly starting 2020-08-01T00:00Z
    base = datetime(2020, 8, 1, 0, 0, 0, tzinfo=timezone.utc)
    return [base + timedelta(hours=i) for i in range(n_steps)]


def _to_percent(arr: np.ndarray, raw_units: str) -> np.ndarray:
    """Clean fill values (``<= -999`` / negative / NaN) and convert ``g/g`` fraction to ``%``."""
    a = np.asarray(arr, dtype=np.float32)
    # WIRC uses -9999 as ocean/nodata fill value
    bad = (~np.isfinite(a)) | (a <= -999.0) | (a < 0.0)
    out = np.where(bad, np.nan, a).astype(np.float32)
    fin = out[np.isfinite(out)]
    if fin.size == 0:
        return out
    is_fraction = (
        ("g/g" in raw_units.lower())
        or ("kg/kg" in raw_units.lower())
        or (raw_units.strip() in {"1", "fraction", ""})
    )
    if is_fraction and float(np.nanpercentile(fin, 99)) <= 2.5:
        out = out * 100.0
    # Clamp impossible numeric artifacts (> 150% dead fuel moisture)
    out = np.where(np.isfinite(out) & (out <= 150.0), out, np.nan).astype(np.float32)
    return out


def _compute_utm_grid(
    bbox_wgs84: tuple[float, float, float, float],
    res_m: float = 2000.0,
) -> tuple[tuple[float, float, float, float], Affine, int, int]:
    """Snap CZU WGS84 bbox onto a clean north-up ``EPSG:32610`` grid with integer 2 km cells."""
    west, south, east, north = bbox_wgs84
    tr = Transformer.from_crs(WGS84_CRS, UTM10N_CRS, always_xy=True)
    xs, ys = tr.transform(
        [west, east, west, east],
        [south, south, north, north],
    )
    min_x = math.floor(min(xs) / res_m) * res_m
    max_x = math.ceil(max(xs) / res_m) * res_m
    min_y = math.floor(min(ys) / res_m) * res_m
    max_y = math.ceil(max(ys) / res_m) * res_m
    nx = max(1, int(round((max_x - min_x) / res_m)))
    ny = max(1, int(round((max_y - min_y) / res_m)))
    transform = from_bounds(min_x, min_y, max_x, max_y, nx, ny)
    return (min_x, min_y, max_x, max_y), transform, ny, nx


def _find_var_name(available: Sequence[str], aliases: Sequence[str]) -> str | None:
    avail_map = {a.lower(): a for a in available}
    for cand in aliases:
        if cand in available:
            return cand
        if cand.lower() in avail_map:
            return avail_map[cand.lower()]
    return None


def _regrid_curvilinear_to_utm(
    values_2d: np.ndarray,
    lat_2d: np.ndarray,
    lon_2d: np.ndarray,
    dst_transform: Affine,
    dst_ny: int,
    dst_nx: int,
) -> np.ndarray:
    """Nearest-neighbor projection of curvilinear ``(lat, lon)`` 2 km cells onto UTM 10N grid."""
    tr = Transformer.from_crs(WGS84_CRS, UTM10N_CRS, always_xy=True)
    src_x, src_y = tr.transform(lon_2d.astype(np.float64), lat_2d.astype(np.float64))

    # Build destination UTM cell centers
    cols = np.arange(dst_nx, dtype=np.float64) + 0.5
    rows = np.arange(dst_ny, dtype=np.float64) + 0.5
    dst_x = dst_transform.c + cols * dst_transform.a
    dst_y = dst_transform.f + rows * dst_transform.e
    gx, gy = np.meshgrid(dst_x, dst_y)

    # Flatten valid finite source points (still preserve ocean NaN so ocean stays NaN!)
    sx = src_x.ravel()
    sy = src_y.ravel()
    sv = values_2d.ravel()

    out = np.full((dst_ny, dst_nx), np.nan, dtype=np.float32)
    # Chunked nearest-neighbor lookup in UTM meters (exact, tiny grid <= ~3000 pts)
    max_dist_sq = (2500.0) ** 2
    for r in range(dst_ny):
        dx = gx[r, :, np.newaxis] - sx[np.newaxis, :]
        dy = gy[r, :, np.newaxis] - sy[np.newaxis, :]
        d2 = dx * dx + dy * dy
        idx = np.argmin(d2, axis=1)
        min_d2 = d2[np.arange(dst_nx), idx]
        chosen = sv[idx]
        out[r, :] = np.where(min_d2 <= max_dist_sq, chosen, np.nan).astype(np.float32)
    return out


def _read_wirc_via_rasterio(
    nc_path: Path,
    coords_path: Path | None,
    bbox_wgs84: tuple[float, float, float, float],
    dst_transform: Affine,
    dst_ny: int,
    dst_nx: int,
    window_start_utc: datetime,
    window_end_utc: datetime,
) -> dict[str, Any]:
    """Windowed read of SJSU WIRC NetCDF-4 via bundled GDAL ``netCDF`` driver."""
    west, south, east, north = bbox_wgs84
    halo_deg = 0.08

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.Env(GDAL_NETCDF_BOTTOMUP="NO"):
            with rasterio.open(str(nc_path)) as root:
                subdatasets = list(root.subdatasets)

            sds_by_name: dict[str, str] = {}
            for sds in subdatasets:
                vname = sds.rsplit(":", 1)[-1]
                sds_by_name[vname] = sds

            var_10h = _find_var_name(list(sds_by_name.keys()), FM_VAR_ALIASES["10h"])
            if var_10h is None:
                raise ValueError(
                    f"WIRC NetCDF {nc_path.name!r} missing 10-hr DFMC variable. "
                    f"Available: {sorted(sds_by_name.keys())}"
                )

            var_map = {
                "1h": _find_var_name(list(sds_by_name.keys()), FM_VAR_ALIASES["1h"]),
                "10h": var_10h,
                "100h": _find_var_name(list(sds_by_name.keys()), FM_VAR_ALIASES["100h"]),
                "1000h": _find_var_name(list(sds_by_name.keys()), FM_VAR_ALIASES["1000h"]),
            }

            with rasterio.open(sds_by_name[var_10h]) as ref:
                src_crs = ref.crs
                src_transform = ref.transform
                src_h, src_w = ref.height, ref.width
                n_steps = ref.count
                tags = dict(ref.tags())
                raw_units = str(tags.get(f"{var_10h}#units") or tags.get("units") or "g/g")

            timestamps = _parse_time_values(tags, n_steps)
            sel_indices = [
                i
                for i, dt in enumerate(timestamps)
                if window_start_utc <= dt <= window_end_utc
            ]
            if not sel_indices:
                # Fallback to all timesteps if file covers a custom short window
                sel_indices = list(range(n_steps))
            band_indices = [i + 1 for i in sel_indices]
            sel_times = [timestamps[i] for i in sel_indices]

            # Determine spatial read window (fast windowed read even on 1.1 GB statewide fmrp_2020_08.nc!)
            has_native_crs = src_crs is not None and not src_transform.is_identity
            lat_sub: np.ndarray | None = None
            lon_sub: np.ndarray | None = None

            if has_native_crs:
                tr = Transformer.from_crs(WGS84_CRS, src_crs, always_xy=True)
                px, py = tr.transform(
                    [west - halo_deg, east + halo_deg, west - halo_deg, east + halo_deg],
                    [south - halo_deg, south - halo_deg, north + halo_deg, north + halo_deg],
                )
                inv = ~src_transform
                cols_f, rows_f = [], []
                for x_v, y_v in zip(px, py):
                    c_f, r_f = inv * (x_v, y_v)
                    cols_f.append(c_f)
                    rows_f.append(r_f)
                c0 = max(0, int(math.floor(min(cols_f))) - 2)
                c1 = min(src_w, int(math.ceil(max(cols_f))) + 2)
                r0 = max(0, int(math.floor(min(rows_f))) - 2)
                r1 = min(src_h, int(math.ceil(max(rows_f))) + 2)
                win = Window(col_off=c0, row_off=r0, width=max(1, c1 - c0), height=max(1, r1 - r0))
                win_transform = rasterio.windows.transform(win, src_transform)
            else:
                # Use embedded XLAT/XLONG or external fmrp_coordinates.nc
                lat_sds = sds_by_name.get("XLAT") or sds_by_name.get("lat")
                lon_sds = sds_by_name.get("XLONG") or sds_by_name.get("lon")
                if (lat_sds is None or lon_sds is None) and coords_path is not None and coords_path.is_file():
                    with rasterio.open(str(coords_path)) as croot:
                        for csds in croot.subdatasets:
                            cname = csds.rsplit(":", 1)[-1]
                            if cname.upper() in ("XLAT", "LAT"):
                                lat_sds = csds
                            elif cname.upper() in ("XLONG", "LON"):
                                lon_sds = csds
                if lat_sds is None or lon_sds is None:
                    raise ValueError(
                        "WIRC NetCDF lacks spatial_ref CRS and XLAT/XLONG coordinates; pass wirc_coords_path."
                    )
                with rasterio.open(lat_sds) as slat, rasterio.open(lon_sds) as slon:
                    lat_full = slat.read(1).astype(np.float32)
                    lon_full = slon.read(1).astype(np.float32)
                in_box = (
                    (lat_full >= south - halo_deg)
                    & (lat_full <= north + halo_deg)
                    & (lon_full >= west - halo_deg)
                    & (lon_full <= east + halo_deg)
                )
                ys, xs = np.where(in_box)
                if ys.size == 0:
                    raise ValueError(f"WIRC coordinates do not intersect bbox {bbox_wgs84}.")
                r0 = max(0, int(ys.min()) - 2)
                r1 = min(src_h, int(ys.max()) + 3)
                c0 = max(0, int(xs.min()) - 2)
                c1 = min(src_w, int(xs.max()) + 3)
                win = Window(col_off=c0, row_off=r0, width=c1 - c0, height=r1 - r0)
                lat_sub = lat_full[r0:r1, c0:c1]
                lon_sub = lon_full[r0:r1, c0:c1]
                win_transform = None

            # Read selected timesteps for each available fuel moisture class on the small window
            raw_stacks: dict[str, np.ndarray] = {}
            for key, vname in var_map.items():
                if vname is None:
                    continue
                with rasterio.open(sds_by_name[vname]) as sub:
                    cube = sub.read(band_indices, window=win)
                raw_stacks[key] = _to_percent(cube, raw_units)

            # Reproject each timestep onto the north-up 2 km UTM 10N grid (exact nearest-cell preservation)
            utm_stacks: dict[str, np.ndarray] = {}
            for key, cube in raw_stacks.items():
                out_cube = np.full((len(sel_times), dst_ny, dst_nx), np.nan, dtype=np.float32)
                if has_native_crs and win_transform is not None:
                    for ti in range(cube.shape[0]):
                        reproject(
                            source=cube[ti],
                            destination=out_cube[ti],
                            src_transform=win_transform,
                            src_crs=src_crs,
                            src_nodata=np.nan,
                            dst_transform=dst_transform,
                            dst_crs=UTM10N_CRS,
                            dst_nodata=np.nan,
                            resampling=Resampling.nearest,
                        )
                else:
                    assert lat_sub is not None and lon_sub is not None
                    for ti in range(cube.shape[0]):
                        out_cube[ti] = _regrid_curvilinear_to_utm(
                            cube[ti], lat_sub, lon_sub, dst_transform, dst_ny, dst_nx
                        )
                utm_stacks[key] = out_cube

            return {
                "backend": "rasterio_gdal_netcdf",
                "raw_units": raw_units,
                "src_crs": str(src_crs) if src_crs is not None else "curvilinear_wgs84",
                "src_shape": (src_h, src_w),
                "window_shape": (int(win.height), int(win.width)),
                "total_file_timesteps": n_steps,
                "timestamps": sel_times,
                "utm_stacks": utm_stacks,
                "variables_found": {k: v for k, v in var_map.items() if v is not None},
            }


def _period_label(dt: datetime) -> str:
    d = dt.date()
    if datetime(2020, 8, 15).date() <= d <= datetime(2020, 8, 16).date():
        return "pre_ignition"
    if d == datetime(2020, 8, 17).date():
        return "ignition_transition"
    if datetime(2020, 8, 18).date() <= d <= datetime(2020, 8, 20).date():
        return "peak_spread"
    if d < datetime(2020, 8, 15).date():
        return "early_august"
    return "post_peak"


def _temporal_reduce(
    cube: np.ndarray | None,
    mask_t: np.ndarray,
    *,
    mode: str = "mean",
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    if cube is None:
        if fallback is not None:
            return fallback.copy()
        raise ValueError("Cannot reduce missing fuel moisture cube without fallback.")
    sub = cube[mask_t] if np.any(mask_t) else cube
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if mode == "min":
            return np.nanmin(sub, axis=0).astype(np.float32)
        return np.nanmean(sub, axis=0).astype(np.float32)


def _write_wirc_2km_cog(
    out_path: Path,
    *,
    bands: Sequence[tuple[str, np.ndarray]],
    transform: Affine,
    crs: str,
) -> Path:
    ny, nx = bands[0][1].shape
    profile = {
        "driver": "GTiff",
        "height": ny,
        "width": nx,
        "count": len(bands),
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": -9999.0,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "DEFLATE",
        "predictor": 3,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        for idx, (desc, arr) in enumerate(bands, start=1):
            clean = np.where(np.isfinite(arr), arr, -9999.0).astype(np.float32)
            dst.write(clean, idx)
            dst.set_band_description(idx, desc)
        dst.update_tags(
            SOURCE_DATASET=WIRC_ATTRIBUTION["dataset"],
            SOURCE_DOI=WIRC_ATTRIBUTION["doi"],
            SOURCE_LICENSE=WIRC_ATTRIBUTION["license"],
            UNITS="percent_dead_fuel_moisture",
        )
    return out_path


def ingest_wirc_dfmc(
    wirc_dfmc_path: str | Path,
    out_dir: str | Path,
    *,
    wirc_coords_path: str | Path | None = None,
    bbox_wgs84: tuple[float, float, float, float] = CZU_DEFAULT_BBOX,
    grid_res_m: float = 2000.0,
    window_start_utc: datetime = datetime(2020, 8, 14, 0, 0, tzinfo=timezone.utc),
    window_end_utc: datetime = datetime(2020, 8, 22, 23, 0, tzinfo=timezone.utc),
) -> WircDfmcBundle:
    """Ingest SJSU WIRC 2 km DFMC NetCDF into governed UTM 10N COG + WGS84 GeoParquet time series."""
    nc_path = Path(wirc_dfmc_path)
    if not nc_path.is_file():
        raise FileNotFoundError(f"WIRC DFMC NetCDF not found: {nc_path}")
    coords_p = Path(wirc_coords_path) if wirc_coords_path is not None else None
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    bbox_utm, utm_transform, ny_2km, nx_2km = _compute_utm_grid(bbox_wgs84, res_m=grid_res_m)

    loaded = _read_wirc_via_rasterio(
        nc_path,
        coords_p,
        bbox_wgs84,
        utm_transform,
        ny_2km,
        nx_2km,
        window_start_utc,
        window_end_utc,
    )
    timestamps: list[datetime] = loaded["timestamps"]
    stacks: dict[str, np.ndarray] = loaded["utm_stacks"]

    pre_mask = np.array(
        [datetime(2020, 8, 15).date() <= dt.date() <= datetime(2020, 8, 16).date() for dt in timestamps],
        dtype=bool,
    )
    peak_mask = np.array(
        [datetime(2020, 8, 18).date() <= dt.date() <= datetime(2020, 8, 20).date() for dt in timestamps],
        dtype=bool,
    )
    if not np.any(pre_mask):
        half = max(1, len(timestamps) // 2)
        pre_mask = np.zeros(len(timestamps), dtype=bool)
        pre_mask[:half] = True
    if not np.any(peak_mask):
        half = max(1, len(timestamps) // 2)
        peak_mask = np.zeros(len(timestamps), dtype=bool)
        peak_mask[half:] = True

    c10 = stacks["10h"]
    c1 = stacks.get("1h")
    c100 = stacks.get("100h")
    c1000 = stacks.get("1000h")

    dfmc_10h_pre = _temporal_reduce(c10, pre_mask, mode="mean")
    dfmc_10h_peak = _temporal_reduce(c10, peak_mask, mode="mean")
    dfmc_10h_peak_min = _temporal_reduce(c10, peak_mask, mode="min")
    dfmc_1h_peak = _temporal_reduce(c1, peak_mask, mode="mean", fallback=dfmc_10h_peak * 0.72)
    dfmc_100h_pre = _temporal_reduce(c100, pre_mask, mode="mean", fallback=dfmc_10h_pre * 1.35)
    dfmc_100h_peak = _temporal_reduce(c100, peak_mask, mode="mean", fallback=dfmc_10h_peak * 1.35)
    dfmc_1000h_peak = _temporal_reduce(c1000, peak_mask, mode="mean", fallback=dfmc_100h_peak * 1.35)

    cog_path = _write_wirc_2km_cog(
        out_root / "wirc_dfmc_2km.tif",
        bands=[
            ("dfmc_10hr_pre_ignition_pct", dfmc_10h_pre),
            ("dfmc_10hr_peak_spread_pct", dfmc_10h_peak),
            ("dfmc_1hr_peak_spread_pct", dfmc_1h_peak),
            ("dfmc_100hr_peak_spread_pct", dfmc_100h_peak),
            ("dfmc_1000hr_peak_spread_pct", dfmc_1000h_peak),
            ("dfmc_100hr_pre_ignition_pct", dfmc_100h_pre),
            ("dfmc_10hr_peak_min_pct", dfmc_10h_peak_min),
        ],
        transform=utm_transform,
        crs=UTM10N_CRS,
    )

    # Build WGS84 GeoParquet hourly domain time series with exact WIRC CC BY 4.0 provenance
    domain_geom = box(*bbox_wgs84)
    hourly_records: list[dict[str, Any]] = []
    for ti, dt in enumerate(timestamps):
        v10 = c10[ti]
        fin10 = v10[np.isfinite(v10)]
        v1 = c1[ti] if c1 is not None else None
        v100 = c100[ti] if c100 is not None else None
        v1000 = c1000[ti] if c1000 is not None else None
        fin1 = v1[np.isfinite(v1)] if v1 is not None else np.array([], dtype=np.float32)
        fin100 = v100[np.isfinite(v100)] if v100 is not None else np.array([], dtype=np.float32)
        fin1000 = v1000[np.isfinite(v1000)] if v1000 is not None else np.array([], dtype=np.float32)
        hourly_records.append(
            {
                "timestamp_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "period": _period_label(dt),
                "valid_land_cells": int(fin10.size),
                "dfmc_1hr_mean_pct": round(float(np.mean(fin1)), 3) if fin1.size else None,
                "dfmc_10hr_mean_pct": round(float(np.mean(fin10)), 3) if fin10.size else None,
                "dfmc_10hr_min_pct": round(float(np.min(fin10)), 3) if fin10.size else None,
                "dfmc_10hr_p10_pct": round(float(np.percentile(fin10, 10)), 3) if fin10.size else None,
                "dfmc_10hr_p90_pct": round(float(np.percentile(fin10, 90)), 3) if fin10.size else None,
                "dfmc_100hr_mean_pct": round(float(np.mean(fin100)), 3) if fin100.size else None,
                "dfmc_1000hr_mean_pct": round(float(np.mean(fin1000)), 3) if fin1000.size else None,
                "source_doi": WIRC_ATTRIBUTION["doi"],
                "source_license": WIRC_ATTRIBUTION["license"],
                "geometry": domain_geom,
            }
        )

    ts_path = out_root / "wirc_dfmc_timeseries.parquet"
    gpd.GeoDataFrame(hourly_records, crs=WGS84_CRS).to_parquet(ts_path, index=False)

    valid_land_cells = int(np.sum(np.isfinite(dfmc_10h_peak)))
    meta = {
        "attribution": WIRC_ATTRIBUTION,
        "backend": loaded["backend"],
        "rawUnits": loaded["raw_units"],
        "outputUnits": "percent (%)",
        "nativeCrs": loaded["src_crs"],
        "nativeGridShape": list(loaded["src_shape"]),
        "windowShape": list(loaded["window_shape"]),
        "variablesFound": loaded["variables_found"],
        "totalFileTimesteps": loaded["total_file_timesteps"],
        "extractedHourlyTimesteps": len(timestamps),
        "preIgnitionHours": int(np.sum(pre_mask)),
        "peakSpreadHours": int(np.sum(peak_mask)),
        "utmGridShape2km": [ny_2km, nx_2km],
        "validLandCells2km": valid_land_cells,
        "domainSummaryPct": {
            "dfmc10hrPreIgnitionMean": round(float(np.nanmean(dfmc_10h_pre)), 3) if valid_land_cells else None,
            "dfmc10hrPeakSpreadMean": round(float(np.nanmean(dfmc_10h_peak)), 3) if valid_land_cells else None,
            "dfmc10hrPeakSpreadMin": round(float(np.nanmin(dfmc_10h_peak_min)), 3) if valid_land_cells else None,
            "dfmc1hrPeakSpreadMean": round(float(np.nanmean(dfmc_1h_peak)), 3) if valid_land_cells else None,
            "dfmc100hrPreIgnitionMean": round(float(np.nanmean(dfmc_100h_pre)), 3) if valid_land_cells else None,
            "dfmc100hrPeakSpreadMean": round(float(np.nanmean(dfmc_100h_peak)), 3) if valid_land_cells else None,
            "dfmc1000hrPeakSpreadMean": round(float(np.nanmean(dfmc_1000h_peak)), 3) if valid_land_cells else None,
        },
    }

    return WircDfmcBundle(
        source_path=nc_path,
        coords_path=coords_p,
        backend=loaded["backend"],
        raw_units=loaded["raw_units"],
        crs=UTM10N_CRS,
        transform=utm_transform,
        shape_2km=(ny_2km, nx_2km),
        bbox_wgs84=bbox_wgs84,
        bbox_utm10n=bbox_utm,
        dfmc_10hr_pre_ignition_pct=dfmc_10h_pre,
        dfmc_10hr_peak_spread_pct=dfmc_10h_peak,
        dfmc_10hr_peak_min_pct=dfmc_10h_peak_min,
        dfmc_1hr_peak_spread_pct=dfmc_1h_peak,
        dfmc_100hr_pre_ignition_pct=dfmc_100h_pre,
        dfmc_100hr_peak_spread_pct=dfmc_100h_peak,
        dfmc_1000hr_peak_spread_pct=dfmc_1000h_peak,
        cog_path=cog_path,
        timeseries_path=ts_path,
        hourly_records=hourly_records,
        metadata=meta,
    )


def extract_wirc_hourly_at_points(
    wirc_dfmc_path: str | Path,
    points_wgs84: Mapping[str, tuple[float, float]],
    *,
    wirc_coords_path: str | Path | None = None,
    fm_class: str = "10h",
    max_curvilinear_dist_m: float = 2500.0,
) -> tuple[list[datetime], dict[str, dict[str, Any]]]:
    """Extract native hourly WIRC DFMC time series (%) at arbitrary WGS84 ``(lon, lat)`` points.

    Reads directly from the source WIRC NetCDF (e.g. ``czu_wirc_dfmc_2020_08.nc`` or
    ``fmrp_2020_08.nc``) without cropping to the tight CZU fusion bbox, ensuring regional
    Santa Cruz Mountain RAWS stations (``BNDC1``, ``CTOC1``, ``LSGC1``) are never dropped.
    """
    nc_path = Path(wirc_dfmc_path)
    if not nc_path.is_file():
        raise FileNotFoundError(f"WIRC DFMC NetCDF not found: {nc_path}")
    coords_p = Path(wirc_coords_path) if wirc_coords_path is not None else None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.Env(GDAL_NETCDF_BOTTOMUP="NO"):
            with rasterio.open(str(nc_path)) as root:
                subdatasets = list(root.subdatasets)

            sds_by_name: dict[str, str] = {s.rsplit(":", 1)[-1]: s for s in subdatasets}
            aliases = FM_VAR_ALIASES.get(fm_class, FM_VAR_ALIASES["10h"])
            var_name = _find_var_name(list(sds_by_name.keys()), aliases)
            if var_name is None:
                raise ValueError(
                    f"WIRC NetCDF {nc_path.name!r} missing {fm_class} DFMC variable. "
                    f"Available: {sorted(sds_by_name.keys())}"
                )

            with rasterio.open(sds_by_name[var_name]) as sub:
                src_crs = sub.crs
                src_transform = sub.transform
                src_h, src_w = sub.height, sub.width
                n_steps = sub.count
                tags = dict(sub.tags())
                raw_units = str(tags.get(f"{var_name}#units") or tags.get("units") or "g/g")
                timestamps = _parse_time_values(tags, n_steps)

                has_native_crs = src_crs is not None and not src_transform.is_identity
                results: dict[str, dict[str, Any]] = {}

                if has_native_crs:
                    tr = Transformer.from_crs(WGS84_CRS, src_crs, always_xy=True)
                    inv = ~src_transform
                    for pid, (lon, lat) in points_wgs84.items():
                        px, py = tr.transform(float(lon), float(lat))
                        col_f, row_f = inv * (px, py)
                        ri, ci = int(math.floor(row_f)), int(math.floor(col_f))
                        if 0 <= ri < src_h and 0 <= ci < src_w:
                            raw_ts = sub.read(window=Window(ci, ri, 1, 1))[:, 0, 0]
                            pct_ts = _to_percent(raw_ts, raw_units).astype(np.float64)
                            results[pid] = {
                                "inWircNetcdf": bool(np.any(np.isfinite(pct_ts))),
                                "gridRowCol": [ri, ci],
                                "valuesPct": pct_ts,
                            }
                        else:
                            results[pid] = {
                                "inWircNetcdf": False,
                                "gridRowCol": None,
                                "valuesPct": np.full(n_steps, np.nan, dtype=np.float64),
                            }
                else:
                    lat_sds = sds_by_name.get("XLAT") or sds_by_name.get("lat")
                    lon_sds = sds_by_name.get("XLONG") or sds_by_name.get("lon")
                    if (lat_sds is None or lon_sds is None) and coords_p is not None and coords_p.is_file():
                        with rasterio.open(str(coords_p)) as croot:
                            for csds in croot.subdatasets:
                                cname = csds.rsplit(":", 1)[-1].upper()
                                if cname in ("XLAT", "LAT"):
                                    lat_sds = csds
                                elif cname in ("XLONG", "LON"):
                                    lon_sds = csds
                    if lat_sds is None or lon_sds is None:
                        raise ValueError("WIRC NetCDF lacks CRS and XLAT/XLONG coordinates.")
                    with rasterio.open(lat_sds) as slat, rasterio.open(lon_sds) as slon:
                        lat_full = slat.read(1).astype(np.float64)
                        lon_full = slon.read(1).astype(np.float64)
                    tr_utm = Transformer.from_crs(WGS84_CRS, UTM10N_CRS, always_xy=True)
                    gx, gy = tr_utm.transform(lon_full, lat_full)
                    for pid, (lon, lat) in points_wgs84.items():
                        ux, uy = tr_utm.transform(float(lon), float(lat))
                        d2 = (gx - ux) ** 2 + (gy - uy) ** 2
                        flat_idx = int(np.argmin(d2))
                        ri, ci = divmod(flat_idx, src_w)
                        dist_m = math.sqrt(float(d2[ri, ci]))
                        if dist_m <= max_curvilinear_dist_m:
                            raw_ts = sub.read(window=Window(ci, ri, 1, 1))[:, 0, 0]
                            pct_ts = _to_percent(raw_ts, raw_units).astype(np.float64)
                            results[pid] = {
                                "inWircNetcdf": bool(np.any(np.isfinite(pct_ts))),
                                "gridRowCol": [ri, ci],
                                "valuesPct": pct_ts,
                            }
                        else:
                            results[pid] = {
                                "inWircNetcdf": False,
                                "gridRowCol": None,
                                "valuesPct": np.full(n_steps, np.nan, dtype=np.float64),
                            }

                return timestamps, results

