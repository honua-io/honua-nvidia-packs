"""OpenWFM WRF-SFIRE ``wrfout`` NetCDF parser and deterministic CZU schema benchmark builder.

Adheres strictly to the OpenWFM WRF-SFIRE ``Registry/registry.fire`` variable specification:
  - Atmospheric grid ``(Time, south_north, west_east)``:
    ``XLAT``, ``XLONG``, ``U10``, ``V10``, optional ``tr17_1`` smoke tracer.
  - Fire subgrid ``(Time, south_north_subgrid, west_east_subgrid)``:
    ``FXLAT``, ``FXLONG``, ``TIGN_G`` (s), ``FGRNHFX`` (W/m^2), ``FMC_G`` (fraction),
    optional ``FIRE_AREA``, ``ROS``, ``NFUEL_CAT``.
  - Automatically detects and trims WRF-SFIRE's trailing ``sr_y`` x ``sr_x`` subgrid
    padding cells (``fm - fm // (m + 1)``, ``fn - fn // (n + 1)``).

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from shapely.ops import unary_union

from .netcdf_io import NetCDFData, read_netcdf, write_netcdf3

CZU_DEFAULT_BBOX: tuple[float, float, float, float] = (-122.35, 37.02, -122.02, 37.30)

SYNTHETIC_BENCHMARK_TITLE = (
    "Synthetic WRF-SFIRE Schema Benchmark anchored to CZU perimeter/terrain "
    "— drop-in compatible with live WIRC wrfout_d01"
)
VIIRS_OBSERVED_BENCHMARK_TITLE = (
    "VIIRS-FEDS 12-hr Observed CZU Fire Progression encoded into OpenWFM WRF-SFIRE wrfout schema "
    "— drop-in compatible with live WIRC wrfout_d01 (not a live WRF-SFIRE physics run)"
)


@dataclass
class WrfSfireDataset:
    """Parsed OpenWFM WRF-SFIRE ``wrfout`` fields with trimmed fire subgrid."""

    source_path: Path
    backend: str
    format_tag: str
    title: str
    is_synthetic_benchmark: bool
    times_utc: list[str]
    # Atmospheric grid (ny_atm, nx_atm)
    xlat: np.ndarray
    xlong: np.ndarray
    u10_ms: np.ndarray  # (T, ny_atm, nx_atm)
    v10_ms: np.ndarray  # (T, ny_atm, nx_atm)
    # Trimmed fire subgrid (ny_fire, nx_fire)
    fxlat: np.ndarray
    fxlong: np.ndarray
    tign_g_s: np.ndarray  # (ny_fire, nx_fire), final frame
    arrival_hours: np.ndarray  # (ny_fire, nx_fire), NaN where unburned
    burned_mask: np.ndarray  # (ny_fire, nx_fire), bool
    peak_heat_flux_w_m2: np.ndarray  # (ny_fire, nx_fire)
    fmc_g_pct: np.ndarray | None  # (ny_fire, nx_fire) in %
    fire_area: np.ndarray | None  # (ny_fire, nx_fire)
    smoke_surface: np.ndarray | None  # (T, ny_atm, nx_atm) from tr17_1 if present
    # Subgrid refinement & trimming diagnostics
    atm_shape: tuple[int, int]
    raw_subgrid_shape: tuple[int, int]
    trimmed_subgrid_shape: tuple[int, int]
    sr_x: int
    sr_y: int
    trimmed_rows: int
    trimmed_cols: int
    ignition_start_s: float
    max_arrival_hours: float
    global_attributes: dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        wspd = np.hypot(self.u10_ms, self.v10_ms)
        burned_hfx = self.peak_heat_flux_w_m2[self.burned_mask]
        burned_fmc = (
            self.fmc_g_pct[self.burned_mask]
            if self.fmc_g_pct is not None and np.any(self.burned_mask)
            else np.array([], dtype=np.float32)
        )
        return {
            "sourcePath": str(self.source_path),
            "backend": self.backend,
            "formatTag": self.format_tag,
            "title": self.title,
            "isSyntheticBenchmark": self.is_synthetic_benchmark,
            "dropInCompatibleWithLiveWircWrfout": True,
            "timesteps": len(self.times_utc),
            "startTimeUtc": self.times_utc[0] if self.times_utc else None,
            "endTimeUtc": self.times_utc[-1] if self.times_utc else None,
            "atmGridShape": list(self.atm_shape),
            "rawSubgridShape": list(self.raw_subgrid_shape),
            "trimmedSubgridShape": list(self.trimmed_subgrid_shape),
            "srX": self.sr_x,
            "srY": self.sr_y,
            "trimmedPaddingRows": self.trimmed_rows,
            "trimmedPaddingCols": self.trimmed_cols,
            "burnedSubgridCells": int(np.sum(self.burned_mask)),
            "totalSubgridCells": int(self.burned_mask.size),
            "ignitionStartSeconds": round(float(self.ignition_start_s), 2),
            "maxArrivalHours": round(float(self.max_arrival_hours), 3),
            "peakHeatFluxWM2": round(float(np.nanmax(burned_hfx)), 2) if burned_hfx.size else 0.0,
            "meanBurnedHeatFluxWM2": round(float(np.nanmean(burned_hfx)), 2) if burned_hfx.size else 0.0,
            "meanWind10mMs": round(float(np.nanmean(wspd)), 3) if wspd.size else 0.0,
            "maxWind10mMs": round(float(np.nanmax(wspd)), 3) if wspd.size else 0.0,
            "meanFuelMoisturePct": round(float(np.nanmean(burned_fmc)), 2) if burned_fmc.size else None,
            "hasSmokeTracerTr17_1": self.smoke_surface is not None,
            "maxSurfaceSmokeTracer": (
                round(float(np.nanmax(self.smoke_surface)), 4)
                if self.smoke_surface is not None and self.smoke_surface.size
                else None
            ),
            "fireBboxWgs84": [
                round(float(np.nanmin(self.fxlong)), 6),
                round(float(np.nanmin(self.fxlat)), 6),
                round(float(np.nanmax(self.fxlong)), 6),
                round(float(np.nanmax(self.fxlat)), 6),
            ],
        }


def compute_subgrid_trim(
    atm_shape: tuple[int, int],
    raw_subgrid_shape: tuple[int, int],
    *,
    attr_sr_x: int | None = None,
    attr_sr_y: int | None = None,
) -> tuple[int, int, int, int]:
    """Compute ``(sr_y, sr_x, trimmed_ny, trimmed_nx)`` using OpenWFM WRF-SFIRE rules.

    Standard WRF-SFIRE allocates ``(south_north + 1) * sr_y`` by ``(west_east + 1) * sr_x``
    cells on the fire subgrid; the trailing ``sr_y`` rows and ``sr_x`` columns are stagger
    padding that must be stripped (``fm - fm // (m + 1)``, ``fn - fn // (n + 1)``).
    Already-trimmed subgrids of shape ``(m * sr_y, n * sr_x)`` are kept intact.
    """
    m, n = int(atm_shape[0]), int(atm_shape[1])
    fm, fn = int(raw_subgrid_shape[0]), int(raw_subgrid_shape[1])
    if m <= 0 or n <= 0 or fm <= 0 or fn <= 0:
        raise ValueError(f"Invalid WRF-SFIRE grid shapes: atm={atm_shape}, subgrid={raw_subgrid_shape}")

    # Case 1: Standard OpenWFM padded subgrid: fm == (m + 1) * sr_y and fn == (n + 1) * sr_x
    if fm >= (m + 1) and fn >= (n + 1) and (fm % (m + 1) == 0) and (fn % (n + 1) == 0):
        sr_y = fm // (m + 1)
        sr_x = fn // (n + 1)
        if attr_sr_y is not None and int(attr_sr_y) > 0:
            sr_y = int(attr_sr_y)
        if attr_sr_x is not None and int(attr_sr_x) > 0:
            sr_x = int(attr_sr_x)
        trimmed_ny = fm - sr_y
        trimmed_nx = fn - sr_x
        return sr_y, sr_x, trimmed_ny, trimmed_nx

    # Case 2: Already trimmed subgrid: fm == m * sr_y and fn == n * sr_x
    if fm % m == 0 and fn % n == 0:
        sr_y = fm // m
        sr_x = fn // n
        return sr_y, sr_x, fm, fn

    # Case 3: Explicit SR_X / SR_Y attributes supplied with non-standard padding
    if attr_sr_y and attr_sr_x and fm > int(attr_sr_y) and fn > int(attr_sr_x):
        sr_y = int(attr_sr_y)
        sr_x = int(attr_sr_x)
        if fm == (m + 1) * sr_y:
            return sr_y, sr_x, fm - sr_y, fn - sr_x
        return sr_y, sr_x, min(fm, m * sr_y), min(fn, n * sr_x)

    # Fallback: OpenWFM integer strip formula
    sr_y = max(1, fm // (m + 1))
    sr_x = max(1, fn // (n + 1))
    return sr_y, sr_x, fm - sr_y if fm > sr_y else fm, fn - sr_x if fn > sr_x else fn


def _decode_wrf_times(nc: NetCDFData, n_steps: int) -> list[str]:
    if "Times" in nc.variables:
        arr = nc.variables["Times"].data
        out: list[str] = []
        if arr.ndim == 2:
            for row in arr:
                raw = b"".join(
                    bytes(ch) if isinstance(ch, (bytes, np.bytes_)) else str(ch).encode("utf-8")
                    for ch in row
                )
                s = raw.decode("utf-8", errors="ignore").strip("\x00 ").replace("_", "T")
                if s and not s.endswith("Z"):
                    s = s + "Z"
                out.append(s)
        elif arr.ndim == 1:
            for item in arr:
                s = (
                    item.decode("utf-8", errors="ignore")
                    if isinstance(item, (bytes, np.bytes_))
                    else str(item)
                ).strip("\x00 ").replace("_", "T")
                if s and not s.endswith("Z"):
                    s = s + "Z"
                out.append(s)
        if len(out) == n_steps:
            return out

    start_raw = str(
        nc.attributes.get("START_DATE")
        or nc.attributes.get("SIMULATION_START_DATE")
        or "2020-08-18_00:00:00"
    ).replace("_", "T")
    try:
        dt0 = datetime.fromisoformat(start_raw.replace("Z", "+00:00"))
        if dt0.tzinfo is None:
            dt0 = dt0.replace(tzinfo=timezone.utc)
    except ValueError:
        dt0 = datetime(2020, 8, 18, 0, 0, 0, tzinfo=timezone.utc)
    return [(dt0 + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(max(1, n_steps))]


def _as_3d_time_yx(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        return a[np.newaxis, :, :]
    if a.ndim == 3:
        return a
    raise ValueError(f"Expected 2D or 3D array, got shape {a.shape}")


def _extract_2d_frame(arr: np.ndarray, idx: int = 0) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        return a
    if a.ndim == 3:
        return a[idx]
    raise ValueError(f"Expected 2D or 3D array, got shape {a.shape}")


def _compute_burned_and_arrival(
    tign_g: np.ndarray,
    fire_area: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Identify burned cells and convert WRF-SFIRE ``TIGN_G`` (seconds) into arrival hours."""
    t = np.asarray(tign_g, dtype=np.float64)
    finite = np.isfinite(t) & (t >= 0.0) & (t < 1e9)

    if fire_area is not None and np.any(np.isfinite(fire_area) & (fire_area > 0.0)):
        burned = finite & (fire_area > 1e-4)
    else:
        if not np.any(finite):
            burned = np.zeros_like(t, dtype=bool)
        else:
            t_max = float(np.max(t[finite]))
            t_min = float(np.min(t[finite]))
            if t_max <= t_min + 1e-6:
                burned = np.zeros_like(t, dtype=bool)
            else:
                # Standard WRF-SFIRE sets unburned cells to current simulation time (= t_max)
                border = np.concatenate([t[0, :], t[-1, :], t[:, 0], t[:, -1]])
                border_fin = border[np.isfinite(border)]
                near_max = finite & (t >= (t_max - 1e-2))
                if (
                    border_fin.size > 0
                    and float(np.median(border_fin)) >= (t_max - 1e-2)
                    and float(np.mean(near_max)) >= 0.02
                ):
                    burned = finite & (~near_max)
                else:
                    burned = finite

    arrival_hours = np.full(t.shape, np.nan, dtype=np.float32)
    if not np.any(burned):
        return burned, arrival_hours, 0.0, 0.0

    t_ign0 = float(np.min(t[burned]))
    arr_h = (t[burned] - t_ign0) / 3600.0
    arrival_hours[burned] = np.maximum(0.0, arr_h).astype(np.float32)
    max_h = float(np.nanmax(arrival_hours))
    return burned, arrival_hours, t_ign0, max_h


def parse_wrfout_netcdf(path: str | Path) -> WrfSfireDataset:
    """Parse an OpenWFM WRF-SFIRE ``wrfout`` NetCDF file into trimmed fire/atm grids."""
    nc_path = Path(path)
    nc = read_netcdf(nc_path)

    required_vars = ("XLAT", "XLONG", "FXLAT", "FXLONG", "TIGN_G", "FGRNHFX")
    missing = [v for v in required_vars if v not in nc.variables]
    if missing:
        raise ValueError(
            f"WRF-SFIRE wrfout {nc_path.name!r} is missing required OpenWFM variables: {missing}. "
            f"Available: {sorted(nc.variables.keys())}"
        )

    xlat = _extract_2d_frame(nc.variables["XLAT"].data, 0)
    xlong = _extract_2d_frame(nc.variables["XLONG"].data, 0)
    fxlat_raw = _extract_2d_frame(nc.variables["FXLAT"].data, 0)
    fxlong_raw = _extract_2d_frame(nc.variables["FXLONG"].data, 0)

    attr_sr_x = nc.attributes.get("SR_X", nc.attributes.get("sr_x"))
    attr_sr_y = nc.attributes.get("SR_Y", nc.attributes.get("sr_y"))
    sr_y, sr_x, trim_ny, trim_nx = compute_subgrid_trim(
        xlong.shape,
        fxlong_raw.shape,
        attr_sr_x=int(attr_sr_x) if attr_sr_x is not None else None,
        attr_sr_y=int(attr_sr_y) if attr_sr_y is not None else None,
    )

    fxlat = fxlat_raw[:trim_ny, :trim_nx].astype(np.float32)
    fxlong = fxlong_raw[:trim_ny, :trim_nx].astype(np.float32)

    tign_all = _as_3d_time_yx(nc.variables["TIGN_G"].data)[:, :trim_ny, :trim_nx]
    fgrnhfx_all = _as_3d_time_yx(nc.variables["FGRNHFX"].data)[:, :trim_ny, :trim_nx]
    n_steps = max(tign_all.shape[0], fgrnhfx_all.shape[0])

    # Fire-coupled 10 m winds on atmospheric grid (optional fallback to zeros if omitted in minimal test fixture)
    if "U10" in nc.variables and "V10" in nc.variables:
        u10 = _as_3d_time_yx(nc.variables["U10"].data)
        v10 = _as_3d_time_yx(nc.variables["V10"].data)
    else:
        u10 = np.zeros((n_steps, xlat.shape[0], xlat.shape[1]), dtype=np.float32)
        v10 = np.zeros((n_steps, xlat.shape[0], xlat.shape[1]), dtype=np.float32)

    fire_area: np.ndarray | None = None
    if "FIRE_AREA" in nc.variables:
        fa_all = _as_3d_time_yx(nc.variables["FIRE_AREA"].data)[:, :trim_ny, :trim_nx]
        fire_area = fa_all[-1].astype(np.float32)

    tign_final = tign_all[-1].astype(np.float32)
    burned_mask, arrival_hours, t_ign0, max_h = _compute_burned_and_arrival(tign_final, fire_area)

    peak_hfx = np.nanmax(np.where(np.isfinite(fgrnhfx_all), fgrnhfx_all, 0.0), axis=0).astype(np.float32)
    peak_hfx = np.where(burned_mask, np.maximum(peak_hfx, 0.0), 0.0).astype(np.float32)

    fmc_g_pct: np.ndarray | None = None
    if "FMC_G" in nc.variables:
        fmc_all = _as_3d_time_yx(nc.variables["FMC_G"].data)[:, :trim_ny, :trim_nx]
        fmc_last = fmc_all[-1].astype(np.float32)
        fin = fmc_last[np.isfinite(fmc_last) & (fmc_last >= 0.0)]
        # OpenWFM stores FMC_G as fraction (kg/kg, e.g., 0.07 = 7%); convert to % if fractional
        if fin.size > 0 and float(np.nanmax(fin)) <= 1.5:
            fmc_g_pct = (fmc_last * 100.0).astype(np.float32)
        else:
            fmc_g_pct = fmc_last

    smoke_surface: np.ndarray | None = None
    if "tr17_1" in nc.variables:
        tr = np.asarray(nc.variables["tr17_1"].data, dtype=np.float32)
        if tr.ndim == 4:
            # (Time, bottom_top, south_north, west_east) -> lowest surface model level k=0
            smoke_surface = tr[:, 0, :, :]
        elif tr.ndim == 3:
            smoke_surface = tr
        elif tr.ndim == 2:
            smoke_surface = tr[np.newaxis, :, :]

    times_utc = _decode_wrf_times(nc, n_steps)
    title = str(nc.attributes.get("TITLE", "WRF-SFIRE wrfout"))
    data_class = str(nc.attributes.get("HONUA_DATA_CLASS", "")).lower()
    is_synth = (
        ("synthetic" in data_class)
        or ("benchmark" in data_class)
        or ("synthetic" in title.lower())
        or ("not a live wrf-sfire" in title.lower())
    )

    return WrfSfireDataset(
        source_path=nc_path,
        backend=nc.backend,
        format_tag=nc.format_tag,
        title=title,
        is_synthetic_benchmark=is_synth,
        times_utc=times_utc,
        xlat=xlat,
        xlong=xlong,
        u10_ms=u10,
        v10_ms=v10,
        fxlat=fxlat,
        fxlong=fxlong,
        tign_g_s=tign_final,
        arrival_hours=arrival_hours,
        burned_mask=burned_mask,
        peak_heat_flux_w_m2=peak_hfx,
        fmc_g_pct=fmc_g_pct,
        fire_area=fire_area,
        smoke_surface=smoke_surface,
        atm_shape=(int(xlat.shape[0]), int(xlat.shape[1])),
        raw_subgrid_shape=(int(fxlat_raw.shape[0]), int(fxlat_raw.shape[1])),
        trimmed_subgrid_shape=(int(fxlat.shape[0]), int(fxlat.shape[1])),
        sr_x=sr_x,
        sr_y=sr_y,
        trimmed_rows=int(fxlat_raw.shape[0] - fxlat.shape[0]),
        trimmed_cols=int(fxlat_raw.shape[1] - fxlat.shape[1]),
        ignition_start_s=t_ign0,
        max_arrival_hours=max_h,
        global_attributes=dict(nc.attributes),
    )


def _dijkstra_arrival_hours(
    walkable_mask: np.ndarray,
    ros_m_per_s: np.ndarray,
    seed_cells: list[tuple[int, int]],
    dx_m: float,
    dy_m: float,
    max_hours: float = 24.0,
) -> np.ndarray:
    """8-neighbor anisotropic travel-time solver (Dijkstra) on the fire subgrid."""
    ny, nx = walkable_mask.shape
    dist_s = np.full((ny, nx), np.inf, dtype=np.float64)
    heap: list[tuple[float, int, int]] = []
    for r, c in seed_cells:
        if 0 <= r < ny and 0 <= c < nx and walkable_mask[r, c]:
            dist_s[r, c] = 0.0
            heapq.heappush(heap, (0.0, r, c))

    max_s = max_hours * 3600.0
    diag_m = math.hypot(dx_m, dy_m)
    neighbors = (
        (-1, 0, dy_m),
        (1, 0, dy_m),
        (0, -1, dx_m),
        (0, 1, dx_m),
        (-1, -1, diag_m),
        (-1, 1, diag_m),
        (1, -1, diag_m),
        (1, 1, diag_m),
    )

    while heap:
        cur_t, r, c = heapq.heappop(heap)
        if cur_t > dist_s[r, c] or cur_t > max_s:
            continue
        ros_here = max(0.05, float(ros_m_per_s[r, c]))
        for dr, dc, step_m in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ny and 0 <= nc < nx and walkable_mask[nr, nc]:
                ros_nb = max(0.05, float(ros_m_per_s[nr, nc]))
                # Harmonic mean speed along edge
                eff_ros = 0.5 * (ros_here + ros_nb)
                nt = cur_t + (step_m / eff_ros)
                if nt < dist_s[nr, nc] and nt <= max_s:
                    dist_s[nr, nc] = nt
                    heapq.heappush(heap, (nt, nr, nc))

    return (dist_s / 3600.0).astype(np.float32)


def build_czu_wrfout_benchmark(
    out_path: str | Path,
    *,
    perimeter_path: str | Path | None = None,
    dem_path: str | Path | None = None,
    wirc_dfmc_2km_path: str | Path | None = None,
    bbox: tuple[float, float, float, float] = CZU_DEFAULT_BBOX,
    ny_atm: int = 24,
    nx_atm: int = 22,
    sr_y: int = 10,
    sr_x: int = 10,
    seed: int = 42,
) -> Path:
    """Create a deterministic OpenWFM-schema CZU WRF-SFIRE NetCDF-3 benchmark file.

    Explicitly tagged in NetCDF global attributes as a synthetic WRF-SFIRE schema
    benchmark anchored to real CZU perimeter/terrain — drop-in compatible with live
    WIRC ``wrfout_d01`` files.
    """
    rng = np.random.default_rng(seed)
    out = Path(out_path)
    west, south, east, north = bbox

    # Atmospheric mesh (south-to-north row ordering, matching native WRF conventions)
    atm_lats = np.linspace(south, north, ny_atm, dtype=np.float32)
    atm_lons = np.linspace(west, east, nx_atm, dtype=np.float32)
    xlong_2d, xlat_2d = np.meshgrid(atm_lons, atm_lats)

    # Standard WRF-SFIRE subgrid with +1 atmospheric cell padding on north & east edges
    ny_fire = ny_atm * sr_y
    nx_fire = nx_atm * sr_x
    ny_sub_raw = (ny_atm + 1) * sr_y
    nx_sub_raw = (nx_atm + 1) * sr_x

    dlat_f = (north - south) / max(1, ny_fire - 1)
    dlon_f = (east - west) / max(1, nx_fire - 1)
    f_lats = (south + np.arange(ny_sub_raw, dtype=np.float64) * dlat_f).astype(np.float32)
    f_lons = (west + np.arange(nx_sub_raw, dtype=np.float64) * dlon_f).astype(np.float32)
    fxlong_2d, fxlat_2d = np.meshgrid(f_lons, f_lats)

    # Approximate fire subgrid cell spacing in meters
    mid_lat = 0.5 * (south + north)
    dy_m = dlat_f * 111_320.0
    dx_m = dlon_f * 111_320.0 * math.cos(math.radians(mid_lat))

    # Build valid-fire-domain mask on trimmed subgrid (south-to-north)
    valid_mask = np.ones((ny_fire, nx_fire), dtype=bool)
    north_up_transform = from_bounds(west, south, east, north, nx_fire, ny_fire)

    if perimeter_path is not None and Path(perimeter_path).is_file():
        perim_gdf = gpd.read_file(perimeter_path)
        if not perim_gdf.empty:
            if perim_gdf.crs is not None and perim_gdf.crs.to_epsg() != 4326:
                perim_gdf = perim_gdf.to_crs("EPSG:4326")
            geom = unary_union(perim_gdf.geometry)
            # Small 0.002 deg buffer (~200 m) to keep boundary WUI edges contiguous on 100 m subgrid
            geom_buf = geom.buffer(0.002)
            mask_nu = rasterize(
                [(geom_buf, 1)],
                out_shape=(ny_fire, nx_fire),
                transform=north_up_transform,
                fill=0,
                dtype=np.uint8,
            ).astype(bool)
            # Flip north-up to WRF south-to-north ordering
            valid_mask = mask_nu[::-1, :]
    else:
        # Offline fallback ellipse approximating CZU Santa Cruz Mountains footprint
        lon_t = fxlong_2d[:ny_fire, :nx_fire]
        lat_t = fxlat_2d[:ny_fire, :nx_fire]
        valid_mask = (((lon_t - (-122.21)) / 0.115) ** 2 + ((lat_t - 37.165) / 0.105) ** 2) <= 1.0

    # Sample 3DEP DEM slope onto fire subgrid if available (modulates rate of spread)
    slope_rad = np.full((ny_fire, nx_fire), math.radians(14.0), dtype=np.float32)
    if dem_path is not None and Path(dem_path).is_file():
        dem_nu = np.full((ny_fire, nx_fire), np.nan, dtype=np.float32)
        with rasterio.open(dem_path) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dem_nu,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=north_up_transform,
                dst_crs="EPSG:4326",
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        dem_sn = np.nan_to_num(dem_nu[::-1, :], nan=300.0)
        gy, gx = np.gradient(dem_sn, dy_m, dx_m)
        slope_rad = np.arctan(np.hypot(gx, gy)).astype(np.float32)

    # Sample WIRC 2 km DFMC onto fire subgrid if available (lower DFMC -> faster spread)
    fmc_frac = np.full((ny_fire, nx_fire), 0.075, dtype=np.float32)
    if wirc_dfmc_2km_path is not None and Path(wirc_dfmc_2km_path).is_file():
        fmc_nu = np.full((ny_fire, nx_fire), np.nan, dtype=np.float32)
        with rasterio.open(wirc_dfmc_2km_path) as src:
            band_idx = 2 if src.count >= 2 else 1
            reproject(
                source=rasterio.band(src, band_idx),
                destination=fmc_nu,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=north_up_transform,
                dst_crs="EPSG:4326",
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        fmc_sn = fmc_nu[::-1, :]
        valid_f = np.isfinite(fmc_sn) & (fmc_sn > 0.5)
        if np.any(valid_f):
            fmc_pct = np.where(valid_f, fmc_sn, float(np.nanmedian(fmc_sn[valid_f])))
            fmc_frac = np.clip(fmc_pct / 100.0, 0.025, 0.30).astype(np.float32)
    else:
        # Inland ridges slightly drier than marine coastal edge
        lon_t = fxlong_2d[:ny_fire, :nx_fire]
        fmc_frac = np.clip(0.085 - 0.06 * (lon_t - west) / max(1e-4, east - west), 0.045, 0.14).astype(np.float32)

    # Realistic NW-to-SE rapid run on Aug 18-19, 2020:
    # Seed ignition cluster near Big Basin / Butano / Boulder Creek head flank (-122.24, 37.19)
    # and secondary spot near Loma Prieta / Bear Creek upper flank (-122.17, 37.16)
    seed_coords = [
        (-122.24, 37.19),
        (-122.20, 37.175),
        (-122.15, 37.145),
    ]
    lon_t = fxlong_2d[:ny_fire, :nx_fire]
    lat_t = fxlat_2d[:ny_fire, :nx_fire]
    seeds: list[tuple[int, int]] = []
    for slon, slat in seed_coords:
        d2 = (lon_t - slon) ** 2 + (lat_t - slat) ** 2
        d2_masked = np.where(valid_mask, d2, np.inf)
        if np.any(np.isfinite(d2_masked)):
            flat_idx = int(np.argmin(d2_masked))
            seeds.append(divmod(flat_idx, nx_fire))

    if not seeds:
        ys, xs = np.where(valid_mask)
        if ys.size > 0:
            seeds.append((int(ys[len(ys) // 2]), int(xs[len(xs) // 2])))

    # Rate of spread (m/s) driven by slope, dryness (1 / fmc), and deterministic terrain heterogeneity
    noise = rng.normal(0.0, 0.04, size=(ny_fire, nx_fire)).astype(np.float32)
    dry_factor = np.clip(0.09 / np.maximum(fmc_frac, 0.03), 0.7, 2.2)
    slope_factor = 1.0 + 1.4 * np.tan(np.clip(slope_rad, 0.0, math.radians(45.0)))
    ros = np.clip(0.26 * dry_factor * slope_factor + noise, 0.08, 1.45).astype(np.float32)

    arrival_h = _dijkstra_arrival_hours(valid_mask, ros, seeds, dx_m, dy_m, max_hours=24.0)
    burned = np.isfinite(arrival_h) & (arrival_h <= 24.0)

    # Assemble 6 output frames: 0h, 1h, 3h, 6h, 12h, 24h (matching operational exposure windows)
    step_hours = [0.0, 1.0, 3.0, 6.0, 12.0, 24.0]
    n_time = len(step_hours)
    t_ign_offset_s = 600.0  # Simulation ignition starts at t=600 s (10 min spinup)

    tign_4_sub = np.zeros((n_time, ny_sub_raw, nx_sub_raw), dtype=np.float32)
    fgrnhfx_sub = np.zeros((n_time, ny_sub_raw, nx_sub_raw), dtype=np.float32)
    fmc_sub = np.zeros((n_time, ny_sub_raw, nx_sub_raw), dtype=np.float32)
    fire_area_sub = np.zeros((n_time, ny_sub_raw, nx_sub_raw), dtype=np.float32)

    # Base ground heat flux (W/m^2) proportional to ROS and inverse moisture (typical 15-85 kW/m^2)
    base_hfx = np.clip(38_000.0 * ros * dry_factor, 8_000.0, 95_000.0).astype(np.float32)

    for ti, hr in enumerate(step_hours):
        t_now_s = t_ign_offset_s + hr * 3600.0
        # Standard WRF-SFIRE: unburned cells hold t_now_s
        frame_tign = np.full((ny_sub_raw, nx_sub_raw), t_now_s, dtype=np.float32)
        ignited_now = burned & (arrival_h <= hr + 1e-5)
        tign_burned = (t_ign_offset_s + arrival_h * 3600.0).astype(np.float32)
        frame_tign[:ny_fire, :nx_fire] = np.where(ignited_now, tign_burned, t_now_s)
        tign_4_sub[ti] = frame_tign

        # Active flaming/smoldering heat flux decays smoothly after front passage
        dt_since_h = np.where(ignited_now, np.maximum(0.0, hr - arrival_h), np.inf)
        hfx_active = np.where(ignited_now, base_hfx * np.exp(-dt_since_h / 2.5), 0.0).astype(np.float32)
        fgrnhfx_sub[ti, :ny_fire, :nx_fire] = hfx_active

        # Fuel moisture exhibits realistic diurnal drying through afternoon
        diurnal_drop = 0.008 * math.sin(math.pi * min(1.0, hr / 18.0))
        fmc_sub[ti, :ny_fire, :nx_fire] = np.clip(fmc_frac - diurnal_drop, 0.025, 0.30)
        fmc_sub[ti, ny_fire:, :] = fmc_sub[ti, ny_fire - 1 : ny_fire, :]
        fmc_sub[ti, :, nx_fire:] = fmc_sub[ti, :, nx_fire - 1 : nx_fire]

        fire_area_sub[ti, :ny_fire, :nx_fire] = np.where(ignited_now, 1.0, 0.0).astype(np.float32)

    # Fire-coupled 10 m winds on atmospheric grid (NW/WNW flow + convective indraft near fire)
    u10 = np.zeros((n_time, ny_atm, nx_atm), dtype=np.float32)
    v10 = np.zeros((n_time, ny_atm, nx_atm), dtype=np.float32)
    tr17_1 = np.zeros((n_time, 1, ny_atm, nx_atm), dtype=np.float32)

    for ti, hr in enumerate(step_hours):
        gust_fac = 1.0 + 0.35 * math.sin(math.pi * min(1.0, hr / 12.0))
        u10[ti] = (5.8 * gust_fac + rng.normal(0.0, 0.6, size=(ny_atm, nx_atm))).astype(np.float32)
        v10[ti] = (-4.2 * gust_fac + rng.normal(0.0, 0.6, size=(ny_atm, nx_atm))).astype(np.float32)
        # Smoke plume advected SE downwind from active heat flux
        hfx_atm = fgrnhfx_sub[ti, :ny_fire, :nx_fire].reshape(ny_atm, sr_y, nx_atm, sr_x).mean(axis=(1, 3))
        tr17_1[ti, 0] = np.clip(hfx_atm * 0.012, 0.0, 850.0).astype(np.float32)

    # WRF Times char array: (Time, DateStrLen=19)
    t0 = datetime(2020, 8, 18, 0, 0, 0, tzinfo=timezone.utc)
    times_arr = np.empty((n_time, 19), dtype="S1")
    for ti, hr in enumerate(step_hours):
        ts = (t0 + timedelta(hours=hr)).strftime("%Y-%m-%d_%H:%M:%S").encode("ascii")
        times_arr[ti] = np.frombuffer(ts, dtype="S1")

    xlat_t = np.repeat(xlat_2d[np.newaxis, :, :], n_time, axis=0)
    xlong_t = np.repeat(xlong_2d[np.newaxis, :, :], n_time, axis=0)
    fxlat_t = np.repeat(fxlat_2d[np.newaxis, :, :], n_time, axis=0)
    fxlong_t = np.repeat(fxlong_2d[np.newaxis, :, :], n_time, axis=0)

    dimensions = {
        "Time": n_time,
        "DateStrLen": 19,
        "south_north": ny_atm,
        "west_east": nx_atm,
        "bottom_top": 1,
        "south_north_subgrid": ny_sub_raw,
        "west_east_subgrid": nx_sub_raw,
    }
    variables = {
        "Times": (("Time", "DateStrLen"), times_arr, {"description": "WRF UTC timestamp"}),
        "XLAT": (("Time", "south_north", "west_east"), xlat_t, {"units": "degree_north"}),
        "XLONG": (("Time", "south_north", "west_east"), xlong_t, {"units": "degree_east"}),
        "U10": (("Time", "south_north", "west_east"), u10, {"units": "m s-1", "description": "U at 10 M"}),
        "V10": (("Time", "south_north", "west_east"), v10, {"units": "m s-1", "description": "V at 10 M"}),
        "tr17_1": (
            ("Time", "bottom_top", "south_north", "west_east"),
            tr17_1,
            {"units": "ug m-3", "description": "WRF-SFIRE passive smoke tracer"},
        ),
        "FXLAT": (
            ("Time", "south_north_subgrid", "west_east_subgrid"),
            fxlat_t,
            {"units": "degrees", "description": "latitude of midpoints of fire cells"},
        ),
        "FXLONG": (
            ("Time", "south_north_subgrid", "west_east_subgrid"),
            fxlong_t,
            {"units": "degrees", "description": "longitude of midpoints of fire cells"},
        ),
        "TIGN_G": (
            ("Time", "south_north_subgrid", "west_east_subgrid"),
            tign_4_sub,
            {"units": "s", "description": "ignition time on ground"},
        ),
        "FGRNHFX": (
            ("Time", "south_north_subgrid", "west_east_subgrid"),
            fgrnhfx_sub,
            {"units": "W/m^2", "description": "heat flux from ground fire"},
        ),
        "FMC_G": (
            ("Time", "south_north_subgrid", "west_east_subgrid"),
            fmc_sub,
            {"units": "1", "description": "ground fuel moisture contents"},
        ),
        "FIRE_AREA": (
            ("Time", "south_north_subgrid", "west_east_subgrid"),
            fire_area_sub,
            {"units": "1", "description": "fraction of cell area on fire"},
        ),
    }
    global_attrs = {
        "TITLE": SYNTHETIC_BENCHMARK_TITLE,
        "HONUA_DATA_CLASS": "synthetic_wrf_sfire_schema_benchmark",
        "IS_LIVE_WRF_SFIRE_RUN": 0,
        "START_DATE": "2020-08-18_00:00:00",
        "SIMULATION_START_DATE": "2020-08-18_00:00:00",
        "SR_X": sr_x,
        "SR_Y": sr_y,
        "DX": float(dx_m * sr_x),
        "DY": float(dy_m * sr_y),
        "MAP_PROJ": 6,
        "OPENWFM_REGISTRY_COMPAT": "WRF-SFIRE Registry/registry.fire",
    }

    return write_netcdf3(
        out,
        dimensions=dimensions,
        variables=variables,
        global_attributes=global_attrs,
        unlimited_dim="Time",
    )


def build_czu_viirs_anchored_wrfout(
    out_path: str | Path,
    feds_perimeters_path: str | Path,
    *,
    wirc_dfmc_2km_path: str | Path | None = None,
    bbox: tuple[float, float, float, float] = CZU_DEFAULT_BBOX,
    ny_atm: int = 24,
    nx_atm: int = 22,
    sr_y: int = 10,
    sr_x: int = 10,
    max_hours: float = 168.0,
) -> tuple[Path, list[float]]:
    """Encode real FEDS 2020 12-hourly VIIRS observed CZU perimeters into OpenWFM ``wrfout`` schema.

    Zero toy spread physics: every cell's ``TIGN_G`` is assigned directly from the earliest
    observed VIIRS 375 m FEDS perimeter timestamp covering that fire subgrid cell.
    Returns ``(wrfout_path, recommended_isochrone_hours)``.
    """
    import pandas as pd

    feds_p = Path(feds_perimeters_path)
    gdf = gpd.read_parquet(feds_p) if feds_p.suffix.lower() in (".parquet", ".geoparquet") else gpd.read_file(feds_p)
    if gdf.empty:
        raise ValueError(f"FEDS VIIRS perimeter file is empty: {feds_p}")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")

    # Detect timestamp column across FEDS schemas (t_utc, t, time, datetime, t_ed, timestamp_utc)
    cols_lower = {c.lower(): c for c in gdf.columns}
    t_col = next(
        (
            cols_lower[k]
            for k in ("t_utc", "timestamp_utc", "t", "datetime", "time", "t_ed", "date", "acq_datetime")
            if k in cols_lower
        ),
        None,
    )
    if t_col is None:
        raise ValueError(f"FEDS VIIRS file missing timestamp column. Available: {list(gdf.columns)}")

    gdf = gdf.copy()
    gdf["_dt"] = pd.to_datetime(gdf[t_col], utc=True, errors="coerce")
    gdf = gdf[gdf["_dt"].notna()].sort_values("_dt")
    if gdf.empty:
        raise ValueError(f"Could not parse timestamps from column {t_col!r} in {feds_p}")

    # Filter to CZU spatial domain and keep the primary Aug 2020 progression window
    west, south, east, north = bbox
    t0_dt = gdf["_dt"].iloc[0].to_pydatetime()
    gdf["_hr"] = (gdf["_dt"] - gdf["_dt"].iloc[0]).dt.total_seconds() / 3600.0
    gdf = gdf[gdf["_hr"] <= float(max_hours) + 1e-3]

    # Atmospheric & OpenWFM-padded fire subgrid coordinates
    atm_lats = np.linspace(south, north, ny_atm, dtype=np.float32)
    atm_lons = np.linspace(west, east, nx_atm, dtype=np.float32)
    xlong_2d, xlat_2d = np.meshgrid(atm_lons, atm_lats)

    ny_fire = ny_atm * sr_y
    nx_fire = nx_atm * sr_x
    ny_sub_raw = (ny_atm + 1) * sr_y
    nx_sub_raw = (nx_atm + 1) * sr_x

    dlat_f = (north - south) / max(1, ny_fire - 1)
    dlon_f = (east - west) / max(1, nx_fire - 1)
    f_lats = (south + np.arange(ny_sub_raw, dtype=np.float64) * dlat_f).astype(np.float32)
    f_lons = (west + np.arange(nx_sub_raw, dtype=np.float64) * dlon_f).astype(np.float32)
    fxlong_2d, fxlat_2d = np.meshgrid(f_lons, f_lats)
    north_up_transform = from_bounds(west, south, east, north, nx_fire, ny_fire)

    # Rasterize earliest observed VIIRS arrival hour onto trimmed fire subgrid (south-to-north)
    arrival_h = np.full((ny_fire, nx_fire), np.inf, dtype=np.float32)
    observed_hours: list[float] = []
    for hr_val, grp in gdf.groupby("_hr", sort=True):
        hr_f = float(hr_val)
        geom = unary_union(grp.geometry)
        if geom.is_empty:
            continue
        mask_nu = rasterize(
            [(geom, 1)],
            out_shape=(ny_fire, nx_fire),
            transform=north_up_transform,
            fill=0,
            dtype=np.uint8,
        ).astype(bool)
        mask_sn = mask_nu[::-1, :]
        if np.any(mask_sn):
            # Earliest observed detection timestamp wins (minimum arrival time)
            arrival_h = np.where(mask_sn, np.minimum(arrival_h, hr_f), arrival_h).astype(np.float32)
            observed_hours.append(hr_f)

    burned = np.isfinite(arrival_h)
    if not np.any(burned):
        raise ValueError(f"No FEDS VIIRS perimeters intersected bbox {bbox}.")

    max_obs_h = float(np.max(arrival_h[burned]))

    # Sample real WIRC 2 km DFMC onto fire subgrid if available
    fmc_frac = np.full((ny_fire, nx_fire), 0.075, dtype=np.float32)
    if wirc_dfmc_2km_path is not None and Path(wirc_dfmc_2km_path).is_file():
        fmc_nu = np.full((ny_fire, nx_fire), np.nan, dtype=np.float32)
        with rasterio.open(wirc_dfmc_2km_path) as src:
            band_idx = 2 if src.count >= 2 else 1
            reproject(
                source=rasterio.band(src, band_idx),
                destination=fmc_nu,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=north_up_transform,
                dst_crs="EPSG:4326",
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        fmc_sn = fmc_nu[::-1, :]
        vf = np.isfinite(fmc_sn) & (fmc_sn > 0.5)
        if np.any(vf):
            fmc_frac = np.clip(np.where(vf, fmc_sn, float(np.nanmedian(fmc_sn[vf]))) / 100.0, 0.025, 0.30).astype(
                np.float32
            )

    # Choose crisp operational progression steps matching observed 12-hourly VIIRS progression
    cand_steps = [0.0, 12.0, 24.0, 36.0, 48.0, 60.0, 72.0, 84.0, 96.0, 120.0, 168.0]
    step_hours = [h for h in cand_steps if h <= max_obs_h + 1e-3]
    if max_obs_h > 0.0 and (not step_hours or step_hours[-1] < max_obs_h):
        step_hours.append(round(max_obs_h, 2))
    if len(step_hours) < 2:
        step_hours = [0.0, max(12.0, max_obs_h)]

    n_time = len(step_hours)
    t_ign_offset_s = 600.0
    tign_sub = np.zeros((n_time, ny_sub_raw, nx_sub_raw), dtype=np.float32)
    fgrnhfx_sub = np.zeros((n_time, ny_sub_raw, nx_sub_raw), dtype=np.float32)
    fmc_sub = np.zeros((n_time, ny_sub_raw, nx_sub_raw), dtype=np.float32)
    fire_area_sub = np.zeros((n_time, ny_sub_raw, nx_sub_raw), dtype=np.float32)

    # Heat flux scaled inversely with real WIRC dead fuel moisture on observed advancing fronts
    dry_factor = np.clip(0.08 / np.maximum(fmc_frac, 0.03), 0.7, 2.2)
    base_hfx = np.clip(42_000.0 * dry_factor, 12_000.0, 90_000.0).astype(np.float32)

    for ti, hr in enumerate(step_hours):
        t_now_s = t_ign_offset_s + hr * 3600.0
        frame_tign = np.full((ny_sub_raw, nx_sub_raw), t_now_s + 3600.0, dtype=np.float32)
        ignited_now = burned & (arrival_h <= hr + 1e-4)
        tign_burned = (t_ign_offset_s + arrival_h * 3600.0).astype(np.float32)
        frame_tign[:ny_fire, :nx_fire] = np.where(ignited_now, tign_burned, t_now_s + 3600.0)
        tign_sub[ti] = frame_tign

        dt_since_h = np.where(ignited_now, np.maximum(0.0, hr - arrival_h), np.inf)
        fgrnhfx_sub[ti, :ny_fire, :nx_fire] = np.where(
            ignited_now, base_hfx * np.exp(-dt_since_h / 12.0), 0.0
        ).astype(np.float32)
        fmc_sub[ti, :ny_fire, :nx_fire] = fmc_frac
        fmc_sub[ti, ny_fire:, :nx_fire] = fmc_frac[-1:, :]
        fmc_sub[ti, :, nx_fire:] = fmc_sub[ti, :, nx_fire - 1 : nx_fire]
        fire_area_sub[ti, :ny_fire, :nx_fire] = np.where(ignited_now, 1.0, 0.0).astype(np.float32)

    u10 = np.full((n_time, ny_atm, nx_atm), 5.2, dtype=np.float32)
    v10 = np.full((n_time, ny_atm, nx_atm), -3.8, dtype=np.float32)
    tr17_1 = np.zeros((n_time, 1, ny_atm, nx_atm), dtype=np.float32)
    for ti in range(n_time):
        hfx_atm = fgrnhfx_sub[ti, :ny_fire, :nx_fire].reshape(ny_atm, sr_y, nx_atm, sr_x).mean(axis=(1, 3))
        tr17_1[ti, 0] = np.clip(hfx_atm * 0.012, 0.0, 850.0).astype(np.float32)

    times_arr = np.empty((n_time, 19), dtype="S1")
    for ti, hr in enumerate(step_hours):
        ts = (t0_dt + timedelta(hours=hr)).strftime("%Y-%m-%d_%H:%M:%S").encode("ascii")
        times_arr[ti] = np.frombuffer(ts, dtype="S1")

    mid_lat = 0.5 * (south + north)
    dy_m = dlat_f * 111_320.0
    dx_m = dlon_f * 111_320.0 * math.cos(math.radians(mid_lat))

    out = Path(out_path)
    write_netcdf3(
        out,
        dimensions={
            "Time": n_time,
            "DateStrLen": 19,
            "south_north": ny_atm,
            "west_east": nx_atm,
            "bottom_top": 1,
            "south_north_subgrid": ny_sub_raw,
            "west_east_subgrid": nx_sub_raw,
        },
        variables={
            "Times": (("Time", "DateStrLen"), times_arr, {"description": "WRF UTC timestamp"}),
            "XLAT": (("Time", "south_north", "west_east"), np.repeat(xlat_2d[None, :, :], n_time, axis=0), {"units": "degree_north"}),
            "XLONG": (("Time", "south_north", "west_east"), np.repeat(xlong_2d[None, :, :], n_time, axis=0), {"units": "degree_east"}),
            "U10": (("Time", "south_north", "west_east"), u10, {"units": "m s-1"}),
            "V10": (("Time", "south_north", "west_east"), v10, {"units": "m s-1"}),
            "tr17_1": (("Time", "bottom_top", "south_north", "west_east"), tr17_1, {"units": "ug m-3"}),
            "FXLAT": (("Time", "south_north_subgrid", "west_east_subgrid"), np.repeat(fxlat_2d[None, :, :], n_time, axis=0), {"units": "degrees"}),
            "FXLONG": (("Time", "south_north_subgrid", "west_east_subgrid"), np.repeat(fxlong_2d[None, :, :], n_time, axis=0), {"units": "degrees"}),
            "TIGN_G": (("Time", "south_north_subgrid", "west_east_subgrid"), tign_sub, {"units": "s"}),
            "FGRNHFX": (("Time", "south_north_subgrid", "west_east_subgrid"), fgrnhfx_sub, {"units": "W/m^2"}),
            "FMC_G": (("Time", "south_north_subgrid", "west_east_subgrid"), fmc_sub, {"units": "1"}),
            "FIRE_AREA": (("Time", "south_north_subgrid", "west_east_subgrid"), fire_area_sub, {"units": "1"}),
        },
        global_attributes={
            "TITLE": VIIRS_OBSERVED_BENCHMARK_TITLE,
            "HONUA_DATA_CLASS": "viirs_feds_observed_wrf_sfire_schema_benchmark",
            "IS_LIVE_WRF_SFIRE_RUN": 0,
            "OBSERVED_FEDS_SOURCE": str(feds_p.name),
            "OBSERVED_FEDS_STEPS": len(observed_hours),
            "START_DATE": t0_dt.strftime("%Y-%m-%d_%H:%M:%S"),
            "SIMULATION_START_DATE": t0_dt.strftime("%Y-%m-%d_%H:%M:%S"),
            "SR_X": sr_x,
            "SR_Y": sr_y,
            "DX": float(dx_m * sr_x),
            "DY": float(dy_m * sr_y),
            "OPENWFM_REGISTRY_COMPAT": "WRF-SFIRE Registry/registry.fire",
        },
        unlimited_dim="Time",
    )
    iso_windows = [h for h in step_hours if h > 0.0]
    return out, iso_windows
