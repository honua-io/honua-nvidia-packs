"""Strict numerical parity & pack contract tests for `packs.gpu_raster_ops`.

Verifies:
  1. `pack.json` manifest schema & `netguard` SSRF/allowlist enforcement.
  2. `surface.hillshade` (Horn's 3x3 PyTorch conv2d) vs. exact GDAL `gdaldem hillshade`
     CPU reference (`max abs diff < 1e-4` float32, `<= 1` DN uint8), zero seam
     artifacts across multi-tile halos, and strict 3x3 NoData propagation.
  3. `surface.viewshed` (PyTorch radial horizon sweep) vs. exact per-pixel CPU
     reference ray-marching (`>= 99.5%` pixel agreement), geodetic Earth curvature
     + atmospheric refraction (`k = 0.13`), and strict NoData preservation.
  4. `raster.zonal-statistics` (tiled rasterize + PyTorch `bincount` / `scatter_reduce_`)
     vs. exact full-raster NumPy reference (`max abs diff < 1e-4` on `min`, `max`,
     `mean`, `sum`, `std`, exact `count`) across multi-tile seams, GeoJSON/GeoParquet/
     base64 inputs, and automatic CRS reprojection.
  5. Unified `packs.gpu_raster_ops.tool:execute` `GpContextProtocol` contract,
     3-layer provenance (`trace.json` + `provenance.json` + GPU telemetry), and
     strict `< 64 MiB` Broker cap enforcement.
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from rasterio.features import rasterize
from shapely.geometry import Polygon, box

from packs.common.contract import BROKER_MAX_TOTAL_BYTES, create_local_context
from packs.common.netguard import OutboundUrlRejectedError
from packs.gpu_raster_ops.io_tiling import iter_raster_tiles, validate_raster_source
from packs.gpu_raster_ops.kernels_terrain import (
    HILLSHADE_FLOAT32_NODATA,
    HILLSHADE_UINT8_NODATA,
    run_hillshade_tiled,
)
from packs.gpu_raster_ops.kernels_viewshed import (
    DEFAULT_REFRACTION_COEFF,
    VIEWSHED_INVISIBLE_VAL,
    VIEWSHED_NODATA_VAL,
    VIEWSHED_VISIBLE_VAL,
    WGS84_EARTH_RADIUS_M,
    compute_viewshed_roi_torch,
    run_viewshed_tiled,
)
from packs.gpu_raster_ops.kernels_zonal import run_zonal_statistics_tiled
from packs.gpu_raster_ops.tool import PROCESS_ID, SUPPORTED_OPERATIONS, execute

PACK_DIR = Path(__file__).resolve().parents[1] / "packs" / "gpu_raster_ops"


# ---------------------------------------------------------------------------
# Helpers & exact CPU reference implementations
# ---------------------------------------------------------------------------


def _make_synthetic_volcanic_dem(
    height: int = 192,
    width: int = 208,
    *,
    base_elev_m: float = 2400.0,
    nodata_holes: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate rugged volcanic ridge + caldera terrain (Maui-like relief) with optional NoData."""
    y = np.linspace(-1.0, 1.0, height, dtype=np.float64)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float64)[None, :]
    r = np.hypot(x - 0.1, y + 0.05)

    # Central caldera rim + radial ridges + secondary cinder cone + gentle slope
    rim = 480.0 * np.exp(-((r - 0.38) ** 2) / 0.032)
    cone = 220.0 * np.exp(-((x + 0.42) ** 2 + (y - 0.35) ** 2) / 0.025)
    ridges = 65.0 * np.sin(9.0 * x + 4.0 * y) * np.cos(7.0 * y - 3.0 * x)
    tilt = 140.0 * x - 95.0 * y
    dem = (base_elev_m + rim + cone + ridges + tilt).astype(np.float32)

    valid = np.ones((height, width), dtype=bool)
    if nodata_holes:
        # Interior rectangular NoData patch + single-pixel NoData + NaN patch scaled to raster dims
        r1a, r1b = max(4, height // 8), max(8, height // 8 + 6)
        c1a, c1b = max(4, width // 5), max(10, width // 5 + 8)
        dem[r1a:r1b, c1a:c1b] = -9999.0
        valid[r1a:r1b, c1a:c1b] = False

        rs, cs = (height * 3) // 5, (width * 3) // 5
        dem[rs, cs] = -9999.0
        valid[rs, cs] = False

        r2a, r2b = (height * 3) // 4, min(height - 3, (height * 3) // 4 + 5)
        c2a, c2b = (width * 3) // 4, min(width - 3, (width * 3) // 4 + 5)
        dem[r2a:r2b, c2a:c2b] = np.nan
        valid[r2a:r2b, c2a:c2b] = False
    return dem, valid


def _write_dem_tif(
    path: Path,
    dem: np.ndarray,
    *,
    dx: float = 10.0,
    dy: float = 10.0,
    origin_x: float = 760000.0,
    origin_y: float = 2310000.0,
    crs: str = "EPSG:32604",
    nodata: float | None = -9999.0,
) -> Affine:
    h, w = dem.shape
    transform = Affine(dx, 0.0, origin_x, 0.0, -dy, origin_y)
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(dem.astype(np.float32), 1)
    return transform


def _gdal_horn_hillshade_cpu_reference(
    dem: np.ndarray,
    valid: np.ndarray,
    *,
    dx: float,
    dy: float,
    azimuth: float = 315.0,
    altitude: float = 45.0,
    z_factor: float = 1.0,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact CPU reference matching GDAL `gdaldem hillshade` (Horn's 3x3 formula)."""
    h, w = dem.shape
    illum = np.zeros((h, w), dtype=np.float32)
    valid_out = np.zeros((h, w), dtype=bool)
    dn_out = np.zeros((h, w), dtype=np.uint8)

    az_rad = math.radians(azimuth)
    alt_rad = math.radians(altitude)
    sin_alt = math.sin(alt_rad)
    cos_alt = math.cos(alt_rad)
    z_eff = z_factor / scale

    z64 = dem.astype(np.float64)
    # Interior 3x3 windows (outer 1-pixel border stays invalid matching gdaldem default)
    a = z64[0 : h - 2, 0 : w - 2]
    b = z64[0 : h - 2, 1 : w - 1]
    c = z64[0 : h - 2, 2:w]
    d = z64[1 : h - 1, 0 : w - 2]
    f = z64[1 : h - 1, 2:w]
    g = z64[2:h, 0 : w - 2]
    h_ = z64[2:h, 1 : w - 1]
    i = z64[2:h, 2:w]

    v_all = (
        valid[0 : h - 2, 0 : w - 2]
        & valid[0 : h - 2, 1 : w - 1]
        & valid[0 : h - 2, 2:w]
        & valid[1 : h - 1, 0 : w - 2]
        & valid[1 : h - 1, 1 : w - 1]
        & valid[1 : h - 1, 2:w]
        & valid[2:h, 0 : w - 2]
        & valid[2:h, 1 : w - 1]
        & valid[2:h, 2:w]
    )

    dz_dx = z_eff * ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * dx)
    dz_dy = z_eff * ((a + 2.0 * b + c) - (g + 2.0 * h_ + i)) / (8.0 * dy)
    cang = (sin_alt - dz_dx * cos_alt * math.sin(az_rad) - dz_dy * cos_alt * math.cos(az_rad)) / np.sqrt(
        1.0 + dz_dx * dz_dx + dz_dy * dz_dy
    )
    cang_safe = np.where(v_all, np.clip(cang, 0.0, 1.0), 0.0)
    dn = np.clip(np.floor(1.5 + 254.0 * cang_safe), 1.0, 255.0).astype(np.uint8)

    illum[1 : h - 1, 1 : w - 1] = np.where(v_all, cang_safe.astype(np.float32), 0.0)
    valid_out[1 : h - 1, 1 : w - 1] = v_all
    dn_out[1 : h - 1, 1 : w - 1] = np.where(v_all, dn, 0)
    return illum, dn_out, valid_out


def _exact_raymarch_viewshed_cpu_reference(
    z: np.ndarray,
    valid: np.ndarray,
    *,
    obs_row: int,
    obs_col: int,
    dx_m: float,
    dy_m: float,
    obs_height_m: float = 2.0,
    target_height_m: float = 0.0,
    max_distance_m: float | None = None,
    refraction_coeff: float = DEFAULT_REFRACTION_COEFF,
    earth_radius_m: float = WGS84_EARTH_RADIUS_M,
) -> np.ndarray:
    """Exact per-pixel bilinear ray-marching CPU reference for viewshed parity."""
    h, w = z.shape
    out = np.where(valid, VIEWSHED_INVISIBLE_VAL, VIEWSHED_NODATA_VAL).astype(np.uint8)
    out[obs_row, obs_col] = VIEWSHED_VISIBLE_VAL

    z_obs = float(z[obs_row, obs_col]) + float(obs_height_m)
    curv = (1.0 - float(refraction_coeff)) / (2.0 * float(earth_radius_m))
    z64 = np.where(valid, z.astype(np.float64), 0.0)
    v64 = valid.astype(np.float64)

    def _bilinear_sample(rf: float, cf: float) -> tuple[float, float]:
        r0 = int(math.floor(rf))
        c0 = int(math.floor(cf))
        r1 = min(h - 1, r0 + 1)
        c1 = min(w - 1, c0 + 1)
        r0 = max(0, r0)
        c0 = max(0, c0)
        wr = rf - r0
        wc = cf - c0
        w00 = (1.0 - wr) * (1.0 - wc)
        w01 = (1.0 - wr) * wc
        w10 = wr * (1.0 - wc)
        w11 = wr * wc
        vw = w00 * v64[r0, c0] + w01 * v64[r0, c1] + w10 * v64[r1, c0] + w11 * v64[r1, c1]
        if vw < 0.5:
            return 0.0, 0.0
        zw = w00 * z64[r0, c0] + w01 * z64[r0, c1] + w10 * z64[r1, c0] + w11 * z64[r1, c1]
        return zw / vw, vw

    for r in range(h):
        dr = r - obs_row
        for c in range(w):
            if not valid[r, c] or (r == obs_row and c == obs_col):
                continue
            dc = c - obs_col
            dist_m = math.hypot(dc * dx_m, dr * dy_m)
            if max_distance_m is not None and dist_m > max_distance_m:
                continue

            rho = math.hypot(dr, dc)
            tgt_slope = (float(z[r, c]) + target_height_m - curv * dist_m * dist_m - z_obs) / dist_m

            n_steps = int(math.floor((rho - 1.0) / 0.5))
            if n_steps <= 0:
                out[r, c] = VIEWSHED_VISIBLE_VAL
                continue

            u_r = dr / rho
            u_c = dc / rho
            m_per_px = dist_m / rho
            max_h_slope = -1e30
            occluded = False
            for k in range(1, n_steps + 1):
                s = k * 0.5
                sr = obs_row + s * u_r
                sc = obs_col + s * u_c
                zs, vw = _bilinear_sample(sr, sc)
                if vw >= 0.5:
                    dm = s * m_per_px
                    slp = (zs - curv * dm * dm - z_obs) / dm
                    if slp > max_h_slope:
                        max_h_slope = slp
                        if max_h_slope > tgt_slope + 1e-6:
                            occluded = True
                            break
            out[r, c] = VIEWSHED_INVISIBLE_VAL if occluded else VIEWSHED_VISIBLE_VAL
    return out


# ---------------------------------------------------------------------------
# 1. Pack manifest & netguard I/O tiling tests
# ---------------------------------------------------------------------------


def test_pack_manifest_schema() -> None:
    manifest = json.loads((PACK_DIR / "pack.json").read_text(encoding="utf-8"))
    assert manifest["schemaVersion"] == "honua.gp.pack.v1"
    assert manifest["processId"] == PROCESS_ID
    assert manifest["runtimeProfile"] == "gpu-nvidia"
    assert manifest["entrypoint"] == "packs.gpu_raster_ops.tool:execute"
    assert set(manifest["supportedOperations"]) == SUPPORTED_OPERATIONS
    assert manifest["admissionLimits"]["tileSizePx"] == 2048
    assert manifest["admissionLimits"]["fixedGpuCount"] == 1
    assert manifest["resources"]["gpuCount"] == 1


def test_io_tiling_exact_coverage_and_netguard(tmp_path: Path) -> None:
    transform = Affine(10.0, 0.0, 760000.0, 0.0, -10.0, 2310000.0)
    tiles = list(iter_raster_tiles(150, 170, transform, tile_px=64, halo_px=2))
    assert len(tiles) == 9  # 3 rows x 3 cols

    covered = np.zeros((150, 170), dtype=np.int32)
    for t in tiles:
        r0 = int(t.core_window.row_off)
        c0 = int(t.core_window.col_off)
        r1 = r0 + int(t.core_window.height)
        c1 = c0 + int(t.core_window.width)
        covered[r0:r1, c0:c1] += 1
        # Interior sides have full 2-pixel halo; outer edges clamp to 0
        assert t.pad_top == (0 if r0 == 0 else 2)
        assert t.pad_left == (0 if c0 == 0 else 2)
        assert t.pad_bottom == (0 if r1 == 150 else 2)
        assert t.pad_right == (0 if c1 == 170 else 2)
    assert np.all(covered == 1)

    # Netguard enforcement on remote COG URLs
    with pytest.raises(OutboundUrlRejectedError):
        validate_raster_source("http://copernicus-dem-30m.s3.amazonaws.com/test.tif", resolve_dns=False)
    with pytest.raises(OutboundUrlRejectedError):
        validate_raster_source("https://169.254.169.254/latest/meta-data/", resolve_dns=False)
    with pytest.raises(OutboundUrlRejectedError):
        validate_raster_source("https://evil.example.com/dem.tif", resolve_dns=False)
    with pytest.raises(OutboundUrlRejectedError):
        validate_raster_source("/vsicurl/https://127.0.0.1/secret.tif", resolve_dns=False)

    ok_url = validate_raster_source(
        "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/test.tif",
        resolve_dns=False,
    )
    assert ok_url == "/vsicurl/https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/test.tif"

    # Local path accepted when present
    local_tif = tmp_path / "local.tif"
    local_tif.write_bytes(b"placeholder")
    assert validate_raster_source(local_tif) == str(local_tif)


# ---------------------------------------------------------------------------
# 2. `surface.hillshade` parity, zero-seam halos & NoData propagation
# ---------------------------------------------------------------------------


def test_hillshade_parity_float32_and_uint8_and_zero_seams(tmp_path: Path) -> None:
    dem, valid = _make_synthetic_volcanic_dem(192, 208, nodata_holes=True)
    dem_path = tmp_path / "dem.tif"
    _write_dem_tif(dem_path, dem, dx=10.0, dy=10.0)

    ref_illum, ref_dn, ref_valid = _gdal_horn_hillshade_cpu_reference(
        dem, valid, dx=10.0, dy=10.0, azimuth=315.0, altitude=45.0, z_factor=1.5
    )

    # Multi-tile (tile_px=64, halo_px=2 -> 12 tiles) vs single-tile float32
    hs_f32_multi = tmp_path / "hs_f32_multi.tif"
    hs_f32_single = tmp_path / "hs_f32_single.tif"
    stats_multi = run_hillshade_tiled(
        dem_path,
        hs_f32_multi,
        azimuth=315.0,
        altitude=45.0,
        z_factor=1.5,
        output_dtype="float32",
        tile_px=64,
        halo_px=2,
        device="auto",
    )
    run_hillshade_tiled(
        dem_path,
        hs_f32_single,
        azimuth=315.0,
        altitude=45.0,
        z_factor=1.5,
        output_dtype="float32",
        tile_px=512,
        halo_px=2,
        device="auto",
    )
    assert stats_multi.tiles_processed == 12

    with rasterio.open(hs_f32_multi) as src_m, rasterio.open(hs_f32_single) as src_s:
        out_m = src_m.read(1)
        out_s = src_s.read(1)
        assert src_m.nodata == HILLSHADE_FLOAT32_NODATA

    # Zero seam artifacts: multi-tile vs single-tile match identically on NoData mask
    # and within float32 conv2d associativity (< 5e-5, zero visible seam)
    np.testing.assert_array_equal(out_m == HILLSHADE_FLOAT32_NODATA, out_s == HILLSHADE_FLOAT32_NODATA)
    seam_max_diff = float(np.max(np.abs(out_m[ref_valid] - out_s[ref_valid])))
    assert seam_max_diff < 5e-5, f"Multi-tile vs single-tile seam diff={seam_max_diff}"

    # Strict NoData propagation parity
    out_valid = out_m != HILLSHADE_FLOAT32_NODATA
    np.testing.assert_array_equal(out_valid, ref_valid)

    # Numerical parity against GDAL Horn formula: max abs diff < 1e-4
    max_abs_diff = float(np.max(np.abs(out_m[ref_valid] - ref_illum[ref_valid])))
    assert max_abs_diff < 1e-4, f"float32 hillshade max_abs_diff={max_abs_diff} exceeded 1e-4"

    # uint8 parity (<= 1 DN) + COG tiling check
    hs_u8_path = tmp_path / "hs_u8.tif"
    run_hillshade_tiled(
        dem_path,
        hs_u8_path,
        azimuth=315.0,
        altitude=45.0,
        z_factor=1.5,
        output_dtype="uint8",
        tile_px=64,
        halo_px=2,
        compression="LZW",
        device="auto",
    )
    with rasterio.open(hs_u8_path) as src_u8:
        out_u8 = src_u8.read(1)
        assert src_u8.nodata == HILLSHADE_UINT8_NODATA
        assert bool(src_u8.profile.get("tiled"))

    np.testing.assert_array_equal(out_u8 == 0, ~ref_valid)
    max_dn_diff = int(np.max(np.abs(out_u8[ref_valid].astype(np.int16) - ref_dn[ref_valid].astype(np.int16))))
    assert max_dn_diff <= 1, f"uint8 hillshade max DN diff={max_dn_diff} exceeded 1"


def test_hillshade_flat_plane_matches_gdaldem_constant(tmp_path: Path) -> None:
    """Flat terrain at altitude=45 deg must yield sin(45)=0.707107 -> DN 181."""
    flat = np.full((32, 32), 500.0, dtype=np.float32)
    dem_path = tmp_path / "flat.tif"
    _write_dem_tif(dem_path, flat, dx=10.0, dy=10.0)

    out_path = tmp_path / "flat_hs.tif"
    run_hillshade_tiled(dem_path, out_path, azimuth=315.0, altitude=45.0, tile_px=16, halo_px=2)
    with rasterio.open(out_path) as src:
        arr = src.read(1)
    assert np.all(arr[1:-1, 1:-1] == 181)
    assert np.all(arr[0, :] == 0)
    assert np.all(arr[-1, :] == 0)


# ---------------------------------------------------------------------------
# 3. `surface.viewshed` parity, curvature/refraction & NoData preservation
# ---------------------------------------------------------------------------


def test_viewshed_parity_against_exact_raymarch_reference(tmp_path: Path) -> None:
    dem, valid = _make_synthetic_volcanic_dem(110, 120, nodata_holes=True)
    obs_r, obs_c = 55, 60
    # Place observer on a prominent knoll with ridge shadows around it
    dem[obs_r, obs_c] = float(np.nanmax(dem[valid])) - 80.0
    valid[obs_r, obs_c] = True

    dx_m, dy_m = 30.0, 30.0
    max_dist_m = 1400.0
    obs_h = 15.0
    tgt_h = 2.0

    ref_vis = _exact_raymarch_viewshed_cpu_reference(
        dem,
        valid,
        obs_row=obs_r,
        obs_col=obs_c,
        dx_m=dx_m,
        dy_m=dy_m,
        obs_height_m=obs_h,
        target_height_m=tgt_h,
        max_distance_m=max_dist_m,
        refraction_coeff=DEFAULT_REFRACTION_COEFF,
    )

    dem_path = tmp_path / "viewshed_dem.tif"
    transform = _write_dem_tif(dem_path, dem, dx=dx_m, dy=dy_m)
    obs_x, obs_y = transform @ (obs_c + 0.5, obs_r + 0.5)

    out_path = tmp_path / "viewshed.tif"
    stats = run_viewshed_tiled(
        dem_path,
        out_path,
        obs_x=obs_x,
        obs_y=obs_y,
        obs_height_m=obs_h,
        target_height_m=tgt_h,
        max_distance_m=max_dist_m,
        refraction_coeff=DEFAULT_REFRACTION_COEFF,
        tile_px=64,
        device="auto",
    )

    with rasterio.open(out_path) as src:
        gpu_vis = src.read(1)
        assert src.nodata == VIEWSHED_NODATA_VAL
        assert bool(src.profile.get("tiled"))

    # Strict NoData preservation everywhere (inside and outside max_distance_m)
    np.testing.assert_array_equal(gpu_vis == VIEWSHED_NODATA_VAL, ~valid)

    # Pixel agreement on all valid cells must be >= 99.5%
    agreement = float(np.mean(gpu_vis[valid] == ref_vis[valid]))
    assert agreement >= 0.995, f"Viewshed agreement {agreement:.4%} fell below 99.5%"
    # Both visible and occluded regions exist in this terrain
    assert stats.visible_pixels > 200
    assert stats.invisible_pixels > 200


def test_viewshed_earth_curvature_and_refraction_horizon() -> None:
    """On a flat 80 km ocean surface, observer at h=2m sees out to the curved horizon (~5.4 km)."""
    h, w = 81, 81
    dx_m = 500.0
    dem = np.zeros((h, w), dtype=np.float32)
    valid = np.ones((h, w), dtype=bool)
    obs_r, obs_c = 40, 40
    obs_h = 2.0

    # Horizon distance with k=0.13: d_hor = sqrt(2 * R * h / (1 - k))
    d_hor_m = math.sqrt(2.0 * WGS84_EARTH_RADIUS_M * obs_h / (1.0 - DEFAULT_REFRACTION_COEFF))
    assert 5300.0 < d_hor_m < 5600.0

    # Place a low 0.1m ridge right at distance 5.5 km? Even simpler: check visibility on flat terrain!
    # Wait: on a smooth sphere with observer at height h > 0, the slope to distance d is
    #   s(d) = (-curv * d^2 - h) / d = -curv * d - h / d
    # which reaches its MAXIMUM (tangent horizon!) at d* = sqrt(h / curv) = d_hor_m!
    # Every point beyond d_hor_m has s(d) < s(d_hor_m), so the curved Earth itself occludes it!
    vis_t, _, _ = compute_viewshed_roi_torch(
        dem,
        valid,
        obs_row=obs_r,
        obs_col=obs_c,
        dx_m=dx_m,
        dy_m=dx_m,
        obs_height_m=obs_h,
        target_height_m=0.0,
        refraction_coeff=DEFAULT_REFRACTION_COEFF,
    )
    vis = vis_t.cpu().numpy()

    # Points well inside the geometric horizon (< 4 km = 8 px) must be visible
    assert vis[obs_r, obs_c + 6] == VIEWSHED_VISIBLE_VAL  # 3.0 km
    # Points well past the horizon (> 10 km = 20 px) must be occluded by Earth curvature!
    assert vis[obs_r, obs_c + 24] == VIEWSHED_INVISIBLE_VAL  # 12.0 km
    assert vis[obs_r - 30, obs_c] == VIEWSHED_INVISIBLE_VAL  # 15.0 km


# ---------------------------------------------------------------------------
# 4. `raster.zonal-statistics` parity across multi-tile seams & formats
# ---------------------------------------------------------------------------


def test_zonal_statistics_parity_multi_tile_and_formats(tmp_path: Path) -> None:
    dem, valid = _make_synthetic_volcanic_dem(192, 208, base_elev_m=3000.0, nodata_holes=True)
    dem_path = tmp_path / "dem_zonal.tif"
    transform = _write_dem_tif(dem_path, dem, dx=10.0, dy=10.0, origin_x=760000.0, origin_y=2310000.0)

    # Create 8 zones: some straddling tile_px=64 seams, one covering NoData, one outside raster
    def _px_box(c0: int, r0: int, c1: int, r1: int) -> Polygon:
        x0, y0 = transform @ (c0, r0)
        x1, y1 = transform @ (c1, r1)
        return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    zones_specs = [
        ("Z-01-SEAM-NW", _px_box(45, 45, 85, 90)),       # Straddles row=64 and col=64 seams
        ("Z-02-NODATA-MIX", _px_box(36, 20, 60, 42)),    # Contains the [24:30, 41:49] NoData hole
        ("Z-03-ALL-NODATA", _px_box(42, 25, 48, 29)),    # Completely inside NoData hole -> count=0
        ("Z-04-NAN-MIX", _px_box(150, 140, 180, 175)),   # Contains the NaN hole
        ("Z-05-CALDERA", _px_box(90, 80, 145, 140)),     # Straddles row=128 & col=128 seams
        ("Z-06-EAST-EDGE", _px_box(180, 10, 208, 75)),   # Touches raster eastern edge
        ("Z-07-TRIANGLE", Polygon([
            transform @ (10, 120),
            transform @ (70, 130),
            transform @ (35, 185),
        ])),
        ("Z-08-OUTSIDE", _px_box(250, 250, 280, 280)),   # Completely outside raster -> count=0
    ]

    zones_gdf = gpd.GeoDataFrame(
        {"parcel_tmk": [s[0] for s in zones_specs]},
        geometry=[s[1] for s in zones_specs],
        crs="EPSG:32604",
    )

    # Exact full-raster NumPy reference
    full_mask = rasterize(
        [(geom, idx + 1) for idx, (_, geom) in enumerate(zones_specs)],
        out_shape=dem.shape,
        transform=transform,
        fill=0,
        dtype=np.int32,
        all_touched=False,
    )
    expected: dict[str, dict[str, Any]] = {}
    for idx, (zid, _) in enumerate(zones_specs):
        sel = valid & (full_mask == (idx + 1))
        vals = dem[sel].astype(np.float64)
        if vals.size == 0:
            expected[zid] = {"count": 0, "min": None, "max": None, "mean": None, "sum": None, "std": None}
        else:
            expected[zid] = {
                "count": int(vals.size),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "mean": float(np.mean(vals)),
                "sum": float(np.sum(vals)),
                "std": float(np.std(vals, ddof=0)),
            }

    # Test 1: GeoParquet input with multi-tile streaming (tile_px=64)
    pq_zones_path = tmp_path / "zones.parquet"
    zones_gdf.to_parquet(pq_zones_path)
    out_dir_pq = tmp_path / "out_pq"
    res_pq = run_zonal_statistics_tiled(
        dem_path,
        pq_zones_path,
        out_dir_pq,
        zone_id_field="parcel_tmk",
        tile_px=64,
        device="auto",
    )
    assert res_pq.tiles_total == 12
    assert res_pq.parquet_path.is_file()
    assert res_pq.json_path.is_file()

    df_out = pd.read_parquet(res_pq.parquet_path)
    assert len(df_out) == len(zones_specs)
    for rec in res_pq.records:
        exp = expected[rec["zone_id"]]
        assert rec["count"] == exp["count"]
        if exp["count"] == 0:
            for k in ("min", "max", "mean", "sum", "std"):
                assert rec[k] is None
        else:
            for k in ("min", "max", "mean", "sum", "std"):
                diff = abs(float(rec[k]) - float(exp[k]))
                assert diff < 1e-4, f"Zone {rec['zone_id']} stat {k} diff={diff} exceeded 1e-4"

    # Test 2: Base64-encoded WGS84 GeoJSON (auto-reprojected to EPSG:32604!)
    zones_wgs84 = zones_gdf.to_crs("EPSG:4326")
    geojson_str = zones_wgs84.to_json()
    b64_geojson = base64.b64encode(geojson_str.encode("utf-8")).decode("ascii")
    out_dir_b64 = tmp_path / "out_b64"
    res_b64 = run_zonal_statistics_tiled(
        dem_path,
        b64_geojson,
        out_dir_b64,
        zone_id_field="parcel_tmk",
        tile_px=64,
        device="auto",
    )
    assert res_b64.populated_zone_count == 6
    # Exact parity against the same WGS84 -> EPSG:32604 round-tripped geometries
    zones_rt = gpd.GeoDataFrame.from_features(
        json.loads(geojson_str)["features"], crs="EPSG:4326"
    ).to_crs("EPSG:32604")
    rt_mask = rasterize(
        [(geom, idx + 1) for idx, geom in enumerate(zones_rt.geometry)],
        out_shape=dem.shape,
        transform=transform,
        fill=0,
        dtype=np.int32,
        all_touched=False,
    )
    for idx, rec in enumerate(res_b64.records):
        rt_vals = dem[valid & (rt_mask == (idx + 1))].astype(np.float64)
        assert rec["count"] == int(rt_vals.size)
        if rt_vals.size > 0:
            assert abs(float(rec["mean"]) - float(np.mean(rt_vals))) < 1e-4

        # Pre-roundtrip UTM sanity check: Z-07-TRIANGLE edges pass through 10 exact
        # pixel centers (gcd(25, 65)=5, gcd(35, 55)=5), so ULP-level PROJ differences
        # across GDAL/PROJ builds can flip up to 10 boundary pixels.
        exp = expected[rec["zone_id"]]
        if exp["count"] > 0:
            assert abs(rec["count"] - exp["count"]) <= 10
            assert abs(float(rec["mean"]) - float(exp["mean"])) < 1.0


# ---------------------------------------------------------------------------
# 5. Unified `GpContextProtocol` pack contract & provenance tests
# ---------------------------------------------------------------------------


def test_pack_execute_all_three_operations_and_provenance(tmp_path: Path) -> None:
    dem, _ = _make_synthetic_volcanic_dem(96, 96, nodata_holes=True)
    dem_path = tmp_path / "maui_mini.tif"
    transform = _write_dem_tif(dem_path, dem, dx=10.0, dy=10.0)
    obs_x, obs_y = transform @ (48.5, 48.5)

    # 5a. surface.hillshade (camelCase aliases)
    ctx_hs = create_local_context(
        params={
            "operation": "surface.hillshade",
            "source": str(dem_path),
            "azimuth": 300.0,
            "altitude": 40.0,
            "zFactor": 1.2,
            "tilePx": 48,
        },
        workdir=tmp_path / "run_hs",
    )
    res_hs = execute(ctx_hs)
    assert res_hs.ok, res_hs.message
    hs_names = {a.name for a in ctx_hs.output.artifacts}
    assert hs_names == {"hillshade.tif", "trace.json", "provenance.json"}
    assert ctx_hs.output.total_bytes < BROKER_MAX_TOTAL_BYTES

    prov_hs = json.loads((tmp_path / "run_hs" / "provenance.json").read_text(encoding="utf-8"))
    trace_hs = json.loads((tmp_path / "run_hs" / "trace.json").read_text(encoding="utf-8"))
    assert prov_hs["schemaVersion"] == "honua.gp.provenance.v1"
    assert prov_hs["processId"] == "surface.hillshade"
    assert "hillshade.tif" in prov_hs["artifacts"]
    assert len(prov_hs["artifacts"]["hillshade.tif"]["sha256"]) == 64
    assert "gpuTelemetry" in prov_hs["summary"]
    assert trace_hs["schemaVersion"] == "honua.gp.trace.v1"
    assert len(trace_hs["steps"]) == 3

    # 5b. surface.viewshed (camelCase aliases)
    ctx_vs = create_local_context(
        params={
            "operation": "surface.viewshed",
            "source": str(dem_path),
            "observerX": obs_x,
            "observerY": obs_y,
            "observerHeight": 10.0,
            "targetHeight": 1.5,
            "maxDistance": 400.0,
            "tilePx": 48,
        },
        workdir=tmp_path / "run_vs",
    )
    res_vs = execute(ctx_vs)
    assert res_vs.ok, res_vs.message
    vs_names = {a.name for a in ctx_vs.output.artifacts}
    assert vs_names == {"viewshed.tif", "trace.json", "provenance.json"}
    assert ctx_vs.output.total_bytes < BROKER_MAX_TOTAL_BYTES

    # 5c. raster.zonal-statistics (staged GeoJSON input)
    x0, y0 = transform @ (10, 10)
    x1, y1 = transform @ (80, 80)
    zones_path = tmp_path / "zones.geojson"
    gpd.GeoDataFrame(
        {"zone_id": ["A", "B"]},
        geometry=[
            box(min(x0, x1), min(y0, y1), 0.5 * (x0 + x1), max(y0, y1)),
            box(0.5 * (x0 + x1), min(y0, y1), max(x0, x1), max(y0, y1)),
        ],
        crs="EPSG:32604",
    ).to_file(zones_path, driver="GeoJSON")

    ctx_zs = create_local_context(
        params={"operation": "raster.zonal-statistics", "tile_px": 48},
        inputs={"source.tif": dem_path, "zones.geojson": zones_path},
        workdir=tmp_path / "run_zs",
    )
    res_zs = execute(ctx_zs)
    assert res_zs.ok, res_zs.message
    zs_names = {a.name for a in ctx_zs.output.artifacts}
    assert zs_names == {"zonal_stats.parquet", "zonal_stats.json", "trace.json", "provenance.json"}
    assert ctx_zs.output.total_bytes < BROKER_MAX_TOTAL_BYTES

    # 5d. Negative contract checks: bad op, SSRF URL, broker cap exceeded
    ctx_bad_op = create_local_context(
        params={"operation": "raster.unsupported", "source": str(dem_path)},
        workdir=tmp_path / "run_bad_op",
    )
    assert not execute(ctx_bad_op).ok

    ctx_ssrf = create_local_context(
        params={
            "operation": "surface.hillshade",
            "source": "https://169.254.169.254/latest/meta-data/iam/security-credentials/",
        },
        workdir=tmp_path / "run_ssrf",
    )
    res_ssrf = execute(ctx_ssrf)
    assert not res_ssrf.ok
    assert "Raw IP" in (res_ssrf.message or "")

    ctx_tiny_cap = create_local_context(
        params={"operation": "surface.hillshade", "source": str(dem_path)},
        workdir=tmp_path / "run_tiny_cap",
        max_total_bytes=256,
    )
    res_tiny = execute(ctx_tiny_cap)
    assert not res_tiny.ok
    assert "exceeds cap" in (res_tiny.message or "")


# ---------------------------------------------------------------------------
# 6. Security, Correctness & Empirical T4 Benchmark Regression Tests
# ---------------------------------------------------------------------------


def test_gpu_raster_tool_ignores_caller_allowed_hosts_and_rejects_vsi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Caller passing allowed_hosts in params MUST NOT override operator allowlist
    ctx = create_local_context(
        params={
            "operation": "surface.hillshade",
            "source": "https://evil.example.com/dem.tif",
            "allowed_hosts": ["evil.example.com"],
            "allowedHosts": ["evil.example.com"],
        },
        workdir=tmp_path / "run_ssrf_override",
    )
    res = execute(ctx)
    assert not res.ok
    assert "allowlist" in (res.message or "").lower()

    # /vsi* prefixes are rejected before URL parsing even for otherwise allowlisted hosts
    for vsi_src in (
        "/vsicurl/https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/test.tif",
        "/vsis3/copernicus-dem-30m/tile.tif",
        "/vsizip//tmp/evil.zip/a.tif",
    ):
        with pytest.raises(OutboundUrlRejectedError):
            validate_raster_source(vsi_src, resolve_dns=False)

    # Strict mode rejects arbitrary local paths outside workdir / staged inputs
    outside_dem = tmp_path / "outside.tif"
    dem, _ = _make_synthetic_volcanic_dem(32, 32, nodata_holes=False)
    _write_dem_tif(outside_dem, dem, dx=10.0, dy=10.0)

    monkeypatch.setenv("HONUA_PACK_STRICT_INPUTS", "1")
    ctx_strict_bad = create_local_context(
        params={"operation": "surface.hillshade", "source": str(outside_dem)},
        workdir=tmp_path / "run_strict_bad",
    )
    res_strict_bad = execute(ctx_strict_bad)
    assert not res_strict_bad.ok
    assert "strict" in (res_strict_bad.message or "").lower()

    # Staged input in context.inputs succeeds under strict mode
    ctx_strict_ok = create_local_context(
        params={"operation": "surface.hillshade", "tile_px": 32},
        inputs={"source.tif": outside_dem},
        workdir=tmp_path / "run_strict_ok",
    )
    res_strict_ok = execute(ctx_strict_ok)
    assert res_strict_ok.ok, res_strict_ok.message


def test_resolve_torch_device_cuda_fails_fast_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from packs.gpu_raster_ops.io_tiling import resolve_torch_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        resolve_torch_device("cuda")
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        resolve_torch_device("gpu")

    # auto still gracefully falls back to CPU
    dev, tel = resolve_torch_device("auto")
    assert dev.type == "cpu"
    assert tel.fallback_reason == "no-local-cuda-device"


def test_rotated_geotiff_and_invalid_band_rejected(tmp_path: Path) -> None:
    dem, _ = _make_synthetic_volcanic_dem(32, 32, nodata_holes=False)
    rot_path = tmp_path / "rotated.tif"
    rot_transform = Affine(10.0, 2.5, 760000.0, 2.5, -10.0, 2310000.0)
    with rasterio.open(
        rot_path,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=1,
        dtype="float32",
        crs="EPSG:32604",
        transform=rot_transform,
    ) as dst:
        dst.write(dem, 1)

    with pytest.raises(ValueError, match="Rotated or sheared"):
        run_hillshade_tiled(rot_path, tmp_path / "rot_hs.tif")

    ok_path = tmp_path / "ok.tif"
    _write_dem_tif(ok_path, dem, dx=10.0, dy=10.0)
    with pytest.raises(ValueError, match="Band index"):
        run_hillshade_tiled(ok_path, tmp_path / "bad_band_hs.tif", band=2)


def test_hillshade_epsg4326_and_projected_feet_crs_no_slope_blowup(tmp_path: Path) -> None:
    """EPSG:4326 (degrees) and projected feet CRS must auto-scale to meters when scale=None."""
    # Smooth 5-degree ramp in meters: 100 m pixel spacing -> dz = 8.75 m/px
    h, w = 48, 48
    ramp_m = (np.arange(w, dtype=np.float32)[None, :] * 8.75).repeat(h, axis=0)

    # 1) Geographic EPSG:4326 at Maui latitude (~20.9 N): ~100 m per pixel in degrees
    lat0 = 20.9
    deg_lat = 100.0 / 110712.0
    deg_lon = 100.0 / (111412.84 * math.cos(math.radians(lat0)))
    geo_path = tmp_path / "maui_4326.tif"
    _write_dem_tif(
        geo_path,
        ramp_m,
        dx=deg_lon,
        dy=deg_lat,
        origin_x=-156.6,
        origin_y=lat0 + h * deg_lat * 0.5,
        crs="EPSG:4326",
        nodata=-9999.0,
    )
    geo_out = tmp_path / "hs_4326.tif"
    stats_geo = run_hillshade_tiled(geo_path, geo_out, scale=None, output_dtype="float32", tile_px=32)
    assert 90.0 < stats_geo.dx_used < 110.0
    assert 90.0 < stats_geo.dy_used < 110.0
    with rasterio.open(geo_out) as src:
        geo_hs = src.read(1)[2:-2, 2:-2]
    # Without metric scaling, 111,000x blowup would clamp illumination to 0.0 or 1.0 everywhere!
    # For a gentle ~5 deg eastward ramp illuminated from NW (315 deg), illumination is ~0.64..0.69.
    assert 0.55 < float(np.mean(geo_hs)) < 0.78

    # 2) Projected non-meter CRS: California State Plane Zone 5 US survey feet (EPSG:2229)
    ft_per_m = 1.0 / 0.3048006096012192
    feet_path = tmp_path / "stateplane_feet.tif"
    _write_dem_tif(
        feet_path,
        ramp_m,
        dx=100.0 * ft_per_m,
        dy=100.0 * ft_per_m,
        origin_x=6400000.0,
        origin_y=1850000.0,
        crs="EPSG:2229",
        nodata=-9999.0,
    )
    feet_out = tmp_path / "hs_feet.tif"
    stats_ft = run_hillshade_tiled(feet_path, feet_out, scale=None, output_dtype="float32", tile_px=32)
    assert abs(stats_ft.dx_used - 100.0) < 0.05
    assert abs(stats_ft.dy_used - 100.0) < 0.05
    with rasterio.open(feet_out) as src:
        ft_hs = src.read(1)[2:-2, 2:-2]
    assert abs(float(np.mean(ft_hs)) - float(np.mean(geo_hs))) < 0.01


def test_float32_non_exact_nodata_and_int32_precision_and_overlapping_zones(tmp_path: Path) -> None:
    from packs.gpu_raster_ops.io_tiling import read_tile_array
    from packs.gpu_raster_ops.kernels_zonal import compute_zonal_stats_tile_torch

    # 1) Float32 non-exact NoData (-9999.9 and -3.4e38) must be masked strictly
    for nd in (-9999.9, -3.4e38):
        arr = np.full((16, 16), 42.5, dtype=np.float32)
        arr[0:4, 0:4] = np.float32(nd)
        tif_path = tmp_path / f"nd_{abs(nd):.1f}.tif"
        _write_dem_tif(tif_path, arr, dx=10.0, dy=10.0, nodata=nd)
        with rasterio.open(tif_path) as src:
            vals, valid = read_tile_array(src, rasterio.windows.Window(0, 0, 16, 16), band=1)
        assert int(np.count_nonzero(~valid)) == 16
        assert int(np.count_nonzero(valid)) == 240
        assert float(vals[valid].mean()) == pytest.approx(42.5, abs=1e-5)

    # 2) Int32 > 2^24 precision preservation in zonal stats (float32 truncation would lose low bits)
    h, w = 32, 32
    base_i32 = 100_000_000  # > 2^24 (16,777,216)
    i32_arr = np.full((h, w), base_i32, dtype=np.int32)
    i32_arr[:, w // 2 :] = base_i32 + 1
    i32_path = tmp_path / "large_int32.tif"
    transform = Affine(10.0, 0.0, 760000.0, 0.0, -10.0, 2310000.0)
    with rasterio.open(
        i32_path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="int32",
        crs="EPSG:32604",
        transform=transform,
        nodata=-1,
    ) as dst:
        dst.write(i32_arr, 1)

    # 3) Overlapping zone polygons MUST both get exact counts/means (zero silent overwrite)
    def _px_box(c0: int, r0: int, c1: int, r1: int) -> Polygon:
        x0, y0 = transform @ (c0, r0)
        x1, y1 = transform @ (c1, r1)
        return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    overlap_gdf = gpd.GeoDataFrame(
        {"zone_id": ["Z_LEFT", "Z_FULL_OVERLAP"]},
        geometry=[_px_box(0, 0, 16, 32), _px_box(0, 0, 32, 32)],
        crs="EPSG:32604",
    )
    res = run_zonal_statistics_tiled(i32_path, overlap_gdf, tmp_path / "z_overlap", tile_px=16)
    assert res.overlapping_zones_detected is True
    assert res.overlap_layers_max == 2
    assert res.rasterize_ms >= 0.0

    by_id = {r["zone_id"]: r for r in res.records}
    assert by_id["Z_LEFT"]["count"] == 16 * 32
    assert by_id["Z_LEFT"]["mean"] == pytest.approx(float(base_i32), abs=1e-6)
    assert by_id["Z_FULL_OVERLAP"]["count"] == 32 * 32
    assert by_id["Z_FULL_OVERLAP"]["mean"] == pytest.approx(float(base_i32) + 0.5, abs=1e-6)
    assert by_id["Z_FULL_OVERLAP"]["std"] == pytest.approx(0.5, abs=1e-6)

    zjson = json.loads(res.json_path.read_text(encoding="utf-8"))
    assert zjson["varianceDdof"] == 0
    assert zjson["overlappingZonesDetected"] is True

    # 4) Verify tile-mean-shifted FP32 inner reduction path (Tesla T4 CUDA opt) achieves <1e-4 parity
    dem_f32, valid_f32 = _make_synthetic_volcanic_dem(64, 64, base_elev_m=3000.0, nodata_holes=True)
    zmask = np.ones((64, 64), dtype=np.int32)
    zmask[:, 32:] = 2
    fp32_shifted = compute_zonal_stats_tile_torch(
        dem_f32, valid_f32, zmask, 2, device="cpu", use_fp32_shifted_inner=True
    )
    fp64_ref = compute_zonal_stats_tile_torch(
        dem_f32, valid_f32, zmask, 2, device="cpu", use_fp32_shifted_inner=False
    )
    for rec_s, rec_r in zip(fp32_shifted, fp64_ref):
        assert rec_s["count"] == rec_r["count"]
        for key in ("min", "max", "mean", "sum", "std"):
            rel_or_abs = abs(float(rec_s[key]) - float(rec_r[key])) / max(1.0, abs(float(rec_r[key])))
            assert rel_or_abs < 1e-5, f"Shifted FP32 zonal stat {key} diverged: {rec_s[key]} vs {rec_r[key]}"


def test_viewshed_annular_chunking_ridge_occlusion_and_oom_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Sharp adjacent ridge occlusion (eliminates sec_rho - 1.0 leakage behind 1-px ridges)
    dem_ridge = np.full((25, 25), 10.0, dtype=np.float32)
    valid_ridge = np.ones((25, 25), dtype=bool)
    obs_r, obs_c = 12, 12
    # Place a tall 1-pixel ridge wall at (obs_r + 1, obs_c + 1) and along col = obs_c + 2
    dem_ridge[obs_r + 1, obs_c + 1] = 200.0
    dem_ridge[obs_r - 2 : obs_r + 3, obs_c + 2] = 200.0
    vis_t, _, _ = compute_viewshed_roi_torch(
        dem_ridge,
        valid_ridge,
        obs_row=obs_r,
        obs_col=obs_c,
        dx_m=10.0,
        dy_m=10.0,
        obs_height_m=2.0,
        target_height_m=0.0,
    )
    vis = vis_t.numpy()
    # Immediate neighbor behind diagonal ridge (obs_r+2, obs_c+1) and (obs_r, obs_c+3) MUST be occluded
    assert vis[obs_r, obs_c + 2] == VIEWSHED_VISIBLE_VAL  # ridge face itself visible
    assert vis[obs_r, obs_c + 3] == VIEWSHED_INVISIBLE_VAL  # cell directly behind ridge occluded!
    assert vis[obs_r + 2, obs_c + 2] == VIEWSHED_INVISIBLE_VAL  # diagonal behind ridge occluded!

    # 2) Annular chunking parity: small radial_chunk_steps & sector_rays match single-chunk bit-for-bit
    dem, valid = _make_synthetic_volcanic_dem(96, 96, nodata_holes=True)
    dem[48, 48] = float(np.nanmax(dem[valid])) - 50.0
    valid[48, 48] = True
    v_full, _, _ = compute_viewshed_roi_torch(
        dem, valid, obs_row=48, obs_col=48, dx_m=20.0, dy_m=20.0, obs_height_m=10.0,
        sector_rays=512, radial_chunk_steps=2048,
    )
    v_chunked, _, _ = compute_viewshed_roi_torch(
        dem, valid, obs_row=48, obs_col=48, dx_m=20.0, dy_m=20.0, obs_height_m=10.0,
        sector_rays=64, radial_chunk_steps=20,
    )
    np.testing.assert_array_equal(v_full.numpy(), v_chunked.numpy())

    # 3) Streaming memmap mode (max_in_memory_roi_pixels=100) matches in-memory mode bit-for-bit
    dem_path = tmp_path / "vs_stream.tif"
    transform = _write_dem_tif(dem_path, dem, dx=20.0, dy=20.0)
    obs_x, obs_y = transform @ (48.5, 48.5)
    out_mem = tmp_path / "vs_mem.tif"
    out_stream = tmp_path / "vs_stream_out.tif"
    run_viewshed_tiled(dem_path, out_mem, obs_x=obs_x, obs_y=obs_y, obs_height_m=10.0, tile_px=48)
    run_viewshed_tiled(
        dem_path, out_stream, obs_x=obs_x, obs_y=obs_y, obs_height_m=10.0, tile_px=48,
        sector_rays=64, radial_chunk_steps=25, max_in_memory_roi_pixels=100,
    )
    with rasterio.open(out_mem) as sm, rasterio.open(out_stream) as ss:
        np.testing.assert_array_equal(sm.read(1), ss.read(1))

    # 4) CUDA OutOfMemoryError is caught cleanly with empty_cache() in tool.execute
    import packs.gpu_raster_ops.tool as raster_tool

    cache_cleared = {"called": False}

    def _boom(*args, **kwargs):  # noqa: ANN001, ANN002
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr(raster_tool, "run_viewshed_tiled", _boom)
    monkeypatch.setattr(raster_tool, "_release_cuda_cache", lambda: cache_cleared.__setitem__("called", True))
    ctx_oom = create_local_context(
        params={
            "operation": "surface.viewshed",
            "source": str(dem_path),
            "obs_x": obs_x,
            "obs_y": obs_y,
        },
        workdir=tmp_path / "run_oom",
    )
    res_oom = execute(ctx_oom)
    assert not res_oom.ok
    assert "out of memory" in (res_oom.message or "").lower()
    assert cache_cleared["called"] is True


def test_tiled_cog_writer_uncompressed_staging_and_resampling(tmp_path: Path) -> None:
    from packs.gpu_raster_ops.io_tiling import TiledCogWriter

    arr = np.arange(64 * 64, dtype=np.uint8).reshape((64, 64))
    out_avg = tmp_path / "avg_cog.tif"
    transform = Affine(10.0, 0.0, 760000.0, 0.0, -10.0, 2310000.0)
    with TiledCogWriter(
        out_avg,
        height=64,
        width=64,
        dtype="uint8",
        crs="EPSG:32604",
        transform=transform,
        nodata=0,
        compression="DEFLATE",
        as_cog=True,
        resampling="AVERAGE",
    ) as writer:
        assert writer._stage_compression == "NONE"
        writer.write_window(arr, rasterio.windows.Window(0, 0, 64, 64))

    assert out_avg.is_file()
    with rasterio.open(out_avg) as src:
        np.testing.assert_array_equal(src.read(1), arr)
        assert src.compression is not None


def test_load_zones_base64_long_and_slash_without_stat_and_strict_local(
    tmp_path: Path,
) -> None:
    from packs.common.netguard import LocalPathRejectedError
    from packs.gpu_raster_ops.kernels_zonal import load_zones_geodataframe

    # Craft a GeoJSON whose base64 encoding is > 512 bytes AND contains '/'
    # (note: '???' encodes to 'Pz8/' in standard base64).
    features = [
        {
            "type": "Feature",
            "properties": {"zone_id": f"Z-{i:02d}-???-{i * 7}"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [-156.5 + i * 0.001, 20.8],
                    [-156.49 + i * 0.001, 20.8],
                    [-156.49 + i * 0.001, 20.81],
                    [-156.5 + i * 0.001, 20.81],
                    [-156.5 + i * 0.001, 20.8],
                ]],
            },
        }
        for i in range(6)
    ]
    geojson_str = json.dumps({"type": "FeatureCollection", "features": features})
    b64_payload = base64.b64encode(geojson_str.encode("utf-8")).decode("ascii")
    assert len(b64_payload) > 512
    assert "/" in b64_payload

    gdf, zone_ids = load_zones_geodataframe(
        b64_payload,
        zone_id_field="zone_id",
        workdir=tmp_path / "workdir",
        strict_local=True,
    )
    assert len(gdf) == 6
    assert zone_ids[0] == "Z-00-???-0"

    # Strict local path confinement still rejects out-of-workdir local paths
    outside = tmp_path / "outside.geojson"
    outside.write_text(geojson_str, encoding="utf-8")
    with pytest.raises(LocalPathRejectedError):
        load_zones_geodataframe(
            str(outside),
            workdir=tmp_path / "workdir",
            strict_local=True,
        )


# ---------------------------------------------------------------------------
# 7. RS-09: All 8 Tier-2 GPU Raster Kernels — Strict < 1e-4 Numerical Parity
# ---------------------------------------------------------------------------


def _write_multiband_tif(
    path: Path,
    bands: list[np.ndarray],
    *,
    dx: float = 10.0,
    dy: float = 10.0,
    origin_x: float = 760000.0,
    origin_y: float = 2310000.0,
    crs: str = "EPSG:32604",
    nodata: float | None = -9999.0,
) -> Affine:
    h, w = bands[0].shape
    transform = Affine(dx, 0.0, origin_x, 0.0, -dy, origin_y)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=len(bands),
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        for i, arr in enumerate(bands, start=1):
            dst.write(arr.astype(np.float32), i)
    return transform


def _horn_grad_cpu_ref(
    dem: np.ndarray,
    valid: np.ndarray,
    *,
    dx: float,
    dy: float,
    z_factor: float = 1.0,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = dem.shape
    z64 = dem.astype(np.float64)
    z_eff = z_factor / scale
    dz_dx = np.zeros((h, w), dtype=np.float64)
    dz_dy = np.zeros((h, w), dtype=np.float64)
    v_out = np.zeros((h, w), dtype=bool)

    a = z64[0 : h - 2, 0 : w - 2]
    b = z64[0 : h - 2, 1 : w - 1]
    c = z64[0 : h - 2, 2:w]
    d = z64[1 : h - 1, 0 : w - 2]
    f = z64[1 : h - 1, 2:w]
    g = z64[2:h, 0 : w - 2]
    h_ = z64[2:h, 1 : w - 1]
    i = z64[2:h, 2:w]

    v_all = (
        valid[0 : h - 2, 0 : w - 2]
        & valid[0 : h - 2, 1 : w - 1]
        & valid[0 : h - 2, 2:w]
        & valid[1 : h - 1, 0 : w - 2]
        & valid[1 : h - 1, 1 : w - 1]
        & valid[1 : h - 1, 2:w]
        & valid[2:h, 0 : w - 2]
        & valid[2:h, 1 : w - 1]
        & valid[2:h, 2:w]
    )
    dz_dx[1 : h - 1, 1 : w - 1] = z_eff * ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * dx)
    dz_dy[1 : h - 1, 1 : w - 1] = z_eff * ((a + 2.0 * b + c) - (g + 2.0 * h_ + i)) / (8.0 * dy)
    v_out[1 : h - 1, 1 : w - 1] = v_all
    return dz_dx, dz_dy, v_out


def test_slope_parity_degrees_percent_and_epsg4326(tmp_path: Path) -> None:
    from packs.gpu_raster_ops.kernels_terrain import SURFACE_FLOAT32_NODATA, run_slope_tiled

    dem, valid = _make_synthetic_volcanic_dem(128, 144, nodata_holes=True)
    dem_path = tmp_path / "dem_slope.tif"
    _write_dem_tif(dem_path, dem, dx=10.0, dy=10.0)

    dz_dx, dz_dy, ref_valid = _horn_grad_cpu_ref(dem, valid, dx=10.0, dy=10.0, z_factor=1.2)
    grad_mag = np.hypot(dz_dx, dz_dy)
    ref_deg = np.degrees(np.arctan(grad_mag)).astype(np.float32)
    ref_pct = (100.0 * grad_mag).astype(np.float32)

    out_deg = tmp_path / "slope_deg.tif"
    out_deg_single = tmp_path / "slope_deg_single.tif"
    out_pct = tmp_path / "slope_pct.tif"

    st_deg = run_slope_tiled(dem_path, out_deg, units="degrees", z_factor=1.2, tile_px=48)
    run_slope_tiled(dem_path, out_deg_single, units="degrees", z_factor=1.2, tile_px=256)
    run_slope_tiled(dem_path, out_pct, units="percent", z_factor=1.2, tile_px=48)
    assert st_deg.tiles_processed == 9

    with rasterio.open(out_deg) as sd, rasterio.open(out_deg_single) as ss, rasterio.open(out_pct) as sp:
        gpu_deg = sd.read(1)
        gpu_deg_s = ss.read(1)
        gpu_pct = sp.read(1)
        assert sd.nodata == SURFACE_FLOAT32_NODATA

    np.testing.assert_array_equal(gpu_deg != SURFACE_FLOAT32_NODATA, ref_valid)
    np.testing.assert_array_equal(gpu_deg == SURFACE_FLOAT32_NODATA, gpu_deg_s == SURFACE_FLOAT32_NODATA)
    assert float(np.max(np.abs(gpu_deg[ref_valid] - gpu_deg_s[ref_valid]))) < 1e-4
    assert float(np.max(np.abs(gpu_deg[ref_valid] - ref_deg[ref_valid]))) < 1e-4
    assert float(np.max(np.abs(gpu_pct[ref_valid] - ref_pct[ref_valid]))) < 1e-4

    # EPSG:4326 geographic DEM with scale=None -> accurate ~5 deg ramp (no 111,000x blowup!)
    h, w = 48, 48
    ramp_m = (np.arange(w, dtype=np.float32)[None, :] * (100.0 * math.tan(math.radians(5.0)))).repeat(h, axis=0)
    lat0 = 20.9
    deg_lat = 100.0 / 110712.0
    deg_lon = 100.0 / (111412.84 * math.cos(math.radians(lat0)))
    geo_path = tmp_path / "slope_4326.tif"
    _write_dem_tif(
        geo_path,
        ramp_m,
        dx=deg_lon,
        dy=deg_lat,
        origin_x=-156.6,
        origin_y=lat0 + h * deg_lat * 0.5,
        crs="EPSG:4326",
    )
    geo_out = tmp_path / "slope_4326_out.tif"
    st_geo = run_slope_tiled(geo_path, geo_out, units="degrees", scale=None, tile_px=32)
    assert 90.0 < st_geo.dx_used < 110.0
    with rasterio.open(geo_out) as sg:
        interior = sg.read(1)[2:-2, 2:-2]
    assert float(np.mean(interior)) == pytest.approx(5.0, abs=0.05)


def test_aspect_parity_cardinal_ramps_flat_and_epsg4326(tmp_path: Path) -> None:
    from packs.gpu_raster_ops.kernels_terrain import (
        ASPECT_FLAT_VALUE,
        SURFACE_FLOAT32_NODATA,
        compute_aspect_tile_torch,
        run_aspect_tiled,
    )

    dem, valid = _make_synthetic_volcanic_dem(128, 144, nodata_holes=True)
    dem_path = tmp_path / "dem_aspect.tif"
    _write_dem_tif(dem_path, dem, dx=10.0, dy=10.0)

    dz_dx, dz_dy, ref_valid = _horn_grad_cpu_ref(dem, valid, dx=10.0, dy=10.0)
    ref_az = np.mod(np.degrees(np.arctan2(-dz_dx, -dz_dy)), 360.0)
    ref_az = np.where(ref_az >= 360.0, 0.0, ref_az).astype(np.float32)

    out_asp = tmp_path / "aspect.tif"
    run_aspect_tiled(dem_path, out_asp, tile_px=48)
    with rasterio.open(out_asp) as src:
        gpu_asp = src.read(1)
        assert src.nodata == SURFACE_FLOAT32_NODATA

    np.testing.assert_array_equal(gpu_asp != SURFACE_FLOAT32_NODATA, ref_valid)
    # Circular angular diff in [0, 180]
    ang_diff = np.abs(gpu_asp[ref_valid] - ref_az[ref_valid])
    ang_diff = np.minimum(ang_diff, 360.0 - ang_diff)
    assert float(np.max(ang_diff)) < 1e-4

    # Cardinal planar slopes + flat plane check
    rr, cc = np.mgrid[0:16, 0:16].astype(np.float32)
    v16 = np.ones((16, 16), dtype=bool)
    # Downslope North (elev increases South = increasing row) -> 0 deg
    asp_n, _ = compute_aspect_tile_torch(rr * 5.0, v16, dx=10.0, dy=10.0)
    assert float(asp_n[8, 8]) == pytest.approx(0.0, abs=1e-4)
    # Downslope East (elev decreases East = decreasing col) -> 90 deg
    asp_e, _ = compute_aspect_tile_torch(-cc * 5.0, v16, dx=10.0, dy=10.0)
    assert float(asp_e[8, 8]) == pytest.approx(90.0, abs=1e-4)
    # Downslope South (elev decreases South = decreasing row) -> 180 deg
    asp_s, _ = compute_aspect_tile_torch(-rr * 5.0, v16, dx=10.0, dy=10.0)
    assert float(asp_s[8, 8]) == pytest.approx(180.0, abs=1e-4)
    # Downslope West (elev increases East = increasing col) -> 270 deg
    asp_w, _ = compute_aspect_tile_torch(cc * 5.0, v16, dx=10.0, dy=10.0)
    assert float(asp_w[8, 8]) == pytest.approx(270.0, abs=1e-4)
    # Flat terrain -> -1.0
    asp_flat, v_flat = compute_aspect_tile_torch(np.full((16, 16), 250.0, dtype=np.float32), v16, dx=10.0, dy=10.0)
    assert bool(v_flat[8, 8]) is True
    assert float(asp_flat[8, 8]) == ASPECT_FLAT_VALUE

    # Geographic EPSG:4326 south-facing ramp -> 180 deg
    geo_path = tmp_path / "aspect_4326.tif"
    _write_dem_tif(
        geo_path,
        (-rr * 5.0).astype(np.float32),
        dx=0.001,
        dy=0.001,
        origin_x=-122.2,
        origin_y=37.2,
        crs="EPSG:4326",
    )
    geo_out = tmp_path / "aspect_4326_out.tif"
    run_aspect_tiled(geo_path, geo_out, scale=None, tile_px=16)
    with rasterio.open(geo_out) as sg:
        assert float(sg.read(1)[8, 8]) == pytest.approx(180.0, abs=1e-4)


def test_morphology_tri_tpi_and_roughness_parity_and_halos(tmp_path: Path) -> None:
    from packs.gpu_raster_ops.kernels_morphology import (
        MORPHOLOGY_FLOAT32_NODATA,
        run_roughness_tiled,
        run_tpi_tiled,
        run_tri_tiled,
    )

    dem, valid = _make_synthetic_volcanic_dem(96, 112, nodata_holes=True)
    dem_path = tmp_path / "dem_morph.tif"
    _write_dem_tif(dem_path, dem, dx=10.0, dy=10.0)
    h, w = dem.shape
    z64 = dem.astype(np.float64)

    # 1) Riley TRI reference (strict 3x3)
    ref_tri = np.full((h, w), MORPHOLOGY_FLOAT32_NODATA, dtype=np.float32)
    ref_tri_valid = np.zeros((h, w), dtype=bool)
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            vp = valid[r - 1 : r + 2, c - 1 : c + 2]
            if np.all(vp):
                zp = z64[r - 1 : r + 2, c - 1 : c + 2]
                ref_tri[r, c] = float(np.sqrt(np.sum((zp - zp[1, 1]) ** 2)))
                ref_tri_valid[r, c] = True

    tri_out = tmp_path / "tri.tif"
    run_tri_tiled(dem_path, tri_out, tile_px=32, halo_px=2)
    with rasterio.open(tri_out) as st:
        gpu_tri = st.read(1)
    np.testing.assert_array_equal(gpu_tri != MORPHOLOGY_FLOAT32_NODATA, ref_tri_valid)
    assert float(np.max(np.abs(gpu_tri[ref_tri_valid] - ref_tri[ref_tri_valid]))) < 1e-4

    # 2) TPI reference (masked neighborhood mean) for BOTH window_radius=1 and window_radius=3
    for radius in (1, 3):
        ref_tpi = np.full((h, w), MORPHOLOGY_FLOAT32_NODATA, dtype=np.float32)
        ref_tpi_valid = np.zeros((h, w), dtype=bool)
        for r in range(h):
            r0, r1 = max(0, r - radius), min(h, r + radius + 1)
            for c in range(w):
                if not valid[r, c]:
                    continue
                c0, c1 = max(0, c - radius), min(w, c + radius + 1)
                vp = valid[r0:r1, c0:c1].copy()
                vp[r - r0, c - c0] = False
                if np.any(vp):
                    zp = z64[r0:r1, c0:c1]
                    ref_tpi[r, c] = float(z64[r, c] - np.mean(zp[vp]))
                    ref_tpi_valid[r, c] = True

        tpi_multi = tmp_path / f"tpi_r{radius}_multi.tif"
        tpi_single = tmp_path / f"tpi_r{radius}_single.tif"
        st_tpi = run_tpi_tiled(dem_path, tpi_multi, window_radius=radius, tile_px=32)
        run_tpi_tiled(dem_path, tpi_single, window_radius=radius, tile_px=256)
        assert st_tpi.halo_px == radius

        with rasterio.open(tpi_multi) as sm, rasterio.open(tpi_single) as ss:
            gpu_tpi = sm.read(1)
            gpu_tpi_s = ss.read(1)
        np.testing.assert_array_equal(gpu_tpi != MORPHOLOGY_FLOAT32_NODATA, ref_tpi_valid)
        assert float(np.max(np.abs(gpu_tpi[ref_tpi_valid] - gpu_tpi_s[ref_tpi_valid]))) < 1e-4
        assert float(np.max(np.abs(gpu_tpi[ref_tpi_valid] - ref_tpi[ref_tpi_valid]))) < 1e-4

    # 3) Roughness reference (max - min over 3x3 valid neighborhood)
    ref_rough = np.full((h, w), MORPHOLOGY_FLOAT32_NODATA, dtype=np.float32)
    ref_rough_valid = np.zeros((h, w), dtype=bool)
    for r in range(h):
        r0, r1 = max(0, r - 1), min(h, r + 2)
        for c in range(w):
            if not valid[r, c]:
                continue
            c0, c1 = max(0, c - 1), min(w, c + 2)
            vp = valid[r0:r1, c0:c1]
            zp = z64[r0:r1, c0:c1][vp]
            ref_rough[r, c] = float(np.max(zp) - np.min(zp))
            ref_rough_valid[r, c] = True

    rough_out = tmp_path / "rough.tif"
    run_roughness_tiled(dem_path, rough_out, tile_px=32, halo_px=2)
    with rasterio.open(rough_out) as sr:
        gpu_rough = sr.read(1)
    np.testing.assert_array_equal(gpu_rough != MORPHOLOGY_FLOAT32_NODATA, ref_rough_valid)
    assert float(np.max(np.abs(gpu_rough[ref_rough_valid] - ref_rough[ref_rough_valid]))) < 1e-4


def test_spectral_index_all_eight_indices_and_zero_denom_nodata_guards(tmp_path: Path) -> None:
    from packs.gpu_raster_ops.kernels_raster_math import (
        RASTER_MATH_FLOAT32_NODATA,
        run_spectral_index_tiled,
    )

    rng = np.random.default_rng(42)
    h, w = 64, 80
    blue = rng.uniform(0.05, 0.25, size=(h, w)).astype(np.float32)
    green = rng.uniform(0.08, 0.35, size=(h, w)).astype(np.float32)
    red = rng.uniform(0.05, 0.40, size=(h, w)).astype(np.float32)
    nir = rng.uniform(0.15, 0.80, size=(h, w)).astype(np.float32)
    swir1 = rng.uniform(0.05, 0.45, size=(h, w)).astype(np.float32)
    swir2 = rng.uniform(0.03, 0.40, size=(h, w)).astype(np.float32)
    post_nir = rng.uniform(0.05, 0.40, size=(h, w)).astype(np.float32)
    post_swir2 = rng.uniform(0.10, 0.55, size=(h, w)).astype(np.float32)

    # Inject zero-denominator pixel and NoData pixel
    nir[5, 5] = 0.0
    red[5, 5] = 0.0
    green[5, 5] = 0.0
    swir1[5, 5] = 0.0
    swir2[5, 5] = 0.0
    post_nir[5, 5] = 0.0
    post_swir2[5, 5] = 0.0
    nir[10:14, 10:14] = -9999.0

    # Multi-band COG (8 bands)
    mb_path = tmp_path / "s2_stack.tif"
    _write_multiband_tif(mb_path, [blue, green, red, nir, swir1, swir2, post_nir, post_swir2])
    bmap = {
        "blue": 1,
        "green": 2,
        "red": 3,
        "nir": 4,
        "swir1": 5,
        "swir": 5,
        "swir2": 6,
        "pre_nir": 4,
        "pre_swir2": 6,
        "post_nir": 7,
        "post_swir2": 8,
    }

    valid_base = nir != -9999.0
    b64, g64, r64, n64 = blue.astype(np.float64), green.astype(np.float64), red.astype(np.float64), nir.astype(np.float64)
    s1_64, s2_64 = swir1.astype(np.float64), swir2.astype(np.float64)
    pn64, ps2_64 = post_nir.astype(np.float64), post_swir2.astype(np.float64)

    expected_map = {
        "ndvi": ((n64 - r64), (n64 + r64), 1.0),
        "ndwi": ((g64 - n64), (g64 + n64), 1.0),
        "ndbi": ((s1_64 - n64), (s1_64 + n64), 1.0),
        "savi": ((n64 - r64), (n64 + r64 + 0.5), 1.5),
        "evi": ((n64 - r64), (n64 + 6.0 * r64 - 7.5 * b64 + 1.0), 2.5),
        "nbr": ((n64 - s2_64), (n64 + s2_64), 1.0),
        "ndmi": ((n64 - s1_64), (n64 + s1_64), 1.0),
    }

    for idx_name, (num, den, mult) in expected_map.items():
        out_tif = tmp_path / f"{idx_name}.tif"
        run_spectral_index_tiled(out_tif, index=idx_name, source=mb_path, band_map=bmap, tile_px=32)
        with rasterio.open(out_tif) as src:
            gpu_arr = src.read(1)
        ok = valid_base & (np.abs(den) > 1e-12)
        ref = np.where(ok, mult * num / np.where(ok, den, 1.0), RASTER_MATH_FLOAT32_NODATA).astype(np.float32)
        np.testing.assert_array_equal(gpu_arr != RASTER_MATH_FLOAT32_NODATA, ok)
        assert float(np.max(np.abs(gpu_arr[ok] - ref[ok]))) < 1e-4
        # Zero-denominator pixel for ratio indices with 0+0 must be NoData
        if idx_name in {"ndvi", "ndwi", "ndbi", "nbr", "ndmi"}:
            assert gpu_arr[5, 5] == RASTER_MATH_FLOAT32_NODATA

    # dNBR from 4 bands (pre_nir, pre_swir2, post_nir, post_swir2)
    dnbr_out = tmp_path / "dnbr.tif"
    run_spectral_index_tiled(dnbr_out, index="dnbr", source=mb_path, band_map=bmap, tile_px=32)
    with rasterio.open(dnbr_out) as src:
        gpu_dnbr = src.read(1)
    ok_dnbr = valid_base & (np.abs(n64 + s2_64) > 1e-12) & (np.abs(pn64 + ps2_64) > 1e-12)
    ref_dnbr = (
        (n64 - s2_64) / np.where(ok_dnbr, n64 + s2_64, 1.0)
        - (pn64 - ps2_64) / np.where(ok_dnbr, pn64 + ps2_64, 1.0)
    ).astype(np.float32)
    np.testing.assert_array_equal(gpu_dnbr != RASTER_MATH_FLOAT32_NODATA, ok_dnbr)
    assert float(np.max(np.abs(gpu_dnbr[ok_dnbr] - ref_dnbr[ok_dnbr]))) < 1e-4

    # Separate per-role GeoTIFF sources (honua-server GdalRasterSpectralIndex pattern)
    nir_tif = tmp_path / "nir.tif"
    red_tif = tmp_path / "red.tif"
    _write_dem_tif(nir_tif, nir)
    _write_dem_tif(red_tif, red)
    sep_out = tmp_path / "ndvi_sep.tif"
    run_spectral_index_tiled(sep_out, index="ndvi", role_sources={"nir": nir_tif, "red": red_tif}, tile_px=32)
    with rasterio.open(sep_out) as s_sep, rasterio.open(tmp_path / "ndvi.tif") as s_mb:
        np.testing.assert_allclose(s_sep.read(1), s_mb.read(1), atol=1e-6)


def test_reclassify_bucketize_mixed_lut_and_nodata_preservation(tmp_path: Path) -> None:
    from packs.gpu_raster_ops.kernels_raster_math import run_reclassify_tiled

    arr = np.linspace(-5.0, 105.0, 64 * 64, dtype=np.float32).reshape((64, 64))
    arr[0:6, 0:6] = -9999.0
    arr[10, 10] = 25.0
    src_path = tmp_path / "reclass_in.tif"
    _write_dem_tif(src_path, arr, nodata=-9999.0)
    valid = arr != -9999.0

    # 1) Monotonic non-overlapping half-open ranges -> torch.bucketize fastpath
    out_fast = tmp_path / "reclass_fast.tif"
    st_fast = run_reclassify_tiled(
        src_path,
        out_fast,
        remap="0..20:1; 20..50:2; 60..100:3",
        default_value=0.0,
        output_dtype="uint8",
        nodata=255,
        tile_px=32,
    )
    assert (st_fast.details or {}).get("bucketizeFastpath") is True
    with rasterio.open(out_fast) as sf:
        gpu_fast = sf.read(1)
        assert sf.nodata == 255
        assert sf.dtypes == ("uint8",)

    ref_fast = np.zeros_like(arr, dtype=np.uint8)
    ref_fast[valid & (arr >= 0.0) & (arr < 20.0)] = 1
    ref_fast[valid & (arr >= 20.0) & (arr < 50.0)] = 2
    ref_fast[valid & (arr >= 60.0) & (arr < 100.0)] = 3
    ref_fast[~valid] = 255
    np.testing.assert_array_equal(gpu_fast, ref_fast)

    # 2) Mixed exact + range precedence (first rule wins)
    out_mix = tmp_path / "reclass_mix.tif"
    run_reclassify_tiled(
        src_path,
        out_mix,
        remap="25:99; 0..50:1; 50..110:2",
        output_dtype="float32",
        tile_px=32,
    )
    with rasterio.open(out_mix) as sm:
        gpu_mix = sm.read(1)
    assert gpu_mix[10, 10] == pytest.approx(99.0, abs=1e-5)
    assert np.all(gpu_mix[0:6, 0:6] == -9999.0)


def test_map_algebra_parity_and_strict_unsafe_ast_rejection(tmp_path: Path) -> None:
    from packs.gpu_raster_ops.kernels_raster_math import (
        RASTER_MATH_FLOAT32_NODATA,
        UnsafeMapAlgebraExpressionError,
        compile_map_algebra_expression,
        run_map_algebra_tiled,
    )

    rng = np.random.default_rng(7)
    b1 = rng.uniform(1.0, 10.0, size=(64, 64)).astype(np.float32)
    b2 = rng.uniform(0.5, 5.0, size=(64, 64)).astype(np.float32)
    b3 = rng.uniform(-2.0, 2.0, size=(64, 64)).astype(np.float32)
    b1[0:4, 0:4] = -9999.0
    b2[20, 20] = 0.0  # triggers division by zero -> NoData

    mb_path = tmp_path / "algebra_in.tif"
    _write_multiband_tif(mb_path, [b1, b2, b3])

    expr = "where(b1 > 4.0, clip(sqrt(b1) + log(b2 + 1.0) + sin(b3) - cos(b3) + min(b1, b2) + max(b2, 1.0) + abs(b3) ** 2, 0.0, 50.0), exp(b3) / b2)"
    out_alg = tmp_path / "algebra_out.tif"
    run_map_algebra_tiled(out_alg, expression=expr, source=mb_path, tile_px=32)

    valid_in = b1 != -9999.0
    b1_64, b2_64, b3_64 = b1.astype(np.float64), b2.astype(np.float64), b3.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        branch_t = np.clip(
            np.sqrt(np.where(valid_in, b1_64, 1.0))
            + np.log(b2_64 + 1.0)
            + np.sin(b3_64)
            - np.cos(b3_64)
            + np.minimum(b1_64, b2_64)
            + np.maximum(b2_64, 1.0)
            + np.abs(b3_64) ** 2,
            0.0,
            50.0,
        )
        branch_f = np.exp(b3_64) / b2_64
        ref = np.where(b1_64 > 4.0, branch_t, branch_f)
    ref_ok = valid_in & np.isfinite(ref)

    with rasterio.open(out_alg) as src:
        gpu_alg = src.read(1)
    np.testing.assert_array_equal(gpu_alg != RASTER_MATH_FLOAT32_NODATA, ref_ok)
    assert float(np.max(np.abs(gpu_alg[ref_ok] - ref[ref_ok]))) < 1e-4

    # Multi-file sources with A/B notation (honua-server parity)
    f1, f2 = tmp_path / "a.tif", tmp_path / "b.tif"
    _write_dem_tif(f1, b1)
    _write_dem_tif(f2, b2)
    out_ab = tmp_path / "algebra_ab.tif"
    run_map_algebra_tiled(out_ab, expression="(A - B) / (A + B)", sources=[f1, f2], tile_px=32)
    with rasterio.open(out_ab) as sab:
        gpu_ab = sab.read(1)
    ref_ab = ((b1_64 - b2_64) / (b1_64 + b2_64)).astype(np.float32)
    assert float(np.max(np.abs(gpu_ab[valid_in] - ref_ab[valid_in]))) < 1e-4

    # Strict AST rejection of ALL unsafe / disallowed expressions (ZERO eval/exec!)
    unsafe_cases = [
        "__import__('os').system('id')",
        "eval('b1 + 1')",
        "exec('x = 1')",
        "open('/etc/passwd').read()",
        "b1.__class__.__mro__",
        "b1[0]",
        "(lambda x: x + 1)(b1)",
        "[b1 for _ in range(1)]",
        "'hello'",
        "b1 + b99",
        "1 + 2",
        "abs(x=b1)",
        "b1 // 2",
        "pow(b1, 2)",
        "b1 and b2",
        "b1 if b1 > 0 else b2",
    ]
    for bad_expr in unsafe_cases:
        with pytest.raises(UnsafeMapAlgebraExpressionError):
            compile_map_algebra_expression(bad_expr, num_bands=3)


def test_rs08_codec_backend_hook_and_nearest_categorical_resampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from packs.gpu_raster_ops import io_tiling

    # Default CPU environment -> gdal-mt-cpu
    info_cpu = io_tiling.detect_cog_codec_backend()
    assert info_cpu.codec_backend == "gdal-mt-cpu"
    assert info_cpu.gdal_num_threads == "ALL_CPUS"

    # Simulated CUDA + nvTIFF runtime -> nvtiff-gpu
    import torch

    monkeypatch.setattr(io_tiling, "_module_spec_exists", lambda name: name in {"nvtiff", "nvcomp"})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    info_gpu = io_tiling.detect_cog_codec_backend()
    assert info_gpu.codec_backend == "nvtiff-gpu"
    assert info_gpu.nvtiff_available is True
    assert info_gpu.nvcomp_available is True

    # Reset and verify codec_backend tag + NEAREST resampling in TiledCogWriter
    monkeypatch.undo()
    arr = np.full((64, 64), 3, dtype=np.uint8)
    out_cat = tmp_path / "cat_cog.tif"
    transform = Affine(10.0, 0.0, 760000.0, 0.0, -10.0, 2310000.0)
    with io_tiling.TiledCogWriter(
        out_cat,
        height=64,
        width=64,
        dtype="uint8",
        crs="EPSG:32604",
        transform=transform,
        nodata=255,
        as_cog=True,
        resampling="NEAREST",
    ) as writer:
        assert writer._stage_compression == "NONE"
        assert writer.codec_backend == "gdal-mt-cpu"
        writer.write_window(arr, rasterio.windows.Window(0, 0, 64, 64))
    with rasterio.open(out_cat) as src:
        assert src.tags().get("codec_backend") == "gdal-mt-cpu"
        np.testing.assert_array_equal(src.read(1), arr)


def test_pack_execute_all_eleven_operations_end_to_end(tmp_path: Path) -> None:
    dem, _ = _make_synthetic_volcanic_dem(64, 64, nodata_holes=True)
    dem_path = tmp_path / "dem11.tif"
    transform = _write_dem_tif(dem_path, dem, dx=10.0, dy=10.0)
    obs_x, obs_y = transform @ (32.5, 32.5)

    rng = np.random.default_rng(11)
    mb_path = tmp_path / "mb11.tif"
    _write_multiband_tif(
        mb_path,
        [
            rng.uniform(0.1, 0.4, size=(64, 64)).astype(np.float32),
            rng.uniform(0.2, 0.8, size=(64, 64)).astype(np.float32),
        ],
    )

    x0, y0 = transform @ (8, 8)
    x1, y1 = transform @ (56, 56)
    zones_path = tmp_path / "zones11.geojson"
    gpd.GeoDataFrame(
        {"zone_id": ["Z1"]},
        geometry=[box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))],
        crs="EPSG:32604",
    ).to_file(zones_path, driver="GeoJSON")

    cases: list[tuple[str, dict[str, Any], str]] = [
        ("surface.hillshade", {"source": str(dem_path), "tile_px": 32}, "hillshade.tif"),
        ("surface.viewshed", {"source": str(dem_path), "obs_x": obs_x, "obs_y": obs_y, "tile_px": 32}, "viewshed.tif"),
        ("raster.zonal-statistics", {"source": str(dem_path), "zones": str(zones_path), "tile_px": 32}, "zonal_stats.parquet"),
        ("surface.slope", {"source": str(dem_path), "units": "degrees", "tile_px": 32}, "slope.tif"),
        ("surface.aspect", {"source": str(dem_path), "tile_px": 32}, "aspect.tif"),
        ("surface.rugosity-tri", {"source": str(dem_path), "tile_px": 32}, "rugosity_tri.tif"),
        ("surface.rugosity-tpi", {"source": str(dem_path), "window_radius": 2, "tile_px": 32}, "rugosity_tpi.tif"),
        ("surface.roughness", {"source": str(dem_path), "tile_px": 32}, "roughness.tif"),
        ("raster.spectral-index", {"source": str(mb_path), "index": "ndvi", "band_map": {"red": 1, "nir": 2}, "tile_px": 32}, "spectral_index.tif"),
        ("raster.reclassify", {"source": str(dem_path), "remap": "2000..2500:1; 2500..3200:2", "default_value": 0, "output_dtype": "uint8", "tile_px": 32}, "reclassify.tif"),
        ("raster.map-algebra", {"source": str(mb_path), "expression": "clip((b2 - b1) / (b2 + b1), -1.0, 1.0)", "tile_px": 32}, "map_algebra.tif"),
    ]
    assert {c[0] for c in cases} == SUPPORTED_OPERATIONS

    for op_id, op_params, expected_artifact in cases:
        wd = tmp_path / f"exec_{op_id.replace('.', '_').replace('-', '_')}"
        ctx = create_local_context(params={"operation": op_id, **op_params}, workdir=wd)
        res = execute(ctx)
        assert res.ok, f"{op_id} failed: {res.message}"
        names = {a.name for a in ctx.output.artifacts}
        assert expected_artifact in names
        assert {"trace.json", "provenance.json"}.issubset(names)
        prov = json.loads((wd / "provenance.json").read_text(encoding="utf-8"))
        assert prov["processId"] == op_id
        assert prov["summary"]["gpuTelemetry"]["codecBackend"] in {"gdal-mt-cpu", "nvtiff-gpu"}



