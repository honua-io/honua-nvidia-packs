"""Offline unit tests for ``packs.fuel_moisture_fusion`` (H2 — WIRC DFMC + 10 m S2/S1 + 3DEP)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_bounds

from packs.common.contract import create_local_context
from packs.common.netguard import OutboundUrlRejectedError, validate_outbound_https_url
from packs.fuel_moisture_fusion.fusion_downscale import (
    FUEL_ALLOWED_HOSTS,
    compute_optical_fuel_indices,
    compute_rothermel_shading_aspect_offset,
    compute_terrain_modifiers,
    evaluate_h2_canopy_stratified,
    mean_preserving_residual_downscale,
    open_clearing_anchored_downscale,
)
from packs.fuel_moisture_fusion.tool import PROCESS_ID, execute
from packs.fuel_moisture_fusion.wirc_dfmc_ingest import WIRC_ATTRIBUTION
from packs.wrf_sfire_bridge.netcdf_io import write_netcdf3

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_test_geotiff(
    path: Path,
    arr: np.ndarray,
    *,
    bbox_utm: tuple[float, float, float, float],
    crs: str = "EPSG:32610",
    dtype: str = "float32",
) -> Path:
    ny, nx = arr.shape
    transform = from_bounds(*bbox_utm, nx, ny)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=ny,
        width=nx,
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(arr.astype(dtype), 1)
    return path


def _build_offline_wirc_nc(
    path: Path,
    *,
    bbox_wgs84: tuple[float, float, float, float],
    ny: int = 8,
    nx: int = 8,
    n_hours: int = 168,
) -> Path:
    """Create a tiny self-contained NetCDF-3 WIRC-schema DFMC fixture (g/g, 1/10/100/1000-hr)."""
    west, south, east, north = bbox_wgs84
    lats = np.linspace(south, north, ny, dtype=np.float32)
    lons = np.linspace(west, east, nx, dtype=np.float32)
    xlong, xlat = np.meshgrid(lons, lats)

    # Spatial inland dryness gradient (west coastal = 11%, east inland ridge = 5%)
    gx = np.linspace(0.0, 1.0, nx, dtype=np.float32)[np.newaxis, :]
    gy = np.linspace(0.0, 1.0, ny, dtype=np.float32)[:, np.newaxis]
    base_10h = (0.105 - 0.050 * gx + 0.010 * gy).astype(np.float32)

    # Mark far-SW corner as ocean (-9999 fill value)
    ocean = (gx < 0.15) & (gy < 0.25)

    # Hours starting 2020-08-14T00:00Z (180432 + 13*24 = 180744 hours since 2000-01-01)
    time_vals = (180432 + 13 * 24 + np.arange(n_hours, dtype=np.int32)).astype(np.int32)
    f10 = np.empty((n_hours, ny, nx), dtype=np.float32)
    f1 = np.empty_like(f10)
    f100 = np.empty_like(f10)
    f1000 = np.empty_like(f10)

    for t in range(n_hours):
        diurnal = 0.012 * math.cos(2.0 * math.pi * (t % 24) / 24.0)
        # Gradual drying into Aug 18-20 peak spread
        heatwave = -0.018 * min(1.0, max(0.0, (t - 48) / 72.0))
        v10 = np.clip(base_10h + diurnal + heatwave, 0.02, 0.28)
        f10[t] = np.where(ocean, -9999.0, v10)
        f1[t] = np.where(ocean, -9999.0, np.clip(v10 * 0.72, 0.015, 0.25))
        f100[t] = np.where(ocean, -9999.0, np.clip(v10 * 1.45, 0.04, 0.30))
        f1000[t] = np.where(ocean, -9999.0, np.clip(v10 * 1.85, 0.06, 0.35))

    return write_netcdf3(
        path,
        dimensions={"Time": n_hours, "y": ny, "x": nx},
        variables={
            "Time": (("Time",), time_vals, {"units": "hours since 2000-01-01 00:00:00"}),
            "XLAT": (("y", "x"), xlat, {"units": "degrees_north"}),
            "XLONG": (("y", "x"), xlong, {"units": "degrees_east"}),
            "1h_FM": (("Time", "y", "x"), f1, {"units": "g/g", "_FillValue": -9999.0}),
            "10h_FM": (("Time", "y", "x"), f10, {"units": "g/g", "_FillValue": -9999.0}),
            "100h_FM": (("Time", "y", "x"), f100, {"units": "g/g", "_FillValue": -9999.0}),
            "1000h_FM": (("Time", "y", "x"), f1000, {"units": "g/g", "_FillValue": -9999.0}),
        },
        global_attributes={"title": "Offline WIRC FMRP DFMC unit test fixture"},
        unlimited_dim="Time",
    )


def test_pack_manifest_cpu_and_netguard() -> None:
    manifest = json.loads((REPO_ROOT / "packs" / "fuel_moisture_fusion" / "pack.json").read_text(encoding="utf-8"))
    assert manifest["processId"] == PROCESS_ID
    assert manifest["runtimeProfile"] == "cpu"
    assert manifest["resources"]["gpuCount"] == 0
    assert manifest["admissionLimits"]["fixedGpuCount"] == 0

    # Strict netguard checks: reject IMDS, non-HTTPS, unallowlisted hosts, /vsicurl/
    with pytest.raises(OutboundUrlRejectedError):
        validate_outbound_https_url("http://earth-search.aws.element84.com/v1/search", allowed_hosts=FUEL_ALLOWED_HOSTS, resolve_dns=False)
    with pytest.raises(OutboundUrlRejectedError):
        validate_outbound_https_url("https://169.254.169.254/latest/meta-data/", allowed_hosts=FUEL_ALLOWED_HOSTS, resolve_dns=False)
    with pytest.raises(OutboundUrlRejectedError):
        validate_outbound_https_url("https://evil.example.com/file.tif", allowed_hosts=FUEL_ALLOWED_HOSTS, resolve_dns=False)
    with pytest.raises(OutboundUrlRejectedError):
        validate_outbound_https_url("/vsicurl/https://earth-search.aws.element84.com/a.tif", allowed_hosts=FUEL_ALLOWED_HOSTS, resolve_dns=False)


def test_optical_indices_and_terrain_modifiers_physics() -> None:
    # Lush redwood pixel (high NIR, low Red, low SWIR) vs. cured dry grass pixel (moderate Red, high SWIR)
    red = np.array([[0.03, 0.22]], dtype=np.float32)
    nir = np.array([[0.42, 0.28]], dtype=np.float32)
    swir16 = np.array([[0.12, 0.34]], dtype=np.float32)
    swir22 = np.array([[0.05, 0.26]], dtype=np.float32)

    idx = compute_optical_fuel_indices(red, nir, swir16, swir22)
    assert idx["ndvi"][0, 0] > 0.80
    assert idx["ndvi"][0, 1] < 0.20
    assert idx["ndmi"][0, 0] > idx["ndmi"][0, 1]
    assert idx["gvmi"][0, 0] > idx["gvmi"][0, 1]
    assert idx["curing_index"][0, 1] > idx["curing_index"][0, 0] + 40.0

    # Synthetic DEM: south-sloping plane (elevation drops moving south -> increasing row index)
    rows = np.arange(32, dtype=np.float32)[:, np.newaxis]
    cols = np.arange(32, dtype=np.float32)[np.newaxis, :]
    dem_south = 500.0 - 5.0 * rows + 0.0 * cols  # 5 m drop per 10 m -> slope = atan(0.5) = 26.565 deg
    terr_s = compute_terrain_modifiers(dem_south, pixel_size_m=10.0, tpi_radius_m=30.0)
    expected_slope = math.degrees(math.atan(0.5))
    assert abs(float(terr_s["slope_deg"][16, 16]) - expected_slope) < 0.2
    assert float(terr_s["solar_south_index"][16, 16]) > 0.35

    # North-facing plane (elevation rises moving south) -> negative solar_south_index
    dem_north = 100.0 + 5.0 * rows + 0.0 * cols
    terr_n = compute_terrain_modifiers(dem_north, pixel_size_m=10.0, tpi_radius_m=30.0)
    assert float(terr_n["solar_south_index"][16, 16]) < -0.35

    # Ridge peak vs. canyon trough TPI sign check
    dem_ridge = 200.0 + 60.0 * np.exp(-((rows - 16) ** 2 + (cols - 16) ** 2) / 12.0)
    terr_r = compute_terrain_modifiers(dem_ridge, pixel_size_m=10.0, tpi_radius_m=50.0)
    assert float(terr_r["tpi_m"][16, 16]) > 15.0


def test_mean_preserving_downscale_strict_cell_conservation_including_clamps() -> None:
    rng = np.random.default_rng(42)
    ny_2km, nx_2km = 4, 4
    factor = 20
    h, w = ny_2km * factor, nx_2km * factor

    # Include boundary-near cells (1.4%, 39.1%), typical CZU cells (5..11%), and an ocean NaN cell!
    wirc_2km = np.array(
        [
            [np.nan, 1.4, 6.2, 8.5],
            [5.1, 7.3, 9.8, 12.4],
            [3.2, 6.9, 10.5, 39.1],
            [4.5, 7.8, 11.2, 6.0],
        ],
        dtype=np.float32,
    )

    # Realistic terrain variation inside every 2 km cell
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    solar = (0.5 * np.sin(8 * yy) * np.cos(6 * xx)).astype(np.float32)
    tpi = (25.0 * np.cos(7 * yy) * np.sin(7 * xx)).astype(np.float32)
    elev = (350.0 + 180.0 * np.sin(3 * yy) + 90.0 * xx).astype(np.float32)
    # Mark partial ocean pixels inside cell (1, 0) to verify partial-land cells also preserve exact mean!
    elev[factor : factor + 8, :8] = np.nan

    curing = np.clip(55.0 + 20.0 * solar + rng.normal(0, 5, (h, w)), 10, 95).astype(np.float32)
    ndvi = np.clip(0.58 - 0.15 * solar, 0.1, 0.9).astype(np.float32)
    s1 = (-6.5 + 1.5 * ndvi).astype(np.float32)

    fused, resid, diag = mean_preserving_residual_downscale(
        wirc_2km,
        solar_south_index_10m=solar,
        tpi_m_10m=tpi,
        elevation_m_10m=elev,
        optical_curing_10m=curing,
        ndvi_10m=ndvi,
        s1_vh_vv_db_10m=s1,
    )

    assert diag["strictMeanPreservationPass"] is True
    assert diag["s1SarIncluded"] is True
    assert diag["cellsVerified"] == 15
    assert diag["maxAbsCellMeanErrorPct"] < 1e-4

    # Independently assert exact cell-by-cell mean conservation < 1e-4 and physical bounds [1%, 40%]
    for r2 in range(ny_2km):
        for c2 in range(nx_2km):
            block = fused[r2 * factor : (r2 + 1) * factor, c2 * factor : (c2 + 1) * factor]
            if not np.isfinite(wirc_2km[r2, c2]):
                assert not np.any(np.isfinite(block))
                continue
            fin = block[np.isfinite(block)]
            assert fin.size > 0
            assert float(fin.min()) >= 1.0 - 1e-5
            assert float(fin.max()) <= 40.0 + 1e-5
            assert abs(float(np.mean(fin, dtype=np.float64)) - float(wirc_2km[r2, c2])) < 1e-4

    # South-facing ridges must be strictly drier than shaded north-facing canyons
    mc = diag["microclimateContrast"]
    assert mc["canyonMinusRidgeDeltaPct"] > 0.5


def test_h2_canopy_stratified_evaluation_determinism() -> None:
    rng = np.random.default_rng(7)
    ny_2km, nx_2km = 6, 6
    factor = 10
    h, w = ny_2km * factor, nx_2km * factor

    # Top 3 rows: Closed Redwood Canopy (NDVI >= 0.72), optical curing decoupled from WIRC DFMC
    # Bottom 3 rows: Open Chaparral/Grass (NDVI ~ 0.38), optical curing strongly negatively tracks WIRC DFMC
    wirc_10h = rng.uniform(5.0, 12.0, size=(ny_2km, nx_2km)).astype(np.float32)
    wirc_100h = (wirc_10h * 1.4).astype(np.float32)
    curing_10m = np.zeros((h, w), dtype=np.float32)
    ndvi_10m = np.zeros((h, w), dtype=np.float32)
    ndmi_10m = np.zeros((h, w), dtype=np.float32)
    gvmi_10m = np.zeros((h, w), dtype=np.float32)

    for r2 in range(ny_2km):
        for c2 in range(nx_2km):
            r0, r1 = r2 * factor, (r2 + 1) * factor
            c0, c1 = c2 * factor, (c2 + 1) * factor
            if r2 < 3:
                ndvi_10m[r0:r1, c0:c1] = 0.76
                curing_10m[r0:r1, c0:c1] = float(rng.uniform(22.0, 28.0))
                ndmi_10m[r0:r1, c0:c1] = 0.34
                gvmi_10m[r0:r1, c0:c1] = 0.42
            else:
                ndvi_10m[r0:r1, c0:c1] = 0.38
                curing_10m[r0:r1, c0:c1] = float(95.0 - 5.5 * wirc_10h[r2, c2] + rng.normal(0, 1.5))
                ndmi_10m[r0:r1, c0:c1] = float(-0.25 + 0.04 * wirc_10h[r2, c2])
                gvmi_10m[r0:r1, c0:c1] = float(-0.15 + 0.04 * wirc_10h[r2, c2])

    ev1 = evaluate_h2_canopy_stratified(
        wirc_10hr_peak=wirc_10h,
        wirc_100hr_peak=wirc_100h,
        wirc_10hr_pre=wirc_10h + 1.0,
        wirc_100hr_pre=wirc_100h + 1.0,
        optical_curing_10m=curing_10m,
        ndvi_10m=ndvi_10m,
        ndmi_10m=ndmi_10m,
        gvmi_10m=gvmi_10m,
        seed=42,
    )
    ev2 = evaluate_h2_canopy_stratified(
        wirc_10hr_peak=wirc_10h,
        wirc_100hr_peak=wirc_100h,
        wirc_10hr_pre=wirc_10h + 1.0,
        wirc_100hr_pre=wirc_100h + 1.0,
        optical_curing_10m=curing_10m,
        ndvi_10m=ndvi_10m,
        ndmi_10m=ndmi_10m,
        gvmi_10m=gvmi_10m,
        seed=42,
    )
    assert ev1 == ev2  # Strictly deterministic with seed=42
    assert ev1["bootstrapSpec"]["method"] == "spatial_block"
    assert ev1["bootstrapSpec"]["blockSizeKm"] == 4.0
    assert ev1["cellCounts"]["closedCanopyCells"] == 18
    assert ev1["cellCounts"]["openChaparralGrassCells"] == 18
    open_rep = ev1["curingVsWircDfmc"]["wirc_10hr_peak_spread_dfmc"]["open_chaparral_grass_wui"]
    closed_rep = ev1["curingVsWircDfmc"]["wirc_10hr_peak_spread_dfmc"]["closed_coastal_redwood_canopy"]
    assert open_rep["bootstrapMethod"] == "spatial_block"
    assert open_rep["spatialBlockCount"] >= 2
    assert open_rep["pearsonR"] < -0.90
    assert abs(closed_rep["pearsonR"]) < 0.55


def test_open_clearing_anchored_rothermel_physics_no_double_counting() -> None:
    """Verify open-clearing RAWS sites have ~0% offset while shaded redwoods retain +1%..+3%."""
    # 3 pixels: [0]=flat open RAWS clearing, [1]=steep NNE closed redwood canyon, [2]=steep SSW open slope
    solar = np.array([[0.0, -0.45, 0.50]], dtype=np.float32)
    tpi = np.array([[0.0, -25.0, 20.0]], dtype=np.float32)
    ndvi = np.array([[0.22, 0.85, 0.25]], dtype=np.float32)
    hag = np.array([[1.0, 35.0, 0.5]], dtype=np.float32)
    elev = np.array([[799.0, 220.0, 650.0]], dtype=np.float32)

    dm_phys, f_shade, meta = compute_rothermel_shading_aspect_offset(
        solar_south_index_10m=solar,
        tpi_m_10m=tpi,
        ndvi_10m=ndvi,
        lidar_hag_m_10m=hag,
    )
    assert meta["lidarHagIncluded"] is True
    assert "empiricalValidationGapDisclosure" in meta
    # Flat open clearing (RAWS reference): strictly 0% shade and 0.0% DFMC offset!
    assert float(f_shade[0, 0]) == 0.0
    assert abs(float(dm_phys[0, 0])) < 1e-6
    # Closed-canopy north-facing redwood canyon: physically bounded +1.0%..+3.0% retention
    assert 1.5 <= float(dm_phys[0, 1]) <= 3.0
    # Steep open SSW slope: modest drying within [-1.0%, -0.2%]
    assert -1.0 <= float(dm_phys[0, 2]) <= -0.2

    wirc_2km = np.array([[4.5]], dtype=np.float32)
    anchored, off, diag = open_clearing_anchored_downscale(
        wirc_2km,
        solar_south_index_10m=solar,
        tpi_m_10m=tpi,
        elevation_m_10m=elev,
        ndvi_10m=ndvi,
        lidar_hag_m_10m=hag,
    )
    assert float(anchored[0, 0]) == pytest.approx(4.5, abs=1e-4)
    assert float(anchored[0, 1]) > float(anchored[0, 0]) + 1.5
    assert float(off[0, 1]) <= 3.0
    assert diag["physics"]["lidarHagIncluded"] is True


def test_fuel_moisture_fusion_execute_offline_end_to_end(tmp_path: Path) -> None:
    bbox_wgs84 = (-122.24, 37.10, -122.12, 37.20)
    wirc_nc = _build_offline_wirc_nc(tmp_path / "wirc_test.nc", bbox_wgs84=bbox_wgs84)

    # Build matching UTM 10N DEM + Sentinel-2 + Sentinel-1 local GeoTIFFs covering the bbox
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32610", always_xy=True)
    xs, ys = tr.transform(
        [bbox_wgs84[0], bbox_wgs84[2], bbox_wgs84[0], bbox_wgs84[2]],
        [bbox_wgs84[1], bbox_wgs84[1], bbox_wgs84[3], bbox_wgs84[3]],
    )
    bbox_utm = (min(xs) - 2000.0, min(ys) - 2000.0, max(xs) + 2000.0, max(ys) + 2000.0)
    ny, nx = 160, 160
    yy, xx = np.meshgrid(np.linspace(0, 1, ny), np.linspace(0, 1, nx), indexing="ij")
    dem = (250.0 + 350.0 * np.sin(math.pi * yy) * np.cos(0.5 * math.pi * xx) + 120.0 * xx).astype(np.float32)
    dem_path = _write_test_geotiff(tmp_path / "dem.tif", dem, bbox_utm=bbox_utm)

    s2_dir = tmp_path / "s2"
    s2_dir.mkdir()
    # West half dense redwood (high NDVI), East half open chaparral (lower NDVI, higher curing)
    is_closed = xx < 0.5
    red = np.where(is_closed, 0.04, 0.16 + 0.05 * yy).astype(np.float32)
    nir = np.where(is_closed, 0.40, 0.28 - 0.04 * yy).astype(np.float32)
    swir16 = np.where(is_closed, 0.14, 0.30 + 0.04 * xx).astype(np.float32)
    swir22 = np.where(is_closed, 0.07, 0.22 + 0.04 * xx).astype(np.float32)
    scl = np.full((ny, nx), 4, dtype=np.uint8)

    _write_test_geotiff(s2_dir / "B04.tif", red, bbox_utm=bbox_utm)
    _write_test_geotiff(s2_dir / "B08.tif", nir, bbox_utm=bbox_utm)
    _write_test_geotiff(s2_dir / "B11.tif", swir16, bbox_utm=bbox_utm)
    _write_test_geotiff(s2_dir / "B12.tif", swir22, bbox_utm=bbox_utm)
    _write_test_geotiff(s2_dir / "SCL.tif", scl, bbox_utm=bbox_utm, dtype="uint8")

    s1_dir = tmp_path / "s1"
    s1_dir.mkdir()
    _write_test_geotiff(s1_dir / "vv.tif", np.full((ny, nx), 0.12, dtype=np.float32), bbox_utm=bbox_utm)
    _write_test_geotiff(s1_dir / "vh.tif", np.where(is_closed, 0.04, 0.015).astype(np.float32), bbox_utm=bbox_utm)

    workdir = tmp_path / "out"
    ctx = create_local_context(
        params={
            "wirc_dfmc_path": str(wirc_nc),
            "dem_path": str(dem_path),
            "s2_bands_dir": str(s2_dir),
            "s1_bands_dir": str(s1_dir),
            "bbox": list(bbox_wgs84),
            "target_resolution_m": 100.0,
            "use_live_stac": False,
            "seed": 42,
        },
        workdir=workdir,
    )
    result = execute(ctx)
    assert result.ok, result.message

    staged = {a.name for a in ctx.output.artifacts}
    assert staged == {
        "wirc_dfmc_2km.tif",
        "s2_optical_curing_10m.tif",
        "fused_fuel_moisture_10m.tif",
        "wirc_dfmc_timeseries.parquet",
        "fuel_fusion_metrics.json",
        "provenance.json",
        "trace.json",
    }

    # Verify GeoParquet time series CRS & WIRC CC BY 4.0 provenance
    ts_gdf = gpd.read_parquet(workdir / "wirc_dfmc_timeseries.parquet")
    assert ts_gdf.crs is not None and ts_gdf.crs.to_epsg() == 4326
    assert len(ts_gdf) == 168
    assert (ts_gdf["source_doi"] == WIRC_ATTRIBUTION["doi"]).all()

    # Verify post-GeoTIFF-roundtrip strict < 1e-4 cell mean conservation on disk!
    with rasterio.open(workdir / "wirc_dfmc_2km.tif") as src2, rasterio.open(
        workdir / "fused_fuel_moisture_10m.tif"
    ) as src10:
        w2 = src2.read(2)  # peak spread 10-hr
        q10 = src10.read(1)
        scale10 = float(src10.scales[0]) if src10.scales else 1.0
        w2 = np.where(w2 == src2.nodata, np.nan, w2)
        f10 = np.where(q10 == src10.nodata, np.nan, q10.astype(np.float64) * scale10)
        fy = f10.shape[0] // w2.shape[0]
        fx = f10.shape[1] // w2.shape[1]
        checked = 0
        for r2 in range(w2.shape[0]):
            for c2 in range(w2.shape[1]):
                if not np.isfinite(w2[r2, c2]):
                    continue
                blk = f10[r2 * fy : (r2 + 1) * fy, c2 * fx : (c2 + 1) * fx]
                fin = blk[np.isfinite(blk)]
                assert fin.size > 0
                assert abs(float(np.mean(fin, dtype=np.float64)) - float(w2[r2, c2])) < 1e-4
                checked += 1
        assert checked >= 10

    metrics = json.loads((workdir / "fuel_fusion_metrics.json").read_text(encoding="utf-8"))
    assert metrics["meanPreservationVerification"]["peakSpread10hr"]["strictMeanPreservationPass"] is True
    assert metrics["inputs"]["wirc"]["attribution"]["doi"] == WIRC_ATTRIBUTION["doi"]


def test_raws_fuel_stick_and_lidar_hag_validation(tmp_path: Path) -> None:
    """Verify RAWS 10-hr validation reads directly from wider WIRC NC and compares both 10 m variants."""
    # Wider WIRC NetCDF covers both tight-bbox BNDC1 and out-of-tight-bbox regional station REGC1
    wide_bbox_wgs84 = (-122.26, 37.08, -122.04, 37.24)
    tight_bbox_wgs84 = (-122.24, 37.10, -122.12, 37.20)
    wirc_nc = _build_offline_wirc_nc(tmp_path / "wirc_raws.nc", bbox_wgs84=wide_bbox_wgs84, ny=10, nx=12)

    tr = Transformer.from_crs("EPSG:4326", "EPSG:32610", always_xy=True)
    xs, ys = tr.transform(
        [tight_bbox_wgs84[0], tight_bbox_wgs84[2], tight_bbox_wgs84[0], tight_bbox_wgs84[2]],
        [tight_bbox_wgs84[1], tight_bbox_wgs84[1], tight_bbox_wgs84[3], tight_bbox_wgs84[3]],
    )
    bbox_utm = (min(xs) - 2000.0, min(ys) - 2000.0, max(xs) + 2000.0, max(ys) + 2000.0)
    ny, nx = 80, 80
    yy, xx = np.meshgrid(np.linspace(0, 1, ny), np.linspace(0, 1, nx), indexing="ij")
    dem_path = _write_test_geotiff(tmp_path / "dem.tif", np.full((ny, nx), 500.0, dtype=np.float32), bbox_utm=bbox_utm)
    # West half tall redwood (32 m), East half open clearing (1 m, where BNDC1 sits)
    hag_path = _write_test_geotiff(
        tmp_path / "lidar_hag.tif", np.where(xx < 0.35, 32.0, 1.0).astype(np.float32), bbox_utm=bbox_utm
    )

    s2_dir = tmp_path / "s2"
    s2_dir.mkdir()
    _write_test_geotiff(s2_dir / "B04.tif", np.where(xx < 0.35, 0.04, 0.18).astype(np.float32), bbox_utm=bbox_utm)
    _write_test_geotiff(s2_dir / "B08.tif", np.where(xx < 0.35, 0.40, 0.27).astype(np.float32), bbox_utm=bbox_utm)
    _write_test_geotiff(s2_dir / "B11.tif", np.where(xx < 0.35, 0.14, 0.31).astype(np.float32), bbox_utm=bbox_utm)
    _write_test_geotiff(s2_dir / "B12.tif", np.where(xx < 0.35, 0.07, 0.24).astype(np.float32), bbox_utm=bbox_utm)

    raws_csv = tmp_path / "raws.csv"
    raws_csv.write_text(
        "station,valid,lat,lon,MMIRGZ\n"
        "BNDC1,2020-08-15T12:50:00Z,37.1310,-122.1727,8.4\n"
        "BNDC1,2020-08-15T18:50:00Z,37.1310,-122.1727,7.2\n"
        "BNDC1,2020-08-19T12:50:00Z,37.1310,-122.1727,6.5\n"
        "BNDC1,2020-08-19T18:50:00Z,37.1310,-122.1727,5.4\n"
        "BNDC1,2020-08-20T18:50:00Z,37.1310,-122.1727,5.0\n"
        "REGC1,2020-08-15T12:30:00Z,37.2100,-122.0700,7.1\n"
        "REGC1,2020-08-15T18:30:00Z,37.2100,-122.0700,6.2\n"
        "REGC1,2020-08-19T12:30:00Z,37.2100,-122.0700,5.5\n"
        "REGC1,2020-08-19T18:30:00Z,37.2100,-122.0700,4.8\n"
        "REGC1,2020-08-20T18:30:00Z,37.2100,-122.0700,4.5\n",
        encoding="utf-8",
    )

    workdir = tmp_path / "out"
    ctx = create_local_context(
        params={
            "wirc_dfmc_path": str(wirc_nc),
            "dem_path": str(dem_path),
            "lidar_hag_path": str(hag_path),
            "raws_obs_path": str(raws_csv),
            "s2_bands_dir": str(s2_dir),
            "bbox": list(tight_bbox_wgs84),
            "target_resolution_m": 200.0,
            "use_live_stac": False,
            "seed": 42,
        },
        workdir=workdir,
    )
    res = execute(ctx)
    assert res.ok, res.message
    m = json.loads((workdir / "fuel_fusion_metrics.json").read_text(encoding="utf-8"))
    assert m["meanPreservationVerification"]["peakSpread10hr"]["lidarHagIncluded"] is True
    assert m["meanPreservationVerification"]["peakSpread10hr"]["strictMeanPreservationPass"] is True
    assert "openClearingAnchoredDownscaling" in m
    assert "empiricalValidationGapDisclosure" in m
    assert "lidarCanopyHeightStratified" in m["h2Evaluation"]

    rv = m["rawsFuelStickValidation"]
    assert rv["status"] == "validated"
    assert rv["inWircNetcdfStationsCount"] == 2  # Both in-bbox BNDC1 and out-of-bbox REGC1 validated!
    assert rv["pooledWirc2kmHourly"]["nHours"] == 10
    assert rv["pooledWirc2kmHourly"]["rmsePct"] is not None

    by_id = {s["stationId"]: s for s in rv["stations"]}
    assert by_id["BNDC1"]["inCzuDomain"] is True
    assert by_id["BNDC1"]["inWircNetcdf"] is True
    assert by_id["BNDC1"]["wirc2kmHourly"]["rmsePct"] is not None
    # Open flat clearing at BNDC1 must NOT be over-dried by anchored 10 m model!
    assert abs(by_id["BNDC1"]["openClearingAnchored10m"]["pixelOffsetPct"]) < 0.05
    assert by_id["BNDC1"]["openClearingAnchored10m"]["hourly"]["rmsePct"] is not None
    assert by_id["BNDC1"]["meanPreserving10m"]["hourly"]["rmsePct"] is not None

    # Regional station outside tight CZU bbox is STILL validated against native WIRC NetCDF (never null!)
    assert by_id["REGC1"]["inCzuDomain"] is False
    assert by_id["REGC1"]["inWircNetcdf"] is True
    assert by_id["REGC1"]["wirc2kmPeakSpreadPct"] is not None
    assert by_id["REGC1"]["wirc2kmHourly"]["nHours"] == 5
    assert by_id["REGC1"]["wirc2kmHourly"]["rmsePct"] is not None


