"""Unit tests for Wave-2 platform primitives RS-20, RS-21, RS-22, RS-23, and RS-25."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from pyproj import CRS, Transformer
from rasterio.windows import Window

from packs.common.cog_cache import (
    HARDENED_GDAL_ENV_DEFAULTS,
    filter_tiles_intersecting_points,
    hardened_gdal_env,
    safe_window_read,
)
from packs.common.contract import create_local_context
from packs.common.copc_hag import (
    CopcTemporalLeakageError,
    assert_copc_gps_time_before_cutoff,
    gps_time_to_utc,
    grid_copc_points_to_hag,
    stream_copc_hag_tiles,
    utc_to_gps_time,
)
from packs.common.governance_gate import (
    DatasetGovernanceGate,
    GovernanceViolationError,
)
from packs.common.netcdf_grid import (
    HRRR_LCC_PROJ4,
    NetCDFGridAlignmentError,
    open_netcdf_aligned,
    rotate_grid_winds_to_earth,
    validate_lat_lon_monotonicity,
)
from packs.common.terrain_wind_mos import (
    SafeFoldPCA,
    apply_loglaw_wind_correction,
    canopy_roughness_and_loglaw_factor,
    compute_winstral_sx,
    extract_station_terrain_profile,
)
from packs.earth2_fire_weather.cascade_runner import (
    CascadeResult,
    compute_fire_weather_fields_from_corrdiff,
    save_cascade_npz,
)
from packs.earth2_fire_weather.tool import execute as execute_earth2


# ---------------------------------------------------------------------------
# RS-20: Hardened GDAL Env, Safe Window Read, Zero-Feature Tile Filtering
# ---------------------------------------------------------------------------
def test_rs20_hardened_gdal_env_defaults_and_overrides() -> None:
    assert HARDENED_GDAL_ENV_DEFAULTS == {
        "GDAL_HTTP_TIMEOUT": "45",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_NETCDF_BOTTOMUP": "NO",
    }
    with hardened_gdal_env(GDAL_HTTP_TIMEOUT="60") as env:
        assert env.options["GDAL_HTTP_TIMEOUT"] == "60"
        assert env.options["GDAL_HTTP_MAX_RETRY"] == "3"
        assert env.options["GDAL_DISABLE_READDIR_ON_OPEN"] == "EMPTY_DIR"
        assert env.options["GDAL_NETCDF_BOTTOMUP"] == "NO"


def test_rs20_safe_window_read_clips_negative_offsets_and_handles_disjoint(tmp_path: Path) -> None:
    tif = tmp_path / "sample.tif"
    data = np.arange(16 * 16, dtype=np.float32).reshape(16, 16)
    transform = Affine(10.0, 0.0, 500000.0, 0.0, -10.0, 4100000.0)
    with rasterio.open(
        tif,
        "w",
        driver="GTiff",
        height=16,
        width=16,
        count=1,
        dtype="float32",
        crs="EPSG:32610",
        transform=transform,
    ) as dst:
        dst.write(data, 1)

    with rasterio.open(tif) as src:
        # Negative col_off/row_off window must be clipped via win.intersection
        res = safe_window_read(src, Window(-4, -3, 10, 8), bands=1)
        assert res is not None
        arr, win_tf, clipped = res
        assert clipped.col_off == 0
        assert clipped.row_off == 0
        assert clipped.width == 6
        assert clipped.height == 5
        assert arr.shape == (5, 6)
        assert np.array_equal(arr, data[:5, :6])
        assert win_tf.c == 500000.0 and win_tf.f == 4100000.0

        # Completely disjoint window returns None (no boundless hang)
        assert safe_window_read(src, Window(-20, -20, 5, 5), bands=1) is None
        assert safe_window_read(src, (400000.0, 4000000.0, 401000.0, 4001000.0), bands=1) is None


def test_rs20_filter_tiles_intersecting_points_drops_empty_edge_tiles() -> None:
    tiles = [
        {"id": "edge_west", "bbox": (0.0, 0.0, 10.0, 10.0)},
        {"id": "hit_center", "bbox": (10.0, 0.0, 20.0, 10.0)},
        {"id": "edge_east", "bbox": (20.0, 0.0, 30.0, 10.0)},
    ]
    pts = np.array([[12.5, 5.0], [19.8, 8.0]], dtype=np.float64)
    kept = filter_tiles_intersecting_points(tiles, pts)
    assert [t["id"] for t in kept] == ["hit_center"]

    # With 0.5 padding, edge_east now intersects point at x=19.8
    kept_pad = filter_tiles_intersecting_points(tiles, pts, pad_m=0.5)
    assert [t["id"] for t in kept_pad] == ["hit_center", "edge_east"]


# ---------------------------------------------------------------------------
# RS-21: NetCDF Alignment & LCC Wind Vector Rotation
# ---------------------------------------------------------------------------
def test_rs21_validate_lat_lon_monotonicity_catches_flip_and_non_monotonic() -> None:
    lat_asc = np.array([36.0, 36.5, 37.0, 37.5])
    lon_asc = np.array([-123.0, -122.5, -122.0])
    res = validate_lat_lon_monotonicity(
        lat_asc, lon_asc, require_lat_direction="ascending", require_lon_direction="ascending"
    )
    assert res == {"lat_order": "ascending", "lon_order": "ascending"}

    # Flipped N-S latitude must fail when ascending is required
    with pytest.raises(NetCDFGridAlignmentError, match="orientation mismatch"):
        validate_lat_lon_monotonicity(lat_asc[::-1], lon_asc, require_lat_direction="ascending")

    # Non-monotonic latitude must fail
    with pytest.raises(NetCDFGridAlignmentError, match="not strictly monotonic"):
        validate_lat_lon_monotonicity(np.array([36.0, 37.0, 36.5, 37.5]), lon_asc)


def test_rs21_open_netcdf_aligned_enforces_bottomup_no(tmp_path: Path) -> None:
    tif = tmp_path / "grid.tif"
    with rasterio.open(
        tif,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=Affine(0.1, 0.0, -122.5, 0.0, -0.1, 37.5),
    ) as dst:
        dst.write(np.ones((4, 4), dtype=np.float32), 1)

    with pytest.raises(NetCDFGridAlignmentError, match="GDAL_NETCDF_BOTTOMUP"):
        with open_netcdf_aligned(tif, GDAL_NETCDF_BOTTOMUP="YES"):
            pass

    lats = np.array([37.45, 37.35, 37.25, 37.15])
    lons = np.array([-122.45, -122.35, -122.25, -122.15])
    with open_netcdf_aligned(tif, lat=lats, lon=lons, require_lat_direction="descending") as ds:
        assert ds.shape == (4, 4)


def test_rs21_rotate_grid_winds_to_earth_matches_pyproj_and_preserves_speed() -> None:
    lons = np.array([-118.5, -97.5, -75.0], dtype=np.float64)
    lats = np.array([34.0, 38.5, 42.0], dtype=np.float64)
    ug = np.array([12.0, -8.5, 6.0], dtype=np.float64)
    vg = np.array([-5.0, 4.2, 9.5], dtype=np.float64)

    ue, vn = rotate_grid_winds_to_earth(ug, vg, lons)

    # Speed preserved to machine precision
    np.testing.assert_allclose(np.hypot(ue, vn), np.hypot(ug, vg), rtol=1e-12, atol=1e-12)
    # Identity at central meridian lon == -97.5
    assert math.isclose(ue[1], ug[1], abs_tol=1e-12)
    assert math.isclose(vn[1], vg[1], abs_tol=1e-12)

    # Verify against numerical pyproj spherical LCC tangent basis
    hrrr_crs = CRS.from_proj4(HRRR_LCC_PROJ4)
    sph_ll = CRS.from_proj4("+proj=longlat +R=6371229 +no_defs")
    to_lcc = Transformer.from_crs(sph_ll, hrrr_crs, always_xy=True)
    eps = 1e-4
    gx0, gy0 = to_lcc.transform(lons, lats)
    gx_e, gy_e = to_lcc.transform(lons + eps, lats)
    gx_n, gy_n = to_lcc.transform(lons, lats + eps)
    dex, dey = gx_e - gx0, gy_e - gy0
    dnx, dny = gx_n - gx0, gy_n - gy0
    enorm = np.hypot(dex, dey)
    nnorm = np.hypot(dnx, dny)
    dex, dey = dex / enorm, dey / enorm
    dnx, dny = dnx / nnorm, dny / nnorm

    ue_ref = ug * dex + vg * dey
    vn_ref = ug * dnx + vg * dny
    np.testing.assert_allclose(ue, ue_ref, atol=1e-4)
    np.testing.assert_allclose(vn, vn_ref, atol=1e-4)


# ---------------------------------------------------------------------------
# RS-22: Streaming COPC Delaunay TIN HAG + Mandatory GPS-Time Cutoff Check
# ---------------------------------------------------------------------------
def test_rs22_copc_gps_time_catches_2018_named_project_flown_in_2019() -> None:
    dt_2018 = datetime(2018, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
    gps_2018 = utc_to_gps_time(dt_2018)
    assert abs((gps_time_to_utc(gps_2018) - dt_2018).total_seconds()) < 1e-3

    ignition = "2018-11-08T14:30:00Z"  # Camp Fire ignition
    ok_audit = assert_copc_gps_time_before_cutoff(
        np.array([gps_2018, gps_2018 + 3600.0]), ignition, project_id="CA_Butte_2018"
    )
    assert ok_audit["n_after_cutoff"] == 0

    # Project named "2018" whose actual flights occurred in March 2019 -> MUST fail closed
    gps_2019 = utc_to_gps_time("2019-03-10T18:00:00Z")
    with pytest.raises(CopcTemporalLeakageError, match="CA_Butte_2018"):
        assert_copc_gps_time_before_cutoff(
            np.array([gps_2018, gps_2019]), ignition, project_id="CA_Butte_2018"
        )


def test_rs22_grid_copc_points_to_hag_and_stream_tiles() -> None:
    rng = np.random.default_rng(7)
    x0, y0 = 500000.0, 4100000.0
    # 40m x 40m patch -> 4x4 grid at 10 m
    gx = x0 + rng.uniform(0.5, 39.5, 80)
    gy = y0 - rng.uniform(0.5, 39.5, 80)
    # Tilted ground plane: z_ground = 100 + 0.1 * (x - x0)
    gz = 100.0 + 0.1 * (gx - x0)
    gcls = np.full(80, 2, dtype=np.int32)

    # Canopy points 12 m above ground + ASPRS noise class 7 at +90 m (must be excluded)
    cx = x0 + rng.uniform(5.0, 35.0, 120)
    cy = y0 - rng.uniform(5.0, 35.0, 120)
    cz = 100.0 + 0.1 * (cx - x0) + 12.0
    ccls = np.full(120, 5, dtype=np.int32)

    nx_pts = np.array([x0 + 15.0, x0 + 25.0])
    ny_pts = np.array([y0 - 15.0, y0 - 25.0])
    nz_pts = np.array([250.0, 260.0])
    ncls = np.array([7, 7], dtype=np.int32)

    x = np.concatenate([gx, cx, nx_pts])
    y = np.concatenate([gy, cy, ny_pts])
    z = np.concatenate([gz, cz, nz_pts])
    cls = np.concatenate([gcls, ccls, ncls])
    gps = np.full(len(x), utc_to_gps_time("2018-05-01T12:00:00Z"), dtype=np.float64)

    # Mandatory GPS-time check rejects missing gps_times
    with pytest.raises(CopcTemporalLeakageError, match="Mandatory COPC GPS-time"):
        grid_copc_points_to_hag(x, y, z, cls, x0=x0, y0=y0, nx=4, ny=4)

    hag = grid_copc_points_to_hag(
        x, y, z, cls, x0=x0, y0=y0, nx=4, ny=4, gps_times=gps, cutoff_utc="2018-11-08T00:00:00Z"
    )
    assert hag.shape == (4, 4)
    assert np.nanmax(hag) < 15.0  # noise class 7 (+150 m) excluded
    assert np.nanmax(hag) > 10.0  # 12 m canopy recovered

    mosaic, summary = stream_copc_hag_tiles(
        [{"x": x, "y": y, "z": z, "classification": cls, "gps_times": gps, "project_id": "tile_a"}],
        x0=x0,
        y0=y0,
        nx=4,
        ny=4,
        cutoff_utc="2018-11-08T00:00:00Z",
    )
    assert summary["tiles_processed"] == 1
    assert summary["valid_pixel_fraction"] > 0.5
    assert mosaic.shape == (4, 4)


# ---------------------------------------------------------------------------
# RS-23: Fail-Closed DatasetGovernanceGate
# ---------------------------------------------------------------------------
def test_rs23_governance_gate_license_temporal_sensors_and_nodata_leakage() -> None:
    gate = DatasetGovernanceGate()

    # Commercial-safe licenses accepted
    assert gate.assert_commercial_license("Apache-2.0", dataset_name="pack") == "APACHE-2.0"
    assert gate.assert_commercial_license("OpenMDW-1.1", dataset_name="corrdiff") == "OPENMDW-1.1"
    assert gate.assert_commercial_license("USGS Public Domain", dataset_name="3dep") == "USGS-PUBLIC-DOMAIN"

    # Non-commercial, ShareAlike, copyleft, unknown rejected fail-closed
    for bad_lic in ("CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "CC-BY-SA-4.0", "GPL-3.0", "unknown", ""):
        with pytest.raises(GovernanceViolationError):
            gate.assert_commercial_license(bad_lic, dataset_name="test_ds")

    # Temporal cutoff
    t_res = gate.assert_temporal_cutoff("2020-08-10T00:00:00Z", "2020-08-16T06:00:00Z", dataset_name="naip")
    assert t_res["passed"] is True
    assert t_res["lead_hours_before_ignition"] > 100.0
    with pytest.raises(GovernanceViolationError):
        gate.assert_temporal_cutoff("2020-08-16T06:00:00Z", "2020-08-16T06:00:00Z", dataset_name="naip")

    # Stuck sensor audit (PPEC1 flatlined 0.0 m/s)
    df = pd.DataFrame(
        {
            "station_id": ["PPEC1"] * 8 + ["TPGC1"] * 8,
            "obs_wind_ms": [0.0] * 8 + [4.2, 6.1, 8.5, 11.0, 9.4, 7.2, 5.5, 4.0],
        }
    )
    audit = gate.audit_stuck_sensors(df)
    assert audit["n_flagged"] == 1
    assert audit["flagged_stations"][0]["station_id"] == "PPEC1"
    assert set(audit["clean_df"]["station_id"].unique()) == {"TPGC1"}
    with pytest.raises(GovernanceViolationError, match="PPEC1"):
        gate.audit_stuck_sensors(df, raise_on_stuck=True)

    # Asymmetric NoData vs target rate leakage
    labels = np.array([1] * 20 + [0] * 20)
    symmetric_feat = np.array([np.nan, 1.0] * 20)
    sym_report = gate.audit_nodata_target_leakage(symmetric_feat, labels, feature_name="sym")
    assert sym_report["leakage_detected"] is False

    leaked_feat = np.array([1.0] * 20 + [np.nan] * 18 + [1.0, 2.0])
    with pytest.raises(GovernanceViolationError, match="Asymmetric NoData"):
        gate.audit_nodata_target_leakage(leaked_feat, labels, feature_name="roof_type")


# ---------------------------------------------------------------------------
# RS-25: Terrain Wind MOS (z0 log-law, Winstral Sx, SafeFoldPCA) + Earth-2 Wiring
# ---------------------------------------------------------------------------
def test_rs25_loglaw_winstral_sx_and_safe_fold_pca() -> None:
    z0_grass, f_grass = canopy_roughness_and_loglaw_factor(0.5)
    z0_forest, f_forest = canopy_roughness_and_loglaw_factor(15.0)
    assert z0_forest > z0_grass
    assert 0.55 <= f_forest < f_grass <= 0.98

    w_corr, z0_arr, fac_arr = apply_loglaw_wind_correction(np.array([10.0, 20.0]), np.array([0.5, 15.0]))
    assert w_corr[0] == pytest.approx(10.0 * f_grass)
    assert w_corr[1] == pytest.approx(20.0 * f_forest)
    assert z0_arr.shape == (2,) and fac_arr.shape == (2,)

    # Synthetic DEM with a tall ridge to the NORTH (row < center) and open valley to the SOUTH
    h, w = 201, 201
    dem = np.full((h, w), 500.0, dtype=np.float64)
    dem[:40, :] = 900.0  # +400 m ridge to the north
    dem[160:, :] = 200.0  # -300 m valley to the south

    sx_bins, rh_bins = compute_winstral_sx(dem, pixel_size_m=20.0, upwind_min_m=200.0, upwind_max_m=1800.0)
    assert len(sx_bins) == 72 and len(rh_bins) == 72
    prof = extract_station_terrain_profile(
        dem, pixel_size_m=20.0, station_id="TEST1", lat=34.1, lon=-118.6, canopy_height_m=4.0,
        upwind_min_m=200.0, upwind_max_m=1800.0,
    )
    sx_north, rh_north = prof.upwind_sheltering(0.0)
    sx_south, _ = prof.upwind_sheltering(180.0)
    assert sx_north > 10.0
    assert rh_north > 300.0
    assert sx_south <= 0.5

    # SafeFoldPCA: deterministic, handles NaN/Inf, preserves top variance axis
    rng = np.random.default_rng(123)
    x_base = rng.normal(size=(60, 16))
    x_base[:, 0] *= 10.0
    x_dirty = x_base.copy()
    x_dirty[0, 3] = np.nan
    x_dirty[1, 4] = np.inf
    pca1 = SafeFoldPCA(n_components=4).fit(x_dirty)
    pca2 = SafeFoldPCA(n_components=4).fit(x_dirty)
    np.testing.assert_array_equal(pca1.components_, pca2.components_)
    proj = pca1.transform(x_dirty)
    assert proj.shape == (60, 4)
    assert proj.dtype == np.float32
    assert np.all(np.isfinite(proj))


def test_rs25_earth2_fire_weather_optional_terrain_roughness_correction(tmp_path: Path) -> None:
    # Build minimal synthetic CascadeResult archive
    lat_2d, lon_2d = np.meshgrid(np.linspace(37.0, 37.3, 4), np.linspace(-122.3, -122.0, 4), indexing="ij")
    shape = (2, 4, 4)
    ts = "2020-08-19T00:00:00Z"
    bucket = {
        ts: compute_fire_weather_fields_from_corrdiff(
            u10m=np.full(shape, 8.0, dtype=np.float64),
            v10m=np.full(shape, 6.0, dtype=np.float64),
            t2m_k=np.full(shape, 303.15, dtype=np.float64),
            q1hl=np.full(shape, 0.004, dtype=np.float64),
            p1hl=np.full(shape, 101325.0, dtype=np.float64),
        )
    }
    dfmc = {ts: np.full((4, 4), 7.5, dtype=np.float64)}
    archive = tmp_path / "cascade.npz"
    res = CascadeResult(
        init_time_utc="2020-08-15T00:00:00Z",
        bbox=(-122.3, 37.0, -122.0, 37.3),
        lat_2d=lat_2d,
        lon_2d=lon_2d,
        land_mask_2d=np.ones((4, 4), dtype=np.float64),
        era5_bilinear_baseline=bucket,
        era5_corrdiff=bucket,
        fcn3_corrdiff={},
        stormcast_conus={},
        dfmc_10h_era5_bilinear=dfmc,
        dfmc_10h_era5_corrdiff=dfmc,
        dfmc_10h_fcn3_corrdiff={},
        dfmc_10h_stormcast_conus={},
        fcn3_synoptic_summary={},
        runtime_meta={"mode": "synthetic"},
    )
    save_cascade_npz(res, archive)

    ctx = create_local_context(
        workdir=tmp_path / "run_out",
        params={
            "precomputed_ensemble_npz": str(archive),
            "terrain_roughness_correction": True,
            "canopy_height_m": 12.0,
        },
    )
    gp_res = execute_earth2(ctx)
    assert gp_res.status == "succeeded", gp_res.error

    scorecard = json.loads((tmp_path / "run_out" / "earth2_verification_scorecard.json").read_text(encoding="utf-8"))
    trc = scorecard["terrain_roughness_correction"]
    assert trc["enabled"] is True
    assert trc["canopy_height_m"] == 12.0
    assert trc["peak_wind_mean_6m_ms"] < trc["peak_wind_mean_10m_ms"]

    with rasterio.open(tmp_path / "run_out" / "earth2_corrdiff_wind_fwi_3km.tif") as ds:
        assert "wind_mean_6m_ms" in ds.descriptions
        assert "wind_p90_6m_ms" in ds.descriptions
