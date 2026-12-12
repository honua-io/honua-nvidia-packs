"""Unit tests for `packs/earth2_fire_weather/` physics, verification, and offline pack contract.

Covers:
  - Saturation vapor pressure, RH from (T, Td) and (T, q, p), VPD (kPa)
  - Fosberg Fire Weather Index (FFWI) physical monotonicity & operational bounds
  - Simard & Nelson 10-hr Equilibrium Moisture Content (EMC) & 10-hr time-lag fuel drying ODE
  - Hydrostatic surface pressure derivation (causal zero-leakage FCN3 -> CorrDiff bridge)
  - Ensemble summary statistics (mean, std/spread, p10, p90, max)
  - Verification metrics: RMSE, MAE, Bias, Pearson r, exact empirical CRPS, Spread-Skill Ratio,
    p90 extreme-wind hit rate & coverage, station IDW matching, and WIRC 10-hr DFMC comparison
  - Full offline `execute(context)` pack run producing COGs, GeoParquet, scorecard, trace, and provenance
  - Manifest schema hygiene (zero forbidden vendor tokens, zero hardcoded AWS account ID)
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio

from packs.common.contract import create_local_context
from packs.earth2_fire_weather.cascade_runner import (
    CascadeResult,
    compute_fire_weather_fields_from_corrdiff,
    integrate_ensemble_dfmc_series,
    load_cascade_npz,
    save_cascade_npz,
)
from packs.earth2_fire_weather.fire_weather_indices import (
    KELVIN_OFFSET,
    boundary_layer_diagnostics,
    derive_hydrostatic_surface_pressure,
    fosberg_fire_weather_index,
    integrate_10hr_dfmc,
    nelson_emc_pct,
    relative_humidity_from_dewpoint,
    relative_humidity_from_specific_humidity,
    saturation_vapor_pressure_kpa,
    simard_emc_pct,
    summarize_ensemble,
    vapor_pressure_deficit_kpa,
    wind_direction_from_deg,
    wind_speed_ms,
)
from packs.earth2_fire_weather.tool import execute
from packs.earth2_fire_weather.verify_hrrr_raws import (
    deterministic_metrics,
    ensemble_crps,
    extreme_wind_metrics,
    load_station_observations_parquet,
    sample_grid_at_points,
    spread_skill_ratio,
    verify_ensemble_against_hrrr,
    verify_ensemble_against_stations,
    verify_fuel_drying_against_wirc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_rh_and_vpd_physics() -> None:
    # At 20 C, es ~ 2.338 kPa
    es_20 = float(saturation_vapor_pressure_kpa(293.15))
    assert 2.30 < es_20 < 2.38

    # T == Td => RH == 100%, VPD == 0 kPa
    rh_sat = float(relative_humidity_from_dewpoint(300.0, 300.0))
    assert rh_sat == pytest.approx(100.0, abs=1e-6)
    vpd_sat = float(vapor_pressure_deficit_kpa(300.0, rh_sat))
    assert vpd_sat == pytest.approx(0.0, abs=1e-6)

    # Hot dry August Santa Cruz ridge: 35 C, 15% RH => VPD ~ 4.78 kPa
    vpd_hot = float(vapor_pressure_deficit_kpa(35.0 + KELVIN_OFFSET, 15.0))
    assert 4.5 < vpd_hot < 5.1

    # Specific humidity RH consistency: at 25 C (es ~ 3.167 kPa), p = 101325 Pa, q = 0.010 kg/kg
    # e = 0.01 * 101.325 / (0.62198 + 0.00378) ~ 1.619 kPa => RH ~ 51.1%
    rh_q = float(relative_humidity_from_specific_humidity(25.0 + KELVIN_OFFSET, 0.010, 101325.0))
    assert 49.0 < rh_q < 53.0


def test_wind_speed_and_meteorological_direction() -> None:
    assert float(wind_speed_ms(3.0, 4.0)) == pytest.approx(5.0, abs=1e-9)
    # West wind (u > 0, v = 0) blows FROM 270 deg
    assert float(wind_direction_from_deg(5.0, 0.0)) == pytest.approx(270.0, abs=1e-6)
    # North wind (u = 0, v < 0) blows FROM 0/360 deg
    dir_n = float(wind_direction_from_deg(0.0, -5.0))
    assert dir_n == pytest.approx(0.0, abs=1e-6) or dir_n == pytest.approx(360.0, abs=1e-6)
    # South wind (u = 0, v > 0) blows FROM 180 deg
    assert float(wind_direction_from_deg(0.0, 5.0)) == pytest.approx(180.0, abs=1e-6)


def test_fosberg_fwi_monotonicity_and_bounds() -> None:
    # Higher wind, higher temp, lower RH must strictly increase FFWI
    cool_moist_calm = float(fosberg_fire_weather_index(2.0, 15.0 + KELVIN_OFFSET, 80.0))
    warm_moderate = float(fosberg_fire_weather_index(7.0, 28.0 + KELVIN_OFFSET, 30.0))
    extreme_diablo = float(fosberg_fire_weather_index(16.0, 38.0 + KELVIN_OFFSET, 10.0))
    assert 0.0 <= cool_moist_calm < warm_moderate < extreme_diablo <= 100.0
    assert extreme_diablo > 60.0

    # Operational cap vs uncapped
    capped = float(fosberg_fire_weather_index(30.0, 40.0 + KELVIN_OFFSET, 5.0, cap=100.0))
    uncapped = float(fosberg_fire_weather_index(30.0, 40.0 + KELVIN_OFFSET, 5.0, cap=None))
    assert capped == 100.0
    assert uncapped > 100.0


def test_10hr_emc_and_timelag_fuel_drying() -> None:
    # Simard & Nelson EMC decrease monotonically as RH drops
    rhs = np.array([85.0, 50.0, 25.0, 10.0])
    ts = np.full_like(rhs, 30.0 + KELVIN_OFFSET)
    s_emc = simard_emc_pct(ts, rhs)
    n_emc_dry = nelson_emc_pct(ts, rhs, drying=True)
    n_emc_wet = nelson_emc_pct(ts, rhs, drying=False)
    assert np.all(np.diff(s_emc) < 0.0)
    assert np.all(np.diff(n_emc_dry) < 0.0)
    assert np.all(np.diff(n_emc_wet) < 0.0)

    # Exact 10-hr exponential relaxation under constant hot/dry forcing
    n_steps = 9  # 0h..48h at 6h spacing
    t_const = np.full((n_steps, 2, 2), 34.0 + KELVIN_OFFSET)
    rh_const = np.full((n_steps, 2, 2), 18.0)
    target_emc = float(simard_emc_pct(34.0 + KELVIN_OFFSET, 18.0))
    dfmc = integrate_10hr_dfmc(t_const, rh_const, dt_hours=6.0, initial_dfmc_pct=18.0, timelag_hours=10.0)
    assert dfmc.shape == (n_steps, 2, 2)
    assert float(dfmc[0, 0, 0]) == pytest.approx(18.0)
    # After 1 step (6 h), m(6) = E_m + (18 - E_m) * exp(-0.6)
    expected_6h = target_emc + (18.0 - target_emc) * np.exp(-0.6)
    assert float(dfmc[1, 0, 0]) == pytest.approx(expected_6h, abs=1e-6)
    # Monotonically dries toward equilibrium over 48 h
    assert np.all(np.diff(dfmc[:, 0, 0]) < 0.0)
    assert abs(float(dfmc[-1, 0, 0]) - target_emc) < 0.25

    # Nelson mode also converges cleanly
    dfmc_n = integrate_10hr_dfmc(
        t_const, rh_const, dt_hours=6.0, initial_dfmc_pct=18.0, emc_model="nelson"
    )
    assert float(dfmc_n[-1, 0, 0]) < float(dfmc_n[0, 0, 0])


def test_hydrostatic_surface_pressure_causal_identity() -> None:
    sp0 = np.array([101200.0, 92000.0])  # sea level & ~800 m ridge
    msl0 = np.array([101300.0, 101300.0])
    t0 = np.array([290.0, 295.0])
    # At t=0, recovers sp0 exactly
    sp_check = derive_hydrostatic_surface_pressure(msl0, t0, sp0, msl0, t0)
    assert np.allclose(sp_check, sp0, rtol=1e-9)
    # When MSLP drops 500 Pa at forecast step t, surface pressure drops proportionally
    sp_low = derive_hydrostatic_surface_pressure(msl0 - 500.0, t0, sp0, msl0, t0)
    assert np.all(sp_low < sp0)


def test_boundary_layer_diagnostics() -> None:
    # Coastal marine layer: cooler surface (14 C) under warm air aloft (22 C) => +8 C inversion
    # Strong aloft low-level jet (u=14, v=-6) over calm surface (u=2, v=-1) => shear = hypot(12, -5) = 13 m/s
    diag = boundary_layer_diagnostics(
        t_hl1_k=np.array([287.15, 305.15]),
        t_hl10_k=np.array([295.15, 297.15]),
        u10m_ms=np.array([2.0, 4.0]),
        v10m_ms=np.array([-1.0, 0.0]),
        u_hl10_ms=np.array([14.0, 4.0]),
        v_hl10_ms=np.array([-6.0, 0.0]),
    )
    assert diag["marine_layer_inversion_c"][0] == pytest.approx(8.0, abs=1e-6)
    assert diag["marine_layer_inversion_c"][1] == pytest.approx(-8.0, abs=1e-6)
    assert diag["llj_wind_shear_ms"][0] == pytest.approx(13.0, abs=1e-6)
    assert diag["llj_wind_shear_ms"][1] == pytest.approx(0.0, abs=1e-6)


def test_ensemble_summary_and_verification_metrics() -> None:
    rng = np.random.default_rng(42)
    h, w, m = 16, 16, 10
    truth_mean = 5.0 + 3.0 * rng.random((h, w))
    # Genuine exchangeable forecast-observation system: both obs & members drawn from N(truth_mean, 1.0)
    obs = truth_mean + rng.normal(0.0, 1.0, size=(h, w))
    members = truth_mean[None, :, :] + rng.normal(0.0, 1.0, size=(m, h, w))

    summ = summarize_ensemble(members, axis=0)
    assert summ["mean"].shape == (h, w)
    assert np.all(summ["p90"] >= summ["p50"])
    assert np.all(summ["p50"] >= summ["p10"])
    assert np.all(summ["max"] >= summ["p90"])

    det = deterministic_metrics(summ["mean"], obs)
    assert det["n_valid"] == h * w
    assert det["rmse"] < 1.3
    assert det["pearson_r"] > 0.5

    crps = ensemble_crps(members, obs)
    assert crps is not None and 0.0 < crps < det["mae"]

    # Deterministic 1-member CRPS equals MAE exactly
    crps_1 = ensemble_crps(summ["mean"][None, :, :], obs)
    assert crps_1 == pytest.approx(det["mae"], abs=1e-3)

    ssr = spread_skill_ratio(members, obs)
    assert ssr["spread_skill_ratio"] is not None and 0.75 <= ssr["spread_skill_ratio"] <= 1.25

    ext = extreme_wind_metrics(members, obs, threshold_ms=7.5)
    assert ext["n_extreme_obs"] > 0
    assert 0.5 <= ext["p90_hit_rate"] <= 1.0
    assert 0.7 <= ext["p90_coverage"] <= 1.0


def test_offline_pack_execution_and_artifacts(tmp_path: Path) -> None:
    """End-to-end offline execution of `packs.earth2_fire_weather.tool:execute`."""
    rng = np.random.default_rng(42)
    h, w, m = 16, 16, 10
    lats_1d = np.linspace(36.2, 38.8, h)
    lons_1d = np.linspace(-123.8, -120.2, w)
    lon_2d, lat_2d = np.meshgrid(lons_1d, lats_1d)

    times = ["2020-08-18T00:00:00Z", "2020-08-19T00:00:00Z"]
    era5_bucket = {}
    fcn3_bucket = {}
    for idx, ts in enumerate(times):
        u = np.full((m, h, w), 3.0 + idx) + rng.normal(0.0, 0.8, (m, h, w))
        v = np.full((m, h, w), -2.5 - idx) + rng.normal(0.0, 0.8, (m, h, w))
        t2m = np.full((m, h, w), 303.0 + 2.0 * idx) + rng.normal(0.0, 0.5, (m, h, w))
        q1 = np.full((m, h, w), 0.0055 - 0.001 * idx)
        p1 = np.full((m, h, w), 98500.0)
        era5_bucket[ts] = compute_fire_weather_fields_from_corrdiff(
            u,
            v,
            t2m,
            q1,
            p1,
            t1hl_k=t2m - 0.5,
            t10hl_k=t2m + 2.5,
            u10hl_ms=u + 4.0,
            v10hl_ms=v - 2.0,
        )
        fcn3_bucket[ts] = compute_fire_weather_fields_from_corrdiff(
            u + 0.3, v - 0.2, t2m + 0.5, q1, p1
        )

    cascade = CascadeResult(
        init_time_utc="2020-08-15T00:00:00Z",
        bbox=(-124.0, 36.0, -120.0, 39.0),
        lat_2d=lat_2d,
        lon_2d=lon_2d,
        era5_corrdiff=era5_bucket,
        fcn3_corrdiff=fcn3_bucket,
        dfmc_10h_era5_corrdiff=integrate_ensemble_dfmc_series(era5_bucket),
        dfmc_10h_fcn3_corrdiff=integrate_ensemble_dfmc_series(fcn3_bucket),
        runtime_meta={"device": "cpu-test", "ensemble_members": m},
    )

    npz_path = save_cascade_npz(cascade, tmp_path / "precomputed.npz")
    reloaded = load_cascade_npz(npz_path)
    assert reloaded.lat_2d.shape == (h, w)
    assert sorted(reloaded.era5_corrdiff.keys()) == times

    # Synthetic station observations parquet for offline point-to-station test (RAWS + ASOS strata)
    st_df = pd.DataFrame(
        [
            {
                "station_id": "BNDC1",
                "lat": 37.1310,
                "lon": -122.1727,
                "valid_utc": "2020-08-18T00:00:00Z",
                "wind_speed_ms": 4.2,
                "u10_ms": 2.9,
                "v10_ms": -3.0,
                "temp_c": 29.0,
                "rh_pct": 25.0,
                "fuel_moisture_10h_pct": 5.5,
            },
            {
                "station_id": "KSJC",
                "lat": 37.3626,
                "lon": -121.9290,
                "valid_utc": "2020-08-19T00:00:00Z",
                "wind_speed_ms": 5.5,
                "u10_ms": 4.0,
                "v10_ms": -3.8,
                "temp_c": 32.5,
                "rh_pct": 18.0,
                "fuel_moisture_10h_pct": np.nan,
            },
        ]
    )
    st_parquet = tmp_path / "stations.parquet"
    st_df.to_parquet(st_parquet, index=False)
    loaded_st = load_station_observations_parquet(st_parquet)
    assert len(loaded_st) == 2

    # Direct verification unit checks (with land mask stratification + vector wind direction)
    land_mask = lon_2d > -122.5
    hrrr_mock = {
        ts: {
            "u10m": np.mean(era5_bucket[ts]["u10m"], axis=0) + 0.2,
            "v10m": np.mean(era5_bucket[ts]["v10m"], axis=0) - 0.1,
            "wind_ms": np.mean(era5_bucket[ts]["wind_ms"], axis=0) + 0.25,
            "t2m_c": np.mean(era5_bucket[ts]["t2m_c"], axis=0) - 0.4,
            "rh_pct": np.mean(era5_bucket[ts]["rh_pct"], axis=0) + 1.5,
            "vpd_kpa": np.mean(era5_bucket[ts]["vpd_kpa"], axis=0) - 0.1,
            "ffwi": np.mean(era5_bucket[ts]["ffwi"], axis=0) + 1.0,
        }
        for ts in times
    }
    hrrr_ver = verify_ensemble_against_hrrr(
        era5_bucket, hrrr_mock, lat_2d, lon_2d, land_mask_2d=land_mask
    )
    assert hrrr_ver["status"] == "verified"
    assert hrrr_ver["overall"]["wind_ms"]["rmse"] == pytest.approx(0.25, abs=1e-3)
    assert hrrr_ver["overall"]["wind_ms"]["crps"] is not None
    assert hrrr_ver["overall"]["vector_wind"]["vector_rmse_ms"] is not None
    assert hrrr_ver["overall"]["vector_wind"]["dir_mae_deg"] is not None
    assert {"full_norcal", "land_only", "santa_cruz_mountains"}.issubset(hrrr_ver["strata"].keys())

    st_ver = verify_ensemble_against_stations(
        era5_bucket, lat_2d, lon_2d, loaded_st, dfmc_by_time=reloaded.dfmc_10h_era5_corrdiff
    )
    assert st_ver["status"] == "verified"
    assert st_ver["n_stations"] == 2
    assert {"mountain_raws", "airport_asos"}.issubset(st_ver["strata"].keys())
    assert st_ver["strata"]["mountain_raws"]["dfmc_10h_pct"]["n_valid"] == 1

    wirc_mock = {ts: reloaded.dfmc_10h_era5_corrdiff[ts] + 0.5 for ts in times}
    wirc_ver = verify_fuel_drying_against_wirc(
        reloaded.dfmc_10h_era5_corrdiff, lat_2d, lon_2d, wirc_mock, lat_2d, lon_2d
    )
    assert wirc_ver["status"] == "verified"
    assert wirc_ver["overall"]["rmse"] == pytest.approx(0.5, abs=1e-3)

    # Full execute(context) run
    outdir = tmp_path / "out"
    ctx = create_local_context(
        params={
            "precomputed_ensemble_npz": str(npz_path),
            "stations_parquet_path": str(st_parquet),
            "vector_stride": 4,
            "seed": 42,
        },
        workdir=outdir,
    )
    res = execute(ctx)
    assert res.ok, res.message

    expected = {
        "earth2_corrdiff_wind_fwi_3km.tif",
        "earth2_fuel_drying_3km.tif",
        "earth2_ensemble_vectors.parquet",
        "earth2_verification_scorecard.json",
        "provenance.json",
        "trace.json",
    }
    staged = {a.name for a in ctx.output.artifacts}
    assert expected == staged

    with rasterio.open(outdir / "earth2_corrdiff_wind_fwi_3km.tif") as src:
        assert src.count == 10
        assert str(src.crs) == "EPSG:4326"
    with rasterio.open(outdir / "earth2_fuel_drying_3km.tif") as src:
        assert src.count == 4

    vec_gdf = gpd.read_parquet(outdir / "earth2_ensemble_vectors.parquet")
    assert len(vec_gdf) > 0
    assert {
        "wind_mean_ms",
        "wind_p90_ms",
        "ffwi_mean",
        "dfmc_10h_pct",
        "marine_layer_inversion_c",
        "llj_wind_shear_ms",
    }.issubset(vec_gdf.columns)

    sc = json.loads((outdir / "earth2_verification_scorecard.json").read_text(encoding="utf-8"))
    assert sc["station_verification"]["era5_corrdiff"]["status"] == "verified"
    assert "boundary_layer_3d_summary" in sc


def test_sample_grid_at_points_idw() -> None:
    lats = np.linspace(36.0, 38.0, 11)
    lons = np.linspace(-123.0, -121.0, 11)
    lon2d, lat2d = np.meshgrid(lons, lats)
    field = 2.0 * lat2d + 0.5 * lon2d
    sampled = sample_grid_at_points(lat2d, lon2d, field, [37.0, 37.5], [-122.0, -121.5], k_neighbors=4)
    assert sampled[0] == pytest.approx(2.0 * 37.0 + 0.5 * (-122.0), abs=1e-4)
    assert sampled[1] == pytest.approx(2.0 * 37.5 + 0.5 * (-121.5), abs=1e-4)


def test_earth2_pack_hygiene() -> None:
    pack_dir = REPO_ROOT / "packs" / "earth2_fire_weather"
    scrubbed_account = "5851" + "92672263"
    forbidden = ("es" + "ri", "arc" + "gis pro")
    for p in sorted(pack_dir.rglob("*")):
        if p.is_file() and p.suffix in {".py", ".json"}:
            txt = p.read_text(encoding="utf-8")
            assert scrubbed_account not in txt, f"Hardcoded AWS account ID in {p}"
            low = txt.lower()
            for tok in forbidden:
                assert tok not in low, f"Forbidden vendor token {tok!r} in {p}"
