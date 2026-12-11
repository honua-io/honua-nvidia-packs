"""Tests for Maui PSPS terrain, USGS ortho, open grid, fire-weather, 3D Venturi wind, and Sentinel-2 fuel curing."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import rasterio

from packs.common.netguard import OutboundUrlRejectedError, validate_outbound_https_url
from packs.maui_psps_risk.fire_weather import (
    MAUI_FIRE_WEATHER_ALLOWED_HOSTS,
    PACIOOS_WRF_HI_BASE_URL,
    WIND3D_LEVELS_M_AGL,
    WIND3D_NX,
    WIND3D_NY,
    compute_span_fire_weather,
    compute_vpd_kpa,
    compute_wind3d_field,
    fetch_earth2_fire_weather_outlook,
)
from packs.maui_psps_risk.fuel_curing import (
    ELEMENT84_STAC_SEARCH_URL,
    FUEL_GRID_NX,
    FUEL_GRID_NY,
    SENTINEL2_ALLOWED_HOSTS,
    classify_fuel_curing,
    compute_curing_indices,
)
from packs.maui_psps_risk.grid_ingest import (
    COPERNICUS_GLO30_MAUI_URLS,
    HONUA_MAUI_TMK_OGC_URL,
    MAUI_BBOX,
    MAUI_GRID_ALLOWED_HOSTS,
    NOAA_CUDEM_MAUI_TILE_URLS,
    USGS_IMAGERY_EXPORT_URL,
    MauiTerrainSpec,
    _fill_nans_nearest,
    compute_terrain_derivatives,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = REPO_ROOT / "packs" / "maui_psps_risk"
DATA_DIR = REPO_ROOT / "poc" / "psps-console" / "public" / "data"
FORBIDDEN_TOKEN = "es" + "ri"


def test_maui_psps_pack_manifest_schema() -> None:
    manifest_path = PACK_DIR / "pack.json"
    assert manifest_path.is_file()
    raw = manifest_path.read_text(encoding="utf-8")
    assert FORBIDDEN_TOKEN not in raw.lower()
    data = json.loads(raw)

    assert data["schemaVersion"] == "honua.gp.pack.v1"
    assert data["processId"] == "honua.utility.maui_psps_risk"
    assert data["ogcProcessId"] == "honua.utility.maui_psps_risk"
    assert data["gpServerTaskName"] == "MauiPspsRisk"
    assert data["skillName"] == "honua-maui-psps-risk"
    assert data["runtimeProfile"] == "cpu"
    assert data["executionKind"] == "Job"
    assert "Async" in data["supportedExecutionModes"]
    assert "Protocol" in data["supportedEntryPoints"]
    assert data["entrypoint"] == "packs.maui_psps_risk.tool:execute"
    assert data["resources"]["gpuCount"] == 0

    limits = data["admissionLimits"]
    assert limits["fixedGpuCount"] == 0
    assert limits["requiredStacItemCount"] == 0
    assert limits["maxForecastHours"] >= 48

    allowed = set(data["allowedOutboundHosts"])
    assert "tiles.maps.eox.at" not in allowed
    assert {
        "copernicus-dem-30m.s3.amazonaws.com",
        "noaa-nos-coastal-lidar-pds.s3.amazonaws.com",
        "basemap.nationalmap.gov",
        "pae-paha.pacioos.hawaii.edu",
        "earth-search.aws.element84.com",
        "sentinel-cogs.s3.us-west-2.amazonaws.com",
        "demo.honua.io",
    }.issubset(allowed)

    output_names = {o["name"] for o in data["outputs"]}
    assert {
        "psps_spans.parquet",
        "psps_impacted_parcels.parquet",
        "psps_gust_preview.tif",
        "sectionalizing_options.json",
        "puc_compliance_receipt.json",
        "provenance.json",
        "trace.json",
    }.issubset(output_names)


def test_netguard_enforces_maui_psps_allowlists() -> None:
    for url in (
        COPERNICUS_GLO30_MAUI_URLS[0],
        NOAA_CUDEM_MAUI_TILE_URLS[0],
        USGS_IMAGERY_EXPORT_URL,
        HONUA_MAUI_TMK_OGC_URL,
    ):
        assert (
            validate_outbound_https_url(
                url, allowed_hosts=MAUI_GRID_ALLOWED_HOSTS, resolve_dns=False
            )
            == url
        )

    assert (
        validate_outbound_https_url(
            PACIOOS_WRF_HI_BASE_URL,
            allowed_hosts=MAUI_FIRE_WEATHER_ALLOWED_HOSTS,
            resolve_dns=False,
        )
        == PACIOOS_WRF_HI_BASE_URL
    )
    assert (
        validate_outbound_https_url(
            ELEMENT84_STAC_SEARCH_URL,
            allowed_hosts=SENTINEL2_ALLOWED_HOSTS,
            resolve_dns=False,
        )
        == ELEMENT84_STAC_SEARCH_URL
    )

    all_allowed = (
        MAUI_GRID_ALLOWED_HOSTS + MAUI_FIRE_WEATHER_ALLOWED_HOSTS + SENTINEL2_ALLOWED_HOSTS
    )
    for bad in (
        "http://pae-paha.pacioos.hawaii.edu/thredds/dodsC/wrf_hi/file.ncd",
        "https://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/internal",
        "https://untrusted.example.com/grid.json",
    ):
        with pytest.raises(OutboundUrlRejectedError):
            validate_outbound_https_url(bad, allowed_hosts=all_allowed, resolve_dns=False)


def test_maui_psps_entrypoints_respect_honua_allowed_stac_hosts_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HONUA_ALLOWED_STAC_HOSTS must override default hosts in build_maui_grid_base & build_maui_fire_weather."""
    import urllib.request

    from packs.maui_psps_risk.fire_weather import build_maui_fire_weather
    from packs.maui_psps_risk.grid_ingest import build_maui_grid_base

    # Guard against any real socket/HTTP call if allowlist check were bypassed
    def _fail_if_opened(*args, **kwargs):  # noqa: ANN001, ANN002
        raise AssertionError("Outbound HTTP request should have been rejected by HONUA_ALLOWED_STAC_HOSTS")

    monkeypatch.setattr(urllib.request, "build_opener", _fail_if_opened)
    monkeypatch.setenv("HONUA_ALLOWED_STAC_HOSTS", "only-operator-approved.example.com")

    spec = MauiTerrainSpec(nx=16, ny=12)
    elev = np.full((spec.ny, spec.nx), 120.0, dtype=np.float32)

    grid_doc = build_maui_grid_base(
        elev,
        spec,
        query_live_osm=True,
        query_live_tmks=True,
    )
    assert grid_doc["provenance"]["osm"]["status"] == "verified_maui_corridor_fallback"
    assert "not in the allowed" in (grid_doc["provenance"]["osm"].get("fallbackReason") or "")
    assert grid_doc["summary"]["liveTmkCircuitsQueried"] == 0
    assert grid_doc["provenance"]["tmkStatus"] == "fallback"

    fw_doc = build_maui_fire_weather(
        elev,
        grid_doc["spans"][:2],
        spec,
        use_live_wrf=True,
    )
    assert fw_doc["pacioosWrf"]["status"] == "fallback"
    assert "not in the allowed" in (fw_doc["pacioosWrf"].get("fallbackReason") or "")


def test_terrain_spec_coordinates_and_nan_filler() -> None:
    spec = MauiTerrainSpec()
    assert spec.bbox == MAUI_BBOX
    assert math.isclose(spec.lon_to_col(spec.west), 0.0, abs_tol=1e-9)
    assert math.isclose(spec.lon_to_col(spec.east), spec.nx - 1, abs_tol=1e-9)
    assert math.isclose(spec.lat_to_row(spec.north), 0.0, abs_tol=1e-9)
    assert math.isclose(spec.lat_to_row(spec.south), spec.ny - 1, abs_tol=1e-9)

    for col, row in [(0.0, 0.0), (119.5, 79.5), (239.0, 159.0)]:
        lon = spec.col_to_lon(col)
        lat = spec.row_to_lat(row)
        assert math.isclose(spec.lon_to_col(lon), col, abs_tol=1e-6)
        assert math.isclose(spec.lat_to_row(lat), row, abs_tol=1e-6)

    arr = np.array([[10.0, np.nan, 30.0], [20.0, np.nan, 40.0], [30.0, 40.0, 50.0]], dtype=np.float32)
    filled = _fill_nans_nearest(arr)
    assert np.isfinite(filled).all()
    assert 15.0 <= float(filled[0, 1]) <= 30.0


def test_topographic_speedup_and_wind3d_physics() -> None:
    spec = MauiTerrainSpec(nx=40, ny=30)
    # Synthetic West Maui + Haleakalā twin-peak test surface
    xx, yy = np.meshgrid(
        np.linspace(spec.west, spec.east, spec.nx),
        np.linspace(spec.north, spec.south, spec.ny),
    )
    elev = (
        1600.0 * np.exp(-(((xx + 156.58) / 0.06) ** 2 + ((yy - 20.89) / 0.06) ** 2))
        + 2900.0 * np.exp(-(((xx + 156.25) / 0.09) ** 2 + ((yy - 20.72) / 0.08) ** 2))
    ).astype(np.float32)
    slope, aspect, exposure = compute_terrain_derivatives(elev, spec)
    assert slope.shape == elev.shape
    assert np.isfinite(slope).all() and np.isfinite(aspect).all()
    assert float(exposure.min()) >= 0.0 and float(exposure.max()) <= 1.0

    # Compare elevated ridge lateral span vs coastal trunk span under strong ENE downslope flow
    spans = [
        {
            "id": "TEST-COAST",
            "circuitId": "WM-01",
            "zoneId": "WM",
            "midLon": -156.68,
            "midLat": 20.88,
            "elevationM": 18.0,
            "groundElevationM": 15.0,
            "slopeDeg": 2.0,
            "aspectDeg": 255.0,
            "ridgeExposure": 0.12,
            "segmentRole": "coastal_trunk",
        },
        {
            "id": "TEST-RIDGE",
            "circuitId": "WM-01",
            "zoneId": "WM",
            "midLon": -156.64,
            "midLat": 20.89,
            "elevationM": 460.0,
            "groundElevationM": 15.0,
            "slopeDeg": 18.0,
            "aspectDeg": 255.0,
            "ridgeExposure": 0.82,
            "segmentRole": "ridge_lateral",
        },
    ]
    fw = compute_span_fire_weather(
        spans,
        synoptic_u_ms=-12.5,
        synoptic_v_ms=-3.5,
        base_rh_pct=34.0,
        base_temp_c=27.0,
        downslope_amplification=1.35,
    )
    coast, ridge = fw[0], fw[1]
    assert ridge["gustMphPole"] > coast["gustMphPole"] + 15.0
    assert ridge["gustMphPole"] > ridge["gustMphGround"] + 10.0
    assert ridge["rhPct"] < coast["rhPct"]
    assert compute_vpd_kpa(28.0, 28.0) > compute_vpd_kpa(24.0, 75.0)

    w3d = compute_wind3d_field(
        elev, spec, synoptic_u_ms=-12.0, synoptic_v_ms=-3.5, nx=12, ny=8, levels_m_agl=(25, 120, 350)
    )
    expected_len = 3 * 8 * 12
    assert len(w3d["uMs"]) == expected_len
    assert len(w3d["vMs"]) == expected_len
    assert len(w3d["wMs"]) == expected_len
    assert len(w3d["speedMph"]) == expected_len
    assert w3d["maxSpeedMph"] > 35.0


def test_sentinel2_fuel_curing_and_earth2_outlook() -> None:
    # Dry cured grass vs moist lush rainforest reflectance signatures
    red = np.array([[0.18, 0.04]], dtype=np.float32)
    nir = np.array([[0.28, 0.46]], dtype=np.float32)
    swir16 = np.array([[0.32, 0.14]], dtype=np.float32)
    swir22 = np.array([[0.25, 0.07]], dtype=np.float32)
    ndvi, ndmi, nbr, curing = compute_curing_indices(red, nir, swir16, swir22)
    assert float(curing[0, 0]) >= 65.0  # Dry cured grass
    assert float(curing[0, 1]) < 45.0   # Lush moist forest
    assert float(ndmi[0, 0]) < float(ndmi[0, 1])
    assert classify_fuel_curing(78.0) == "Critical Cured"
    assert classify_fuel_curing(30.0) == "Moist / Green"

    outlook = fetch_earth2_fire_weather_outlook(
        wrf_forecast=[
            {"hoursFromNow": 0.0, "uMs": -8.0, "vMs": -2.5, "pressureHpa": 1016.0, "tempC": 25.0, "rhPct": 58.0},
            {"hoursFromNow": 48.0, "uMs": -10.5, "vMs": -3.2, "pressureHpa": 1018.0, "tempC": 26.0, "rhPct": 44.0},
        ],
        init_time=datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc),
        prefer_earth2studio=False,
    )
    assert outlook["schemaVersion"] == "honua.maui_psps.earth2_outlook.v1"
    assert outlook["horizonDays"] == 15
    assert len(outlook["steps"]) == 31
    assert outlook["steps"][0]["leadHours"] == 0
    assert outlook["steps"][-1]["leadHours"] == 360


@pytest.mark.skipif(
    not (
        (DATA_DIR / "maui_terrain.json").is_file()
        and (DATA_DIR / "maui_terrain.bin").is_file()
        and (DATA_DIR / "maui_ortho.jpg").is_file()
    ),
    reason="Seeded Maui PSPS terrain/ortho binaries not present in clean checkout (gitignored).",
)
def test_exported_maui_terrain_and_ortho_artifacts() -> None:
    terrain_json = DATA_DIR / "maui_terrain.json"
    terrain_bin = DATA_DIR / "maui_terrain.bin"
    ortho_jpg = DATA_DIR / "maui_ortho.jpg"

    assert terrain_json.is_file(), f"Missing {terrain_json}"
    assert terrain_bin.is_file(), f"Missing {terrain_bin}"
    assert ortho_jpg.is_file(), f"Missing {ortho_jpg}"

    raw_meta = terrain_json.read_text(encoding="utf-8")
    assert FORBIDDEN_TOKEN not in raw_meta.lower()
    meta = json.loads(raw_meta)

    assert meta["schemaVersion"] == "honua.maui_psps.terrain.v1"
    assert meta["bbox"] == list(MAUI_BBOX)
    assert (meta["nx"], meta["ny"]) == (240, 160)
    assert meta["rowOrder"] == "north_to_south"
    assert meta["westMauiMaxM"] >= 1650.0
    assert meta["haleakalaMaxM"] >= 2950.0

    raw_bin = terrain_bin.read_bytes()
    assert len(raw_bin) == 240 * 160 * 4
    assert hashlib.sha256(raw_bin).hexdigest() == meta["binaryFormat"]["sha256"]

    elev = np.frombuffer(raw_bin, dtype="<f4").reshape((160, 240))
    assert np.isfinite(elev).all(), "Terrain binary contains NaN/Inf"
    assert float(elev.min()) >= 0.0
    assert float(elev.max()) >= 2950.0

    ortho_bytes = ortho_jpg.read_bytes()
    assert len(ortho_bytes) > 50_000
    assert hashlib.sha256(ortho_bytes).hexdigest() == meta["orthophoto"]["sha256"]
    with rasterio.open(ortho_jpg) as ds:
        assert ds.count == 3
        assert (ds.width, ds.height) == (1600, 1066)
        assert float(ds.read().std()) > 15.0


@pytest.mark.skipif(
    not (DATA_DIR / "maui_grid_base.json").is_file(),
    reason="Seeded Maui PSPS grid artifact not present in clean checkout (gitignored).",
)
def test_exported_maui_grid_base_artifact() -> None:
    grid_path = DATA_DIR / "maui_grid_base.json"
    assert grid_path.is_file(), f"Missing {grid_path}"
    raw = grid_path.read_text(encoding="utf-8")
    assert FORBIDDEN_TOKEN not in raw.lower()
    data = json.loads(raw)

    assert data["schemaVersion"] == "honua.maui_psps.grid.v1"
    zones = {z["id"] for z in data["zones"]}
    assert zones == {"WM", "UC", "CS"}

    circuits = {c["id"] for c in data["circuits"]}
    assert circuits == {
        "WM-01", "WM-02", "WM-03", "WM-04",
        "UC-01", "UC-02", "UC-03",
        "CS-01", "CS-02",
    }

    spans = data["spans"]
    assert 100 <= len(spans) <= 240
    for sp in spans:
        assert sp["elevationM"] >= 0.0
        assert math.isfinite(sp["slopeDeg"])
        assert 0.0 <= sp["ridgeExposure"] <= 1.0
        assert sp["lengthMiles"] > 0.0
        assert sp["tmkCount"] >= 0

    ridge_switches = [sw for sw in data["switches"] if sw["role"] == "ridge_sectionalizer"]
    assert len(ridge_switches) >= 9
    assert all(sw["isSwitch"] is True and len(sw["controlsSpanIds"]) >= 4 for sw in ridge_switches)

    # Real Maui TMK parcels & critical facilities
    assert data["summary"]["totalTmkParcels"] > 15_000
    assets = data["criticalAssets"]
    water_pumps = [a for a in assets if a["category"] == "water_pump"]
    hospitals = [a for a in assets if a["category"] == "hospital"]
    shelters = [a for a in assets if a["category"] == "shelter"]
    assert len(water_pumps) >= 6
    assert len(hospitals) >= 2
    assert len(shelters) >= 3


@pytest.mark.skipif(
    not (
        (DATA_DIR / "maui_fire_weather.json").is_file()
        and (DATA_DIR / "maui_grid_base.json").is_file()
    ),
    reason="Seeded Maui PSPS fire-weather artifact not present in clean checkout (gitignored).",
)
def test_exported_maui_fire_weather_and_fuel_artifact() -> None:
    fw_path = DATA_DIR / "maui_fire_weather.json"
    grid_path = DATA_DIR / "maui_grid_base.json"
    assert fw_path.is_file(), f"Missing {fw_path}"
    raw = fw_path.read_text(encoding="utf-8")
    assert FORBIDDEN_TOKEN not in raw.lower()

    fw = json.loads(raw)
    grid = json.loads(grid_path.read_text(encoding="utf-8"))

    assert fw["schemaVersion"] == "honua.maui_psps.fire_weather.v1"
    assert len(fw["spanWeather"]) == len(grid["spans"])
    for row in fw["spanWeather"]:
        assert row["gustMphPole"] >= row["gustMphGround"]
        assert 5.0 <= row["rhPct"] <= 100.0
        assert 0.0 <= row["fuelCuring"] <= 100.0

    w3d = fw["wind3d"]
    assert (w3d["nx"], w3d["ny"]) == (WIND3D_NX, WIND3D_NY)
    assert w3d["levelsM"] == list(WIND3D_LEVELS_M_AGL)
    n_cells = len(WIND3D_LEVELS_M_AGL) * WIND3D_NY * WIND3D_NX
    assert len(w3d["uMs"]) == n_cells
    assert len(w3d["vMs"]) == n_cells
    assert len(w3d["wMs"]) == n_cells
    assert len(w3d["speedMph"]) == n_cells
    assert w3d["maxSpeedMph"] > 5.0

    e2 = fw["earth2Outlook"]
    assert e2["horizonDays"] == 15
    assert len(e2["steps"]) >= 30

    fc = fw["fuelCuring"]
    assert len(fc["spanFuel"]) == len(grid["spans"])
    assert (fc["fuelGrid"]["nx"], fc["fuelGrid"]["ny"]) == (FUEL_GRID_NX, FUEL_GRID_NY)
    assert len(fc["fuelGrid"]["values"]) == FUEL_GRID_NX * FUEL_GRID_NY


def test_no_forbidden_vendor_references_in_owned_files() -> None:
    owned_files = [
        PACK_DIR / "__init__.py",
        PACK_DIR / "pack.json",
        PACK_DIR / "grid_ingest.py",
        PACK_DIR / "fire_weather.py",
        PACK_DIR / "fuel_curing.py",
        Path(__file__),
    ]
    for path in owned_files:
        text = path.read_text(encoding="utf-8").lower()
        assert FORBIDDEN_TOKEN not in text, f"Forbidden token found in {path}"
