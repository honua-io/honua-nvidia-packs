"""Tests for Hoʻokipa bathymetry, orthophoto, live metocean, Earth-2 outlook, and pack.json."""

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
from packs.hookipa_wave_twin.bathymetry import (
    CUDEM_HAWAII_TILE_URL,
    HOOKIPA_BATHY_ALLOWED_HOSTS,
    USGS_IMAGERY_EXPORT_URL,
    HookipaGridSpec,
    _fill_nans_nearest,
    grid_to_utm,
    grid_to_wgs84,
    utm_to_grid,
    wgs84_to_grid,
)
from packs.hookipa_wave_twin.earth2_wind import fetch_earth2_wind_outlook
from packs.hookipa_wave_twin.metocean import (
    CDIP_187_BASE_URL,
    HOOKIPA_METOCEAN_ALLOWED_HOSTS,
    NOAA_COOPS_DATAGETTER_URL,
    PACIOOS_SWAN_MAUI_BASE_URL,
    PACIOOS_WRF_HI_BASE_URL,
    _extract_swell_partitions,
    parse_opendap_ascii,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = REPO_ROOT / "packs" / "hookipa_wave_twin"
DATA_DIR = REPO_ROOT / "poc" / "hookipa-viewer" / "public" / "data"
FORBIDDEN_TOKEN = "es" + "ri"


def test_hookipa_pack_manifest_schema() -> None:
    manifest_path = PACK_DIR / "pack.json"
    assert manifest_path.is_file()
    raw = manifest_path.read_text(encoding="utf-8")
    assert FORBIDDEN_TOKEN not in raw.lower()
    data = json.loads(raw)

    assert data["schemaVersion"] == "honua.gp.pack.v1"
    assert data["processId"] == "honua.coastal.hookipa_wave_twin"
    assert data["ogcProcessId"] == "honua.coastal.hookipa_wave_twin"
    assert data["gpServerTaskName"] == "HookipaWaveTwin"
    assert data["skillName"] == "honua-hookipa-wave-twin"
    assert data["runtimeProfile"] == "gpu-nvidia"
    assert data["executionKind"] == "Job"
    assert "Async" in data["supportedExecutionModes"]
    assert "Protocol" in data["supportedEntryPoints"]
    assert data["entrypoint"] == "packs.hookipa_wave_twin.tool:execute"

    limits = data["admissionLimits"]
    assert limits["requiredStacItemCount"] == 0
    assert limits["fixedGpuCount"] == 1
    assert limits["maxTimeoutSeconds"] == 900
    assert limits["maxForecastHours"] >= 24

    allowed = set(data["allowedOutboundHosts"])
    assert set(HOOKIPA_BATHY_ALLOWED_HOSTS).issubset(allowed)
    assert {
        "thredds.cdip.ucsd.edu",
        "pae-paha.pacioos.hawaii.edu",
        "api.tidesandcurrents.noaa.gov",
    }.issubset(allowed)

    output_names = {o["name"] for o in data["outputs"]}
    assert {
        "hookipa_peaks.parquet",
        "coastal_runup.parquet",
        "wave_energy_preview.tif",
        "wave_frames.bin",
        "wave_frames_meta.json",
        "provenance.json",
        "trace.json",
    }.issubset(output_names)


def test_netguard_enforces_hookipa_allowlists() -> None:
    for url in (CUDEM_HAWAII_TILE_URL, USGS_IMAGERY_EXPORT_URL):
        assert (
            validate_outbound_https_url(
                url, allowed_hosts=HOOKIPA_BATHY_ALLOWED_HOSTS, resolve_dns=False
            )
            == url
        )

    for url in (
        CDIP_187_BASE_URL,
        PACIOOS_SWAN_MAUI_BASE_URL,
        PACIOOS_WRF_HI_BASE_URL,
        NOAA_COOPS_DATAGETTER_URL,
    ):
        assert (
            validate_outbound_https_url(
                url, allowed_hosts=HOOKIPA_METOCEAN_ALLOWED_HOSTS, resolve_dns=False
            )
            == url
        )

    bad_urls = [
        "http://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/realtime/187p1_rt.nc",
        "https://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/internal",
        "https://untrusted.example.com/dem.tif",
    ]
    for bad in bad_urls:
        with pytest.raises(OutboundUrlRejectedError):
            validate_outbound_https_url(
                bad,
                allowed_hosts=HOOKIPA_BATHY_ALLOWED_HOSTS + HOOKIPA_METOCEAN_ALLOWED_HOSTS,
                resolve_dns=False,
            )


def test_hookipa_grid_spec_orthogonality_and_roundtrip() -> None:
    spec = HookipaGridSpec()
    ux, uy = spec.axis_x_utm
    vx, vy = spec.axis_y_utm
    assert math.isclose(math.hypot(ux, uy), 1.0, abs_tol=1e-9)
    assert math.isclose(math.hypot(vx, vy), 1.0, abs_tol=1e-9)
    assert math.isclose(ux * vx + uy * vy, 0.0, abs_tol=1e-9)
    # Offshore normal (-axis_y) points NNW (~334 deg)
    assert 300.0 <= spec.shore_normal_azimuth_deg <= 355.0

    for gx, gy in [(0.0, 0.0), (160.0, 120.0), (319.5, 239.5)]:
        e, n = grid_to_utm(spec, gx, gy)
        rx, ry = utm_to_grid(spec, e, n)
        assert math.isclose(rx, gx, abs_tol=1e-6)
        assert math.isclose(ry, gy, abs_tol=1e-6)

        lon, lat = grid_to_wgs84(spec, gx, gy)
        rx2, ry2 = wgs84_to_grid(spec, lon, lat)
        assert math.isclose(rx2, gx, abs_tol=1e-4)
        assert math.isclose(ry2, gy, abs_tol=1e-4)

    corners = spec.corners_wgs84()
    assert set(corners.keys()) == {"nw", "ne", "se", "sw"}
    assert corners["nw"]["lat"] > corners["sw"]["lat"]
    assert corners["ne"]["lon"] > corners["nw"]["lon"]


def test_fill_nans_nearest_eliminates_missing_cells() -> None:
    arr = np.array([[1.0, np.nan, 3.0], [2.0, np.nan, 4.0], [3.0, 4.0, 5.0]], dtype=np.float32)
    filled = _fill_nans_nearest(arr)
    assert np.isfinite(filled).all()
    assert filled[0, 1] > 1.0 and filled[0, 1] < 3.5


def test_parse_opendap_ascii_and_swell_partitions() -> None:
    sample = """Dataset {
    Float32 waveHs[waveTime = 2];
} sample;
---------------------------------------------
waveHs[2]
1.85, 2.12

waveEnergyDensity.waveEnergyDensity[1][4]
[0], 0.1, 4.5, 0.2, 3.2
"""
    parsed = parse_opendap_ascii(sample)
    assert parsed["waveHs"] == pytest.approx([1.85, 2.12])
    assert len(parsed["waveEnergyDensity"]) == 1

    freqs = [0.05, 0.0625, 0.075, 0.10, 0.125, 0.15]
    bws = [0.01, 0.01, 0.01, 0.015, 0.02, 0.02]
    energy = [0.4, 8.0, 1.0, 0.2, 5.5, 0.5]
    dirs = [320.0, 322.0, 325.0, 40.0, 65.0, 70.0]
    parts = _extract_swell_partitions(freqs, bws, energy, dirs)
    assert len(parts) == 2
    assert parts[0]["tpS"] == pytest.approx(16.0, abs=0.2)
    assert parts[1]["tpS"] == pytest.approx(8.0, abs=0.2)
    assert sum(p["energyFraction"] for p in parts) == pytest.approx(1.0, abs=0.01)


def test_earth2_wind_outlook_schema_and_fallback() -> None:
    wrf_mock = [
        {"hoursFromNow": 0.0, "uMs": -7.5, "vMs": -2.0, "pressureHpa": 1015.0},
        {"hoursFromNow": 24.0, "uMs": -8.2, "vMs": -2.4, "pressureHpa": 1014.5},
        {"hoursFromNow": 72.0, "uMs": -6.0, "vMs": -1.8, "pressureHpa": 1016.2},
    ]
    outlook = fetch_earth2_wind_outlook(
        wrf_forecast=wrf_mock,
        init_time=datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc),
        prefer_earth2studio=False,
    )
    assert outlook["schemaVersion"] == "honua.hookipa.earth2_outlook.v1"
    assert outlook["horizonDays"] == 15
    assert outlook["mode"] == "live_gfs_pacioos_synoptic_fallback"
    assert len(outlook["steps"]) == 31  # 0..360h at 12h steps
    assert outlook["steps"][0]["leadHours"] == 0
    assert outlook["steps"][-1]["leadHours"] == 360
    for step in outlook["steps"]:
        assert 0.0 <= step["mauiFromDirDeg"] < 360.0
        assert step["mauiWindKt"] >= 0.0
        assert step["northPacificMaxFetchKt"] > 0.0


@pytest.mark.skipif(
    not (
        (DATA_DIR / "hookipa_grid.json").is_file()
        and (DATA_DIR / "hookipa_bathy.bin").is_file()
        and (DATA_DIR / "hookipa_ortho.jpg").is_file()
    ),
    reason="Seeded Hoʻokipa demo binaries not present in clean checkout (gitignored).",
)
def test_exported_hookipa_bathy_grid_and_ortho_artifacts() -> None:
    grid_path = DATA_DIR / "hookipa_grid.json"
    bathy_path = DATA_DIR / "hookipa_bathy.bin"
    ortho_path = DATA_DIR / "hookipa_ortho.jpg"

    assert grid_path.is_file(), f"Missing {grid_path}"
    assert bathy_path.is_file(), f"Missing {bathy_path}"
    assert ortho_path.is_file(), f"Missing {ortho_path}"

    raw_grid = grid_path.read_text(encoding="utf-8")
    assert FORBIDDEN_TOKEN not in raw_grid.lower()
    grid = json.loads(raw_grid)

    nx, ny = grid["nx"], grid["ny"]
    assert (nx, ny) == (320, 240)
    assert grid["dx"] == 5.0 and grid["dy"] == 5.0
    assert grid["utmEpsg"] == 32604
    assert set(grid["cornersWgs84"].keys()) == {"nw", "ne", "se", "sw"}

    bathy_bytes = bathy_path.read_bytes()
    assert len(bathy_bytes) == nx * ny * 4
    assert hashlib.sha256(bathy_bytes).hexdigest() == grid["binaryFormat"]["sha256"]

    elev = np.frombuffer(bathy_bytes, dtype="<f4").reshape((ny, nx))
    assert np.isfinite(elev).all(), "Bathymetry contains NaN/Inf!"
    # Real Hoʻokipa elevation verification
    assert float(elev[0, :].min()) < -15.0, "Offshore north boundary must be deeper than -15 m"
    assert float(elev[0, :].mean()) < -15.0
    shallow_reef = (elev >= -4.0) & (elev <= -0.5)
    assert shallow_reef.mean() > 0.05, "Expected shallow Hoʻokipa reef shelves (-4..-0.5 m)"
    assert float(elev.max()) > 10.0, "Expected Hoʻokipa coastal bluff > +10 m"
    assert float(elev[-1, :].mean()) > 10.0, "South boundary should be onshore coastal bluff"

    # Orthophoto verification
    ortho_bytes = ortho_path.read_bytes()
    assert len(ortho_bytes) > 40_000
    assert hashlib.sha256(ortho_bytes).hexdigest() == grid["orthophoto"]["sha256"]
    with rasterio.open(ortho_path) as ds:
        assert ds.count == 3
        assert (ds.width, ds.height) == (4096, 3072)
        rgb = ds.read()
        assert float(rgb.std()) > 15.0, "Orthophoto appears blank or constant"


@pytest.mark.skipif(
    not (DATA_DIR / "hookipa_metocean.json").is_file(),
    reason="Seeded Hoʻokipa metocean artifact not present in clean checkout (gitignored).",
)
def test_exported_hookipa_metocean_artifact() -> None:
    met_path = DATA_DIR / "hookipa_metocean.json"
    assert met_path.is_file(), f"Missing {met_path}"
    raw = met_path.read_text(encoding="utf-8")
    assert FORBIDDEN_TOKEN not in raw.lower()
    data = json.loads(raw)

    assert data["schemaVersion"] == "honua.hookipa.metocean.v1"
    buoy = data["liveBuoy"]
    assert buoy["stationId"] == "187"
    assert 0.1 < buoy["hsM"] < 15.0
    assert 3.0 < buoy["tpS"] < 28.0
    assert 0.0 <= buoy["dpDeg"] < 360.0
    assert len(buoy["spectrum"]["frequenciesHz"]) == 64

    tide = data["tide"]
    assert tide["stationId"] == "1615680"
    assert len(tide["predictions"]) >= 96

    swan = data["waveForecast"]
    assert len(swan["steps"]) == 40
    assert "tideMllwM" in swan["steps"][0]
    assert "windSpeedKt" in swan["steps"][0]

    wind = data["localWind"]
    assert len(wind["forecast"]) >= 16
    venturi = wind["mauiVenturiGrid"]
    assert len(venturi["lats"]) >= 5
    assert len(venturi["lons"]) >= 5
    assert venturi["maxVenturiKt"] > 0.0

    e2 = data["earth2Outlook"]
    assert e2["horizonDays"] == 15
    assert len(e2["steps"]) >= 30


def test_no_forbidden_vendor_references_in_owned_files() -> None:
    owned_files = [
        PACK_DIR / "__init__.py",
        PACK_DIR / "pack.json",
        PACK_DIR / "bathymetry.py",
        PACK_DIR / "metocean.py",
        PACK_DIR / "earth2_wind.py",
        Path(__file__),
    ]
    for path in owned_files:
        text = path.read_text(encoding="utf-8").lower()
        assert FORBIDDEN_TOKEN not in text, f"Forbidden token found in {path}"
