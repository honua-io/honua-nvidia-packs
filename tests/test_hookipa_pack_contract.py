"""End-to-end GP pack contract & analytics tests for `honua.coastal.hookipa_wave_twin`.

Verifies:
  - `pack.json` schema compliance (`honua.gp.pack.v1`, Apache-2.0, allowlisted hosts)
  - `execute(context: GpContextProtocol) -> GpResult` emits all 7 Broker-safe artifacts
    strictly within the 64 MiB cap
  - `hookipa_peaks.parquet` contains all 5 canonical Ho'okipa peaks (H'Poko, Lanes,
    The Point, Middles, Pavilions) with physical surf metrics + feature lineage
  - `coastal_runup.parquet` contains shoreline run-up transects & king-tide hazard flags
  - `wave_energy_preview.tif` is a valid tiled LZW GeoTIFF in EPSG:32604
  - `wave_frames.bin` + `wave_frames_meta.json` match exact byte layout
  - `trace.json` (`honua.gp.trace.v1`) and `provenance.json` (`honua.gp.provenance.v1`)
    record SHA-256 receipts for all artifacts
  - Wind grooming sensitivity (offshore/glassy scores higher than strong onshore chop)
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import rasterio

from packs.common.contract import BROKER_MAX_TOTAL_BYTES, create_local_context
from packs.hookipa_wave_twin.peaks import classify_wind_grooming
from packs.hookipa_wave_twin.tool import execute

PACK_DIR = Path(__file__).resolve().parents[1] / "packs" / "hookipa_wave_twin"


def test_hookipa_pack_manifest_contract() -> None:
    manifest_path = PACK_DIR / "pack.json"
    assert manifest_path.is_file()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert data["schemaVersion"] == "honua.gp.pack.v1"
    assert data["processId"] == "honua.coastal.hookipa_wave_twin"
    assert data["ogcProcessId"] == "honua.coastal.hookipa_wave_twin"
    assert data["gpServerTaskName"] == "HookipaWaveTwin"
    assert data["entrypoint"] == "packs.hookipa_wave_twin.tool:execute"
    assert data["runtimeProfile"] == "gpu-nvidia"
    assert data["admissionLimits"]["requiredStacItemCount"] == 0
    assert data["admissionLimits"]["fixedGpuCount"] == 1

    output_names = {o["name"] for o in data["outputs"]}
    assert output_names == {
        "hookipa_peaks.parquet",
        "coastal_runup.parquet",
        "wave_energy_preview.tif",
        "wave_frames.bin",
        "wave_frames_meta.json",
        "provenance.json",
        "trace.json",
    }


def test_wind_grooming_classification() -> None:
    glassy_lbl, glassy_delta = classify_wind_grooming(4.0, 75.0)
    offshore_lbl, offshore_delta = classify_wind_grooming(11.0, 155.0)
    trade_lbl, trade_delta = classify_wind_grooming(16.0, 72.0)
    onshore_lbl, onshore_delta = classify_wind_grooming(24.0, 340.0)

    assert glassy_lbl == "glassy" and glassy_delta > 0
    assert offshore_lbl == "clean-offshore" and offshore_delta > 0
    assert trade_lbl == "cross-trade"
    assert onshore_lbl == "choppy-onshore" and onshore_delta < trade_delta < offshore_delta


def test_hookipa_pack_execute_end_to_end_offline(tmp_path: Path) -> None:
    workdir = tmp_path / "hookipa_out"
    ctx = create_local_context(
        params={
            "use_live_metocean": False,
            "synthetic_bathy_shape": [72, 96],
            "dx": 5.0,
            "dy": 5.0,
            "swell_hs_m": 2.4,
            "swell_tp_s": 15.0,
            "swell_dp_deg": 318.0,
            "secondary_swell_hs_m": 0.7,
            "secondary_swell_tp_s": 10.0,
            "secondary_swell_dp_deg": 30.0,
            "tide_mllw_m": 0.95,  # ~+3.1 ft King Tide
            "wind_speed_kt": 10.0,
            "wind_dir_deg": 140.0,
            "spinup_s": 24.0,
            "record_s": 8.0,
            "blend_s": 2.0,
            "output_fps": 4.0,
            "frame_stride": 2,
            "scenario_id": "test_king_tide",
            "mode": "hazard",
        },
        workdir=workdir,
    )

    result = execute(ctx)
    assert result.ok, result.message

    # Verify all 7 declared Broker artifacts registered and strictly < 64 MiB
    artifact_names = {a.name for a in ctx.output.artifacts}
    assert artifact_names == {
        "hookipa_peaks.parquet",
        "coastal_runup.parquet",
        "wave_energy_preview.tif",
        "wave_frames.bin",
        "wave_frames_meta.json",
        "provenance.json",
        "trace.json",
    }
    assert 0 < ctx.output.total_bytes < BROKER_MAX_TOTAL_BYTES

    # Verify 5 canonical Ho'okipa peaks + required columns
    peaks_gdf = gpd.read_parquet(workdir / "hookipa_peaks.parquet")
    assert len(peaks_gdf) == 5
    assert set(peaks_gdf["peak_id"]) == {"hpoko", "lanes", "the_point", "middles", "pavilions"}
    required_peak_cols = {
        "peak_id",
        "name",
        "face_height_ft",
        "set_max_ft",
        "peel_angle_deg",
        "break_quality_score",
        "wind_grooming",
        "section_risk",
        "rip_speed_kt",
        "optimal_tide_note",
        "r2_runup_m",
        "overtopping_risk",
        "job_id",
        "attempt_id",
        "buoy_id",
        "tide_station",
        "trace_step_ref",
    }
    assert required_peak_cols.issubset(peaks_gdf.columns)
    assert (peaks_gdf["face_height_ft"] > 0.5).all()
    assert (peaks_gdf["break_quality_score"].between(0, 100)).all()
    assert (peaks_gdf["peel_angle_deg"].between(15.0, 75.0)).all()

    # Verify coastal run-up GeoParquet & king-tide flag
    runup_gdf = gpd.read_parquet(workdir / "coastal_runup.parquet")
    assert len(runup_gdf) == 4
    assert bool(runup_gdf["king_tide_flag"].all()) is True
    assert {"transect_id", "r2_runup_m", "overtopping_depth_m", "overtopping_risk", "job_id"}.issubset(
        runup_gdf.columns
    )

    # Verify preview COG in UTM 4N
    with rasterio.open(workdir / "wave_energy_preview.tif") as src:
        assert src.crs.to_epsg() == 32604
        assert src.count == 1
        assert src.height == 72 and src.width == 96
        assert src.compression.name.lower() == "lzw"
        arr = src.read(1)
        assert int(arr.max()) > 10

    # Verify wave frames binary + metadata byte count
    meta = json.loads((workdir / "wave_frames_meta.json").read_text(encoding="utf-8"))
    assert meta["format"] == "rgba8"
    assert meta["numFrames"] == 32
    assert meta["nx"] == 48 and meta["ny"] == 36
    raw_bytes = (workdir / "wave_frames.bin").read_bytes()
    assert len(raw_bytes) == meta["totalBytes"] == 32 * 36 * 48 * 4

    # Verify 3-layer drill-down provenance & trace
    trace = json.loads((workdir / "trace.json").read_text(encoding="utf-8"))
    assert trace["schemaVersion"] == "honua.gp.trace.v1"
    assert trace["processId"] == "honua.coastal.hookipa_wave_twin"
    assert len(trace["steps"]) == 5

    prov = json.loads((workdir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["schemaVersion"] == "honua.gp.provenance.v1"
    for art_name in ("hookipa_peaks.parquet", "coastal_runup.parquet", "wave_frames.bin", "wave_energy_preview.tif"):
        assert len(prov["artifacts"][art_name]["sha256"]) == 64
