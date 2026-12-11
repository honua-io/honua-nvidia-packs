"""Unit & GP Pack contract tests for HECO Maui PSPS concurrent-criteria evaluator,
surgical sectionalizing engine, patrol safety gate, and PUC Docket 2025-0156 receipt.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import geopandas as gpd
import rasterio

from packs.common.contract import BROKER_MAX_TOTAL_BYTES, create_local_context
from packs.maui_psps_risk.sectionalizer import (
    build_patrol_segments,
    build_puc_compliance_receipt,
    build_representative_maui_grid,
    compute_energization,
    compute_surgical_sectionalizing,
    evaluate_concurrent_criteria,
    evaluate_patrol_gate,
    verify_puc_receipt_hash,
)
from packs.maui_psps_risk.tool import execute

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. HECO PUC Docket 2025-0156 Concurrent 3-Factor Criteria Tests
# ---------------------------------------------------------------------------


def test_concurrent_criteria_breach_requires_all_three_factors() -> None:
    # Exact boundary for breach: gust >= 45.0, rh < 45.0, fuel >= 65.0
    breach = evaluate_concurrent_criteria(45.0, 44.9, 65.0, gust_mph_ground=27.0)
    assert breach.status == "breach"
    assert breach.gustMet and breach.rhMet and breach.fuelMet
    assert breach.factorsMet == 3
    assert breach.poleGroundDeltaMph == 18.0
    assert breach.riskScore >= 80.0

    # Missing wind gust (44.9 < 45.0) -> watch, NOT breach
    no_gust = evaluate_concurrent_criteria(44.9, 25.0, 85.0)
    assert no_gust.status == "watch"
    assert no_gust.factorsMet == 2

    # Missing RH (45.0 is NOT strictly < 45.0) -> watch, NOT breach
    no_rh = evaluate_concurrent_criteria(62.0, 45.0, 85.0)
    assert no_rh.status == "watch"
    assert no_rh.factorsMet == 2

    # Missing fuel curing (64.9 < 65.0) -> watch, NOT breach
    no_fuel = evaluate_concurrent_criteria(62.0, 25.0, 64.9)
    assert no_fuel.status == "watch"
    assert no_fuel.factorsMet == 2


def test_concurrent_criteria_watch_and_normal_boundaries() -> None:
    # Secondary watch rule: gust >= 35.0 AND rh < 50.0 even when fuel is green
    watch_wind_rh = evaluate_concurrent_criteria(35.0, 49.9, 30.0)
    assert watch_wind_rh.status == "watch"
    assert watch_wind_rh.factorsMet == 0

    # High wind alone with humid air & green fuel -> normal
    wind_only = evaluate_concurrent_criteria(52.0, 65.0, 40.0)
    assert wind_only.status == "normal"
    assert wind_only.factorsMet == 1

    # Dry fuel alone with calm humid trades -> normal
    fuel_only = evaluate_concurrent_criteria(18.0, 62.0, 78.0)
    assert fuel_only.status == "normal"
    assert fuel_only.factorsMet == 1

    # Typical Maui trade-wind day -> normal
    normal = evaluate_concurrent_criteria(24.0, 60.0, 48.0)
    assert normal.status == "normal"
    assert normal.factorsMet == 0


# ---------------------------------------------------------------------------
# 2. Circuit Graph Reachability & Surgical Sectionalizing Tests
# ---------------------------------------------------------------------------


def test_surgical_sectionalizing_strictly_beats_full_zone_and_preserves_water_pumps() -> None:
    grid = build_representative_maui_grid(red_flag=True)
    report = compute_surgical_sectionalizing(grid)

    full_zone = report["fullZone"]
    surgical = report["surgical"]
    savings = report["savings"]

    # Safety invariant: 100% of breached spans MUST be isolated by surgical plan
    assert surgical["breachSpanCount"] > 0
    assert surgical["unmitigatedBreachCount"] == 0
    assert surgical["allBreachesMitigated"] is True

    # Surgical must dramatically reduce impacted TMKs, customers & patrol miles
    assert surgical["impactedTmks"] < full_zone["impactedTmks"]
    assert savings["savedTmks"] == full_zone["impactedTmks"] - surgical["impactedTmks"]
    assert savings["savedPct"] > 60.0
    assert savings["patrolMilesSaved"] > 0.0

    # 5 of 6 Maui DWS water pumps preserved (only the upper Olinda ridge pump is de-energized)
    assert surgical["totalWaterPumps"] == 6
    assert surgical["waterPumpsPreserved"] == 5
    assert surgical["waterPumpsImpacted"] == 1
    assert full_zone["waterPumpsImpacted"] == 6
    assert savings["waterPumpsSaved"] == 5

    # Exact 4 ridge sectionalizing switches opened (WM-SW-01, WM-SW-02, UC-SW-01, UC-SW-02); CS stays closed!
    opened = set(savings["recommendedSwitchOpens"])
    assert opened == {"WM-SW-01", "WM-SW-02", "UC-SW-01", "UC-SW-02"}
    assert "CS-SW-01" not in opened


def test_interactive_switch_toggle_recalculates_reachability() -> None:
    grid = build_representative_maui_grid(red_flag=True)
    report = compute_surgical_sectionalizing(grid)
    states = dict(report["surgical"]["switchStates"])

    # Closing one ridge switch (WM-SW-01) re-energizes breached West Maui ridge spans!
    states_closed = dict(states)
    states_closed["WM-SW-01"] = "closed"
    sim_closed = compute_energization(grid, switch_states=states_closed)
    assert sim_closed["unmitigatedBreachCount"] == 2
    assert sim_closed["allBreachesMitigated"] is False
    assert sim_closed["impactedTmks"] < report["surgical"]["impactedTmks"]

    # Opening CS-SW-01 unnecessarily de-energizes Central-South spans & raises impacted TMKs
    states_extra = dict(states)
    states_extra["CS-SW-01"] = "open"
    sim_extra = compute_energization(grid, switch_states=states_extra)
    assert sim_extra["impactedTmks"] > report["surgical"]["impactedTmks"]


# ---------------------------------------------------------------------------
# 3. Post-Event Patrol & Re-Energization Hard Safety Gate Tests
# ---------------------------------------------------------------------------


def test_patrol_reenergization_hard_safety_gate() -> None:
    grid = build_representative_maui_grid(red_flag=True)
    report = compute_surgical_sectionalizing(grid)
    de_spans = set(report["surgical"]["deenergizedSpanIds"])

    # 68% patrolled, winds calm (27.5 mph) -> MUST stay LOCKED because segments remain uninspected
    segments = build_patrol_segments(
        grid["spans"],
        de_spans,
        cleared_fraction=0.68,
        max_wind_override_mph=27.5,
    )
    assert len(segments) >= 3
    locked_patrol = evaluate_patrol_gate(segments, current_max_gust_mph=27.5)
    assert locked_patrol["canReenergize"] is False
    assert locked_patrol["allSegmentsCleared"] is False
    assert locked_patrol["weatherCleared"] is True
    assert len(locked_patrol["blockingReasons"]) >= 1

    # Mark all segments cleared, but wind gust is at/above 35.0 mph -> MUST stay LOCKED!
    all_cleared = [dict(s, status="cleared", maxWindMph=35.0) for s in segments]
    locked_wind = evaluate_patrol_gate(all_cleared, current_max_gust_mph=35.0)
    assert locked_wind["canReenergize"] is False
    assert locked_wind["allSegmentsCleared"] is True
    assert locked_wind["weatherCleared"] is False

    # All segments cleared AND winds strictly < 35.0 mph (28.0 mph) -> UNLOCKED!
    safe_cleared = [dict(s, status="cleared", maxWindMph=28.0) for s in segments]
    unlocked = evaluate_patrol_gate(safe_cleared, current_max_gust_mph=28.0)
    assert unlocked["canReenergize"] is True
    assert unlocked["pctComplete"] == 100.0
    assert unlocked["blockingReasons"] == []


# ---------------------------------------------------------------------------
# 4. Immutable PUC Docket 2025-0156 Compliance Receipt Tests
# ---------------------------------------------------------------------------


def test_puc_compliance_receipt_immutability_and_fields() -> None:
    grid = build_representative_maui_grid(red_flag=True)
    sect = compute_surgical_sectionalizing(grid)
    receipt = build_puc_compliance_receipt(
        scenario_id="downslope_red_flag_48h",
        scenario_label="Downslope Red-Flag Event (48-Hr)",
        spans=grid["spans"],
        sectionalizing=sect,
        forecast_hour=18,
    )

    assert receipt["schemaVersion"] == "honua.heco.puc_receipt.v1"
    assert receipt["docketNumber"] == "2025-0156"
    assert receipt["decisionOrder"] == "Decision & Order No. 42228"
    assert len(receipt["receiptSha256"]) == 64
    assert verify_puc_receipt_hash(receipt) is True

    # MCP governance tool chain present
    tools = [s["tool"] for s in receipt["governance"]["mcpProposal"]["toolChain"]]
    assert tools == ["honua_dry_run_plan", "honua_start_process", "honua_propose_psps_action"]

    # Pole-vs-ground speedup highlight populated
    hl = receipt["poleVsGroundDeltaSummary"]["highlightSpan"]
    assert hl is not None and hl["deltaMph"] > 20.0

    # Tampering invalidates canonical SHA-256 receipt digest
    tampered = copy.deepcopy(receipt)
    tampered["concurrentCriteriaEvaluation"]["breachSpanCount"] = 0
    assert verify_puc_receipt_hash(tampered) is False


# ---------------------------------------------------------------------------
# 5. Honua GP Pack End-to-End Contract (`packs.maui_psps_risk.tool:execute`)
# ---------------------------------------------------------------------------


def test_maui_psps_gp_pack_execute_contract_offline(tmp_path: Path) -> None:
    workdir = tmp_path / "psps_out"
    ctx = create_local_context(
        params={
            "scenario_id": "downslope_red_flag_48h",
            "scenario_label": "Maui Downslope Red-Flag 48h",
            "forecast_hour": 18,
            "use_live_feeds": False,
        },
        workdir=workdir,
    )

    res = execute(ctx)
    assert res.ok, res.message

    expected_artifacts = {
        "psps_spans.parquet",
        "psps_impacted_parcels.parquet",
        "psps_gust_preview.tif",
        "sectionalizing_options.json",
        "puc_compliance_receipt.json",
        "trace.json",
        "provenance.json",
    }
    assert {a.name for a in ctx.output.artifacts} == expected_artifacts
    assert 0 < ctx.output.total_bytes < BROKER_MAX_TOTAL_BYTES

    # Verify GeoParquet spans
    spans_gdf = gpd.read_parquet(workdir / "psps_spans.parquet")
    assert len(spans_gdf) >= 16
    assert {
        "span_id",
        "feeder_id",
        "zone_id",
        "gust_mph_pole",
        "gust_mph_ground",
        "pole_ground_delta_mph",
        "rh_pct",
        "fuel_curing",
        "psps_status",
        "energized_full_zone",
        "energized_surgical",
        "job_id",
        "attempt_id",
        "trace_step_ref",
    }.issubset(spans_gdf.columns)
    assert (spans_gdf["psps_status"] == "breach").any()
    # Every breach span must be de-energized under surgical plan
    breached_rows = spans_gdf[spans_gdf["psps_status"] == "breach"]
    assert not breached_rows["energized_surgical"].any()

    # Verify impacted parcels GeoParquet
    parcels_gdf = gpd.read_parquet(workdir / "psps_impacted_parcels.parquet")
    assert len(parcels_gdf) > 0
    assert bool(parcels_gdf["saved_by_surgical"].any()) is True
    assert bool(parcels_gdf["critical_facility_flag"].any()) is True

    # Verify gust preview LZW tiled GeoTIFF (COG)
    with rasterio.open(workdir / "psps_gust_preview.tif") as src:
        assert src.crs.to_epsg() == 4326
        assert src.count == 1
        assert src.compression.name.lower() == "lzw"
        assert src.profile.get("tiled") is True
        arr = src.read(1)
        assert int(arr.max()) > 50

    # Verify sectionalizing options & PUC compliance receipt
    opts = json.loads((workdir / "sectionalizing_options.json").read_text(encoding="utf-8"))
    assert opts["savings"]["savedTmks"] > 0
    assert opts["savings"]["waterPumpsPreserved"] == 5

    receipt = json.loads((workdir / "puc_compliance_receipt.json").read_text(encoding="utf-8"))
    assert verify_puc_receipt_hash(receipt) is True

    # Verify 3-layer drill-down trace & provenance SHA-256 receipts
    trace = json.loads((workdir / "trace.json").read_text(encoding="utf-8"))
    assert trace["schemaVersion"] == "honua.gp.trace.v1"
    assert trace["processId"] == "honua.utility.maui_psps_risk"
    assert len(trace["steps"]) == 4

    prov = json.loads((workdir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["schemaVersion"] == "honua.gp.provenance.v1"
    for art in (
        "psps_spans.parquet",
        "psps_impacted_parcels.parquet",
        "psps_gust_preview.tif",
        "sectionalizing_options.json",
        "puc_compliance_receipt.json",
        "trace.json",
    ):
        assert len(prov["artifacts"][art]["sha256"]) == 64


# ---------------------------------------------------------------------------
# 6. Zero Forbidden Proprietary Tokens Guard
# ---------------------------------------------------------------------------


def test_maui_psps_pack_manifest_contract() -> None:
    manifest_path = REPO_ROOT / "packs" / "maui_psps_risk" / "pack.json"
    if not manifest_path.is_file():
        return
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["schemaVersion"] == "honua.gp.pack.v1"
    assert data["processId"] == "honua.utility.maui_psps_risk"
    assert data["ogcProcessId"] == "honua.utility.maui_psps_risk"
    assert data["gpServerTaskName"] == "MauiPspsRisk"
    assert data["entrypoint"] == "packs.maui_psps_risk.tool:execute"
    assert data["runtimeProfile"] == "cpu"
    assert data["resources"]["gpuCount"] == 0
    assert {o["name"] for o in data["outputs"]} == {
        "psps_spans.parquet",
        "psps_impacted_parcels.parquet",
        "psps_gust_preview.tif",
        "sectionalizing_options.json",
        "puc_compliance_receipt.json",
        "provenance.json",
        "trace.json",
    }


def test_real_exported_psps_scenarios_and_pack_run(tmp_path: Path) -> None:
    data_dir = REPO_ROOT / "poc" / "psps-console" / "public" / "data"
    scenarios_path = data_dir / "psps_scenarios.json"
    grid_path = data_dir / "maui_grid_base.json"
    weather_path = data_dir / "maui_fire_weather.json"
    terrain_path = data_dir / "maui_terrain.json"
    if not scenarios_path.is_file():
        return

    doc = json.loads(scenarios_path.read_text(encoding="utf-8"))
    assert doc["schemaVersion"] == "honua.heco.psps_scenarios.v1"
    assert set(doc["scenarios"].keys()) == {
        "live_maui_today",
        "downslope_red_flag_48h",
        "post_event_patrol",
    }

    # Check all 3 scenarios have 48-hour timelines, 3D wind fields, and valid PUC receipts
    for sid, sc in doc["scenarios"].items():
        assert len(sc["timeline"]) == 48, sid
        w3d = sc["wind3d"]
        assert w3d["nx"] == 48 and w3d["ny"] == 32 and len(w3d["levelsAglM"]) == 3
        expected_len = 3 * 32 * 48
        assert len(w3d["uMph"]) == expected_len
        assert len(w3d["vMph"]) == expected_len
        assert len(w3d["speedMph"]) == expected_len
        assert verify_puc_receipt_hash(sc["pucComplianceReceipt"]) is True

    # Red-flag scenario: dramatic surgical savings, 0 unmitigated breaches, 5/6 water pumps preserved
    rf = doc["scenarios"]["downslope_red_flag_48h"]
    assert rf["sectionalizing"]["surgical"]["unmitigatedBreachCount"] == 0
    assert rf["sectionalizing"]["savings"]["savedPct"] >= 70.0
    assert rf["sectionalizing"]["savings"]["waterPumpsPreserved"] == 5
    assert rf["sectionalizing"]["savings"]["totalWaterPumps"] == 6

    # Post-event patrol: locked initially, all 3 modes represented, unlocks when all cleared
    pe = doc["scenarios"]["post_event_patrol"]
    assert pe["patrolGate"]["canReenergize"] is False
    modes = {s["mode"] for s in pe["patrolSegments"]}
    assert modes == {"ground", "drone", "helicopter"}
    all_cleared = [dict(s, status="cleared") for s in pe["patrolSegments"]]
    unlocked = evaluate_patrol_gate(all_cleared, current_max_gust_mph=pe["patrolGate"]["currentMaxGustMph"])
    assert unlocked["canReenergize"] is True

    # Execute GP pack against real exported Maui grid + live fire weather
    if grid_path.is_file() and weather_path.is_file() and terrain_path.is_file():
        workdir = tmp_path / "real_maui_pack"
        ctx = create_local_context(
            params={
                "scenario": "live_maui_today",
                "grid_base_path": str(grid_path),
                "fire_weather_path": str(weather_path),
                "terrain_json_path": str(terrain_path),
                "use_live_feeds": False,
            },
            workdir=workdir,
        )
        res = execute(ctx)
        assert res.ok, res.message
        assert 0 < ctx.output.total_bytes < BROKER_MAX_TOTAL_BYTES


def test_zero_forbidden_proprietary_tokens_in_owned_files() -> None:
    forbidden = "es" + "ri"
    owned_paths = [
        REPO_ROOT / "packs" / "maui_psps_risk" / "sectionalizer.py",
        REPO_ROOT / "packs" / "maui_psps_risk" / "tool.py",
        REPO_ROOT / "poc" / "psps_2026" / "seed_psps.py",
        REPO_ROOT / "tests" / "test_maui_psps_sectionalizer.py",
    ]
    for path in owned_paths:
        if path.is_file():
            text = path.read_text(encoding="utf-8").lower()
            assert forbidden not in text, f"Forbidden token found in {path}"
