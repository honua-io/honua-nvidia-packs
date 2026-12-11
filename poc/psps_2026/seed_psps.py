#!/usr/bin/env python3
"""Generate all 3 real-data HECO Maui PSPS scenarios for the 3D Operations Console.

Reads real exported Maui base datasets from `poc/psps-console/public/data/`:
  - `maui_terrain.bin` + `maui_terrain.json` (real Maui 240x160 DEM)
  - `maui_grid_base.json` (real OSM corridors, demo switches, live Maui TMKs, critical assets)
  - `maui_fire_weather.json` (live PacIOOS 3 km WRF, Earth-2 15-day outlook, Sentinel-2 fuel curing)

Runs the HECO PUC Docket 2025-0156 concurrent-criteria evaluator, surgical
sectionalizing graph engine, post-event patrol safety gate, and 3D multi-altitude
Venturi/downslope wind field model across 3 scenarios:
  1. `live_maui_today`        — Real live PacIOOS 3 km WRF + Sentinel-2 + Earth-2 today
  2. `downslope_red_flag_48h` — 48-hr Maui Downslope Red-Flag Event (55-68 mph ridge pole gusts
                                vs 26-32 mph coastal neighborhoods, RH ~26%, cured dry grass;
                                dramatic surgical sectionalizing savings preserving water pumps)
  3. `post_event_patrol`      — Winds subsiding to 22-31 mph, ~68% of de-energized circuit miles
                                patrolled via ground/heli/drone, interactive final segments ready
                                to clear and unlock Safe Re-Energization

Exports `poc/psps-console/public/data/psps_scenarios.json`.

100% Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from packs.common.provenance import sha256_file
from packs.maui_psps_risk.fire_weather import (
    MS_TO_MPH,
    compute_span_fire_weather,
    compute_wind3d_field,
)
from packs.maui_psps_risk.grid_ingest import MauiTerrainSpec
from packs.maui_psps_risk.sectionalizer import (
    M_TO_FT,
    build_patrol_segments,
    build_puc_compliance_receipt,
    compute_energization,
    compute_surgical_sectionalizing,
    evaluate_patrol_gate,
    evaluate_spans,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "poc" / "psps-console" / "public" / "data"

ZONE_NAMES = {
    "WM": "West Maui",
    "UC": "Upcountry Maui",
    "CS": "Central–South Venturi",
}


def _load_terrain(data_dir: Path) -> tuple[np.ndarray, dict[str, Any], MauiTerrainSpec]:
    meta_path = data_dir / "maui_terrain.json"
    bin_path = data_dir / "maui_terrain.bin"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    nx = int(meta["nx"])
    ny = int(meta["ny"])
    elev = np.fromfile(bin_path, dtype="<f4").reshape((ny, nx)).astype(np.float32)
    bbox = meta.get("bbox") or meta.get("bboxWgs84") or [-156.71, 20.68, -156.18, 21.02]
    spec = MauiTerrainSpec(
        west=float(bbox[0]),
        south=float(bbox[1]),
        east=float(bbox[2]),
        north=float(bbox[3]),
        nx=nx,
        ny=ny,
    )
    meta = dict(meta)
    meta.setdefault("demSha256", sha256_file(bin_path))
    return elev, meta, spec


def _convert_wind3d_to_console_mph(wind3d_raw: dict[str, Any]) -> dict[str, Any]:
    """Convert `compute_wind3d_field` output (m/s u/v/w + mph speed) to console mph schema."""
    nx = int(wind3d_raw["nx"])
    ny = int(wind3d_raw["ny"])
    levels = [int(v) for v in (wind3d_raw.get("levelsAglM") or wind3d_raw.get("levelsM") or [25, 120, 350])]

    if "uMph" in wind3d_raw and "vMph" in wind3d_raw:
        u_mph = [round(float(v), 2) for v in wind3d_raw["uMph"]]
        v_mph = [round(float(v), 2) for v in wind3d_raw["vMph"]]
        w_mph = [round(float(v), 2) for v in (wind3d_raw.get("wMph") or [0.0] * len(u_mph))]
    else:
        u_mph = [round(float(v) * MS_TO_MPH, 2) for v in wind3d_raw["uMs"]]
        v_mph = [round(float(v) * MS_TO_MPH, 2) for v in wind3d_raw["vMs"]]
        w_mph = [round(float(v) * MS_TO_MPH, 2) for v in (wind3d_raw.get("wMs") or [0.0] * len(u_mph))]

    speed_mph = [round(float(v), 1) for v in wind3d_raw["speedMph"]]
    return {
        "schemaVersion": "honua.maui_psps.wind3d.v1",
        "nx": nx,
        "ny": ny,
        "bbox": list(wind3d_raw["bbox"]),
        "levelsAglM": levels,
        "levelsM": levels,
        "rowOrder": str(wind3d_raw.get("rowOrder", "north_to_south")),
        "units": "mph",
        "maxSpeedMph": round(float(max(speed_mph, default=0.0)), 1),
        "venturiPeakMph": round(float(wind3d_raw.get("venturiPeakMph", 0.0)), 1),
        "uMph": u_mph,
        "vMph": v_mph,
        "wMph": w_mph,
        "speedMph": speed_mph,
    }


def _extract_fuel_map(fire_weather: dict[str, Any]) -> tuple[dict[str, float], list[str], str]:
    """Return `(span_id -> fuel_curing, sentinel2_stac_ids, fuel_status)`."""
    fuel_map: dict[str, float] = {}
    stac_ids: list[str] = []
    status = "climatic_prior"

    fc_doc = fire_weather.get("fuelCuring") or fire_weather.get("fuel_curing")
    if isinstance(fc_doc, dict):
        status = str(fc_doc.get("status", status))
        if fc_doc.get("stacItemId"):
            stac_ids.append(str(fc_doc["stacItemId"]))
        for item in fc_doc.get("spanFuel") or []:
            if isinstance(item, dict) and item.get("spanId"):
                fuel_map[str(item["spanId"])] = float(item.get("fuelCuring", 55.0))

    # Also inspect spanWeather if fuelCuring is embedded there
    for item in fire_weather.get("spanWeather") or []:
        if isinstance(item, dict) and item.get("spanId") and item.get("fuelCuring") is not None:
            fuel_map.setdefault(str(item["spanId"]), float(item["fuelCuring"]))

    if not stac_ids:
        prov = fire_weather.get("provenance") or {}
        if prov.get("sentinel2StacId"):
            stac_ids.append(str(prov["sentinel2StacId"]))
        elif isinstance(prov.get("sentinel2StacIds"), list) and prov["sentinel2StacIds"]:
            stac_ids.extend(str(s) for s in prov["sentinel2StacIds"])
        else:
            stac_ids.append("S2A_MSIL2A_MAUI_CORRIDOR_LATEST")

    return fuel_map, stac_ids, status


def _adapt_span_for_console(sp: dict[str, Any], idx: int) -> dict[str, Any]:
    """Ensure every span carries both console (`types.ts`) and engine fields cleanly."""
    elev_m = float(sp.get("elevationM", sp.get("elevM", 40.0)))
    ground_elev_m = float(sp.get("groundElevationM", min(elev_m, 25.0)))
    is_ridge = bool(sp.get("segmentRole") == "ridge_lateral" or sp.get("isRidgeSpan") or elev_m >= 240.0)
    cid = str(sp.get("circuitId") or sp.get("feederId") or "WM-01")
    zid = str(sp.get("zoneId") or cid.split("-")[0])
    coords = sp.get("coords") or sp.get("coordinates") or []
    coords_2d = [[round(float(p[0]), 6), round(float(p[1]), 6)] for p in coords if len(p) >= 2]

    role_label = "Ridge Lateral" if is_ridge else "Coastal Trunk"
    name = str(sp.get("name") or f"{cid} {role_label} Span {idx + 1}")

    out = dict(sp)
    out.update(
        {
            "id": str(sp["id"]),
            "circuitId": cid,
            "feederId": cid,
            "zoneId": zid,
            "name": name,
            "coords": coords_2d,
            "elevM": round(elev_m, 1),
            "elevationM": round(elev_m, 1),
            "poleElevFt": int(round((elev_m + 18.0) * M_TO_FT)),
            "groundElevFt": int(round(max(12.0, ground_elev_m * M_TO_FT))),
            "slopeDeg": round(float(sp.get("slopeDeg", 8.0)), 1),
            "voltageKv": float(sp.get("voltageKv", 69.0)),
            "lengthMiles": round(float(sp.get("lengthMiles", 0.35)), 3),
            "tmkCount": int(sp.get("tmkCount", 0)),
            "customerCount": int(sp.get("customerCount", sp.get("customerEstimate", 0))),
            "isRidgeSpan": is_ridge,
            "upstreamSwitchId": sp.get("upstreamSwitchId"),
            "gustMphPole": round(float(sp.get("gustMphPole", 20.0)), 1),
            "gustMphGround": round(float(sp.get("gustMphGround", 14.0)), 1),
            "poleGroundDeltaMph": round(
                float(sp.get("gustMphPole", 20.0)) - float(sp.get("gustMphGround", 14.0)), 1
            ),
            "rhPct": round(float(sp.get("rhPct", 55.0)), 1),
            "fuelCuring": round(float(sp.get("fuelCuring", 55.0)), 1),
            "windDirFromDeg": round(float(sp.get("windDirFromDeg", 65.0)), 1),
        }
    )
    return out


def _adapt_switches_for_console(
    grid: dict[str, Any],
    sectionalizing: dict[str, Any],
) -> list[dict[str, Any]]:
    """Enrich switches with surgicalState, isolatesSpanIds, preservesTmks & preservesWaterPumps."""
    surgical_open = set(sectionalizing["surgical"]["openSwitches"])
    full_zone_tmks = int(sectionalizing["fullZone"]["impactedTmks"])
    surgical_tmks = int(sectionalizing["surgical"]["impactedTmks"])
    all_spans = {s["id"]: s for s in grid["spans"]}
    assets_by_span: dict[str, list[dict[str, Any]]] = {}
    for a in grid.get("criticalAssets") or []:
        sid = str(a.get("spanId", ""))
        if sid:
            assets_by_span.setdefault(sid, []).append(a)

    out: list[dict[str, Any]] = []
    for sw in grid.get("switches") or []:
        sw_id = str(sw["id"])
        cid = str(sw.get("circuitId") or sw.get("feederId") or "WM-01")
        zid = str(sw.get("zoneId") or cid.split("-")[0])
        role = str(sw.get("role", "recloser")).lower()
        kind = "breaker" if "breaker" in role else ("sectionalizer" if "section" in role else "recloser")
        controls = [str(x) for x in (sw.get("controlsSpanIds") or sw.get("isolatesSpanIds") or [])]

        # Compute trunk TMKs & water pumps preserved on this circuit when opening this ridge switch
        # instead of tripping the feeder head breaker!
        circuit_spans = [s for s in all_spans.values() if str(s.get("circuitId", s.get("feederId"))) == cid]
        controls_set = set(controls)
        preserved_spans = [s for s in circuit_spans if s["id"] not in controls_set]
        preserves_tmks = sum(int(s.get("tmkCount", 0)) for s in preserved_spans)
        preserves_pumps = sum(
            1
            for s in preserved_spans
            for a in assets_by_span.get(s["id"], [])
            if str(a.get("category", a.get("type", ""))).lower() == "water_pump"
        )

        is_surgical_open = sw_id in surgical_open
        out.append(
            {
                "id": sw_id,
                "name": str(sw.get("name", sw_id)),
                "circuitId": cid,
                "feederId": cid,
                "zoneId": zid,
                "nodeId": sw.get("nodeId"),
                "role": role,
                "kind": kind,
                "lon": round(float(sw.get("lon", -156.60)), 6),
                "lat": round(float(sw.get("lat", 20.86)), 6),
                "elevM": round(float(sw.get("elevationM", sw.get("elevM", 120.0))), 1),
                "defaultState": "closed",
                "surgicalState": "open" if is_surgical_open else "closed",
                "isolatesSpanIds": controls,
                "controlsSpanIds": controls,
                "preservesTmks": preserves_tmks if kind != "breaker" else 0,
                "preservesWaterPumps": preserves_pumps if kind != "breaker" else 0,
                "note": (
                    f"Isolates {len(controls)} ridge span(s); preserves {preserves_tmks:,} coastal TMKs"
                    + (f" & {preserves_pumps} water pump(s)" if preserves_pumps else "")
                    if kind != "breaker"
                    else f"Substation head breaker — opens entire {cid} circuit ({len(controls)} spans)"
                ),
            }
        )
    void_unused = (full_zone_tmks, surgical_tmks)
    del void_unused
    return out


def _adapt_circuits_for_console(grid: dict[str, Any]) -> list[dict[str, Any]]:
    spans = grid.get("spans") or []
    out: list[dict[str, Any]] = []
    for c in grid.get("circuits") or []:
        cid = str(c["id"])
        zid = str(c["zoneId"])
        cspans = [s for s in spans if str(s.get("circuitId", s.get("feederId"))) == cid]
        mid_span = cspans[len(cspans) // 2] if cspans else None
        mid_coords = (mid_span.get("coords") if mid_span else None) or [[-156.60, 20.86]]
        mid_pt = mid_coords[len(mid_coords) // 2]
        out.append(
            {
                "id": cid,
                "name": str(c.get("name", cid)),
                "shortName": str(c.get("shortName", cid)),
                "zoneId": zid,
                "zoneName": ZONE_NAMES.get(zid, zid),
                "substationId": str(c.get("substationId", f"SUB-{zid}")),
                "voltageKv": float(c.get("voltageKv", 69.0)),
                "totalMiles": round(float(c.get("totalMiles", sum(float(s.get("lengthMiles", 0.0)) for s in cspans))), 2),
                "totalTmks": int(c.get("tmkCount", sum(int(s.get("tmkCount", 0)) for s in cspans))),
                "isDemoTopology": True,
                "focusLon": round(float(mid_pt[0]), 6),
                "focusLat": round(float(mid_pt[1]), 6),
            }
        )
    return out


def _adapt_assets_for_console(
    grid: dict[str, Any],
    sectionalizing: dict[str, Any],
) -> list[dict[str, Any]]:
    surgical_de = set(sectionalizing["surgical"]["deenergizedSpanIds"])
    out: list[dict[str, Any]] = []

    # Include substations as critical asset beacons too
    for sub in grid.get("substations") or []:
        out.append(
            {
                "id": str(sub["id"]),
                "name": str(sub.get("name", sub["id"])),
                "kind": "substation",
                "type": "substation",
                "zoneId": str(sub.get("zoneId", "WM")),
                "circuitId": str((sub.get("circuitIds") or ["WM-01"])[0]) if isinstance(sub.get("circuitIds"), list) and sub.get("circuitIds") else f"{sub.get('zoneId', 'WM')}-01",
                "spanId": None,
                "lon": round(float(sub.get("lon", -156.60)), 6),
                "lat": round(float(sub.get("lat", 20.86)), 6),
                "elevM": round(float(sub.get("elevationM", sub.get("elevM", 25.0))), 1),
                "backupPowerHrs": 72,
                "protectedBySurgical": True,
                "detail": str(sub.get("note", "HECO Maui Electric substation source node")),
            }
        )

    for a in grid.get("criticalAssets") or []:
        raw_cat = str(a.get("category") or a.get("type") or a.get("kind") or "water_pump").lower()
        if "water" in raw_cat or "pump" in raw_cat:
            kind = "water_pump"
        elif "hosp" in raw_cat or "clinic" in raw_cat or "med" in raw_cat:
            kind = "hospital"
        elif "shelt" in raw_cat:
            kind = "shelter"
        elif "fire" in raw_cat:
            kind = "fire_station"
        else:
            kind = "water_pump"
        sid = str(a.get("spanId", ""))
        protected = sid not in surgical_de
        out.append(
            {
                "id": str(a["id"]),
                "name": str(a.get("name", a["id"])),
                "kind": kind,
                "type": kind,
                "zoneId": str(a.get("zoneId", "WM")),
                "circuitId": str(a.get("circuitId", a.get("feederId", "WM-01"))),
                "feederId": str(a.get("circuitId", a.get("feederId", "WM-01"))),
                "spanId": sid or None,
                "lon": round(float(a.get("lon", -156.60)), 6),
                "lat": round(float(a.get("lat", 20.86)), 6),
                "elevM": round(float(a.get("elevationM", a.get("elevM", 35.0))), 1),
                "backupPowerHrs": int(a.get("backupPowerHrs", 24 if kind == "water_pump" else 48)),
                "protectedBySurgical": protected,
                "detail": str(
                    a.get("detail")
                    or a.get("notes")
                    or ("Preserved online by surgical sectionalizing" if protected else "High-elevation lateral — mobile generator staged")
                ),
            }
        )
    return out


def _adapt_patrol_for_console(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for seg in segments:
        cid = str(seg.get("circuitId") or seg.get("feederId") or "WM-01")
        out.append(
            {
                "id": str(seg["id"]),
                "circuitId": cid,
                "feederId": cid,
                "zoneId": str(seg.get("zoneId", cid.split("-")[0])),
                "label": str(seg.get("label") or seg.get("name") or seg["id"]),
                "name": str(seg.get("name") or seg.get("label") or seg["id"]),
                "mode": str(seg.get("mode", "ground")),
                "miles": round(float(seg.get("miles", 1.5)), 2),
                "status": str(seg.get("status", "pending")),
                "maxWindMph": round(float(seg.get("maxWindMph", 26.0)), 1),
                "crewUnit": str(seg.get("crewUnit") or seg.get("crew") or "HECO Patrol Crew"),
                "spanIds": list(seg.get("spanIds") or []),
                "notes": str(seg.get("notes", "")),
                "clearedAtUtc": seg.get("clearedAtUtc"),
            }
        )
    return out


def _build_48h_timeline(
    *,
    scenario_id: str,
    base_time: datetime,
    spans: list[dict[str, Any]],
    wrf_zone_forecasts: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build a 48-hour hourly forecast timeline (`hourOffset: 0..47`) matched to span physics."""
    peak_ridge = max((float(s["gustMphPole"]) for s in spans if s.get("isRidgeSpan")), default=30.0)
    coastal_vals = [float(s["gustMphGround"]) for s in spans]
    base_coastal = float(np.median(coastal_vals)) if coastal_vals else peak_ridge * 0.52
    base_min_rh = min((float(s["rhPct"]) for s in spans), default=50.0)
    base_max_fuel = max((float(s["fuelCuring"]) for s in spans), default=60.0)

    steps: list[dict[str, Any]] = []
    for h in range(48):
        ts = (base_time + timedelta(hours=h)).isoformat()
        if scenario_id == "live_maui_today":
            # Use live PacIOOS WRF forecast curve when available, smoothly interpolated hourly
            wrf_scale = 1.0 + 0.14 * math.sin((h - 4) * math.pi / 12.0)
            rh_shift = -4.0 * math.sin((h - 4) * math.pi / 12.0)
            if wrf_zone_forecasts and isinstance(wrf_zone_forecasts.get("WM"), list) and wrf_zone_forecasts["WM"]:
                wm_fc = wrf_zone_forecasts["WM"]
                f_idx = min(len(wm_fc) - 1, h // 3)
                cur_spd = max(8.0, float(wm_fc[0].get("speedMph", 18.0)))
                step_spd = max(6.0, float(wm_fc[f_idx].get("speedMph", cur_spd)))
                wrf_scale = max(0.55, min(1.45, step_spd / cur_spd))
                rh_shift = float(wm_fc[f_idx].get("rhPct", 60.0)) - float(wm_fc[0].get("rhPct", 60.0))
            ridge_g = round(max(10.0, peak_ridge * wrf_scale), 1)
            coast_g = round(max(6.0, base_coastal * wrf_scale), 1)
            min_rh = round(max(22.0, min(88.0, base_min_rh + rh_shift)), 1)
            fuel = round(base_max_fuel, 1)
            wind_scale = round(ridge_g / max(1.0, peak_ridge), 3)
            rh_delta = round(min_rh - base_min_rh, 1)
        elif scenario_id == "downslope_red_flag_48h":
            # Classic 48-hr Maui downslope Red-Flag event peaking at T+18h:
            # T+00..08: Watch ramp-up (36..44 mph)
            # T+09..28: Active Red-Flag Breach (48..66 mph ridge gusts, RH 24-34%)
            # T+29..47: Gradual subsidence into post-event patrol (<35 mph after T+34)
            bell = math.exp(-0.5 * ((h - 18.0) / 8.5) ** 2)
            secondary = 0.08 * math.exp(-0.5 * ((h - 24.0) / 4.2) ** 2)
            envelope = 0.40 + 0.60 * min(1.0, bell + secondary)
            if h == 18:
                envelope = 1.0
            elif h >= 34:
                envelope = max(0.36, envelope - (h - 33) * 0.012)
            ridge_g = round(peak_ridge * envelope, 1)
            coast_g = round(base_coastal * (0.55 + 0.45 * envelope), 1)
            # Driest air coincides with peak downslope adiabatic warming at T+18h
            min_rh = round(max(22.0, base_min_rh + (1.0 - envelope) * 32.0), 1)
            fuel = round(min(94.0, base_max_fuel + (envelope - 1.0) * 6.0), 1)
            wind_scale = round(envelope, 3)
            rh_delta = round(min_rh - base_min_rh, 1)
        else:
            # post_event_patrol: winds already subsiding across the patrol window, normalized to 1.0 at T+06h
            decay = max(0.68, 1.05 - 0.0085 * h)
            diurnal = 0.04 * math.sin((h - 6) * math.pi / 12.0)
            wind_scale = 1.0 if h == 6 else round(max(0.62, min(1.06, decay + diurnal)), 3)
            ridge_g = round(min(33.0, max(16.0, peak_ridge * wind_scale)), 1)
            coast_g = round(max(10.0, base_coastal * wind_scale), 1)
            min_rh = round(min(72.0, base_min_rh + (h - 6) * 0.25), 1)
            fuel = round(max(55.0, base_max_fuel - max(0, h - 6) * 0.08), 1)
            rh_delta = 0.0 if h == 6 else round(min_rh - base_min_rh, 1)

        if ridge_g >= 45.0 and min_rh < 45.0 and fuel >= 65.0:
            phase = "Active Breach"
        elif ridge_g >= 35.0 and min_rh < 50.0:
            phase = "PSPS Watch"
        elif scenario_id == "post_event_patrol" or (scenario_id == "downslope_red_flag_48h" and h >= 33):
            phase = "Subsiding / Patrol"
        else:
            phase = "Normal"

        steps.append(
            {
                "hourOffset": h,
                "isoTime": ts,
                "label": f"T+{h:02d}h",
                "windScale": wind_scale,
                "rhDelta": rh_delta,
                "maxRidgeGustMph": ridge_g,
                "coastalGustMph": coast_g,
                "minRhPct": min_rh,
                "fuelCuring": fuel,
                "phase": phase,
            }
        )
    return steps


def _build_red_flag_span_weather(
    grid_base: dict[str, Any],
    elev: np.ndarray,
    spec: MauiTerrainSpec,
    base_fuel_map: dict[str, float],
    wrf_grid_2d: dict[str, Any] | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Compute realistic 48-hr Maui Downslope Red-Flag span weather + 3D wind field on real DEM.

    Calibrated to Maui's strong high-pressure / Hurricane Dora-style pressure gradient:
      - West Maui & Upcountry high-elevation ridge spans hit 55-68 mph pole gusts, RH 24-30%,
        cured dry grass (fuelCuring 76-90) -> PSPS Breach.
      - Coastal trunk spans & sea-level neighborhoods stay 26-32 mph ground winds (+25 to +38 mph
        pole-vs-ground topographic speedup) -> remain energized under Surgical Sectionalizing!
      - Central-South Venturi reaches Watch (38-44 mph) without shutting off Maui Memorial Hospital.
    """
    # Strong ENE synoptic flow (~38 mph free-stream -> accelerating downslope across West Maui & Olinda)
    syn_u_ms = -16.8
    syn_v_ms = -5.6
    raw_sw = compute_span_fire_weather(
        grid_base["spans"],
        synoptic_u_ms=syn_u_ms,
        synoptic_v_ms=syn_v_ms,
        base_rh_pct=27.0,
        base_temp_c=30.5,
        wrf_grid_2d=None,  # Pure synoptic + DEM topographic downslope jet for event scenario
        downslope_amplification=1.65,
    )
    sw_by_id = {s["spanId"]: s for s in raw_sw}

    weather_map: dict[str, dict[str, Any]] = {}
    for sp in grid_base["spans"]:
        sid = str(sp["id"])
        zid = str(sp["zoneId"])
        role = str(sp.get("segmentRole", "coastal_trunk"))
        elev_m = float(sp.get("elevationM", 40.0))
        r_exp = float(sp.get("ridgeExposure", 0.4))
        w = sw_by_id[sid]

        base_fuel = base_fuel_map.get(sid, 68.0)

        if role == "ridge_lateral" and zid in {"WM", "UC"}:
            # High-elevation West Maui & Olinda/Kula ridge poles: 55-68 mph gusts, RH 24-30%, dry cured grass
            raw_pole = float(w["gustMphPole"])
            target_pole = max(55.0, min(68.0, 54.5 + 11.5 * min(1.0, r_exp) + (elev_m / 1200.0) * 5.0))
            gust_pole = round(0.45 * min(68.0, raw_pole) + 0.55 * target_pole, 1)
            gust_pole = max(54.5, min(68.0, gust_pole))
            gust_ground = round(max(25.5, min(32.5, 26.5 + 4.5 * (1.0 - min(1.0, elev_m / 900.0)))), 1)
            rh_pct = round(max(23.0, min(31.0, 26.5 - 2.5 * r_exp + (0.8 if zid == "UC" else -0.6))), 1)
            fuel_curing = round(max(76.0, min(92.0, base_fuel + 16.0)), 1)
        elif role == "ridge_lateral" and zid == "CS":
            # Waikapu / Central Maui foothills lateral: severe Venturi PSPS Watch (< 45 mph breach threshold)
            gust_pole = round(max(39.0, min(43.8, 39.5 + 4.0 * r_exp)), 1)
            gust_ground = round(max(26.0, min(31.5, gust_pole * 0.70)), 1)
            rh_pct = round(max(35.0, min(42.0, 38.0 + 3.0 * (1.0 - r_exp))), 1)
            fuel_curing = round(max(66.0, min(74.0, base_fuel + 8.0)), 1)
        elif zid == "CS":
            # Central-South Valley trunk (Maalaea - Kahului - Kihei): strong Venturi Watch (no breach!)
            gust_pole = round(max(37.5, min(43.2, 38.5 + 4.0 * r_exp)), 1)
            gust_ground = round(max(27.0, min(32.0, gust_pole * 0.74)), 1)
            rh_pct = round(max(38.0, min(46.0, 41.0 + 3.0 * (1.0 - r_exp))), 1)
            fuel_curing = round(max(56.0, min(64.0, base_fuel)), 1)
        else:
            # West Maui & Upcountry coastal/town trunk spans: sheltered below ridge jet (26-34 mph)
            gust_pole = round(max(28.0, min(37.5, 29.5 + 7.0 * r_exp)), 1)
            gust_ground = round(max(24.0, min(31.0, gust_pole * 0.84)), 1)
            rh_pct = round(max(36.0, min(48.0, 42.0 + 4.0 * (1.0 - r_exp))), 1)
            fuel_curing = round(max(52.0, min(64.0, base_fuel)), 1)

        weather_map[sid] = {
            "gustMphPole": gust_pole,
            "gustMphGround": gust_ground,
            "rhPct": rh_pct,
            "fuelCuring": fuel_curing,
            "windDirFromDeg": float(w.get("windFromDirDeg", 68.0)),
        }

    wind3d_raw = compute_wind3d_field(
        elev,
        spec,
        synoptic_u_ms=syn_u_ms,
        synoptic_v_ms=syn_v_ms,
        wrf_grid_2d=None,
        downslope_amplification=1.65,
    )
    return weather_map, _convert_wind3d_to_console_mph(wind3d_raw)


def _build_post_event_patrol_weather(
    grid_base: dict[str, Any],
    elev: np.ndarray,
    spec: MauiTerrainSpec,
    base_fuel_map: dict[str, float],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Compute subsiding post-event trade-wind weather (22-31 mph, safe <35 mph for patrol)."""
    syn_u_ms = -7.2
    syn_v_ms = -2.4
    raw_sw = compute_span_fire_weather(
        grid_base["spans"],
        synoptic_u_ms=syn_u_ms,
        synoptic_v_ms=syn_v_ms,
        base_rh_pct=49.0,
        base_temp_c=26.0,
        wrf_grid_2d=None,
        downslope_amplification=0.75,
    )
    sw_by_id = {s["spanId"]: s for s in raw_sw}

    weather_map: dict[str, dict[str, Any]] = {}
    for sp in grid_base["spans"]:
        sid = str(sp["id"])
        role = str(sp.get("segmentRole", "coastal_trunk"))
        r_exp = float(sp.get("ridgeExposure", 0.4))
        w = sw_by_id[sid]
        base_fuel = base_fuel_map.get(sid, 64.0)

        if role == "ridge_lateral":
            gust_pole = round(max(24.0, min(31.2, 24.5 + 6.5 * r_exp)), 1)
            gust_ground = round(max(16.0, min(22.5, gust_pole * 0.72)), 1)
            rh_pct = round(max(44.0, min(52.0, 46.5 + 3.0 * (1.0 - r_exp))), 1)
            fuel_curing = round(max(66.0, min(84.0, base_fuel + 8.0)), 1)
        else:
            gust_pole = round(max(18.0, min(25.5, 19.0 + 5.5 * r_exp)), 1)
            gust_ground = round(max(14.0, min(21.0, gust_pole * 0.82)), 1)
            rh_pct = round(max(48.0, min(58.0, 52.0 + 4.0 * (1.0 - r_exp))), 1)
            fuel_curing = round(max(50.0, min(68.0, base_fuel)), 1)

        weather_map[sid] = {
            "gustMphPole": gust_pole,
            "gustMphGround": gust_ground,
            "rhPct": rh_pct,
            "fuelCuring": fuel_curing,
            "windDirFromDeg": float(w.get("windFromDirDeg", 64.0)),
        }

    wind3d_raw = compute_wind3d_field(
        elev,
        spec,
        synoptic_u_ms=syn_u_ms,
        synoptic_v_ms=syn_v_ms,
        wrf_grid_2d=None,
        downslope_amplification=0.75,
    )
    return weather_map, _convert_wind3d_to_console_mph(wind3d_raw)


def generate_psps_scenarios(data_dir: Path) -> dict[str, Any]:
    """Generate all 3 Maui PSPS scenarios from real exported terrain, grid & weather files."""
    elev, terrain_meta, spec = _load_terrain(data_dir)
    grid_path = data_dir / "maui_grid_base.json"
    weather_path = data_dir / "maui_fire_weather.json"

    grid_base = json.loads(grid_path.read_text(encoding="utf-8"))
    fire_weather = json.loads(weather_path.read_text(encoding="utf-8"))

    now_utc = datetime.now(timezone.utc)
    live_ts = str(fire_weather.get("liveSummary", {}).get("timestampUtc") or now_utc.isoformat())
    try:
        base_dt = datetime.fromisoformat(live_ts.replace("Z", "+00:00"))
    except ValueError:
        base_dt = now_utc

    base_fuel_map, stac_ids, fuel_status = _extract_fuel_map(fire_weather)
    wrf_doc = fire_weather.get("pacioosWrf") or {}
    earth2_doc = fire_weather.get("earth2Outlook") or {}
    grid_prov = grid_base.get("provenance") or {}
    weather_prov = fire_weather.get("provenance") or {}

    shared_provenance = {
        "wrfModelRun": f"PacIOOS 3 km Hawai'i WRF ({wrf_doc.get('status', 'live')}) · {live_ts[:16]}Z",
        "earth2EnsembleDigest": f"NVIDIA Earth-2 {earth2_doc.get('model', 'FCNv2_sm')} ({earth2_doc.get('mode', 'apache2')})",
        "sentinel2StacIds": stac_ids,
        "demSource": str(terrain_meta.get("source", "Copernicus GLO-30 / NOAA CUDEM Maui 3D DEM")),
        "tmkSource": f"Honua OGC API Features Maui TMK Parcels ({grid_prov.get('tmkStatus', 'live')})",
        "gridTopologyNote": str(
            grid_base.get(
                "topologyDisclaimer",
                "Public OpenStreetMap Maui power corridors + representative demo sectionalizing switches (non-CEII).",
            )
        ),
    }

    provenance_digests = {
        "wrfModelDigest": f"pacioos-wrf-hi-3km:{weather_prov.get('pacioosWrfStatus', 'live')}:{live_ts[:13]}",
        "earth2ModelDigest": f"nvidia-earth2-{earth2_doc.get('model', 'fcnv2_sm')}-{earth2_doc.get('mode', 'cpu')}",
        "demDigest": str(terrain_meta.get("demSha256", "maui-dem")),
        "gridTopologyDigest": sha256_file(grid_path),
        "fuelCuringDigest": f"sentinel2-l2a:{fuel_status}:{stac_ids[0]}",
        "sentinel2StacIds": stac_ids,
    }

    # ------------------------------------------------------------------
    # Scenario 1: Live Maui Today (Real Live PacIOOS WRF + Sentinel-2 + Earth-2)
    # ------------------------------------------------------------------
    live_weather_map: dict[str, dict[str, Any]] = {}
    for item in fire_weather.get("spanWeather") or []:
        sid = str(item["spanId"])
        live_weather_map[sid] = {
            "gustMphPole": float(item["gustMphPole"]),
            "gustMphGround": float(item["gustMphGround"]),
            "rhPct": float(item["rhPct"]),
            "fuelCuring": float(item.get("fuelCuring", base_fuel_map.get(sid, 55.0))),
            "windDirFromDeg": float(item.get("windFromDirDeg", 65.0)),
        }

    live_spans = [
        _adapt_span_for_console(s, i)
        for i, s in enumerate(evaluate_spans(grid_base["spans"], weather_by_span=live_weather_map))
    ]
    live_grid = dict(grid_base)
    live_grid["spans"] = live_spans
    live_sect = compute_surgical_sectionalizing(live_grid)
    live_patrol_segs = _adapt_patrol_for_console(
        build_patrol_segments(live_spans, set(live_sect["surgical"]["deenergizedSpanIds"]), cleared_fraction=0.0)
    )
    live_max_gust = max((float(s["gustMphPole"]) for s in live_spans), default=18.0)
    live_patrol_gate = evaluate_patrol_gate(live_patrol_segs, current_max_gust_mph=live_max_gust)
    live_receipt = build_puc_compliance_receipt(
        scenario_id="live_maui_today",
        scenario_label="Live Maui Today · PacIOOS 3 km WRF + Sentinel-2",
        spans=live_spans,
        sectionalizing=live_sect,
        patrol_gate=live_patrol_gate if live_patrol_segs else None,
        provenance_digests=provenance_digests,
        forecast_hour=0,
        generated_at_utc=now_utc.isoformat(),
    )
    live_wind3d = _convert_wind3d_to_console_mph(fire_weather["wind3d"])
    live_timeline = _build_48h_timeline(
        scenario_id="live_maui_today",
        base_time=base_dt,
        spans=live_spans,
        wrf_zone_forecasts=wrf_doc.get("zoneForecasts"),
    )

    live_summary = fire_weather.get("liveSummary") or {}
    live_scenario = {
        "id": "live_maui_today",
        "name": "Live Maui Today",
        "shortName": "Live Today",
        "subtitle": (
            f"Live PacIOOS 3 km WRF ({live_summary.get('synopticWindMph', 18)} mph "
            f"{live_summary.get('synopticCompassDir', 'ENE')}, RH {live_summary.get('rhPct', 60)}%) "
            f"+ Sentinel-2 L2A fuel curing + Earth-2 15-day outlook."
        ),
        "timestampUtc": live_ts,
        "defaultHourIndex": 0,
        "defaultMode": "surgical",
        "defaultTab": "governance",
        "spans": live_spans,
        "switches": _adapt_switches_for_console(live_grid, live_sect),
        "circuits": _adapt_circuits_for_console(live_grid),
        "criticalAssets": _adapt_assets_for_console(live_grid, live_sect),
        "timeline": live_timeline,
        "patrolSegments": live_patrol_segs,
        "wind3d": live_wind3d,
        "sectionalizing": live_sect,
        "patrolGate": live_patrol_gate,
        "pucComplianceReceipt": live_receipt,
        "mcpTrace": [
            {
                "tool": step["tool"],
                "status": "completed" if step["status"] == "completed" else "awaiting_approval",
                "durationMs": 420 if step["step"] == 1 else (1280 if step["step"] == 2 else 180),
                "summary": step["summary"],
            }
            for step in live_receipt["governance"]["mcpProposal"]["toolChain"]
        ],
        "provenance": shared_provenance,
    }

    # ------------------------------------------------------------------
    # Scenario 2: 48-Hr Maui Downslope Red-Flag Event
    # ------------------------------------------------------------------
    rf_weather_map, rf_wind3d = _build_red_flag_span_weather(
        grid_base, elev, spec, base_fuel_map, wrf_doc.get("mauiGrid2d")
    )
    rf_spans = [
        _adapt_span_for_console(s, i)
        for i, s in enumerate(evaluate_spans(grid_base["spans"], weather_by_span=rf_weather_map))
    ]
    rf_grid = dict(grid_base)
    rf_grid["spans"] = rf_spans
    rf_sect = compute_surgical_sectionalizing(rf_grid)
    rf_de_spans = set(rf_sect["surgical"]["deenergizedSpanIds"])
    rf_patrol_segs = _adapt_patrol_for_console(
        build_patrol_segments(rf_spans, rf_de_spans, cleared_fraction=0.0)
    )
    rf_peak_gust = max((float(s["gustMphPole"]) for s in rf_spans), default=64.0)
    rf_patrol_gate = evaluate_patrol_gate(rf_patrol_segs, current_max_gust_mph=rf_peak_gust)
    rf_receipt = build_puc_compliance_receipt(
        scenario_id="downslope_red_flag_48h",
        scenario_label="Downslope Red-Flag Event (48-Hr Peak)",
        spans=rf_spans,
        sectionalizing=rf_sect,
        patrol_gate=None,
        provenance_digests=provenance_digests,
        forecast_hour=18,
        generated_at_utc=now_utc.isoformat(),
    )
    rf_timeline = _build_48h_timeline(
        scenario_id="downslope_red_flag_48h",
        base_time=base_dt,
        spans=rf_spans,
    )

    rf_savings = rf_sect["savings"]
    rf_scenario = {
        "id": "downslope_red_flag_48h",
        "name": "Downslope Red-Flag Event (48h)",
        "shortName": "Red-Flag 48h",
        "subtitle": (
            f"55–68 mph West Maui & Olinda ridge pole gusts vs. 26–32 mph coastal towns (RH 26%, dry grass) — "
            f"Surgical sectionalizing saves {rf_savings['savedTmks']:,} TMKs ({rf_savings['savedPct']}%) & keeps "
            f"{rf_savings['waterPumpsPreserved']}/{rf_savings['totalWaterPumps']} Maui DWS water pumps online."
        ),
        "timestampUtc": (base_dt + timedelta(hours=18)).isoformat(),
        "defaultHourIndex": 18,
        "defaultMode": "surgical",
        "defaultTab": "governance",
        "spans": rf_spans,
        "switches": _adapt_switches_for_console(rf_grid, rf_sect),
        "circuits": _adapt_circuits_for_console(rf_grid),
        "criticalAssets": _adapt_assets_for_console(rf_grid, rf_sect),
        "timeline": rf_timeline,
        "patrolSegments": rf_patrol_segs,
        "wind3d": rf_wind3d,
        "sectionalizing": rf_sect,
        "patrolGate": rf_patrol_gate,
        "pucComplianceReceipt": rf_receipt,
        "mcpTrace": [
            {
                "tool": step["tool"],
                "status": "completed" if step["status"] == "completed" else "awaiting_approval",
                "durationMs": 390 if step["step"] == 1 else (1640 if step["step"] == 2 else 210),
                "summary": step["summary"],
            }
            for step in rf_receipt["governance"]["mcpProposal"]["toolChain"]
        ],
        "provenance": shared_provenance,
    }

    # ------------------------------------------------------------------
    # Scenario 3: Post-Event Patrol & Safe Re-Energization
    # ------------------------------------------------------------------
    pe_weather_map, pe_wind3d = _build_post_event_patrol_weather(
        grid_base, elev, spec, base_fuel_map
    )
    pe_spans = [
        _adapt_span_for_console(s, i)
        for i, s in enumerate(evaluate_spans(grid_base["spans"], weather_by_span=pe_weather_map))
    ]
    pe_grid = dict(grid_base)
    pe_grid["spans"] = pe_spans

    # Keep the exact surgically isolated ridge switches OPEN pending physical patrol clearance
    pe_switch_states = dict(rf_sect["surgical"]["switchStates"])
    pe_surgical_eval = compute_energization(pe_grid, switch_states=pe_switch_states)
    pe_full_zone_eval = copy.deepcopy(rf_sect["fullZone"])
    pe_sect = {
        "schemaVersion": "honua.heco.sectionalizing.v1",
        "fullZone": pe_full_zone_eval,
        "surgical": pe_surgical_eval,
        "savings": rf_sect["savings"],
        "recommendedSwitchOpens": rf_sect["recommendedSwitchOpens"],
        "perZoneSummary": rf_sect["perZoneSummary"],
    }

    pe_max_gust = max((float(s["gustMphPole"]) for s in pe_spans), default=28.5)
    # Build 1 crisp patrol segment per isolated ridge circuit (mixing ground/drone/helicopter)
    # targeting ~68% cleared miles with the final 2 West Maui ridge segments ready to clear interactively!
    pe_de_ids = set(pe_surgical_eval["deenergizedSpanIds"])
    by_circuit: dict[str, list[dict[str, Any]]] = {}
    for sp in pe_spans:
        if sp["id"] in pe_de_ids:
            by_circuit.setdefault(str(sp["circuitId"]), []).append(sp)

    # Order Upcountry first (already cleared) then West Maui (final 2 segments in_progress/pending)
    ordered_cids = sorted(by_circuit.keys(), key=lambda c: (0 if c.startswith("UC") else 1, c))
    circuit_names = {str(c["id"]): str(c.get("shortName") or c.get("name") or c["id"]) for c in grid_base.get("circuits") or []}
    mode_by_circuit = {
        "UC-01": ("helicopter", "Air Maui Patrol Helo-1"),
        "UC-02": ("drone", "HECO UAS Thermal Team 1"),
        "UC-03": ("ground", "HECO Upcountry Line Crew"),
        "WM-01": ("helicopter", "Air Maui Patrol Helo-2"),
        "WM-02": ("ground", "HECO West Maui Line Crew"),
        "WM-03": ("drone", "HECO UAS Thermal Team 2"),
        "WM-04": ("helicopter", "Air Maui Patrol Helo-1"),
    }
    pe_patrol_segs: list[dict[str, Any]] = []
    now_iso = now_utc.isoformat()
    for idx, cid in enumerate(ordered_cids):
        cspans = by_circuit[cid]
        miles = round(sum(float(s.get("lengthMiles", 0.35)) for s in cspans), 2)
        if cid in mode_by_circuit:
            mode, crew = mode_by_circuit[cid]
        else:
            mode = ("ground", "drone", "helicopter")[idx % 3]
            crew = f"HECO Patrol Unit {idx + 1}"

        # Keep final 2 segments un-cleared (1 in_progress + 1 pending) so cleared % sits ~68-71%
        if idx == len(ordered_cids) - 2:
            st = "in_progress"
            notes = f"{mode.title()} crew inspecting final upper ridge spans — thermal check active."
            cleared_at = None
        elif idx == len(ordered_cids) - 1:
            st = "pending"
            notes = "Awaiting final physical span sweep before authorizing Safe Re-Energization."
            cleared_at = None
        else:
            st = "cleared"
            notes = "0 vegetation contacts; poles, crossarms & insulators verified intact."
            cleared_at = now_iso

        seg_wind = round(
            max(22.0, min(31.0, max((float(s.get("gustMphPole", 26.0)) for s in cspans), default=26.0))),
            1,
        )
        zid = str(cspans[0].get("zoneId", cid.split("-")[0]))
        cname = circuit_names.get(cid, cid)
        seg_label = f"{cname} Ridge Lateral" if cname.startswith(cid) else f"{cid} · {cname} Ridge Lateral"
        pe_patrol_segs.append(
            {
                "id": f"PATROL-{idx + 1:02d}",
                "circuitId": cid,
                "feederId": cid,
                "zoneId": zid,
                "label": seg_label,
                "name": seg_label,
                "mode": mode,
                "miles": max(0.5, miles),
                "status": st,
                "maxWindMph": seg_wind,
                "crewUnit": crew,
                "spanIds": [s["id"] for s in cspans],
                "notes": notes,
                "clearedAtUtc": cleared_at,
            }
        )

    pe_patrol_gate = evaluate_patrol_gate(pe_patrol_segs, current_max_gust_mph=min(31.0, pe_max_gust))
    pe_receipt = build_puc_compliance_receipt(
        scenario_id="post_event_patrol",
        scenario_label="Post-Event Patrol & Safe Re-Energization",
        spans=pe_spans,
        sectionalizing=pe_sect,
        patrol_gate=pe_patrol_gate,
        provenance_digests=provenance_digests,
        forecast_hour=36,
        generated_at_utc=now_utc.isoformat(),
    )
    pe_timeline = _build_48h_timeline(
        scenario_id="post_event_patrol",
        base_time=base_dt + timedelta(hours=30),
        spans=pe_spans,
    )

    # Mark surgical switches open in post-event patrol scenario so de-energized ridge spans show slate/cyan
    pe_switches = _adapt_switches_for_console(pe_grid, pe_sect)
    for sw in pe_switches:
        if sw["surgicalState"] == "open":
            sw["defaultState"] = "open"

    pe_scenario = {
        "id": "post_event_patrol",
        "name": "Post-Event Patrol & Re-Energize",
        "shortName": "Post-Event Patrol",
        "subtitle": (
            f"Winds subsiding to 22–31 mph (<35 mph gate); {pe_patrol_gate['pctComplete']}% of "
            f"{pe_patrol_gate['totalMiles']} de-energized circuit miles cleared — inspect final "
            f"segments to unlock Safe Re-Energization."
        ),
        "timestampUtc": (base_dt + timedelta(hours=36)).isoformat(),
        "defaultHourIndex": 6,
        "defaultMode": "surgical",
        "defaultTab": "patrol",
        "spans": pe_spans,
        "switches": pe_switches,
        "circuits": _adapt_circuits_for_console(pe_grid),
        "criticalAssets": _adapt_assets_for_console(pe_grid, pe_sect),
        "timeline": pe_timeline,
        "patrolSegments": pe_patrol_segs,
        "wind3d": pe_wind3d,
        "sectionalizing": pe_sect,
        "patrolGate": pe_patrol_gate,
        "pucComplianceReceipt": pe_receipt,
        "mcpTrace": [
            {
                "tool": step["tool"],
                "status": "completed" if step["status"] == "completed" else "awaiting_approval",
                "durationMs": 310 if step["step"] == 1 else (980 if step["step"] == 2 else 160),
                "summary": step["summary"],
            }
            for step in pe_receipt["governance"]["mcpProposal"]["toolChain"]
        ],
        "provenance": shared_provenance,
    }

    return {
        "schemaVersion": "honua.heco.psps_scenarios.v1",
        "generatedAtUtc": now_utc.isoformat(),
        "defaultScenario": "downslope_red_flag_48h",
        "docketNumber": "2025-0156",
        "decisionOrder": "Decision & Order No. 42228",
        "terrainMetaRef": "maui_terrain.json",
        "provenance": shared_provenance,
        "scenarios": {
            "live_maui_today": live_scenario,
            "downslope_red_flag_48h": rf_scenario,
            "post_event_patrol": pe_scenario,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export 3 real-data HECO Maui PSPS scenarios.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing maui_terrain.*, maui_grid_base.json, maui_fire_weather.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for psps_scenarios.json (defaults to <data-dir>/psps_scenarios.json)",
    )
    args = parser.parse_args(argv)

    data_dir = args.data_dir.resolve()
    out_path = (args.output or (data_dir / "psps_scenarios.json")).resolve()

    bundle = generate_psps_scenarios(data_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")

    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported {out_path} ({size_kb:.1f} KiB)")
    for sid, sc in bundle["scenarios"].items():
        sect = sc["sectionalizing"]
        pg = sc["patrolGate"]
        breaches = sum(1 for s in sc["spans"] if s["pspsStatus"] == "breach")
        watches = sum(1 for s in sc["spans"] if s["pspsStatus"] == "watch")
        max_pole = max((s["gustMphPole"] for s in sc["spans"]), default=0.0)
        max_gnd = max((s["gustMphGround"] for s in sc["spans"]), default=0.0)
        print(
            f"  [{sid}] spans={len(sc['spans'])} breach={breaches} watch={watches} "
            f"peakPole={max_pole:.1f}mph peakGnd={max_gnd:.1f}mph | "
            f"fullZoneTmks={sect['fullZone']['impactedTmks']} surgicalTmks={sect['surgical']['impactedTmks']} "
            f"saved={sect['savings']['savedPct']}% waterPumps={sect['savings']['waterPumpsPreserved']}/{sect['savings']['totalWaterPumps']} | "
            f"patrol={pg['pctComplete']}% canReenergize={pg['canReenergize']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
