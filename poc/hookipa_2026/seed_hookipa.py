#!/usr/bin/env python3
"""Run the Ho'okipa Phase-Resolving Wave Solver on 4 real Ho'okipa scenarios.

Reads real NOAA NCEI CUDEM topobathymetry (`hookipa_bathy.bin`, `hookipa_grid.json`)
and live metocean (`hookipa_metocean.json` from CDIP 187 Pauwela + NOAA Kahului
1615680 + PacIOOS WRF/SWAN + Earth-2) from `poc/hookipa-viewer/public/data/`,
runs the GPU/CPU phase-resolving Boussinesq + breaking roller solver on 4 scenarios:
  1. `live_now`         — Live CDIP 187 + Kahului tide + PacIOOS WRF wind
  2. `winter_nw_xl`     — Classic Winter NW Groundswell (315 deg @ 16 s, 9 ft, low-mid tide)
  3. `trade_nne`        — Clean NNE Swell (025 deg @ 12 s, 5.5 ft, morning light trade)
  4. `king_tide_hazard` — King Tide (+3.1 ft MLLW) + 12 ft @ 17 s NW Coastal Hazard showcase

Exports compact 96-frame (24 s @ 4 Hz) RGBA8 binaries (~7.03 MiB each) + metadata
and `scenarios/index.json` (with 5-peak scorecards, R2% run-up GeoJSON, and
bathymetry cross-sections) into `poc/hookipa-viewer/public/data/scenarios/`.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from packs.hookipa_wave_twin.peaks import M_TO_FT, compute_hookipa_analytics
from packs.hookipa_wave_twin.solver import (
    SolverConfig,
    SwellComponent,
    run_wave_simulation,
)

FT_TO_M = 1.0 / M_TO_FT

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "poc" / "hookipa-viewer" / "public" / "data"


def _build_scenario_specs(metocean: dict[str, Any]) -> list[dict[str, Any]]:
    """Construct the 4 canonical Ho'okipa scenarios anchored by live metocean feeds."""
    buoy = metocean.get("liveBuoy") or metocean.get("buoy") or {}
    tide = metocean.get("tide") or {}
    tide_latest = tide.get("latest") if isinstance(tide.get("latest"), dict) else {}
    wind = metocean.get("localWind") or metocean.get("wind") or {}
    wind_curr = wind.get("current") if isinstance(wind.get("current"), dict) else {}

    live_hs_m = float(buoy.get("hsM", 2.16))
    live_hs_ft = round(live_hs_m * M_TO_FT, 1)
    live_tp_s = float(buoy.get("tpS", 14.3))
    live_dp_deg = float(buoy.get("dpDeg", 323.0))
    live_tide_ft = float(tide_latest.get("levelMllwFt", tide.get("currentFtMllw", 0.3)))
    live_wind_kt = float(wind_curr.get("speedKt", wind.get("hookipaSpeedKt", 16.0)))
    live_wind_dir = float(wind_curr.get("fromDirDeg", wind.get("hookipaDirFromDeg", 85.0)))
    live_ts = str(buoy.get("timestampUtc", buoy.get("timestampIso", "")))

    # Extract secondary swell partition from live CDIP 187 if available
    live_sec = None
    parts = buoy.get("swellPartitions")
    if isinstance(parts, list) and len(parts) >= 2:
        p1, p2 = parts[0], parts[1]
        # Primary swell carries the long-period groundswell; secondary carries trade windswell
        if float(p1.get("hsM", 0.0)) > 0.3 and float(p2.get("hsM", 0.0)) > 0.3:
            live_sec = {
                "hs_m": min(float(p2["hsM"]), 1.4),
                "tp_s": max(float(p2.get("tpS", 8.5)), 7.5),
                "dp_deg": float(p2.get("dpDeg", 50.0)),
                "spread_deg": 24.0,
            }

    return [
        {
            "id": "live_now",
            "label": f"Live Now · {live_hs_ft:.1f} ft @ {live_tp_s:.0f}s {live_dp_deg:.0f}°",
            "shortLabel": "Live Now",
            "description": (
                f"Live Scripps CDIP 187 Pauwela ({live_hs_ft:.1f} ft @ {live_tp_s:.1f}s, {live_dp_deg:.0f}°) "
                f"+ NOAA Kahului 1615680 ({live_tide_ft:+.2f} ft MLLW) + PacIOOS 3 km WRF ({live_wind_kt:.0f} kt)."
            ),
            "hs_m": live_hs_m,
            "tp_s": live_tp_s,
            "dp_deg": live_dp_deg,
            "secondary": live_sec,
            "tide_ft_mllw": live_tide_ft,
            "wind_speed_kt": live_wind_kt,
            "wind_dir_deg": live_wind_dir,
            "buoy_timestamp": live_ts,
        },
        {
            "id": "winter_nw_xl",
            "label": "Winter NW XL · 9.0 ft @ 16s 315°",
            "shortLabel": "Winter NW XL",
            "description": (
                "Classic North Pacific winter groundswell (315° @ 16s, 9 ft) on a low-mid tide (+0.6 ft MLLW) "
                "with light morning ENE trades — lights up The Point & Middles with long peeling walls."
            ),
            "hs_m": round(9.0 * FT_TO_M, 3),
            "tp_s": 16.0,
            "dp_deg": 315.0,
            "secondary": {"hs_m": 0.75, "tp_s": 10.5, "dp_deg": 30.0, "spread_deg": 22.0},
            "tide_ft_mllw": 0.6,
            "wind_speed_kt": 9.5,
            "wind_dir_deg": 105.0,
            "buoy_timestamp": "scenario-winter-nw-xl",
        },
        {
            "id": "trade_nne",
            "label": "Clean NNE Trade · 5.5 ft @ 12s 025°",
            "shortLabel": "Clean NNE",
            "description": (
                "Clean NNE swell (025° @ 12s, 5.5 ft) with glassy morning offshore-angled trades (6 kt) — "
                "illuminates Pavilions & Lanes with crisp reef-finger refraction."
            ),
            "hs_m": round(5.5 * FT_TO_M, 3),
            "tp_s": 12.0,
            "dp_deg": 25.0,
            "secondary": {"hs_m": 0.55, "tp_s": 14.0, "dp_deg": 330.0, "spread_deg": 18.0},
            "tide_ft_mllw": 1.25,
            "wind_speed_kt": 6.0,
            "wind_dir_deg": 125.0,
            "buoy_timestamp": "scenario-trade-nne",
        },
        {
            "id": "king_tide_hazard",
            "label": "King Tide Hazard · +3.1 ft + 12 ft NW",
            "shortLabel": "King Tide Hazard",
            "description": (
                "Extreme Maui King Tide (+3.1 ft MLLW) paired with 12 ft @ 17s NW groundswell — "
                "Coastal Hazard Mode showcase highlighting R2% shoreline run-up & beach/bluff overtopping."
            ),
            "hs_m": round(12.0 * FT_TO_M, 3),
            "tp_s": 17.0,
            "dp_deg": 320.0,
            "secondary": {"hs_m": 1.0, "tp_s": 11.0, "dp_deg": 25.0, "spread_deg": 22.0},
            "tide_ft_mllw": 3.1,
            "wind_speed_kt": 21.0,
            "wind_dir_deg": 65.0,
            "buoy_timestamp": "scenario-king-tide-hazard",
        },
    ]


def _run_one_scenario(
    spec: dict[str, Any],
    bathy_path_str: str,
    grid_meta: dict[str, Any],
    scenarios_dir_str: str,
    datum_offset_m: float,
    spinup_s: float,
    record_s: float,
    frame_stride: int,
) -> dict[str, Any]:
    """Worker function to run one Ho'okipa scenario and write its frame binary & meta JSON."""
    t0 = time.perf_counter()
    nx = int(grid_meta["nx"])
    ny = int(grid_meta["ny"])
    dx = float(grid_meta["dx"])
    dy = float(grid_meta["dy"])
    bathy = np.fromfile(bathy_path_str, dtype="<f4").reshape((ny, nx)).astype(np.float32)

    tide_ft = float(spec["tide_ft_mllw"])
    tide_mllw_m = tide_ft * FT_TO_M
    tide_lmsl_m = tide_mllw_m + datum_offset_m

    sec = None
    if spec.get("secondary"):
        s2 = spec["secondary"]
        sec = SwellComponent(
            hs_m=float(s2["hs_m"]),
            tp_s=float(s2["tp_s"]),
            dp_deg=float(s2["dp_deg"]),
            spread_deg=float(s2.get("spread_deg", 22.0)),
        )

    cfg = SolverConfig(
        dx=dx,
        dy=dy,
        tide_m=tide_lmsl_m,
        axis_x_utm=(float(grid_meta["axisXUtm"][0]), float(grid_meta["axisXUtm"][1])),
        axis_y_utm=(float(grid_meta["axisYUtm"][0]), float(grid_meta["axisYUtm"][1])),
        primary_swell=SwellComponent(
            hs_m=float(spec["hs_m"]),
            tp_s=float(spec["tp_s"]),
            dp_deg=float(spec["dp_deg"]),
            spread_deg=16.0,
        ),
        secondary_swell=sec,
        spinup_s=spinup_s,
        record_s=record_s,
        blend_s=3.0,
        output_fps=4.0,
        frame_stride=frame_stride,
        enable_boussinesq=True,
    )

    sim = run_wave_simulation(bathy, cfg)

    scenarios_dir = Path(scenarios_dir_str)
    scen_id = str(spec["id"])
    bin_name = f"{scen_id}_frames.bin"
    meta_name = f"{scen_id}_meta.json"
    frame_meta = sim.write_frames(
        scenarios_dir / bin_name,
        scenarios_dir / meta_name,
        frames_url=bin_name,
    )

    analytics = compute_hookipa_analytics(
        sim,
        bathy,
        grid_meta=grid_meta,
        tide_ft_mllw=tide_ft,
        datum_offset_m=datum_offset_m,
        wind_speed_kt=float(spec["wind_speed_kt"]),
        wind_dir_from_deg=float(spec["wind_dir_deg"]),
        swell_dp_deg=float(spec["dp_deg"]),
        swell_tp_s=float(spec["tp_s"]),
        scenario_id=scen_id,
    )

    wall_s = round(time.perf_counter() - t0, 2)
    print(
        f"[seed_hookipa] {scen_id:18s} done in {wall_s:5.1f}s "
        f"({sim.runtime.backend}, {frame_meta['totalBytes'] / 1048576:.2f} MiB, "
        f"maxHs={float(sim.hs_grid_m.max()):.2f}m, foam>0.3={float((sim.foam_max > 0.3).mean() * 100):.1f}%, "
        f"R2max={analytics['r2MaxM']:.2f}m)",
        flush=True,
    )

    return {
        "id": scen_id,
        "label": spec["label"],
        "shortLabel": spec["shortLabel"],
        "description": spec["description"],
        "hsM": round(float(spec["hs_m"]), 3),
        "hsFt": round(float(spec["hs_m"]) * M_TO_FT, 1),
        "tpS": round(float(spec["tp_s"]), 1),
        "dpDeg": round(float(spec["dp_deg"]), 1),
        "tideFtMllw": round(tide_ft, 2),
        "windSpeedKt": round(float(spec["wind_speed_kt"]), 1),
        "windDirFromDeg": round(float(spec["wind_dir_deg"]), 1),
        "r2MaxM": analytics["r2MaxM"],
        "hazardSummary": analytics["hazardSummary"],
        "frameLayout": {
            "numFrames": frame_meta["numFrames"],
            "nx": frame_meta["nx"],
            "ny": frame_meta["ny"],
            "fps": frame_meta["fps"],
            "format": frame_meta["format"],
            "etaMinM": frame_meta["etaMinM"],
            "etaMaxM": frame_meta["etaMaxM"],
            "velMaxMs": frame_meta["velMaxMs"],
            "framesUrl": bin_name,
        },
        "metaUrl": meta_name,
        "solverBackend": sim.runtime.backend,
        "solverWallTimeS": sim.runtime.wall_time_s,
        "peaks": analytics["peaks"],
        "ripZones": analytics["ripZones"],
        "runupGeojson": analytics["runupGeojson"],
        "bathymetryProfiles": analytics["bathymetryProfiles"],
    }


def seed_hookipa_scenarios(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    spinup_s: float = 84.0,
    record_s: float = 24.0,
    frame_stride: int = 2,
    workers: int = 4,
) -> Path:
    """Run all 4 real Ho'okipa scenarios and write `scenarios/index.json` + binaries."""
    bathy_path = data_dir / "hookipa_bathy.bin"
    grid_path = data_dir / "hookipa_grid.json"
    metocean_path = data_dir / "hookipa_metocean.json"
    if not bathy_path.is_file() or not grid_path.is_file():
        raise FileNotFoundError(
            f"Missing real Ho'okipa bathymetry files in {data_dir}. Run packs.hookipa_wave_twin.bathymetry first."
        )

    grid_meta = json.loads(grid_path.read_text(encoding="utf-8"))
    metocean = json.loads(metocean_path.read_text(encoding="utf-8")) if metocean_path.is_file() else {}
    datum_offset_m = float(
        grid_meta.get(
            "kahuluiMllwToLmslOffsetM",
            (metocean.get("tide") or {}).get("mllwToLmslOffsetM", -0.339),
        )
    )

    scenarios_dir = data_dir / "scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    specs = _build_scenario_specs(metocean)

    print(
        f"[seed_hookipa] Running {len(specs)} real Ho'okipa scenarios on "
        f"{grid_meta['nx']}x{grid_meta['ny']} @ {grid_meta['dx']}m (stride={frame_stride}, workers={workers})",
        flush=True,
    )

    results_by_id: dict[str, dict[str, Any]] = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(specs))) as pool:
            futs = {
                pool.submit(
                    _run_one_scenario,
                    spec,
                    str(bathy_path),
                    grid_meta,
                    str(scenarios_dir),
                    datum_offset_m,
                    spinup_s,
                    record_s,
                    frame_stride,
                ): spec["id"]
                for spec in specs
            }
            for fut in as_completed(futs):
                scen_doc = fut.result()
                results_by_id[scen_doc["id"]] = scen_doc
    else:
        for spec in specs:
            scen_doc = _run_one_scenario(
                spec,
                str(bathy_path),
                grid_meta,
                str(scenarios_dir),
                datum_offset_m,
                spinup_s,
                record_s,
                frame_stride,
            )
            results_by_id[scen_doc["id"]] = scen_doc

    ordered = [results_by_id[s["id"]] for s in specs]
    index_doc = {
        "schemaVersion": "honua.hookipa.scenarios.v1",
        "generatedAtIso": datetime.now(timezone.utc).isoformat(),
        "defaultScenario": "live_now",
        "gridNx": int(grid_meta["nx"]),
        "gridNy": int(grid_meta["ny"]),
        "frameStride": int(frame_stride),
        "scenarios": ordered,
    }
    index_path = scenarios_dir / "index.json"
    index_path.write_text(json.dumps(index_doc, indent=2), encoding="utf-8")
    print(f"[seed_hookipa] Wrote {index_path} ({len(ordered)} scenarios)", flush=True)
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed 4 real Ho'okipa 3D Wave Twin scenarios")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--spinup-s", type=float, default=84.0)
    parser.add_argument("--record-s", type=float, default=24.0)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    seed_hookipa_scenarios(
        args.data_dir,
        spinup_s=args.spinup_s,
        record_s=args.record_s,
        frame_stride=args.frame_stride,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
