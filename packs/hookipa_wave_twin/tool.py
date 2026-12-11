"""Honua GPU GP Pack: `honua.coastal.hookipa_wave_twin`.

Implements Honua's pure Apache-2.0 `execute(context: GpContextProtocol) -> GpResult`
contract:
  1. Load Ho'okipa rotated topobathymetry (`hookipa_bathy.bin` + `hookipa_grid.json`)
     from staged inputs, local paths, live NOAA NCEI CUDEM, or synthetic test reef.
  2. Resolve wave & tide forcing from live CDIP 187 Pauwela + NOAA 1615680 Kahului +
     PacIOOS 3 km Hawai'i WRF / Earth-2 metocean data or explicit override parameters.
  3. Execute the PyTorch/CUDA (with CPU/NumPy fallback) phase-resolving Boussinesq
     wave & breaking-roller + wet/dry shoreline run-up solver.
  4. Compute Ho'okipa 5-peak surf metrics (`hookipa_peaks.parquet`), coastal run-up
     transects (`coastal_runup.parquet`), LZW tiled significant-wave-height GeoTIFF
     (`wave_energy_preview.tif`), and compact 96-frame RGBA8 wave animation
     (`wave_frames.bin` + `wave_frames_meta.json`).
  5. Emit 3-layer drill-down provenance (`trace.json` + `provenance.json` + lineage
     columns on every feature) strictly within the 64 MiB Job Artifact Broker cap.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.transform import Affine

from ..common.contract import GpContextProtocol, GpResult
from ..common.netguard import validate_local_input_path
from ..common.provenance import ProvenanceBuilder, sha256_file
from .peaks import M_TO_FT, GridTransform, compute_hookipa_analytics
from .solver import (
    SolverConfig,
    SwellComponent,
    make_synthetic_hookipa_bathy,
    run_wave_simulation,
)

PROCESS_ID = "honua.coastal.hookipa_wave_twin"


def _write_wave_energy_cog(
    path: Path,
    hs_grid_m: np.ndarray,
    grid_transform: GridTransform,
) -> dict[str, Any]:
    """Write a compact 8-bit LZW tiled GeoTIFF (COG) of significant breaking wave height Hs."""
    hs_max = max(float(np.nanmax(hs_grid_m)), 0.5)
    scale_m = hs_max / 254.0
    scaled = np.where(
        hs_grid_m > 0.01,
        np.clip(np.round(hs_grid_m / scale_m) + 1.0, 1.0, 255.0),
        0.0,
    ).astype(np.uint8)

    # Rotated UTM affine mapping pixel (col, row) -> UTM (Easting, Northing)
    ax_e, ax_n = grid_transform.axis_x_utm
    ay_e, ay_n = grid_transform.axis_y_utm
    aff = Affine(
        ax_e * grid_transform.dx,
        ay_e * grid_transform.dy,
        grid_transform.origin_utm_x,
        ax_n * grid_transform.dx,
        ay_n * grid_transform.dy,
        grid_transform.origin_utm_y,
    )

    h, w = scaled.shape
    blk_x = 128 if w >= 128 else max(16, (w // 16) * 16)
    blk_y = 128 if h >= 128 else max(16, (h // 16) * 16)
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": "uint8",
        "crs": f"EPSG:{grid_transform.utm_epsg}",
        "transform": aff,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": blk_x,
        "blockysize": blk_y,
        "nodata": 0,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(scaled, 1)
        dst.update_tags(
            metric="significant_wave_height_m",
            scale_m_per_unit=f"{scale_m:.6f}",
            max_hs_m=f"{hs_max:.4f}",
        )

    return {"max_hs_m": round(hs_max, 4), "scale_m_per_unit": round(scale_m, 6)}


def _load_bathymetry(
    context: GpContextProtocol,
) -> tuple[np.ndarray, dict[str, Any], str]:
    """Resolve Ho'okipa bathymetry grid `(bathy_m, grid_meta, source_label)`."""
    params = context.params

    # 1. Explicit local paths or staged inputs
    grid_path = None
    bathy_path = None
    if "grid_json_path" in params and params["grid_json_path"]:
        candidate_grid = validate_local_input_path(
            str(params["grid_json_path"]), workdir=context.workdir, inputs=context.inputs
        )
        if candidate_grid.is_file():
            grid_path = candidate_grid
    elif "hookipa_grid.json" in context.inputs and context.inputs["hookipa_grid.json"].is_file():
        grid_path = context.inputs["hookipa_grid.json"]

    if "bathy_bin_path" in params and params["bathy_bin_path"]:
        candidate_bathy = validate_local_input_path(
            str(params["bathy_bin_path"]), workdir=context.workdir, inputs=context.inputs
        )
        if candidate_bathy.is_file():
            bathy_path = candidate_bathy
    elif "hookipa_bathy.bin" in context.inputs and context.inputs["hookipa_bathy.bin"].is_file():
        bathy_path = context.inputs["hookipa_bathy.bin"]

    if bathy_path is not None and grid_path is not None:
        meta = json.loads(grid_path.read_text(encoding="utf-8"))
        nx = int(meta["nx"])
        ny = int(meta["ny"])
        raw = np.fromfile(bathy_path, dtype="<f4")
        if raw.size != nx * ny:
            raise ValueError(
                f"Bathymetry binary size mismatch: expected {nx * ny} float32 values, got {raw.size}."
            )
        bathy = raw.reshape((ny, nx)).astype(np.float32)
        meta = dict(meta)
        meta.setdefault("bathySha256", sha256_file(bathy_path))
        return bathy, meta, f"local:{bathy_path.name}"

    # 2. Optional synthetic reef for fast offline unit/contract tests
    if "synthetic_bathy_shape" in params:
        shape = params["synthetic_bathy_shape"]
        ny, nx = int(shape[0]), int(shape[1])
        dx = float(params.get("dx", 5.0))
        dy = float(params.get("dy", 5.0))
        bathy = make_synthetic_hookipa_bathy(nx=nx, ny=ny, dx=dx, dy=dy)
        gt = GridTransform.from_grid_meta(None, nx=nx, ny=ny, dx=dx, dy=dy)
        meta = {
            "nx": nx,
            "ny": ny,
            "dx": dx,
            "dy": dy,
            "utmEpsg": gt.utm_epsg,
            "originUtmX": gt.origin_utm_x,
            "originUtmY": gt.origin_utm_y,
            "axisXUtm": list(gt.axis_x_utm),
            "axisYUtm": list(gt.axis_y_utm),
            "minElevM": float(bathy.min()),
            "maxElevM": float(bathy.max()),
            "cudemUrl": "synthetic-offline-hookipa-reef",
            "cudemSha256": "synthetic",
        }
        return bathy, meta, "synthetic-offline"

    # 3. Live NOAA NCEI CUDEM stream via bathymetry module
    try:
        from .bathymetry import build_hookipa_bathymetry  # type: ignore[import-not-found]

        cache_dir = context.workdir / "_bathy_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        grid_meta = build_hookipa_bathymetry(cache_dir)
        bathy_file = cache_dir / "hookipa_bathy.bin"
        nx = int(grid_meta["nx"])
        ny = int(grid_meta["ny"])
        bathy = np.fromfile(bathy_file, dtype="<f4").reshape((ny, nx)).astype(np.float32)
        return bathy, dict(grid_meta), "live:noaa-cudem-1-9-arcsec"
    except Exception as exc:
        context.log.warn(f"Live CUDEM bathymetry unavailable ({exc}); falling back to synthetic reef grid.")
        bathy = make_synthetic_hookipa_bathy(nx=160, ny=120, dx=5.0, dy=5.0)
        gt = GridTransform.from_grid_meta(None, nx=160, ny=120, dx=5.0, dy=5.0)
        meta = {
            "nx": 160,
            "ny": 120,
            "dx": 5.0,
            "dy": 5.0,
            "utmEpsg": gt.utm_epsg,
            "originUtmX": gt.origin_utm_x,
            "originUtmY": gt.origin_utm_y,
            "axisXUtm": list(gt.axis_x_utm),
            "axisYUtm": list(gt.axis_y_utm),
            "minElevM": float(bathy.min()),
            "maxElevM": float(bathy.max()),
            "cudemUrl": "synthetic-fallback",
            "cudemSha256": "fallback",
        }
        return bathy, meta, "fallback-synthetic"


def _resolve_metocean_forcing(context: GpContextProtocol) -> dict[str, Any]:
    """Resolve primary/secondary swell, tide, and wind forcing with full provenance."""
    params = context.params
    use_live = bool(params.get("use_live_metocean", False))

    metocean_doc: dict[str, Any] | None = None
    if "metocean_json_path" in params and params["metocean_json_path"]:
        candidate_met = validate_local_input_path(
            str(params["metocean_json_path"]), workdir=context.workdir, inputs=context.inputs
        )
        if candidate_met.is_file():
            metocean_doc = json.loads(candidate_met.read_text(encoding="utf-8"))
    elif "hookipa_metocean.json" in context.inputs and context.inputs["hookipa_metocean.json"].is_file():
        metocean_doc = json.loads(context.inputs["hookipa_metocean.json"].read_text(encoding="utf-8"))
    elif use_live:
        try:
            from .metocean import fetch_hookipa_metocean  # type: ignore[import-not-found]

            metocean_doc = fetch_hookipa_metocean()
        except Exception as exc:
            context.log.warn(f"Live metocean fetch failed ({exc}); using explicit/default swell parameters.")

    # Defaults from metocean_doc (supports both `honua.hookipa.metocean.v1` and viewer schemas)
    buoy = (metocean_doc or {}).get("liveBuoy") or (metocean_doc or {}).get("buoy") or {}
    tide_info = (metocean_doc or {}).get("tide") or {}
    tide_latest = tide_info.get("latest") if isinstance(tide_info.get("latest"), dict) else {}
    wind_info = (metocean_doc or {}).get("localWind") or (metocean_doc or {}).get("wind") or {}
    wind_curr = wind_info.get("current") if isinstance(wind_info.get("current"), dict) else {}

    hs_m = float(params.get("swell_hs_m", buoy.get("hsM", 2.0)))
    tp_s = float(params.get("swell_tp_s", buoy.get("tpS", 14.0)))
    dp_deg = float(params.get("swell_dp_deg", buoy.get("dpDeg", 325.0)))

    # Tide offset relative to CUDEM LMSL datum (Kahului MLLW = LMSL - 0.339 m -> LMSL = MLLW + offset)
    datum_offset_m = float(
        tide_info.get("mllwToLmslOffsetM", tide_info.get("datumOffsetToCudemM", -0.339))
    )
    if "tide_mllw_m" in params:
        tide_mllw_m = float(params["tide_mllw_m"])
        tide_ft_mllw = tide_mllw_m * M_TO_FT
    elif "tide_ft_mllw" in params:
        tide_ft_mllw = float(params["tide_ft_mllw"])
        tide_mllw_m = tide_ft_mllw / M_TO_FT
    else:
        tide_mllw_m = float(tide_latest.get("levelMllwM", tide_info.get("currentM", 0.35)))
        tide_ft_mllw = float(tide_latest.get("levelMllwFt", tide_info.get("currentFtMllw", tide_mllw_m * M_TO_FT)))

    tide_solver_m = tide_mllw_m + datum_offset_m

    # Optional secondary swell partition
    sec_swell = None
    if "secondary_swell_hs_m" in params and float(params["secondary_swell_hs_m"]) > 0.05:
        sec_swell = SwellComponent(
            hs_m=float(params["secondary_swell_hs_m"]),
            tp_s=float(params.get("secondary_swell_tp_s", 10.0)),
            dp_deg=float(params.get("secondary_swell_dp_deg", 30.0)),
            spread_deg=float(params.get("secondary_swell_spread_deg", 22.0)),
        )
    elif isinstance(buoy.get("secondarySwell"), dict) and float(buoy["secondarySwell"].get("hsM", 0.0)) > 0.05:
        sw2 = buoy["secondarySwell"]
        sec_swell = SwellComponent(
            hs_m=float(sw2["hsM"]),
            tp_s=float(sw2.get("tpS", 10.0)),
            dp_deg=float(sw2.get("dpDeg", 35.0)),
            spread_deg=22.0,
        )
    elif isinstance(buoy.get("swellPartitions"), list) and len(buoy["swellPartitions"]) >= 2:
        sw2 = buoy["swellPartitions"][1]
        if float(sw2.get("hsM", 0.0)) > 0.05:
            sec_swell = SwellComponent(
                hs_m=float(sw2["hsM"]),
                tp_s=float(sw2.get("tpS", 10.0)),
                dp_deg=float(sw2.get("dpDeg", 35.0)),
                spread_deg=22.0,
            )

    wind_speed_kt = float(
        params.get("wind_speed_kt", wind_curr.get("speedKt", wind_info.get("hookipaSpeedKt", 12.0)))
    )
    wind_dir_deg = float(
        params.get("wind_dir_deg", wind_curr.get("fromDirDeg", wind_info.get("hookipaDirFromDeg", 65.0)))
    )

    return {
        "primary_swell": SwellComponent(
            hs_m=hs_m,
            tp_s=tp_s,
            dp_deg=dp_deg,
            spread_deg=float(params.get("swell_spread_deg", 16.0)),
        ),
        "secondary_swell": sec_swell,
        "tide_mllw_m": tide_mllw_m,
        "tide_ft_mllw": tide_ft_mllw,
        "tide_solver_m": tide_solver_m,
        "datum_offset_m": datum_offset_m,
        "wind_speed_kt": wind_speed_kt,
        "wind_dir_deg": wind_dir_deg,
        "buoy_id": str(buoy.get("stationId", "CDIP-187-Pauwela")),
        "buoy_timestamp": str(buoy.get("timestampUtc", buoy.get("timestampIso", "manual-override"))),
        "tide_station": str(tide_info.get("stationId", "NOAA-1615680-Kahului")),
        "wind_model": str(wind_info.get("model", "PacIOOS-WRF-3km")),
    }


def execute(context: GpContextProtocol) -> GpResult:
    """Honua GP entrypoint: `packs.hookipa_wave_twin.tool:execute`."""
    params = context.params
    mode = str(params.get("mode", "surf")).lower()
    scenario_id = str(params.get("scenario_id", "live_now"))
    forecast_hours = int(params.get("forecast_hours", 24))

    context.log.info(f"Starting {PROCESS_ID} (scenario={scenario_id}, mode={mode})")
    context.progress.report(5.0, "Loading Ho'okipa topobathymetry & forcing")
    context.cancellation.raise_if_cancelled()

    prov = ProvenanceBuilder(
        process_id=PROCESS_ID,
        job_id=str(params.get("job_id")) if params.get("job_id") else None,
        model_id="honua-boussinesq-nlsw-v1",
        model_weights_sha256="physics-deterministic-no-learned-weights",
        compute_device="initializing",
    )

    # ------------------------------------------------------------------
    # Step 1: Load Topobathymetry
    # ------------------------------------------------------------------
    t0 = prov.start_timer()
    bathy_m, grid_meta, bathy_source = _load_bathymetry(context)
    ny, nx = bathy_m.shape
    dx = float(grid_meta.get("dx", 5.0))
    dy = float(grid_meta.get("dy", 5.0))
    gt = GridTransform.from_grid_meta(grid_meta, nx=nx, ny=ny, dx=dx, dy=dy)

    prov.record_step(
        step_id="load_bathymetry",
        name="Ho'okipa Topobathymetry Grid Load",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "source": bathy_source,
            "grid_shape": [int(ny), int(nx)],
            "dx_m": dx,
            "dy_m": dy,
            "min_elev_m": round(float(bathy_m.min()), 2),
            "max_elev_m": round(float(bathy_m.max()), 2),
            "cudem_url": str(grid_meta.get("cudemUrl", "")),
            "cudem_sha256": str(grid_meta.get("cudemSha256", grid_meta.get("bathySha256", ""))),
        },
    )

    # ------------------------------------------------------------------
    # Step 2: Metocean Forcing Resolution
    # ------------------------------------------------------------------
    t0 = prov.start_timer()
    forcing = _resolve_metocean_forcing(context)
    primary = forcing["primary_swell"]
    secondary = forcing["secondary_swell"]

    prov.record_step(
        step_id="metocean_forcing",
        name="Offshore Swell, Tide & Maui Venturi Wind Forcing",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "buoy_id": forcing["buoy_id"],
            "buoy_timestamp": forcing["buoy_timestamp"],
            "primary_swell": {"hs_m": primary.hs_m, "tp_s": primary.tp_s, "dp_deg": primary.dp_deg},
            "secondary_swell": (
                {"hs_m": secondary.hs_m, "tp_s": secondary.tp_s, "dp_deg": secondary.dp_deg}
                if secondary is not None
                else None
            ),
            "tide_station": forcing["tide_station"],
            "tide_ft_mllw": round(forcing["tide_ft_mllw"], 2),
            "tide_datum_offset_m": round(forcing["datum_offset_m"], 3),
            "wind_model": forcing["wind_model"],
            "wind_speed_kt": round(forcing["wind_speed_kt"], 1),
            "wind_dir_deg": round(forcing["wind_dir_deg"], 1),
            "forecast_hours": forecast_hours,
        },
    )
    context.progress.report(18.0, "Running GPU phase-resolving Boussinesq wave solver")
    context.cancellation.raise_if_cancelled()

    # ------------------------------------------------------------------
    # Step 3: Phase-Resolving Wave Simulation
    # ------------------------------------------------------------------
    t0 = prov.start_timer()
    default_stride = 2 if (nx >= 240 and ny >= 160) else 1
    solver_cfg = SolverConfig(
        dx=dx,
        dy=dy,
        tide_m=float(forcing["tide_solver_m"]),
        axis_x_utm=gt.axis_x_utm,
        axis_y_utm=gt.axis_y_utm,
        primary_swell=primary,
        secondary_swell=secondary,
        spinup_s=float(params.get("spinup_s", 84.0)),
        record_s=float(params.get("record_s", 24.0)),
        blend_s=float(params.get("blend_s", 3.0)),
        output_fps=float(params.get("output_fps", 4.0)),
        frame_stride=int(params.get("frame_stride", default_stride)),
        enable_boussinesq=bool(params.get("enable_boussinesq", True)),
        prefer_backend=str(params.get("prefer_backend", "auto")),
    )

    def _on_progress(frac: float, msg: str) -> None:
        context.cancellation.raise_if_cancelled()
        context.progress.report(18.0 + 54.0 * frac, msg)

    sim = run_wave_simulation(bathy_m, solver_cfg, progress_callback=_on_progress)
    prov.compute_device = f"{sim.runtime.backend} @ {sim.runtime.device}"

    prov.record_step(
        step_id="gpu_wave_solver",
        name="Phase-Resolving Boussinesq Wave & Breaking Solver",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "backend": sim.runtime.backend,
            "device": sim.runtime.device,
            "peak_vram_mb": sim.runtime.peak_vram_mb,
            "wall_time_s": sim.runtime.wall_time_s,
            "num_steps": sim.runtime.num_steps,
            "dt_s": sim.runtime.dt_s,
            "spectral_component_count": len(sim.spectral_components),
            "max_hs_m": round(float(sim.hs_grid_m.max()), 3),
            "max_foam": round(float(sim.foam_max.max()), 3),
            "max_vel_ms": round(float(sim.vel_max_mag.max()), 3),
        },
    )

    # ------------------------------------------------------------------
    # Step 4: Ho'okipa 5-Peak Surf & Coastal-Hazard Run-Up Analytics
    # ------------------------------------------------------------------
    context.progress.report(78.0, "Computing 5-peak surf & coastal run-up analytics")
    context.cancellation.raise_if_cancelled()
    t0 = prov.start_timer()

    analytics = compute_hookipa_analytics(
        sim,
        bathy_m,
        grid_meta=grid_meta,
        tide_ft_mllw=forcing["tide_ft_mllw"],
        wind_speed_kt=forcing["wind_speed_kt"],
        wind_dir_from_deg=forcing["wind_dir_deg"],
        swell_dp_deg=primary.dp_deg,
        swell_tp_s=primary.tp_s,
        scenario_id=scenario_id,
        buoy_id=forcing["buoy_id"],
        tide_station=forcing["tide_station"],
        job_id=prov.job_id,
        attempt_id=prov.attempt_id,
    )

    peaks_path = context.workdir / "hookipa_peaks.parquet"
    analytics["peaks_gdf"].to_parquet(peaks_path, index=False)

    runup_path = context.workdir / "coastal_runup.parquet"
    analytics["runup_gdf"].to_parquet(runup_path, index=False)

    prov.record_step(
        step_id="hookipa_peak_analytics",
        name="Ho'okipa 5-Peak Surf & Coastal Run-Up Analytics",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "peak_count": len(analytics["peaks"]),
            "top_peak": max(analytics["peaks"], key=lambda p: p["breakQualityScore"])["name"],
            "r2_max_m": analytics["r2MaxM"],
            "king_tide_flag": analytics["kingTideFlag"],
            "wind_grooming": analytics["windGrooming"],
            "hazard_summary": analytics["hazardSummary"],
        },
    )

    # ------------------------------------------------------------------
    # Step 5: Export Preview COG + Quantized Wave Frames + Provenance
    # ------------------------------------------------------------------
    context.progress.report(88.0, "Exporting preview COG, wave frames & provenance")
    context.cancellation.raise_if_cancelled()
    t0 = prov.start_timer()

    preview_path = context.workdir / "wave_energy_preview.tif"
    cog_meta = _write_wave_energy_cog(preview_path, sim.hs_grid_m, gt)

    frames_bin_path = context.workdir / "wave_frames.bin"
    frames_meta_path = context.workdir / "wave_frames_meta.json"
    frames_meta = sim.write_frames(frames_bin_path, frames_meta_path, frames_url="wave_frames.bin")

    prov.record_step(
        step_id="export_artifacts",
        name="COG Preview & Quantized RGBA8 Wave Frames Export",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "preview_cog_bytes": preview_path.stat().st_size,
            "preview_cog_scale": cog_meta,
            "wave_frames_bytes": frames_bin_path.stat().st_size,
            "wave_frames_shape": [frames_meta["numFrames"], frames_meta["ny"], frames_meta["nx"], 4],
            "fps": frames_meta["fps"],
        },
    )

    trace_path = context.workdir / "trace.json"
    prov.write_trace(trace_path)

    artifact_map = {
        "hookipa_peaks.parquet": peaks_path,
        "coastal_runup.parquet": runup_path,
        "wave_energy_preview.tif": preview_path,
        "wave_frames.bin": frames_bin_path,
        "wave_frames_meta.json": frames_meta_path,
        "trace.json": trace_path,
    }

    summary = {
        "scenario_id": scenario_id,
        "mode": mode,
        "peak_count": len(analytics["peaks"]),
        "peaks": [
            {
                "id": p["id"],
                "name": p["name"],
                "face_height_ft": p["faceHeightFt"],
                "peel_angle_deg": p["peelAngleDeg"],
                "break_quality_score": p["breakQualityScore"],
                "rip_speed_kt": p["ripSpeedKt"],
            }
            for p in analytics["peaks"]
        ],
        "r2_max_m": analytics["r2MaxM"],
        "hazard_summary": analytics["hazardSummary"],
        "solver_backend": sim.runtime.backend,
        "wave_frames_bytes": frames_bin_path.stat().st_size,
    }

    provenance_path = context.workdir / "provenance.json"
    prov.write_provenance(
        provenance_path,
        inputs={
            "bathy_source": bathy_source,
            "cudem_url": str(grid_meta.get("cudemUrl", "")),
            "cudem_sha256": str(grid_meta.get("cudemSha256", grid_meta.get("bathySha256", ""))),
            "buoy_id": forcing["buoy_id"],
            "buoy_timestamp": forcing["buoy_timestamp"],
            "tide_station": forcing["tide_station"],
            "tide_ft_mllw": round(forcing["tide_ft_mllw"], 2),
            "tide_datum_offset_m": round(forcing["datum_offset_m"], 3),
            "primary_swell": {"hs_m": primary.hs_m, "tp_s": primary.tp_s, "dp_deg": primary.dp_deg},
            "wind_speed_kt": round(forcing["wind_speed_kt"], 1),
            "wind_dir_deg": round(forcing["wind_dir_deg"], 1),
            "solver_dt_s": sim.runtime.dt_s,
            "solver_steps": sim.runtime.num_steps,
        },
        summary=summary,
        artifact_paths=artifact_map,
    )

    for name, fpath in {**artifact_map, "provenance.json": provenance_path}.items():
        context.output.add_artifact(name, fpath)

    context.progress.report(100.0, "Completed")
    best_peak = max(analytics["peaks"], key=lambda p: p["breakQualityScore"])
    return GpResult.succeeded(
        f"Simulated Ho'okipa ({primary.hs_m * M_TO_FT:.1f} ft @ {primary.tp_s:.0f}s {primary.dp_deg:.0f}°, "
        f"tide {forcing['tide_ft_mllw']:+.1f} ft): top peak {best_peak['name']} "
        f"{best_peak['faceHeightFt']:.1f} ft face (score {best_peak['breakQualityScore']}), "
        f"R2% {analytics['r2MaxM']:.2f} m ({context.output.total_bytes / (1024 * 1024):.2f} MiB staged)."
    )
