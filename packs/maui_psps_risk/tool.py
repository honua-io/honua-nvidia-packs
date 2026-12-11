"""Honua Managed GPU Pack: `honua.utility.maui_psps_risk`.

Implements Honua's pure Apache-2.0 `execute(context: GpContextProtocol) -> GpResult`
contract for Hawaiian Electric (Maui Electric) Public Safety Power Shutoff (PSPS)
concurrent-criteria risk evaluation, surgical circuit sectionalizing, post-event
patrol safety gating, and Hawai'i PUC Docket 2025-0156 compliance provenance.

Emits all 6 Broker-safe (`< 64 MiB`) artifacts:
  1. `psps_spans.parquet`            — Span-by-span concurrent PSPS evaluation & energization
  2. `psps_impacted_parcels.parquet` — Impacted Maui TMK parcels & critical facility flags
  3. `psps_gust_preview.tif`         — LZW tiled GeoTIFF (COG) of peak pole-elevation gusts
  4. `sectionalizing_options.json`   — Full-zone vs. surgical switch isolation & patrol gate
  5. `puc_compliance_receipt.json`   — Immutable PUC Docket 2025-0156 audit bundle
  6. `trace.json` + `provenance.json` — 3-layer drill-down lineage & SHA-256 receipts

100% Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import LineString, box

from ..common.contract import GpContextProtocol, GpResult
from ..common.netguard import validate_local_input_path
from ..common.provenance import ProvenanceBuilder, sha256_file
from .sectionalizer import (
    FUEL_BREACH_INDEX,
    GUST_BREACH_MPH,
    RH_BREACH_PCT,
    build_patrol_segments,
    build_puc_compliance_receipt,
    build_representative_maui_grid,
    compute_energization,
    compute_surgical_sectionalizing,
    evaluate_patrol_gate,
    evaluate_spans,
)

PROCESS_ID = "honua.utility.maui_psps_risk"
MAUI_DEFAULT_BBOX = (-156.71, 20.68, -156.18, 21.02)  # (min_lon, min_lat, max_lon, max_lat)


def _load_json_input(
    context: GpContextProtocol,
    param_key: str,
    input_key: str,
) -> tuple[dict[str, Any] | None, Path | None]:
    p_val = context.params.get(param_key)
    if p_val:
        validated_p = validate_local_input_path(
            str(p_val), workdir=context.workdir, inputs=context.inputs
        )
        if validated_p.is_file():
            return json.loads(validated_p.read_text(encoding="utf-8")), validated_p
    if input_key in context.inputs and context.inputs[input_key].is_file():
        path = context.inputs[input_key]
        return json.loads(path.read_text(encoding="utf-8")), path
    return None, None


def _extract_span_weather_map(
    fire_weather: dict[str, Any] | None,
    *,
    forecast_hour: int = 0,
) -> dict[str, dict[str, Any]]:
    """Adapt fire-weather JSON into a per-span `{gustMphPole, gustMphGround, rhPct, fuelCuring}` map."""
    if not fire_weather:
        return {}

    out: dict[str, dict[str, Any]] = {}

    # Option 1: direct spanWeather / span_weather mapping or list
    span_w = fire_weather.get("spanWeather") or fire_weather.get("span_weather") or fire_weather.get("spans")
    if isinstance(span_w, dict):
        for sid, vals in span_w.items():
            if isinstance(vals, dict):
                out[str(sid)] = dict(vals)
    elif isinstance(span_w, list):
        for item in span_w:
            if isinstance(item, dict) and (item.get("id") or item.get("spanId")):
                sid = str(item.get("spanId") or item.get("id"))
                out[sid] = dict(item)

    # Option 2: hourly timeline entry for requested forecast_hour
    timeline = fire_weather.get("hourly") or fire_weather.get("timeline")
    if isinstance(timeline, list) and timeline:
        idx = max(0, min(len(timeline) - 1, int(forecast_hour)))
        step = timeline[idx]
        if isinstance(step, dict):
            step_spans = step.get("spanWeather") or step.get("spans")
            if isinstance(step_spans, dict):
                for sid, vals in step_spans.items():
                    if isinstance(vals, dict):
                        out.setdefault(str(sid), {}).update(vals)
            elif isinstance(step_spans, list):
                for item in step_spans:
                    if isinstance(item, dict) and (item.get("spanId") or item.get("id")):
                        sid = str(item.get("spanId") or item.get("id"))
                        out.setdefault(sid, {}).update(item)

    # Option 3: separate fuelCuringBySpan / fuelCuring.spanFuel map
    fuel_map = fire_weather.get("fuelCuringBySpan") or fire_weather.get("fuel_curing_by_span")
    if isinstance(fuel_map, dict):
        for sid, val in fuel_map.items():
            if isinstance(val, dict):
                fc = val.get("fuelCuring", val.get("curingIndex", val.get("index")))
                if fc is not None:
                    out.setdefault(str(sid), {})["fuelCuring"] = float(fc)
            elif val is not None:
                out.setdefault(str(sid), {})["fuelCuring"] = float(val)

    fc_doc = fire_weather.get("fuelCuring")
    if isinstance(fc_doc, dict) and isinstance(fc_doc.get("spanFuel"), list):
        for item in fc_doc["spanFuel"]:
            if isinstance(item, dict) and item.get("spanId") and item.get("fuelCuring") is not None:
                out.setdefault(str(item["spanId"]), {})["fuelCuring"] = float(item["fuelCuring"])

    return out


def _build_gust_raster(
    spans: list[dict[str, Any]],
    fire_weather: dict[str, Any] | None,
    bbox: tuple[float, float, float, float],
    *,
    width: int = 240,
    height: int = 160,
) -> np.ndarray:
    """Build a 2D peak pole-elevation gust raster (mph) across Maui for COG preview."""
    min_lon, min_lat, max_lon, max_lat = bbox

    # If fire_weather already contains a 2D or 3D wind speed grid at pole level (level 0), resample it
    w3d = (fire_weather or {}).get("wind3d") or (fire_weather or {}).get("windField3d")
    if isinstance(w3d, dict):
        speed = w3d.get("speedMph") or w3d.get("gustMph")
        if isinstance(speed, list) and speed:
            arr = np.asarray(speed, dtype=np.float32)
            wnx = int(w3d.get("nx", 0) or 0)
            wny = int(w3d.get("ny", 0) or 0)
            if arr.ndim == 1 and wnx > 0 and wny > 0 and arr.size >= wnx * wny:
                arr2d = arr[: wnx * wny].reshape((wny, wnx))
            elif arr.ndim == 3 and arr.shape[0] >= 1:
                arr2d = arr[0]
            elif arr.ndim == 2:
                arr2d = arr
            else:
                arr2d = None
            if arr2d is not None and arr2d.size > 0:
                # Resample to (height, width)
                sy = np.linspace(0, arr2d.shape[0] - 1, height)
                sx = np.linspace(0, arr2d.shape[1] - 1, width)
                iy = np.clip(np.round(sy).astype(int), 0, arr2d.shape[0] - 1)
                ix = np.clip(np.round(sx).astype(int), 0, arr2d.shape[1] - 1)
                return np.asarray(arr2d[np.ix_(iy, ix)], dtype=np.float32)

    # Otherwise build smooth IDW field from span pole gusts over Maui bbox
    lons = np.linspace(min_lon, max_lon, width, dtype=np.float32)
    lats = np.linspace(max_lat, min_lat, height, dtype=np.float32)  # North-up raster rows
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    pts: list[tuple[float, float, float]] = []
    for sp in spans:
        coords = sp.get("coordinates") or sp.get("coords") or []
        if coords:
            mid = coords[len(coords) // 2]
            pts.append((float(mid[0]), float(mid[1]), float(sp.get("gustMphPole", 20.0))))

    if not pts:
        return np.full((height, width), 20.0, dtype=np.float32)

    num = np.zeros((height, width), dtype=np.float32)
    den = np.zeros((height, width), dtype=np.float32)
    eps = 1e-4
    for px, py, g in pts:
        d2 = (lon_grid - px) ** 2 + (lat_grid - py) ** 2 + eps
        w = 1.0 / d2
        num += w * g
        den += w
    field = num / np.maximum(den, 1e-6)
    return np.clip(field, 0.0, 120.0).astype(np.float32)


def _write_gust_preview_cog(
    path: Path,
    gust_mph: np.ndarray,
    bbox: tuple[float, float, float, float],
) -> dict[str, Any]:
    """Write a compact 8-bit LZW tiled Cloud Optimized GeoTIFF of peak pole gusts."""
    min_lon, min_lat, max_lon, max_lat = bbox
    g_max = max(float(np.nanmax(gust_mph)), 45.0)
    scale = g_max / 254.0
    scaled = np.where(
        np.isfinite(gust_mph) & (gust_mph > 0.1),
        np.clip(np.round(gust_mph / scale) + 1.0, 1.0, 255.0),
        0.0,
    ).astype(np.uint8)

    h, w = scaled.shape
    blk_x = 128 if w >= 128 else max(16, (w // 16) * 16)
    blk_y = 128 if h >= 128 else max(16, (h // 16) * 16)
    transform = from_bounds(min_lon, min_lat, max_lon, max_lat, w, h)

    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": "uint8",
        "crs": "EPSG:4326",
        "transform": transform,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": blk_x,
        "blockysize": blk_y,
        "nodata": 0,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(scaled, 1)
        dst.update_tags(
            metric="peak_pole_gust_mph",
            max_gust_mph=f"{g_max:.2f}",
            scale_mph_per_unit=f"{scale:.6f}",
            heco_breach_threshold_mph="45.0",
        )
    return {
        "maxGustMph": round(g_max, 2),
        "scaleMphPerUnit": round(scale, 6),
        "width": int(w),
        "height": int(h),
    }


def _span_geometry(span: dict[str, Any]) -> LineString:
    coords = span.get("coordinates") or span.get("coords") or []
    pts: list[tuple[float, float]] = []
    for c in coords:
        if isinstance(c, (list, tuple)) and len(c) >= 2:
            pts.append((float(c[0]), float(c[1])))
    if len(pts) >= 2:
        return LineString(pts)
    lon = float(span.get("lon", -156.50))
    lat = float(span.get("lat", 20.85))
    return LineString([(lon - 0.002, lat), (lon + 0.002, lat)])


def _build_impacted_parcels_gdf(
    spans: list[dict[str, Any]],
    critical_assets: list[dict[str, Any]],
    full_zone_de: set[str],
    surgical_de: set[str],
    *,
    job_id: str,
    attempt_id: str,
) -> gpd.GeoDataFrame:
    """Construct `psps_impacted_parcels.parquet` combining span TMK clusters & critical assets."""
    assets_by_span: dict[str, list[dict[str, Any]]] = {}
    for a in critical_assets:
        sid = str(a.get("spanId", ""))
        if sid:
            assets_by_span.setdefault(sid, []).append(a)

    rows: list[dict[str, Any]] = []
    for idx, sp in enumerate(spans):
        sid = sp["id"]
        in_fz = sid in full_zone_de
        in_sg = sid in surgical_de
        tmk_cnt = int(sp.get("tmkCount", 0))
        if not in_fz and not in_sg and sid not in assets_by_span:
            continue

        line = _span_geometry(sp)
        mid = line.interpolate(0.5, normalized=True)
        # Small representative parcel footprint box (~120m) around span midpoint or asset
        pad = 0.0011
        poly = box(mid.x - pad, mid.y - pad, mid.x + pad, mid.y + pad)

        span_assets = assets_by_span.get(sid, [])
        crit_flag = len(span_assets) > 0
        crit_type = str(span_assets[0].get("category", span_assets[0].get("type", ""))) if crit_flag else ""
        crit_name = str(span_assets[0].get("name", "")) if crit_flag else ""

        zone_id = str(sp.get("zoneId", ""))
        feeder_id = str(sp.get("feederId", sp.get("circuitId", "")))
        tmk_prefix = {"WM": "246", "UC": "223", "CS": "238"}.get(zone_id, "240")
        tmk_code = f"{tmk_prefix}{idx + 101:05d}"

        rows.append(
            {
                "geometry": poly,
                "tmk": tmk_code,
                "zone_id": zone_id,
                "feeder_id": feeder_id,
                "span_id": sid,
                "parcel_cluster_count": tmk_cnt,
                "customer_estimate": int(sp.get("customerCount", sp.get("customerEstimate", round(tmk_cnt * 1.42)))),
                "impact_full_zone": bool(in_fz),
                "impact_surgical": bool(in_sg),
                "saved_by_surgical": bool(in_fz and not in_sg),
                "critical_facility_flag": crit_flag,
                "critical_facility_type": crit_type,
                "critical_facility_name": crit_name,
                "psps_status": str(sp.get("pspsStatus", "normal")),
                "job_id": job_id,
                "attempt_id": attempt_id,
                "trace_step_ref": "surgical_sectionalizing",
            }
        )

    if rows:
        return gpd.GeoDataFrame(rows, crs="EPSG:4326")

    return gpd.GeoDataFrame(
        columns=[
            "geometry",
            "tmk",
            "zone_id",
            "feeder_id",
            "span_id",
            "parcel_cluster_count",
            "customer_estimate",
            "impact_full_zone",
            "impact_surgical",
            "saved_by_surgical",
            "critical_facility_flag",
            "critical_facility_type",
            "critical_facility_name",
            "psps_status",
            "job_id",
            "attempt_id",
            "trace_step_ref",
        ],
        crs="EPSG:4326",
    )


def execute(context: GpContextProtocol) -> GpResult:
    """Honua GP entrypoint: `packs.maui_psps_risk.tool:execute`."""
    params = context.params
    scenario_id = str(params.get("scenario_id", params.get("scenario", "downslope_red_flag_48h")))
    scenario_label = str(params.get("scenario_label", "Maui Downslope Red-Flag PSPS Evaluation"))
    forecast_hour = int(params.get("forecast_hour", 0))
    use_live = bool(params.get("use_live_feeds", False))
    gust_threshold_mph = float(params.get("gust_threshold_mph", GUST_BREACH_MPH))
    rh_threshold_pct = float(params.get("rh_threshold_pct", RH_BREACH_PCT))
    fuel_curing_threshold = float(params.get("fuel_curing_threshold", FUEL_BREACH_INDEX))
    sectionalizing_mode = str(params.get("sectionalizing_mode", "surgical"))
    open_switch_ids = [str(s) for s in (params.get("open_switch_ids") or [])]

    context.log.info(f"Starting {PROCESS_ID} (scenario={scenario_id}, hour={forecast_hour})")
    context.progress.report(5.0, "Initializing HECO Maui PSPS risk pack & provenance")
    context.cancellation.raise_if_cancelled()

    prov = ProvenanceBuilder(
        process_id=PROCESS_ID,
        job_id=str(params.get("job_id")) if params.get("job_id") else None,
        model_id="heco-maui-psps-sectionalizer-v1",
        model_weights_sha256=str(params.get("model_digest", "puc-docket-2025-0156-order-42228")),
        compute_device="cpu-graph-solver",
    )

    # ------------------------------------------------------------------
    # Step 1: Load Maui Grid Topology & Fire-Weather / Fuel Curing Feeds
    # ------------------------------------------------------------------
    t0 = prov.start_timer()
    grid_doc, grid_path = _load_json_input(context, "grid_base_path", "maui_grid_base.json")
    weather_doc, weather_path = _load_json_input(context, "fire_weather_path", "maui_fire_weather.json")
    terrain_meta, _ = _load_json_input(context, "terrain_json_path", "maui_terrain.json")

    data_source_mode = "local-files" if grid_doc is not None else "representative-offline"
    if grid_doc is None and use_live:
        try:
            from .grid_ingest import build_maui_grid_base  # type: ignore[import-not-found]

            grid_doc = build_maui_grid_base()
            data_source_mode = "live-osm-tmk"
        except Exception as exc:
            context.log.warn(f"Live grid ingest unavailable ({exc}); using representative Maui corridor topology.")

    if weather_doc is None and use_live:
        try:
            from .fire_weather import build_maui_fire_weather  # type: ignore[import-not-found]

            weather_doc = build_maui_fire_weather(grid_doc)
        except Exception as exc:
            context.log.warn(f"Live fire-weather fetch unavailable ({exc}); using span weather attributes.")

    if grid_doc is None:
        red_flag = scenario_id != "live_maui_today"
        grid_doc = build_representative_maui_grid(red_flag=red_flag)

    bbox = MAUI_DEFAULT_BBOX
    if isinstance(terrain_meta, dict):
        raw_bbox = terrain_meta.get("bboxWgs84") or terrain_meta.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            bbox = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))

    prov.record_step(
        step_id="ingest_grid_weather",
        name="Maui Grid Topology & Fire-Weather / Fuel Curing Load",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "sourceMode": data_source_mode,
            "spanCount": len(grid_doc.get("spans") or []),
            "switchCount": len(grid_doc.get("switches") or []),
            "criticalAssetCount": len(grid_doc.get("criticalAssets") or []),
            "gridSha256": sha256_file(grid_path) if grid_path else "inline",
            "weatherSha256": sha256_file(weather_path) if weather_path else "inline",
        },
    )

    # ------------------------------------------------------------------
    # Step 2: HECO PUC Docket 2025-0156 Concurrent 3-Factor Evaluation
    # ------------------------------------------------------------------
    context.progress.report(30.0, "Evaluating HECO concurrent 3-factor PSPS criteria")
    context.cancellation.raise_if_cancelled()
    t0 = prov.start_timer()

    weather_by_span = _extract_span_weather_map(weather_doc, forecast_hour=forecast_hour)
    evaluated_spans = evaluate_spans(
        grid_doc.get("spans") or [],
        weather_by_span=weather_by_span,
        gust_threshold_mph=gust_threshold_mph,
        rh_threshold_pct=rh_threshold_pct,
        fuel_curing_threshold=fuel_curing_threshold,
    )
    grid_eval = dict(grid_doc)
    grid_eval["spans"] = evaluated_spans

    breach_count = sum(1 for s in evaluated_spans if s["pspsStatus"] == "breach")
    watch_count = sum(1 for s in evaluated_spans if s["pspsStatus"] == "watch")
    normal_count = sum(1 for s in evaluated_spans if s["pspsStatus"] == "normal")
    peak_pole_gust = max((float(s["gustMphPole"]) for s in evaluated_spans), default=0.0)
    peak_ground_gust = max((float(s["gustMphGround"]) for s in evaluated_spans), default=0.0)

    prov.record_step(
        step_id="concurrent_criteria_eval",
        name="HECO PUC 2025-0156 Concurrent 3-Factor Evaluation",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "breachSpans": breach_count,
            "watchSpans": watch_count,
            "normalSpans": normal_count,
            "peakGustMphPole": round(peak_pole_gust, 1),
            "peakGustMphGround": round(peak_ground_gust, 1),
        },
    )

    # ------------------------------------------------------------------
    # Step 3: Circuit Graph Reachability & Optimal Surgical Sectionalizing
    # ------------------------------------------------------------------
    context.progress.report(55.0, "Computing surgical sectionalizing vs. full-zone shutoff")
    context.cancellation.raise_if_cancelled()
    t0 = prov.start_timer()

    sectionalizing = compute_surgical_sectionalizing(grid_eval)
    if open_switch_ids:
        custom_states = {str(sw["id"]): "closed" for sw in (grid_eval.get("switches") or []) if sw.get("id")}
        for sw_id in open_switch_ids:
            custom_states[sw_id] = "open"
        sectionalizing["customSwitchEvaluation"] = compute_energization(grid_eval, switch_states=custom_states)
    sectionalizing["selectedMode"] = sectionalizing_mode
    full_zone_de = set(sectionalizing["fullZone"]["deenergizedSpanIds"])
    surgical_de = set(sectionalizing["surgical"]["deenergizedSpanIds"])

    # Patrol & Re-Energization Safety Gate
    raw_patrol = params.get("patrol_segments")
    if isinstance(raw_patrol, list) and raw_patrol:
        patrol_segments = [dict(s) for s in raw_patrol]
    else:
        cleared_frac = float(params.get("patrol_cleared_fraction", 0.68 if scenario_id == "post_event_patrol" else 0.0))
        patrol_wind = params.get("current_max_gust_mph")
        patrol_segments = build_patrol_segments(
            evaluated_spans,
            surgical_de,
            cleared_fraction=cleared_frac,
            max_wind_override_mph=float(patrol_wind) if patrol_wind is not None else None,
        )

    current_gust_for_gate = float(
        params.get(
            "current_max_gust_mph",
            max((float(s.get("maxWindMph", peak_pole_gust)) for s in patrol_segments), default=peak_pole_gust),
        )
    )
    patrol_gate = evaluate_patrol_gate(patrol_segments, current_gust_for_gate)

    prov.record_step(
        step_id="surgical_sectionalizing",
        name="Circuit Reachability, Surgical Sectionalizing & Patrol Gate",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "fullZoneTmks": sectionalizing["fullZone"]["impactedTmks"],
            "surgicalTmks": sectionalizing["surgical"]["impactedTmks"],
            "savedTmks": sectionalizing["savings"]["savedTmks"],
            "savedPct": sectionalizing["savings"]["savedPct"],
            "waterPumpsPreserved": sectionalizing["savings"]["waterPumpsPreserved"],
            "recommendedSwitchOpens": sectionalizing["savings"]["recommendedSwitchOpens"],
            "patrolCanReenergize": patrol_gate["canReenergize"],
        },
    )

    # ------------------------------------------------------------------
    # Step 4: Write Broker-Safe Geospatial & Governance Artifacts (<64 MiB)
    # ------------------------------------------------------------------
    context.progress.report(78.0, "Writing GeoParquet, COG, Sectionalizing & PUC Receipt artifacts")
    context.cancellation.raise_if_cancelled()
    t0 = prov.start_timer()

    workdir = context.workdir
    workdir.mkdir(parents=True, exist_ok=True)

    # 1. psps_spans.parquet
    patrol_status_by_span: dict[str, str] = {}
    for seg in patrol_segments:
        for sid in seg.get("spanIds") or []:
            patrol_status_by_span[str(sid)] = str(seg.get("status", "pending"))

    span_rows: list[dict[str, Any]] = []
    for sp in evaluated_spans:
        sid = sp["id"]
        span_rows.append(
            {
                "geometry": _span_geometry(sp),
                "span_id": sid,
                "name": str(sp.get("name", sid)),
                "feeder_id": str(sp.get("feederId", sp.get("circuitId", ""))),
                "zone_id": str(sp.get("zoneId", "")),
                "elev_m": float(sp.get("elevM", sp.get("elevationM", 0.0))),
                "length_miles": float(sp.get("lengthMiles", 0.25)),
                "gust_mph_pole": float(sp["gustMphPole"]),
                "gust_mph_ground": float(sp["gustMphGround"]),
                "pole_ground_delta_mph": float(sp["poleGroundDeltaMph"]),
                "rh_pct": float(sp["rhPct"]),
                "fuel_curing": float(sp["fuelCuring"]),
                "psps_status": str(sp["pspsStatus"]),
                "factors_met": int(sp["factorsMet"]),
                "risk_score": float(sp["riskScore"]),
                "energized_full_zone": sid not in full_zone_de,
                "energized_surgical": sid not in surgical_de,
                "patrol_status": patrol_status_by_span.get(sid, "n/a"),
                "tmk_count": int(sp.get("tmkCount", 0)),
                "customer_count": int(sp.get("customerCount", sp.get("customerEstimate", 0))),
                "job_id": prov.job_id,
                "attempt_id": prov.attempt_id,
                "trace_step_ref": "concurrent_criteria_eval",
            }
        )

    spans_gdf = (
        gpd.GeoDataFrame(span_rows, crs="EPSG:4326")
        if span_rows
        else gpd.GeoDataFrame(columns=["geometry", "span_id"], crs="EPSG:4326")
    )
    spans_path = workdir / "psps_spans.parquet"
    spans_gdf.to_parquet(spans_path, index=False)

    # 2. psps_impacted_parcels.parquet
    parcels_gdf = _build_impacted_parcels_gdf(
        evaluated_spans,
        grid_eval.get("criticalAssets") or [],
        full_zone_de,
        surgical_de,
        job_id=prov.job_id,
        attempt_id=prov.attempt_id,
    )
    parcels_path = workdir / "psps_impacted_parcels.parquet"
    parcels_gdf.to_parquet(parcels_path, index=False)

    # 3. psps_gust_preview.tif
    gust_raster = _build_gust_raster(evaluated_spans, weather_doc, bbox)
    gust_preview_path = workdir / "psps_gust_preview.tif"
    cog_meta = _write_gust_preview_cog(gust_preview_path, gust_raster, bbox)

    # 4. sectionalizing_options.json
    options_payload = dict(sectionalizing)
    options_payload["patrolGate"] = patrol_gate
    options_payload["scenarioId"] = scenario_id
    options_payload["forecastHour"] = forecast_hour
    options_path = workdir / "sectionalizing_options.json"
    options_path.write_text(json.dumps(options_payload, indent=2), encoding="utf-8")

    # 5. puc_compliance_receipt.json
    weather_prov = (weather_doc or {}).get("provenance") or {}
    digests = {
        "wrfModelDigest": weather_prov.get("wrfDigest", "pacioos-wrf-hi-3km-live"),
        "earth2ModelDigest": weather_prov.get("earth2Digest", "nvidia-earth2-synoptic-fallback"),
        "demDigest": (terrain_meta or {}).get("demSha256", "noaa-cudem-usgs-3dep-maui-10m"),
        "gridTopologyDigest": sha256_file(grid_path) if grid_path else "osm-maui-demo-topology",
        "fuelCuringDigest": weather_prov.get("fuelCuringDigest", "sentinel2-l2a-geonemo-clay"),
        "sentinel2StacIds": weather_prov.get("sentinel2StacIds") or ["S2A_MSIL2A_MAUI_CORRIDOR_LATEST"],
    }
    puc_receipt = build_puc_compliance_receipt(
        scenario_id=scenario_id,
        scenario_label=scenario_label,
        spans=evaluated_spans,
        sectionalizing=sectionalizing,
        patrol_gate=patrol_gate,
        provenance_digests=digests,
        forecast_hour=forecast_hour,
    )
    receipt_path = workdir / "puc_compliance_receipt.json"
    receipt_path.write_text(json.dumps(puc_receipt, indent=2), encoding="utf-8")

    prov.record_step(
        step_id="emit_artifacts",
        name="Write GeoParquet, Gust COG, Sectionalizing & PUC Audit Artifacts",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "spansRows": len(spans_gdf),
            "parcelsRows": len(parcels_gdf),
            "gustPreviewCog": cog_meta,
            "pucReceiptId": puc_receipt["receiptId"],
            "pucReceiptSha256": puc_receipt["receiptSha256"],
        },
    )

    # 6. trace.json + provenance.json
    context.progress.report(94.0, "Finalizing 3-layer provenance & registering Broker artifacts")
    trace_path = workdir / "trace.json"
    prov.write_trace(trace_path)

    artifact_map = {
        "psps_spans.parquet": spans_path,
        "psps_impacted_parcels.parquet": parcels_path,
        "psps_gust_preview.tif": gust_preview_path,
        "sectionalizing_options.json": options_path,
        "puc_compliance_receipt.json": receipt_path,
        "trace.json": trace_path,
    }
    provenance_path = workdir / "provenance.json"
    prov.write_provenance(
        provenance_path,
        inputs={
            "scenarioId": scenario_id,
            "forecastHour": forecast_hour,
            "sourceMode": data_source_mode,
            "bboxWgs84": list(bbox),
        },
        summary={
            "breachSpans": breach_count,
            "watchSpans": watch_count,
            "normalSpans": normal_count,
            "fullZoneTmks": sectionalizing["fullZone"]["impactedTmks"],
            "surgicalTmks": sectionalizing["surgical"]["impactedTmks"],
            "savedTmks": sectionalizing["savings"]["savedTmks"],
            "savedPct": sectionalizing["savings"]["savedPct"],
            "waterPumpsPreserved": sectionalizing["savings"]["waterPumpsPreserved"],
            "patrolCanReenergize": patrol_gate["canReenergize"],
            "pucReceiptId": puc_receipt["receiptId"],
            "pucReceiptSha256": puc_receipt["receiptSha256"],
        },
        artifact_paths=artifact_map,
    )
    artifact_map["provenance.json"] = provenance_path

    for name, path in artifact_map.items():
        context.output.add_artifact(name, path)

    context.progress.report(100.0, "Completed HECO Maui PSPS risk & sectionalizing pack")
    return GpResult.succeeded(
        f"Evaluated {len(evaluated_spans)} Maui spans ({breach_count} breach, {watch_count} watch); "
        f"surgical sectionalizing saves {sectionalizing['savings']['savedTmks']:,} TMKs "
        f"({sectionalizing['savings']['savedPct']}%) and preserves "
        f"{sectionalizing['savings']['waterPumpsPreserved']}/{sectionalizing['savings']['totalWaterPumps']} "
        f"water pumps; PUC receipt {puc_receipt['receiptId']}."
    )
