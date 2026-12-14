"""WRF-SFIRE arrival-time isochrone polygonization, heat-flux COG, and exposure joins.

Converts parsed OpenWFM ``WrfSfireDataset`` grids into:
  1. ``wrf_sfire_isochrones.parquet`` — Valid WGS84 GeoParquet 1h/3h/6h/12h/24h arrival polygons
  2. ``wrf_sfire_heat_flux.tif``      — Multi-band LZW tiled COG (peak heat flux, arrival hours, FMC)
  3. ``wrf_sfire_exposure_summary.json`` — Automated structure & evacuation-corridor exposure rollups

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.transform import from_bounds
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.validation import make_valid

from .wrfout_parser import WrfSfireDataset

DEFAULT_ISOCHRONE_HOURS: tuple[float, ...] = (1.0, 3.0, 6.0, 12.0, 24.0)
UTM10N_CRS = "EPSG:32610"
WGS84_CRS = "EPSG:4326"
SQM_PER_ACRE = 4046.8564224
KM_PER_MILE = 1.609344


def _grid_fire_fields_wgs84(
    ds: WrfSfireDataset,
    *,
    target_res_m: float = 50.0,
) -> tuple[dict[str, np.ndarray], Any, tuple[float, float, float, float]]:
    """Regrid curvilinear trimmed fire subgrid onto a north-up WGS84 raster grid.

    Uses fast nearest-neighbor / splatting in regular WGS84 space derived directly
    from ``(FXLAT, FXLONG)``, handling both regular lat-lon and rotated Lambert
    Conformal Conic WRF-SFIRE subgrids cleanly.
    """
    lat = ds.fxlat
    lon = ds.fxlong
    west = float(np.nanmin(lon))
    east = float(np.nanmax(lon))
    south = float(np.nanmin(lat))
    north = float(np.nanmax(lat))
    mid_lat = 0.5 * (south + north)

    # Determine output raster dimensions bounded so artifacts stay crisp and compact
    deg_per_m_lat = 1.0 / 111_320.0
    deg_per_m_lon = 1.0 / (111_320.0 * max(0.2, math.cos(math.radians(mid_lat))))

    # Native fire cell spacing in degrees
    native_dlat = (north - south) / max(1, lat.shape[0] - 1)
    native_dlon = (east - west) / max(1, lon.shape[1] - 1)
    eff_dlat = max(native_dlat, target_res_m * deg_per_m_lat)
    eff_dlon = max(native_dlon, target_res_m * deg_per_m_lon)

    nx = int(np.clip(round((east - west) / eff_dlon) + 1, 32, 1200))
    ny = int(np.clip(round((north - south) / eff_dlat) + 1, 32, 1200))
    transform = from_bounds(west, south, east, north, nx, ny)

    # Map each subgrid cell (r, c) into output north-up raster index
    col_idx = np.clip(
        np.floor((lon - west) / max(1e-9, east - west) * nx).astype(np.int32),
        0,
        nx - 1,
    )
    row_idx = np.clip(
        np.floor((north - lat) / max(1e-9, north - south) * ny).astype(np.int32),
        0,
        ny - 1,
    )

    # Accumulate minimum arrival hour, maximum heat flux, and mean FMC per raster pixel
    arrival_grid = np.full((ny, nx), np.inf, dtype=np.float32)
    hfx_grid = np.full((ny, nx), 0.0, dtype=np.float32)
    fmc_sum = np.zeros((ny, nx), dtype=np.float64)
    fmc_cnt = np.zeros((ny, nx), dtype=np.int32)

    flat_r = row_idx.ravel()
    flat_c = col_idx.ravel()
    flat_arr = ds.arrival_hours.ravel()
    flat_hfx = ds.peak_heat_flux_w_m2.ravel()

    valid_arr = np.isfinite(flat_arr)
    if np.any(valid_arr):
        np.minimum.at(arrival_grid, (flat_r[valid_arr], flat_c[valid_arr]), flat_arr[valid_arr])
    arrival_grid = np.where(np.isfinite(arrival_grid), arrival_grid, np.nan).astype(np.float32)

    valid_hfx = np.isfinite(flat_hfx) & (flat_hfx > 0.0)
    if np.any(valid_hfx):
        np.maximum.at(hfx_grid, (flat_r[valid_hfx], flat_c[valid_hfx]), flat_hfx[valid_hfx])

    if ds.fmc_g_pct is not None:
        flat_fmc = ds.fmc_g_pct.ravel()
        valid_fmc = np.isfinite(flat_fmc) & (flat_fmc >= 0.0)
        if np.any(valid_fmc):
            np.add.at(fmc_sum, (flat_r[valid_fmc], flat_c[valid_fmc]), flat_fmc[valid_fmc])
            np.add.at(fmc_cnt, (flat_r[valid_fmc], flat_c[valid_fmc]), 1)
    fmc_grid = np.where(fmc_cnt > 0, fmc_sum / np.maximum(fmc_cnt, 1), np.nan).astype(np.float32)

    return (
        {
            "arrival_hours": arrival_grid,
            "peak_heat_flux_w_m2": hfx_grid,
            "fmc_g_pct": fmc_grid,
        },
        transform,
        (west, south, east, north),
    )


def _write_heat_flux_cog(
    out_path: Path,
    grids: dict[str, np.ndarray],
    transform: Any,
    ds: WrfSfireDataset,
) -> Path:
    hfx = grids["peak_heat_flux_w_m2"].astype(np.float32)
    arr = grids["arrival_hours"].astype(np.float32)
    fmc = grids["fmc_g_pct"].astype(np.float32)
    ny, nx = hfx.shape

    profile = {
        "driver": "GTiff",
        "height": ny,
        "width": nx,
        "count": 3,
        "dtype": "float32",
        "crs": WGS84_CRS,
        "transform": transform,
        "nodata": -9999.0,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "DEFLATE",
        "predictor": 3,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(np.where(np.isfinite(hfx), hfx, -9999.0).astype(np.float32), 1)
        dst.write(np.where(np.isfinite(arr), arr, -9999.0).astype(np.float32), 2)
        dst.write(np.where(np.isfinite(fmc), fmc, -9999.0).astype(np.float32), 3)
        dst.set_band_description(1, "peak_heat_flux_w_m2")
        dst.set_band_description(2, "arrival_time_hours")
        dst.set_band_description(3, "ground_fuel_moisture_pct")
        dst.update_tags(
            WRF_SFIRE_TITLE=ds.title,
            IS_SYNTHETIC_BENCHMARK=str(ds.is_synthetic_benchmark).lower(),
            SR_X=str(ds.sr_x),
            SR_Y=str(ds.sr_y),
        )
    return out_path


def _polygonize_mask(mask: np.ndarray, transform: Any) -> Any | None:
    if not np.any(mask):
        return None
    u8 = mask.astype(np.uint8)
    polys = [
        shape(geom)
        for geom, val in shapes(u8, mask=mask, transform=transform)
        if int(val) == 1
    ]
    if not polys:
        return None
    merged = unary_union(polys)
    valid = make_valid(merged)
    if valid.is_empty:
        return None
    return valid


def _detect_damage_column(gdf: gpd.GeoDataFrame) -> str | None:
    for col in ("DAMAGE", "damage", "damage_class", "DAMAGE_CLASS"):
        if col in gdf.columns:
            return col
    return None


def _detect_road_name_column(gdf: gpd.GeoDataFrame) -> str | None:
    for col in ("corridor_name", "corridor", "name", "road_name", "ref", "NAME", "REF"):
        if col in gdf.columns:
            return col
    return None


def _extract_route_number(label: str) -> str | None:
    """Extract highway/state-route number token from labels like 'Highway 236' or 'State Rte 9'."""
    match = re.search(
        r"\b(?:highway|hwy|state\s+rte|state\s+route|sr|rte|route|ca)[-\s#]*(\d+[a-z]?)\b",
        label,
        flags=re.IGNORECASE,
    )
    return match.group(1).lower() if match else None


def _dedup_corridor_geoms_utm(geoms: list[Any], *, parallel_tol_m: float = 2.0) -> Any | None:
    """Merge exact and near-collinear/parallel duplicate route aliases in EPSG:32610 meters.

    First removes exact collinear overlap via ``unary_union`` / ``difference``, then checks
    whether any remaining segment lies predominantly within ``parallel_tol_m`` of an already-kept
    centerline (catching reprojection chord sag or dual-digitized route aliases without
    truncating genuine branching spur roads).
    """
    feats = [g for g in geoms if g is not None and not g.is_empty and float(g.length) > 1e-3]
    if not feats:
        return None
    if len(feats) == 1:
        return feats[0]

    feats.sort(key=lambda g: float(g.length), reverse=True)
    kept: list[Any] = [feats[0]]
    accum_union = feats[0]
    accum_buf = feats[0].buffer(parallel_tol_m, quad_segs=2)

    for g in feats[1:]:
        if not g.intersects(accum_buf):
            kept.append(g)
            accum_union = unary_union([accum_union, g])
            accum_buf = unary_union([accum_buf, g.buffer(parallel_tol_m, quad_segs=2)])
            continue

        rem_exact = g.difference(accum_union)
        if rem_exact.is_empty or float(rem_exact.length) <= 1e-3:
            continue
        rem_buf = rem_exact.difference(accum_buf)
        if rem_buf.is_empty or float(rem_buf.length) <= parallel_tol_m:
            continue

        chosen = rem_buf if (float(rem_buf.length) / float(rem_exact.length) < 0.90) else rem_exact
        kept.append(chosen)
        accum_union = unary_union([accum_union, chosen])
        accum_buf = unary_union([accum_buf, chosen.buffer(parallel_tol_m, quad_segs=2)])

    return unary_union(kept)


def _deduplicate_evac_corridors_utm(
    roads_utm: gpd.GeoDataFrame | None,
    road_name_col: str | None,
) -> tuple[dict[str, Any], Any | None, float, dict[str, float]]:
    """Deduplicate overlapping road route aliases via exact ``unary_union`` in EPSG:32610.

    Handles both:
      1. Within-corridor TIGERweb / OSM route aliases sharing identical or near-collinear
         centerlines (e.g. ``Big Basin Hwy`` + ``State Rte 236``, ``Empire Grade`` +
         ``Empire Grade Rd``, ``State Rte 9`` + ``Hwy 9``) via per-corridor ``unary_union``
         and near-parallel segment deduplication.
      2. Cross-corridor mis-attributed alias segments (a non-numbered alias row in corridor A
         that is >=99% collinear with another corridor B's officially numbered route) so no
         shared roadway segment is ever double-counted across corridors.

    Returns ``(corridor_unions, all_roads_union, raw_total_km, corridor_totals_km)``.
    """
    if roads_utm is None or roads_utm.empty:
        return {}, None, 0.0, {}

    valid_rows = roads_utm[roads_utm.geometry.notna() & (~roads_utm.geometry.is_empty)].copy()
    if valid_rows.empty:
        return {}, None, 0.0, {}

    raw_total_km = float(valid_rows.geometry.length.sum() / 1000.0)

    if road_name_col is None:
        all_union = _dedup_corridor_geoms_utm(list(valid_rows.geometry))
        return {}, all_union, raw_total_km, {}

    valid_rows["_corridor_key"] = (
        valid_rows[road_name_col].fillna("Unnamed Corridor").astype(str).str.strip().replace("", "Unnamed Corridor")
    )
    subname_col = "name" if ("name" in valid_rows.columns and road_name_col != "name") else None

    # Identify each numbered corridor's primary-route geometry (segments carrying its route number)
    corridor_route_nums: dict[str, str | None] = {
        cname: _extract_route_number(cname) for cname in valid_rows["_corridor_key"].unique()
    }
    primary_route_unions: dict[str, Any] = {}
    if subname_col is not None:
        for cname, grp in valid_rows.groupby("_corridor_key"):
            rnum = corridor_route_nums[cname]
            if rnum is None:
                continue
            sub_names = grp[subname_col].fillna("").astype(str)
            matching = grp[sub_names.map(lambda s: _extract_route_number(s) == rnum)]
            if not matching.empty:
                primary_route_unions[cname] = unary_union(list(matching.geometry))

    # Build per-corridor deduplicated geometries, excluding cross-corridor alias duplicates
    corridor_unions: dict[str, Any] = {}
    for cname, grp in valid_rows.groupby("_corridor_key"):
        kept_geoms: list[Any] = []
        rnum = corridor_route_nums[cname]
        for _, row in grp.iterrows():
            geom = row.geometry
            seg_len = float(geom.length)
            if seg_len <= 1e-6:
                continue
            is_cross_corridor_alias = False
            if subname_col is not None and primary_route_unions:
                seg_rnum = _extract_route_number(str(row[subname_col] or ""))
                # Only test rows that do NOT carry this corridor's own official route number
                if rnum is None or seg_rnum != rnum:
                    for other_cname, other_geom in primary_route_unions.items():
                        if other_cname == cname:
                            continue
                        if geom.intersects(other_geom):
                            overlap_frac = float(geom.intersection(other_geom).length) / seg_len
                            if overlap_frac >= 0.99:
                                is_cross_corridor_alias = True
                                break
            if not is_cross_corridor_alias:
                kept_geoms.append(geom)
        if kept_geoms:
            merged = _dedup_corridor_geoms_utm(kept_geoms)
            if merged is not None and not merged.is_empty:
                corridor_unions[str(cname)] = merged

    all_union = unary_union(list(corridor_unions.values())) if corridor_unions else None
    corridor_totals_km = {
        cname: round(float(geom.length / 1000.0), 3)
        for cname, geom in sorted(corridor_unions.items(), key=lambda kv: -kv[1].length)
    }
    return corridor_unions, all_union, raw_total_km, corridor_totals_km


def _load_vector_layer(path: str | Path | None) -> gpd.GeoDataFrame | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    if p.suffix.lower() in (".parquet", ".geoparquet"):
        gdf = gpd.read_parquet(p)
    else:
        gdf = gpd.read_file(p)
    if gdf.empty:
        return gdf
    if gdf.crs is None:
        gdf = gdf.set_crs(WGS84_CRS)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(WGS84_CRS)
    return gdf


def build_exposure_products(
    ds: WrfSfireDataset,
    out_dir: str | Path,
    *,
    structures_path: str | Path | None = None,
    evac_roads_path: str | Path | None = None,
    isochrone_hours: Sequence[float] = DEFAULT_ISOCHRONE_HOURS,
    grid_resolution_m: float = 50.0,
) -> dict[str, Any]:
    """Generate arrival isochrones GeoParquet, heat-flux COG, and exposure summary JSON."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    grids, transform, bbox = _grid_fire_fields_wgs84(ds, target_res_m=grid_resolution_m)
    cog_path = _write_heat_flux_cog(out_root / "wrf_sfire_heat_flux.tif", grids, transform, ds)

    structures_gdf = _load_vector_layer(structures_path)
    roads_gdf = _load_vector_layer(evac_roads_path)

    structures_utm = structures_gdf.to_crs(UTM10N_CRS) if (structures_gdf is not None and not structures_gdf.empty) else None
    roads_utm = roads_gdf.to_crs(UTM10N_CRS) if (roads_gdf is not None and not roads_gdf.empty) else None
    damage_col = _detect_damage_column(structures_gdf) if structures_gdf is not None else None
    road_name_col = _detect_road_name_column(roads_gdf) if roads_gdf is not None else None
    corridor_unions, all_roads_union, raw_road_km, corridor_totals_km = _deduplicate_evac_corridors_utm(
        roads_utm, road_name_col
    )

    arr_grid = grids["arrival_hours"]
    hfx_grid = grids["peak_heat_flux_w_m2"]
    fmc_grid = grids["fmc_g_pct"]

    sorted_hours = sorted({float(h) for h in isochrone_hours if float(h) > 0.0})
    iso_records: list[dict[str, Any]] = []
    window_summaries: list[dict[str, Any]] = []
    prev_area_km2 = 0.0

    for hr in sorted_hours:
        mask = np.isfinite(arr_grid) & (arr_grid <= hr + 1e-5)
        geom_wgs84 = _polygonize_mask(mask, transform)
        if geom_wgs84 is None:
            window_summaries.append(
                {
                    "windowHours": hr,
                    "windowLabel": f"0-{int(hr) if hr.is_integer() else hr}h",
                    "cumulativeAreaKm2": 0.0,
                    "cumulativeAreaAcres": 0.0,
                    "incrementalAreaKm2": 0.0,
                    "meanHeatFluxWM2": 0.0,
                    "maxHeatFluxWM2": 0.0,
                    "meanFuelMoisturePct": None,
                    "structuresReached": 0,
                    "structuresByDamageClass": {},
                    "evacRoadKmReached": 0.0,
                    "evacRoadMilesReached": 0.0,
                    "corridorBreakdownKm": {},
                }
            )
            continue

        iso_utm = gpd.GeoSeries([geom_wgs84], crs=WGS84_CRS).to_crs(UTM10N_CRS).iloc[0]
        cum_area_m2 = float(iso_utm.area)
        cum_area_km2 = cum_area_m2 / 1e6
        cum_area_acres = cum_area_m2 / SQM_PER_ACRE
        inc_area_km2 = max(0.0, cum_area_km2 - prev_area_km2)
        prev_area_km2 = cum_area_km2

        hfx_vals = hfx_grid[mask]
        fmc_vals = fmc_grid[mask]
        fmc_vals = fmc_vals[np.isfinite(fmc_vals)]

        # Structure exposure join (exact metric spatial predicate)
        structs_reached = 0
        structs_destroyed = 0
        damage_counts: dict[str, int] = {}
        if structures_utm is not None and not structures_utm.empty:
            hit_mask = structures_utm.geometry.intersects(iso_utm)
            hits = structures_utm[hit_mask]
            structs_reached = int(len(hits))
            if damage_col is not None and structs_reached > 0:
                vc = hits[damage_col].fillna("Unknown").astype(str).value_counts()
                damage_counts = {str(k): int(v) for k, v in vc.items()}
                structs_destroyed = sum(
                    cnt for label, cnt in damage_counts.items() if "destroyed" in label.lower()
                )
            elif "label_destroyed" in hits.columns and structs_reached > 0:
                structs_destroyed = int((hits["label_destroyed"] == 1).sum())

        # Evacuation corridor exposure join (exact deduplicated unary_union length in EPSG:32610 meters)
        evac_km = 0.0
        corridor_km: dict[str, float] = {}
        if all_roads_union is not None and all_roads_union.intersects(iso_utm):
            evac_km = float(all_roads_union.intersection(iso_utm).length / 1000.0)
            for cname, cgeom in corridor_unions.items():
                if cgeom.intersects(iso_utm):
                    lkm = float(cgeom.intersection(iso_utm).length / 1000.0)
                    if lkm > 1e-4:
                        corridor_km[cname] = round(lkm, 3)

        wlabel = f"0-{int(hr) if hr.is_integer() else hr}h"
        corridors_str = ", ".join(sorted(corridor_km.keys()))
        mean_hfx = round(float(np.mean(hfx_vals)), 2) if hfx_vals.size else 0.0
        max_hfx = round(float(np.max(hfx_vals)), 2) if hfx_vals.size else 0.0
        mean_fmc = round(float(np.mean(fmc_vals)), 2) if fmc_vals.size else None

        iso_records.append(
            {
                "window_hours": float(hr),
                "window_label": wlabel,
                "cumulative_area_km2": round(cum_area_km2, 3),
                "cumulative_area_acres": round(cum_area_acres, 1),
                "incremental_area_km2": round(inc_area_km2, 3),
                "mean_heat_flux_w_m2": mean_hfx,
                "max_heat_flux_w_m2": max_hfx,
                "mean_fmc_pct": mean_fmc,
                "structures_reached": structs_reached,
                "structures_destroyed_dins": structs_destroyed,
                "evac_road_km_reached": round(evac_km, 3),
                "evac_road_miles_reached": round(evac_km / KM_PER_MILE, 3),
                "corridors_impacted": corridors_str,
                "source_dataset_label": ds.title,
                "is_synthetic_benchmark": bool(ds.is_synthetic_benchmark),
                "geometry": geom_wgs84,
            }
        )
        window_summaries.append(
            {
                "windowHours": hr,
                "windowLabel": wlabel,
                "cumulativeAreaKm2": round(cum_area_km2, 3),
                "cumulativeAreaAcres": round(cum_area_acres, 1),
                "incrementalAreaKm2": round(inc_area_km2, 3),
                "meanHeatFluxWM2": mean_hfx,
                "maxHeatFluxWM2": max_hfx,
                "meanFuelMoisturePct": mean_fmc,
                "structuresReached": structs_reached,
                "structuresDestroyedDins": structs_destroyed,
                "structuresByDamageClass": damage_counts,
                "evacRoadKmReached": round(evac_km, 3),
                "evacRoadMilesReached": round(evac_km / KM_PER_MILE, 3),
                "corridorBreakdownKm": dict(sorted(corridor_km.items(), key=lambda kv: -kv[1])),
            }
        )

    iso_path = out_root / "wrf_sfire_isochrones.parquet"
    if iso_records:
        iso_gdf = gpd.GeoDataFrame(iso_records, crs=WGS84_CRS)
    else:
        iso_gdf = gpd.GeoDataFrame(
            columns=[
                "window_hours",
                "window_label",
                "cumulative_area_km2",
                "cumulative_area_acres",
                "incremental_area_km2",
                "mean_heat_flux_w_m2",
                "max_heat_flux_w_m2",
                "mean_fmc_pct",
                "structures_reached",
                "structures_destroyed_dins",
                "evac_road_km_reached",
                "evac_road_miles_reached",
                "corridors_impacted",
                "source_dataset_label",
                "is_synthetic_benchmark",
                "geometry",
            ],
            geometry="geometry",
            crs=WGS84_CRS,
        )
    iso_gdf.to_parquet(iso_path, index=False)

    total_structures = int(len(structures_utm)) if structures_utm is not None else 0
    total_road_km = round(float(all_roads_union.length / 1000.0), 3) if all_roads_union is not None else 0.0

    summary_payload = {
        "schemaVersion": "honua.wrf_sfire.exposure_summary.v1",
        "wrfout": ds.summary_dict(),
        "provenanceNotice": (
            "Synthetic WRF-SFIRE Schema Benchmark anchored to CZU perimeter/terrain — "
            "drop-in compatible with live WIRC wrfout_d01 (Honua did not execute live WRF-SFIRE physics)."
            if ds.is_synthetic_benchmark
            else "Parsed directly from external OpenWFM WRF-SFIRE wrfout NetCDF."
        ),
        "exposureInputs": {
            "structuresPath": str(structures_path) if structures_path else None,
            "totalStructuresEvaluated": total_structures,
            "evacRoadsPath": str(evac_roads_path) if evac_roads_path else None,
            "totalEvacRoadKmEvaluated": total_road_km,
            "rawEvacRoadKmBeforeUnion": round(raw_road_km, 3),
            "evacRoadDeduplicationMethod": "per_corridor_and_global_unary_union_epsg32610",
            "corridorTotalKmEvaluated": corridor_totals_km,
            "gridResolutionM": float(grid_resolution_m),
            "rasterBboxWgs84": [round(float(x), 6) for x in bbox],
        },
        "arrivalWindows": window_summaries,
        "outputs": {
            "isochronesParquet": str(iso_path),
            "heatFluxCog": str(cog_path),
        },
    }
    summary_path = out_root / "wrf_sfire_exposure_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return {
        "isochrones_path": iso_path,
        "heat_flux_cog_path": cog_path,
        "summary_path": summary_path,
        "summary": summary_payload,
    }
