"""Honua GPU GP Pack: `nvidia.geonemo.wildfire_burn_impact`.

Implements Honua's `execute(context: GpContext) -> GpResult` contract:
  1. Resolve pre/post Sentinel-2 L2A COGs (Element 84 Earth Search STAC or local rasters).
  2. Stream bounded 512x512 tiles with 64px halo (`iter_cog_windows`) + SCL cloud/water mask.
  3. Run NVIDIA GeoNeMo Clay embeddings + GPU spectral dNBR fusion (`0.65 Clay + 0.35 dNBR`).
  4. Polygonize burn severity contours (`burn_scars.parquet`) + write 8-bit LZW COG preview (`burn_severity_preview.tif`).
  5. Spatially join RLS-filtered Maui TMK parcels (`impacted_parcels.parquet` with `<10%` / `<5m`
     `sliver_edge_flag` uncertainty) and building footprints (`impacted_buildings.parquet`).
  6. Emit durable 3-layer drill-down provenance (`trace.json` + `provenance.json` + feature-level
     lineage columns on every output row) — all 6 artifacts stay well under the 64 MiB Broker cap.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask, shapes
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds
from shapely.geometry import box, shape

from ..common.contract import GpContextProtocol, GpResult
from ..common.netguard import (
    fetch_allowed_json_bytes,
    hardened_gdal_env,
    reject_vsi_prefix,
    validate_local_input_path,
    validate_outbound_https_url,
)
from ..common.provenance import ProvenanceBuilder
from ..common.tiling import iter_cog_windows, stitch_tile_mosaic
from ..common.weights import resolve_model_weights, verify_checkpoint_sha256
from .model import (
    SENTINEL2_10BANDS,
    SENTINEL2_BANDS,
    ClayBurnChangeModel,
    compute_dnbr_normalized,
    compute_scl_valid_mask,
    fuse_burn_scores,
)

PROCESS_ID = "nvidia.geonemo.wildfire_burn_impact"
SLIVER_AREA_PCT_THRESHOLD = 10.0
SLIVER_PENETRATION_METERS = 5.0
CLOUD_UNCERTAINTY_THRESHOLD = 0.12
MIN_TILE_PX = 256
MAX_TILE_PX = 2048
MIN_HALO_PX = 0
MAX_HALO_PX = 128
DEFAULT_CLAY_WEIGHTS_SHA256 = "sha256:21432069250b9b3fc6312d429805be1b5a044b6d8a6427182d394b0030b8cc93"


def _fetch_stac_item_assets(
    item_url: str,
    *,
    workdir: Path | None = None,
    inputs: Any = None,
) -> tuple[str, str, dict[str, str], dict[str, tuple[float, float]]]:
    """Fetch a STAC Item JSON (local path or allowlisted HTTPS URL) and return (item_id, datetime, band_hrefs, band_scale_offset)."""
    raw = str(item_url).strip()
    reject_vsi_prefix(raw)
    p = Path(raw)
    if "://" not in raw and p.is_file():
        validated_p = validate_local_input_path(p, workdir=workdir, inputs=inputs)
        item = json.loads(validated_p.read_text(encoding="utf-8"))
    else:
        raw_bytes = fetch_allowed_json_bytes(raw, timeout=30.0)
        item = json.loads(raw_bytes.decode("utf-8"))

    item_id = str(item.get("id", p.stem or "stac-item"))
    dt = str(item.get("properties", {}).get("datetime", ""))
    assets = item.get("assets", {})

    # Earth Search Sentinel-2 L2A 10-band COG mapping matching `geonemo.packs.clay.profile.BANDS`
    aliases = {
        "blue": ("blue", "B02"),
        "green": ("green", "B03"),
        "red": ("red", "B04"),
        "rededge1": ("rededge1", "B05"),
        "rededge2": ("rededge2", "B06"),
        "rededge3": ("rededge3", "B07"),
        "nir": ("nir", "B08"),
        "nir08": ("nir08", "B8A"),
        "swir16": ("swir16", "B11"),
        "swir22": ("swir22", "B12"),
        "scl": ("scl", "SCL"),
    }
    hrefs: dict[str, str] = {}
    scale_offsets: dict[str, tuple[float, float]] = {}
    for canonical, candidates in aliases.items():
        for key in candidates:
            if key in assets and "href" in assets[key]:
                asset = assets[key]
                hrefs[canonical] = str(asset["href"])
                rb = asset.get("raster:bands")
                if isinstance(rb, list) and rb and isinstance(rb[0], dict):
                    scale = float(rb[0].get("scale", 0.0001))
                    offset = float(rb[0].get("offset", 0.0))
                    scale_offsets[canonical] = (scale, offset)
                break
    return item_id, dt, hrefs, scale_offsets


def _load_aoi_geometry(aoi_geojson: Any) -> Any:
    if isinstance(aoi_geojson, str):
        aoi_geojson = json.loads(aoi_geojson)
    if isinstance(aoi_geojson, dict) and aoi_geojson.get("type") == "FeatureCollection":
        geom = shape(aoi_geojson["features"][0]["geometry"])
    elif isinstance(aoi_geojson, dict) and aoi_geojson.get("type") == "Feature":
        geom = shape(aoi_geojson["geometry"])
    elif isinstance(aoi_geojson, dict):
        geom = shape(aoi_geojson)
    elif isinstance(aoi_geojson, (list, tuple)) and len(aoi_geojson) == 4:
        geom = box(*[float(v) for v in aoi_geojson])
    else:
        raise ValueError("aoi_geojson must be a GeoJSON geometry/feature or [minx, miny, maxx, maxy] bbox.")
    return geom


def _read_multiband_local_raster(
    path: Path,
) -> tuple[np.ndarray, np.ndarray | None, Affine, Any]:
    """Read a local 6-band (optional 7th SCL band) GeoTIFF into normalized float32 reflectance."""
    with hardened_gdal_env(), rasterio.open(path) as src:
        count = src.count
        if count < 6:
            raise ValueError(f"Expected >= 6 Sentinel-2 bands in {path}; got {count}.")
        arr = src.read([1, 2, 3, 4, 5, 6]).astype(np.float32)
        # Scale uint16 Sentinel-2 L2A DN (0..10000) to reflectance if needed
        if float(np.nanmax(arr)) > 2.0:
            arr = np.clip(arr / 10000.0, 0.0, 1.5)
        scl = src.read(7) if count >= 7 else None
        return arr, scl, src.transform, src.crs


def _read_stac_cog_aoi(
    band_hrefs: dict[str, str],
    aoi_geom_wgs84: Any,
    scale_offsets: dict[str, tuple[float, float]] | None = None,
    *,
    workdir: Path | None = None,
    inputs: Any = None,
) -> tuple[np.ndarray, np.ndarray | None, Affine, Any]:
    """Stream ONLY the AOI window from remote Sentinel-2 L2A COGs via hardened GDAL ``rasterio.Env``."""
    # Use all 10 GeoNeMo Clay bands when present in the STAC item, else 6-band subset
    band_list = SENTINEL2_10BANDS if all(b in band_hrefs for b in SENTINEL2_10BANDS) else SENTINEL2_BANDS
    missing = [b for b in band_list if b not in band_hrefs]
    if missing:
        raise ValueError(f"STAC item missing required Sentinel-2 bands: {missing}")

    def _validate_asset_href(href: str) -> str:
        raw_href = str(href).strip()
        reject_vsi_prefix(raw_href)
        if "://" not in raw_href and Path(raw_href).is_file():
            return str(validate_local_input_path(raw_href, workdir=workdir, inputs=inputs))
        validated = validate_outbound_https_url(raw_href)
        return f"/vsicurl/{validated}"

    # Validate every remote COG asset URL against the outbound allowlist before GDAL opens it
    resolved_hrefs: dict[str, str] = {bname: _validate_asset_href(band_hrefs[bname]) for bname in band_list}
    scl_href = _validate_asset_href(band_hrefs["scl"]) if "scl" in band_hrefs else None

    with hardened_gdal_env():
        # Anchor grid on 10m NIR (B08) band
        with rasterio.open(resolved_hrefs["nir"]) as ref:
            crs = ref.crs
            minx, miny, maxx, maxy = transform_bounds("EPSG:4326", crs, *aoi_geom_wgs84.bounds)
            win = from_bounds(minx, miny, maxx, maxy, transform=ref.transform).round_offsets().round_lengths()
            # Clamp to raster dimensions
            win = win.intersection(rasterio.windows.Window(0, 0, ref.width, ref.height))
            out_h = max(1, int(win.height))
            out_w = max(1, int(win.width))
            out_transform = ref.window_transform(win)

        stack = np.zeros((len(band_list), out_h, out_w), dtype=np.float32)
        for idx, bname in enumerate(band_list):
            with rasterio.open(resolved_hrefs[bname]) as src:
                dst = np.zeros((out_h, out_w), dtype=np.float32)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=out_transform,
                    dst_crs=crs,
                    resampling=Resampling.bilinear,
                )
                if scale_offsets and bname in scale_offsets:
                    scale, offset = scale_offsets[bname]
                    dst = np.where(dst > 0, np.clip(dst * scale + offset, 0.0, 1.5), 0.0)
                elif float(np.nanmax(dst)) > 2.0:
                    dst = np.clip(dst / 10000.0, 0.0, 1.5)
                stack[idx] = dst

        scl_arr: np.ndarray | None = None
        if scl_href is not None:
            with rasterio.open(scl_href) as src:
                dst_scl = np.zeros((out_h, out_w), dtype=np.uint8)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst_scl,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=out_transform,
                    dst_crs=crs,
                    resampling=Resampling.nearest,
                )
                scl_arr = dst_scl

    return stack, scl_arr, out_transform, crs


def _load_vector_layer(
    context: GpContextProtocol,
    *,
    layer_param: str,
    path_param: str,
    input_key: str,
    aoi_wgs84: Any,
) -> gpd.GeoDataFrame | None:
    """Load a vector layer via HonuaClient (RLS-enforced) or local GeoParquet/GeoJSON path."""
    path_val = context.params.get(path_param)
    if path_val:
        validated_path = validate_local_input_path(
            str(path_val), workdir=context.workdir, inputs=context.inputs
        )
        if validated_path.is_file():
            gdf = _read_vector_file(validated_path)
            return _clip_wgs84(gdf, aoi_wgs84)

    if input_key in context.inputs and context.inputs[input_key].is_file():
        gdf = _read_vector_file(context.inputs[input_key])
        return _clip_wgs84(gdf, aoi_wgs84)

    layer_ref = context.params.get(layer_param)
    if layer_ref and context.client is not None and hasattr(context.client, "query_features"):
        # Scoped HonuaClient query — honua-server enforces OIDC + IRlsPolicyStore + IFieldMaskPolicyStore
        fc = context.client.query_features(str(layer_ref), bbox=aoi_wgs84.bounds)
        if fc and fc.get("features"):
            gdf = gpd.GeoDataFrame.from_features(fc["features"], crs="EPSG:4326")
            return _clip_wgs84(gdf, aoi_wgs84)

    return None


def _read_vector_file(path: Path) -> gpd.GeoDataFrame:
    if path.suffix.lower() in {".parquet", ".geoparquet"}:
        gdf = gpd.read_parquet(path)
    else:
        gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif str(gdf.crs) != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")
    return gdf


def _clip_wgs84(gdf: gpd.GeoDataFrame, aoi_wgs84: Any) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf
    return gdf[gdf.geometry.intersects(aoi_wgs84)].copy()


def _zonal_stats(
    geom_in_raster_crs: Any,
    transform: Affine,
    arrays: dict[str, np.ndarray],
) -> dict[str, float]:
    """Compute fast zonal means inside a geometry mask over aligned raster arrays."""
    h, w = next(iter(arrays.values())).shape
    mask = geometry_mask([geom_in_raster_crs], out_shape=(h, w), transform=transform, invert=True, all_touched=True)
    if not np.any(mask):
        return {k: 0.0 for k in arrays}
    return {k: float(np.mean(v[mask])) for k, v in arrays.items()}


def _write_preview_cog(path: Path, fused: np.ndarray, transform: Affine, crs: Any) -> None:
    """Write a compact 8-bit LZW Cloud Optimized GeoTIFF preview for web and desktop GIS clients."""
    scaled = np.clip(np.round(fused * 255.0), 0, 255).astype(np.uint8)
    profile = {
        "driver": "GTiff",
        "height": scaled.shape[0],
        "width": scaled.shape[1],
        "count": 1,
        "dtype": "uint8",
        "crs": crs,
        "transform": transform,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "nodata": 0,
    }
    with hardened_gdal_env(), rasterio.open(path, "w", **profile) as dst:
        dst.write(scaled, 1)


def execute(context: GpContextProtocol) -> GpResult:
    """Honua GP entrypoint: `packs.wildfire_burn_impact.tool:execute`."""
    params = context.params
    confidence_threshold = float(params.get("confidence_threshold", 0.70))
    moderate_threshold = max(0.35, confidence_threshold - 0.20)
    tile_px = max(MIN_TILE_PX, min(MAX_TILE_PX, int(params.get("tile_px", 512))))
    halo_px = max(MIN_HALO_PX, min(MAX_HALO_PX, int(params.get("halo_px", 64))))

    context.log.info(f"Starting {PROCESS_ID} (threshold={confidence_threshold:.2f})")
    context.progress.report(5.0, "Initializing model weights & provenance")
    context.cancellation.raise_if_cancelled()

    expected_sha256 = os.environ.get("HONUA_MODEL_WEIGHTS_SHA256") or DEFAULT_CLAY_WEIGHTS_SHA256
    staged_weights = context.inputs.get("model_weights")
    if staged_weights is not None and Path(staged_weights).is_file():
        weights_path: Path | None = Path(staged_weights)
        weights_sha256 = verify_checkpoint_sha256(weights_path, expected_sha256)
    else:
        weights_path, weights_sha256 = resolve_model_weights(expected_sha256=expected_sha256)
    model = ClayBurnChangeModel(weights_path=weights_path, weights_sha256=weights_sha256)
    rt = model.runtime_info()

    prov = ProvenanceBuilder(
        process_id=PROCESS_ID,
        job_id=str(params.get("job_id")) if params.get("job_id") else None,
        model_id=rt.model_id,
        model_weights_sha256=rt.weights_sha256,
        compute_device=f"{rt.backend} @ {rt.device}",
    )

    # ------------------------------------------------------------------
    # Step 1: STAC Discovery & Raster Streaming
    # ------------------------------------------------------------------
    t0 = prov.start_timer()
    pre_stac_id = str(params.get("pre_stac_id", "local-pre-scene"))
    post_stac_id = str(params.get("post_stac_id", "local-post-scene"))
    pre_dt = str(params.get("pre_datetime", "2023-08-03T21:19:11Z"))
    post_dt = str(params.get("post_datetime", "2023-08-13T21:19:11Z"))

    pre_raster_param = params.get("pre_raster_path")
    post_raster_param = params.get("post_raster_path")
    aoi_geom = _load_aoi_geometry(params["aoi_geojson"]) if "aoi_geojson" in params else None

    if pre_raster_param and post_raster_param:
        pre_path = validate_local_input_path(
            str(pre_raster_param), workdir=context.workdir, inputs=context.inputs
        )
        post_path = validate_local_input_path(
            str(post_raster_param), workdir=context.workdir, inputs=context.inputs
        )
        pre_stack, pre_scl, transform, crs = _read_multiband_local_raster(pre_path)
        post_stack, post_scl, _, _ = _read_multiband_local_raster(post_path)
        if aoi_geom is None:
            h, w = pre_stack.shape[1], pre_stack.shape[2]
            b = rasterio.transform.array_bounds(h, w, transform)
            aoi_geom = box(*transform_bounds(crs, "EPSG:4326", *b))
    elif "pre_scene.tif" in context.inputs and "post_scene.tif" in context.inputs:
        pre_stack, pre_scl, transform, crs = _read_multiband_local_raster(context.inputs["pre_scene.tif"])
        post_stack, post_scl, _, _ = _read_multiband_local_raster(context.inputs["post_scene.tif"])
        if aoi_geom is None:
            h, w = pre_stack.shape[1], pre_stack.shape[2]
            b = rasterio.transform.array_bounds(h, w, transform)
            aoi_geom = box(*transform_bounds(crs, "EPSG:4326", *b))
    else:
        if "pre_stac_item_url" not in params or "post_stac_item_url" not in params or aoi_geom is None:
            return GpResult.failed(
                "Must supply pre_stac_item_url, post_stac_item_url, and aoi_geojson (or local pre/post rasters)."
            )
        pre_stac_id, pre_dt, pre_hrefs, pre_so = _fetch_stac_item_assets(
            str(params["pre_stac_item_url"]), workdir=context.workdir, inputs=context.inputs
        )
        post_stac_id, post_dt, post_hrefs, post_so = _fetch_stac_item_assets(
            str(params["post_stac_item_url"]), workdir=context.workdir, inputs=context.inputs
        )
        pre_stack, pre_scl, transform, crs = _read_stac_cog_aoi(
            pre_hrefs, aoi_geom, pre_so, workdir=context.workdir, inputs=context.inputs
        )
        post_stack, post_scl, _, _ = _read_stac_cog_aoi(
            post_hrefs, aoi_geom, post_so, workdir=context.workdir, inputs=context.inputs
        )

    if pre_stack.shape != post_stack.shape:
        return GpResult.failed(
            f"Pre/post raster shapes mismatch: {pre_stack.shape} vs {post_stack.shape}."
        )

    height, width = pre_stack.shape[1], pre_stack.shape[2]
    prov.record_step(
        step_id="stac_discovery",
        name="STAC Discovery & AOI Window Read",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "pre_stac_id": pre_stac_id,
            "pre_datetime": pre_dt,
            "post_stac_id": post_stac_id,
            "post_datetime": post_dt,
            "raster_shape": [int(height), int(width)],
            "crs": str(crs),
        },
    )
    context.progress.report(20.0, "Running SCL cloud & water mask")
    context.cancellation.raise_if_cancelled()

    # ------------------------------------------------------------------
    # Step 2: Sentinel-2 SCL Cloud & Water Masking
    # ------------------------------------------------------------------
    t0 = prov.start_timer()
    valid_mask, cloud_fraction = compute_scl_valid_mask(pre_scl, post_scl, (height, width))
    scl_warnings = []
    if cloud_fraction >= CLOUD_UNCERTAINTY_THRESHOLD:
        scl_warnings.append(
            f"Scene cloud fraction {cloud_fraction * 100:.1f}% exceeds {CLOUD_UNCERTAINTY_THRESHOLD * 100:.0f}% review threshold."
        )
    prov.record_step(
        step_id="scl_mask",
        name="SCL Cloud & Water Mask",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "cloud_pct": round(cloud_fraction * 100.0, 2),
            "valid_pixel_pct": round(float(np.mean(valid_mask)) * 100.0, 2),
        },
        warnings=scl_warnings,
    )

    # ------------------------------------------------------------------
    # Step 3: Tiled GeoNeMo Clay Embeddings + dNBR Fusion
    # ------------------------------------------------------------------
    context.progress.report(35.0, "Running tiled GeoNeMo Clay + dNBR inference")
    t0 = prov.start_timer()
    clay_tiles = []
    dnbr_tiles = []
    fused_tiles = []
    tile_summaries = []
    tile_warnings = []

    aoi_centroid = aoi_geom.centroid
    windows = list(iter_cog_windows(height, width, tile_px=tile_px, halo_px=halo_px))
    for i, tw in enumerate(windows):
        context.cancellation.raise_if_cancelled()
        r0 = int(tw.read_window.row_off)
        r1 = r0 + int(tw.read_window.height)
        c0 = int(tw.read_window.col_off)
        c1 = c0 + int(tw.read_window.width)

        pre_chip = pre_stack[:, r0:r1, c0:c1]
        post_chip = post_stack[:, r0:r1, c0:c1]
        valid_chip = valid_mask[r0:r1, c0:c1]

        clay_chip = model.predict_clay_change(
            pre_chip,
            post_chip,
            pre_datetime=pre_dt,
            post_datetime=post_dt,
            center_lat=float(aoi_centroid.y),
            center_lon=float(aoi_centroid.x),
        )
        _, dnbr_chip = compute_dnbr_normalized(pre_chip, post_chip)
        fused_chip = fuse_burn_scores(clay_chip, dnbr_chip, valid_chip)

        clay_tiles.append((tw, clay_chip))
        dnbr_tiles.append((tw, dnbr_chip))
        fused_tiles.append((tw, fused_chip))

        tile_cloud_pct = round(float(1.0 - np.mean(valid_chip)) * 100.0, 2)
        if tile_cloud_pct >= 15.0:
            tile_warnings.append(f"{tw.tile_id}: {tile_cloud_pct:.1f}% masked cloud/water edge")
        tile_summaries.append(
            {
                "tile_id": tw.tile_id,
                "mean_clay": round(float(np.mean(clay_chip)), 4),
                "mean_dnbr": round(float(np.mean(dnbr_chip)), 4),
                "masked_pct": tile_cloud_pct,
            }
        )
        pct = 35.0 + (30.0 * (i + 1) / max(1, len(windows)))
        context.progress.report(pct, f"Inferred {tw.tile_id} ({i + 1}/{len(windows)})")

    clay_mosaic, _ = stitch_tile_mosaic(height, width, clay_tiles)
    dnbr_mosaic, _ = stitch_tile_mosaic(height, width, dnbr_tiles)
    fused_mosaic, halo_var = stitch_tile_mosaic(height, width, fused_tiles)

    prov.record_step(
        step_id="clay_dnbr_inference",
        name="GeoNeMo Clay GPU Inference & dNBR Fusion",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "backend": rt.backend,
            "device": rt.device,
            "geonemo_space_id": rt.geonemo_space_id,
            "weights_sha256": rt.weights_sha256,
            "band_count": int(pre_stack.shape[0]),
            "tile_count": len(windows),
            "tile_px": tile_px,
            "halo_px": halo_px,
            "peak_vram_mb": model.peak_vram_mb(),
            "tiles": tile_summaries,
        },
        warnings=tile_warnings,
    )

    # ------------------------------------------------------------------
    # Step 4: Polygonize Burn Scars + Preview COG
    # ------------------------------------------------------------------
    context.progress.report(70.0, "Polygonizing burn severity contours")
    context.cancellation.raise_if_cancelled()
    t0 = prov.start_timer()

    sev_class_raster = np.zeros((height, width), dtype=np.uint8)
    sev_class_raster[fused_mosaic >= moderate_threshold] = 1  # Moderate
    sev_class_raster[fused_mosaic >= confidence_threshold] = 2  # High

    scar_rows: list[dict[str, Any]] = []
    pixel_area_m2 = abs(transform.a * transform.e)
    min_poly_area = max(pixel_area_m2 * 4.0, 1e-10)

    for geom_dict, val in shapes(sev_class_raster, mask=sev_class_raster > 0, transform=transform):
        poly = shape(geom_dict)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.area < min_poly_area:
            continue
        stats = _zonal_stats(
            poly,
            transform,
            {
                "clay": clay_mosaic,
                "dnbr": dnbr_mosaic,
                "fused": fused_mosaic,
                "var": halo_var,
            },
        )
        sev_label = "high" if int(val) == 2 else "moderate"
        scar_rows.append(
            {
                "geometry": poly,
                "severity_class": sev_label,
                "mean_clay_change": round(stats["clay"], 4),
                "mean_dnbr": round(stats["dnbr"], 4),
                "fused_impact_score": round(stats["fused"], 4),
                "cloud_pct": round(cloud_fraction * 100.0, 2),
                "uncertainty_score": round(math.sqrt(max(0.0, stats["var"])), 4),
                "job_id": prov.job_id,
                "attempt_id": prov.attempt_id,
                "pre_stac_id": pre_stac_id,
                "post_stac_id": post_stac_id,
                "trace_step_ref": "clay_dnbr_inference",
            }
        )

    if scar_rows:
        scars_gdf = gpd.GeoDataFrame(scar_rows, crs=crs)
        scars_wgs84 = scars_gdf.to_crs("EPSG:4326")
    else:
        scars_gdf = gpd.GeoDataFrame(
            columns=[
                "geometry",
                "severity_class",
                "mean_clay_change",
                "mean_dnbr",
                "fused_impact_score",
                "cloud_pct",
                "uncertainty_score",
                "job_id",
                "attempt_id",
                "pre_stac_id",
                "post_stac_id",
                "trace_step_ref",
            ],
            crs=crs,
        )
        scars_wgs84 = scars_gdf.to_crs("EPSG:4326")

    scars_path = context.workdir / "burn_scars.parquet"
    scars_wgs84.to_parquet(scars_path, index=False)

    preview_path = context.workdir / "burn_severity_preview.tif"
    _write_preview_cog(preview_path, fused_mosaic, transform, crs)

    prov.record_step(
        step_id="polygonize_scars",
        name="Burn Severity Polygonization & Preview COG",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "burn_scar_polygons": len(scars_wgs84),
            "high_polygons": int((scars_wgs84["severity_class"] == "high").sum()) if len(scars_wgs84) else 0,
            "moderate_polygons": int((scars_wgs84["severity_class"] == "moderate").sum()) if len(scars_wgs84) else 0,
            "preview_cog_bytes": preview_path.stat().st_size,
        },
    )

    # ------------------------------------------------------------------
    # Step 5: Maui TMK Parcel & Building Spatial Join + Sliver QA
    # ------------------------------------------------------------------
    context.progress.report(82.0, "Joining Maui TMK parcels & building footprints")
    context.cancellation.raise_if_cancelled()
    t0 = prov.start_timer()

    parcels_wgs84 = _load_vector_layer(
        context,
        layer_param="target_parcels_layer",
        path_param="parcels_path",
        input_key="maui_parcels.parquet",
        aoi_wgs84=aoi_geom,
    )
    buildings_wgs84 = _load_vector_layer(
        context,
        layer_param="target_buildings_layer",
        path_param="buildings_path",
        input_key="maui_buildings.parquet",
        aoi_wgs84=aoi_geom,
    )

    # Unified burn union in raster metric CRS for accurate area % & sliver penetration distance
    metric_crs = crs if (crs is not None and crs.is_projected) else "EPSG:32604"  # UTM 4N (Maui)
    scars_metric = scars_wgs84.to_crs(metric_crs) if len(scars_wgs84) else gpd.GeoDataFrame(geometry=[], crs=metric_crs)
    burn_union_metric = scars_metric.geometry.union_all() if len(scars_metric) else None

    # Buildings impact scoring
    bldg_rows: list[dict[str, Any]] = []
    if buildings_wgs84 is not None and len(buildings_wgs84):
        bldgs_raster = buildings_wgs84.to_crs(crs)
        parcels_for_join = (
            parcels_wgs84[["tmk", "geometry"]].copy()
            if (parcels_wgs84 is not None and "tmk" in parcels_wgs84.columns and len(parcels_wgs84))
            else None
        )
        if parcels_for_join is not None:
            bldg_tmk_join = gpd.sjoin(buildings_wgs84, parcels_for_join, how="left", predicate="intersects")
            bldg_tmk_map = bldg_tmk_join.groupby(level=0)["tmk"].first().to_dict()
        else:
            bldg_tmk_map = {}

        for idx, row in buildings_wgs84.iterrows():
            geom_r = bldgs_raster.loc[idx, "geometry"]
            stats = _zonal_stats(
                geom_r,
                transform,
                {
                    "clay": clay_mosaic,
                    "dnbr": dnbr_mosaic,
                    "fused": fused_mosaic,
                    "var": halo_var,
                    "valid": valid_mask.astype(np.float32),
                },
            )
            fused_val = stats["fused"]
            clay_val = stats["clay"]
            dnbr_val = stats["dnbr"]
            b_cloud_pct = round((1.0 - stats["valid"]) * 100.0, 2)
            if fused_val >= confidence_threshold:
                impact_cls = "likely_destroyed"
            elif fused_val >= moderate_threshold:
                impact_cls = "damaged"
            else:
                impact_cls = "unimpacted"

            clay_only_catch = bool(
                fused_val >= confidence_threshold
                and clay_val >= confidence_threshold
                and dnbr_val < confidence_threshold
            )
            bldg_rows.append(
                {
                    "geometry": row.geometry,
                    "building_id": str(row.get("building_id", f"bldg-{idx}")),
                    "tmk": str(bldg_tmk_map.get(idx, row.get("tmk", "")) or ""),
                    "impact_class": impact_cls,
                    "clay_change_score": round(clay_val, 4),
                    "dnbr_score": round(dnbr_val, 4),
                    "fused_impact_score": round(fused_val, 4),
                    "clay_only_wui_catch": clay_only_catch,
                    "cloud_pct": b_cloud_pct,
                    "uncertainty_flag": bool(b_cloud_pct >= 12.0 or math.sqrt(max(0.0, stats["var"])) >= 0.12),
                    "job_id": prov.job_id,
                    "attempt_id": prov.attempt_id,
                    "pre_stac_id": pre_stac_id,
                    "post_stac_id": post_stac_id,
                    "trace_step_ref": "parcel_building_join",
                }
            )

    bldgs_out = (
        gpd.GeoDataFrame(bldg_rows, crs="EPSG:4326")
        if bldg_rows
        else gpd.GeoDataFrame(
            columns=[
                "geometry",
                "building_id",
                "tmk",
                "impact_class",
                "clay_change_score",
                "dnbr_score",
                "fused_impact_score",
                "clay_only_wui_catch",
                "cloud_pct",
                "uncertainty_flag",
                "job_id",
                "attempt_id",
                "pre_stac_id",
                "post_stac_id",
                "trace_step_ref",
            ],
            crs="EPSG:4326",
        )
    )
    bldgs_path = context.workdir / "impacted_buildings.parquet"
    bldgs_out.to_parquet(bldgs_path, index=False)

    # Maui TMK Parcel rollup + sliver_edge_flag QA
    parcel_rows: list[dict[str, Any]] = []
    sliver_count = 0
    if parcels_wgs84 is not None and len(parcels_wgs84):
        parcels_raster = parcels_wgs84.to_crs(crs)
        parcels_metric = parcels_wgs84.to_crs(metric_crs)

        for idx, row in parcels_wgs84.iterrows():
            geom_r = parcels_raster.loc[idx, "geometry"]
            geom_m = parcels_metric.loc[idx, "geometry"]
            tmk_val = str(row.get("tmk", row.get("TMK", f"TMK-{idx}")))
            zone_val = str(row.get("zone", row.get("Zone", "Lahaina")))
            qpub_val = str(row.get("qpub_link", ""))
            gis_acres = float(row.get("gis_acres", row.get("GIS_Acres", geom_m.area / 4046.8564)))

            stats = _zonal_stats(
                geom_r,
                transform,
                {
                    "clay": clay_mosaic,
                    "dnbr": dnbr_mosaic,
                    "fused": fused_mosaic,
                    "var": halo_var,
                    "valid": valid_mask.astype(np.float32),
                },
            )
            p_cloud_pct = round((1.0 - stats["valid"]) * 100.0, 2)

            burned_area_pct = 0.0
            sliver_edge_flag = False
            if burn_union_metric is not None and not burn_union_metric.is_empty and geom_m.area > 0:
                inter = geom_m.intersection(burn_union_metric)
                if not inter.is_empty:
                    burned_area_pct = round(min(100.0, (inter.area / geom_m.area) * 100.0), 2)
                    # Penetration depth check: if eroding the overlap by 5m collapses it,
                    # the burn scar only grazes the parcel boundary (<5m edge sliver).
                    penetration_thin = inter.buffer(-SLIVER_PENETRATION_METERS / 2.0).is_empty
                    if burned_area_pct < SLIVER_AREA_PCT_THRESHOLD or penetration_thin:
                        sliver_edge_flag = True
                        sliver_count += 1

            # Building rollup for this TMK
            if len(bldgs_out):
                sub_b = bldgs_out[bldgs_out["tmk"] == tmk_val]
                b_cnt = int(len(sub_b))
                destroyed_cnt = int((sub_b["impact_class"] == "likely_destroyed").sum())
            else:
                b_cnt = 0
                destroyed_cnt = 0

            uncertainty_flag = bool(
                sliver_edge_flag
                or p_cloud_pct >= (CLOUD_UNCERTAINTY_THRESHOLD * 100.0)
                or math.sqrt(max(0.0, stats["var"])) >= 0.12
            )

            if sliver_edge_flag or p_cloud_pct >= (CLOUD_UNCERTAINTY_THRESHOLD * 100.0):
                sev_cls = "uncertain"
            elif stats["fused"] >= confidence_threshold:
                sev_cls = "high"
            elif stats["fused"] >= moderate_threshold:
                sev_cls = "moderate"
            else:
                sev_cls = "low"

            parcel_rows.append(
                {
                    "geometry": row.geometry,
                    "tmk": tmk_val,
                    "zone": zone_val,
                    "qpub_link": qpub_val,
                    "gis_acres": round(gis_acres, 3),
                    "burned_area_pct": burned_area_pct,
                    "building_count": b_cnt,
                    "likely_destroyed_count": destroyed_cnt,
                    "severity_class": sev_cls,
                    "mean_clay_change": round(stats["clay"], 4),
                    "mean_dnbr": round(stats["dnbr"], 4),
                    "fused_impact_score": round(stats["fused"], 4),
                    "cloud_pct": p_cloud_pct,
                    "uncertainty_score": round(math.sqrt(max(0.0, stats["var"])), 4),
                    "sliver_edge_flag": sliver_edge_flag,
                    "uncertainty_flag": uncertainty_flag,
                    "job_id": prov.job_id,
                    "attempt_id": prov.attempt_id,
                    "pre_stac_id": pre_stac_id,
                    "post_stac_id": post_stac_id,
                    "trace_step_ref": "parcel_building_join",
                }
            )

    parcels_out = (
        gpd.GeoDataFrame(parcel_rows, crs="EPSG:4326")
        if parcel_rows
        else gpd.GeoDataFrame(
            columns=[
                "geometry",
                "tmk",
                "zone",
                "gis_acres",
                "burned_area_pct",
                "building_count",
                "likely_destroyed_count",
                "severity_class",
                "mean_clay_change",
                "mean_dnbr",
                "fused_impact_score",
                "cloud_pct",
                "uncertainty_score",
                "sliver_edge_flag",
                "uncertainty_flag",
                "job_id",
                "attempt_id",
                "pre_stac_id",
                "post_stac_id",
                "trace_step_ref",
            ],
            crs="EPSG:4326",
        )
    )
    parcels_path = context.workdir / "impacted_parcels.parquet"
    parcels_out.to_parquet(parcels_path, index=False)

    join_warnings = []
    if sliver_count > 0:
        join_warnings.append(f"{sliver_count} TMK parcel(s) flagged with <10% / <5m sliver_edge_flag for review.")

    prov.record_step(
        step_id="parcel_building_join",
        name="PostGIS RLS TMK Parcel & Building Join",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "parcels_evaluated": len(parcels_out),
            "sliver_flagged_parcels": sliver_count,
            "buildings_evaluated": len(bldgs_out),
            "likely_destroyed_buildings": int((bldgs_out["impact_class"] == "likely_destroyed").sum())
            if len(bldgs_out)
            else 0,
            "clay_only_wui_catches": int(bldgs_out["clay_only_wui_catch"].sum()) if len(bldgs_out) else 0,
        },
        warnings=join_warnings,
    )

    # ------------------------------------------------------------------
    # Step 6: Write trace.json + provenance.json and register all 6 artifacts
    # ------------------------------------------------------------------
    context.progress.report(94.0, "Writing provenance & registering artifacts")
    trace_path = context.workdir / "trace.json"
    prov.write_trace(trace_path)

    total_burned_acres = (
        round(float(scars_metric.geometry.area.sum()) / 4046.8564, 2) if len(scars_metric) else 0.0
    )
    summary = {
        "burned_acres": total_burned_acres,
        "burn_scar_polygons": len(scars_wgs84),
        "impacted_parcels": len(parcels_out),
        "sliver_flagged_parcels": sliver_count,
        "impacted_buildings": len(bldgs_out),
        "likely_destroyed_buildings": int((bldgs_out["impact_class"] == "likely_destroyed").sum())
        if len(bldgs_out)
        else 0,
        "clay_only_wui_catches": int(bldgs_out["clay_only_wui_catch"].sum()) if len(bldgs_out) else 0,
        "confidence_threshold": confidence_threshold,
    }

    provenance_path = context.workdir / "provenance.json"
    artifact_map = {
        "burn_scars.parquet": scars_path,
        "impacted_parcels.parquet": parcels_path,
        "impacted_buildings.parquet": bldgs_path,
        "burn_severity_preview.tif": preview_path,
        "trace.json": trace_path,
    }
    prov.write_provenance(
        provenance_path,
        inputs={
            "pre_stac_id": pre_stac_id,
            "post_stac_id": post_stac_id,
            "confidence_threshold": confidence_threshold,
            "aoi_bounds_wgs84": [round(float(x), 6) for x in aoi_geom.bounds],
        },
        summary=summary,
        artifact_paths=artifact_map,
    )

    for name, fpath in {**artifact_map, "provenance.json": provenance_path}.items():
        context.output.add_artifact(name, fpath)

    context.progress.report(100.0, "Completed")
    return GpResult.succeeded(
        f"Mapped {total_burned_acres:.1f} burned acres, {len(parcels_out)} TMK parcels "
        f"({sliver_count} sliver-flagged), {len(bldgs_out)} buildings "
        f"({context.output.total_bytes / (1024 * 1024):.2f} MiB staged)."
    )
