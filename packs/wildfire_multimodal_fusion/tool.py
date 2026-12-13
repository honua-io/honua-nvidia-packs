"""Honua GPU GP Pack entrypoint: `honua.geoai.wildfire_multimodal_fusion`.

Implements the Apache-2.0 `execute(context: GpContextProtocol) -> GpResult` contract:
  1. Loads CAL FIRE DINS structures & verifies strict 1 km UTM spatial-block CV folds.
  2. Extracts 0.6 m 4-band NAIP Clay v1.5 (CLS + Roof Core + Zone 0/1 Ring) + radiometrics.
  3. Extracts aligned 10 m Sentinel-2 (dNBR/RdNBR/RBR/Clay) + Sentinel-1 SAR + 3DEP DEM.
  4. Runs deterministic 6-arm spatial-block 5-fold CV (`seed=42`, zero PCA/scaler leakage)
     with 1,000-iteration paired block-bootstrap 95% CIs, DeLong p-values, Split-Conformal
     90% coverage sets, canopy-stratified metrics, modality permutation importance, Moran's I
     residual diagnostics, and top-10 honest FP/FN failure cases.
  5. Evaluates landscape burn perimeter IoU/F1 vs. official CZU perimeter (+ optional MTBS).
  6. Emits governed artifacts: `ablation_scorecard.json`, `czu_fused_structures.parquet`,
     `czu_fused_burn_severity.tif`, `boulder_creek_naip_pre.jpg`, `boulder_creek_naip_post.jpg`,
     `provenance.json`, and `trace.json`.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject

from ..common.clay_multisensor import (
    DEFAULT_GEONEMO_HARDWARE_PREFERENCE,
    DEFAULT_SUBPATCH_UPSAMPLE_FACTOR,
    S2_PHYSICAL_GSD_M,
    TokenPoolingMode,
    assess_bf16_hardware,
    resolve_token_pooling_mode,
)
from ..common.contract import GpContextProtocol, GpResult
from ..common.netguard import validate_local_input_path
from ..common.provenance import ProvenanceBuilder
from ..common.weights import resolve_model_weights
from .dofa_encoder import DofaNaipEncoder
from .features_naip_clay import (
    CLAY_V15_CHECKPOINT_SHA256,
    MultiSensorClayEncoder,
    PlanetaryComputerSigner,
    extract_naip_structure_features,
    render_naip_ortho_jpeg,
)
from .features_s2_sar_dem import (
    build_canonical_grid,
    extract_s2_sar_dem_features,
)
from .fusion_model import (
    MultimodalFeatureTable,
    PureNumpyLogistic,
    assign_stratified_spatial_folds,
    assert_spatial_folds_disjoint,
    compute_spatial_block_ids,
    evaluate_landscape_perimeter,
    run_spatial_cv_ablation,
)
from .h5_prefire_hindcast import (
    H5PrefireStructureBundle,
    run_h5a_prefire_structure_hindcast,
    run_h5b_prefire_mtbs_high_severity_hindcast,
    sample_hrrr_weather_points,
    sample_wirc_dfmc_points,
)

PROCESS_ID = "honua.geoai.wildfire_multimodal_fusion"
DEFAULT_CZU_BOUNDS_WGS84: tuple[float, float, float, float] = (-122.35, 37.02, -122.02, 37.30)
DEFAULT_BOULDER_CREEK_ORTHO_BOUNDS: tuple[float, float, float, float] = (
    -122.215,
    37.095,
    -122.095,
    37.195,
)


def _resolve_input_path(
    context: GpContextProtocol,
    param_key: str,
    input_fallback_names: tuple[str, ...] = (),
) -> Path | None:
    raw = context.params.get(param_key)
    if raw:
        return validate_local_input_path(
            str(raw), workdir=context.workdir, inputs=context.inputs
        )
    for name in input_fallback_names:
        if name in context.inputs:
            return Path(context.inputs[name])
    return None


def _normalize_naip_tiles(manifest: dict[str, Any], period: str) -> tuple[list[dict[str, Any]], str]:
    """Extract normalized list of `{href, bbox, id}` dicts + representative datetime from manifest."""
    naip_sec = manifest.get("naip_06m") or manifest.get("naip") or {}
    if period == "pre":
        raw_items = (
            naip_sec.get("pre_fire_2020_05_27")
            or naip_sec.get("pre_fire")
            or naip_sec.get("pre")
            or manifest.get("naip_pre")
            or naip_sec.get("pre_items")
            or []
        )
    else:
        raw_items = (
            naip_sec.get("post_fire_2022_05_19")
            or naip_sec.get("post_fire")
            or naip_sec.get("post")
            or manifest.get("naip_post")
            or naip_sec.get("post_items")
            or []
        )
    tiles: list[dict[str, Any]] = []
    dt_val = "2020-05-27T18:00:00Z" if period == "pre" else "2022-05-19T18:00:00Z"
    for item in raw_items:
        if isinstance(item, str):
            tiles.append({"href": item, "bbox": None, "id": Path(item).stem})
            continue
        href = item.get("href")
        if not href:
            assets = item.get("assets", {})
            for key in ("image", "data", "visual", "cog"):
                val = assets.get(key)
                if isinstance(val, str):
                    href = val
                    break
                if isinstance(val, dict) and "href" in val:
                    href = val["href"]
                    break
        if href:
            tiles.append(
                {
                    "href": str(href),
                    "bbox": item.get("bbox"),
                    "id": str(item.get("id", Path(str(href)).stem)),
                }
            )
            dt_cand = item.get("datetime") or item.get("properties", {}).get("datetime")
            if dt_cand:
                dt_val = str(dt_cand)
    return tiles, dt_val


def _normalize_s2_items(manifest: dict[str, Any], period: str) -> tuple[list[dict[str, Any]], str]:
    sec = (
        manifest.get("sentinel_2_l2a_10m")
        or manifest.get("sentinel_2")
        or manifest.get("s2")
        or manifest.get("sentinel2")
        or {}
    )
    key_cands = ("pre_fire", "pre", "pre_items") if period == "pre" else ("post_fire", "post", "post_items")
    raw_items: Any = []
    for k in key_cands:
        if sec.get(k):
            raw_items = sec[k]
            break
    if isinstance(raw_items, dict):
        raw_items = [raw_items]
    dt_val = "2020-06-18T18:59:21Z" if period == "pre" else "2020-10-26T19:05:11Z"
    out = [item for item in raw_items if isinstance(item, dict)]
    for item in out:
        dt_cand = item.get("datetime") or item.get("properties", {}).get("datetime")
        if dt_cand:
            dt_val = str(dt_cand)
            break
    return out, dt_val


def _normalize_s1_items(manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Prefer terrain-corrected `sentinel_1_rtc_10m` (same orbit pass), fallback to `sentinel_1_grd_10m`."""
    if manifest.get("sentinel_1_rtc_10m"):
        sec = manifest["sentinel_1_rtc_10m"]
        collection = str(sec.get("collection", "sentinel-1-rtc"))
    else:
        sec = (
            manifest.get("sentinel_1_grd_10m")
            or manifest.get("sentinel_1")
            or manifest.get("s1")
            or manifest.get("sentinel1")
            or {}
        )
        collection = str(sec.get("collection", "sentinel-1-grd"))

    pre_raw = (
        sec.get("pre_fire_ascending_rel35")
        or sec.get("pre_fire_descending_rel42")
        or sec.get("pre_fire")
        or sec.get("pre")
        or []
    )
    post_raw = (
        sec.get("post_fire_ascending_rel35")
        or sec.get("post_fire_descending_rel42")
        or sec.get("post_fire")
        or sec.get("post")
        or []
    )
    if isinstance(pre_raw, dict):
        pre_raw = [pre_raw]
    if isinstance(post_raw, dict):
        post_raw = [post_raw]
    return (
        [x for x in pre_raw if isinstance(x, dict)],
        [x for x in post_raw if isinstance(x, dict)],
        collection,
    )


def _extract_structures_dataframe(path: Path, *, seed: int = 42) -> tuple[gpd.GeoDataFrame, np.ndarray, np.ndarray]:
    """Load CAL FIRE DINS GeoParquet and guarantee deterministic 1 km UTM blocks & spatial folds."""
    gdf = gpd.read_parquet(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf_wgs = gdf.to_crs("EPSG:4326")
    gdf_utm = gdf_wgs.to_crs("EPSG:32610")

    xs_utm = gdf_utm.geometry.x.to_numpy(dtype=np.float64)
    ys_utm = gdf_utm.geometry.y.to_numpy(dtype=np.float64)

    # Normalize label_destroyed if not already present
    if "label_destroyed" not in gdf_wgs.columns:
        dmg_col = next(
            (c for c in ("DAMAGE", "damage", "damage_raw", "DAMAGE_STATUS") if c in gdf_wgs.columns),
            None,
        )
        if dmg_col is None:
            raise ValueError("Structures parquet must include `label_destroyed` or `DAMAGE` column.")
        dmg_str = gdf_wgs[dmg_col].fillna("").astype(str)
        labels = np.full(len(gdf_wgs), -1, dtype=np.int64)
        labels[dmg_str.str.contains("Destroyed", case=False, na=False)] = 1
        labels[dmg_str.str.contains("No Damage", case=False, na=False)] = 0
        gdf_wgs["label_destroyed"] = labels

    if "block_id" not in gdf_wgs.columns:
        gdf_wgs["block_id"] = compute_spatial_block_ids(xs_utm, ys_utm, block_size_m=1000.0)
    if "spatial_fold" not in gdf_wgs.columns:
        gdf_wgs["spatial_fold"] = assign_stratified_spatial_folds(
            gdf_wgs["block_id"].to_numpy(),
            gdf_wgs["label_destroyed"].to_numpy(dtype=np.int64),
            n_splits=5,
            seed=seed,
        )

    assert_spatial_folds_disjoint(
        gdf_wgs["block_id"].to_numpy(),
        gdf_wgs["spatial_fold"].to_numpy(dtype=np.int64),
    )
    return gdf_wgs, xs_utm, ys_utm


def _build_full_grid_fused_severity(
    s2_sar_dem: Any,
    ft: MultimodalFeatureTable,
    arm6_probs: np.ndarray,
) -> np.ndarray:
    """Project multi-modal fusion signal onto the full 10 m CZU grid (0..1 float32).

    Fits a clean calibrated logistic map from the full-footprint 10 m layers
    (`dNBR`, `RdNBR`, `RBR`, `dNDVI`, `dNDMI`, `clay_s2_cos_dist`, `dVH_dB`, `dRVI`)
    to the held-out Arm 6 fused probability so landscape severity aligns with structure fusion.
    """
    labeled = np.isin(ft.label_destroyed, (0, 1))
    x_struct = np.column_stack(
        [
            ft.dnbr[labeled],
            ft.rdnbr[labeled],
            ft.rbr[labeled],
            ft.dndvi[labeled],
            ft.dndmi[labeled],
            ft.clay_s2_cos_dist[labeled],
            ft.dvh_db[labeled],
            ft.drvi[labeled],
        ]
    ).astype(np.float64)
    y_bin = ft.label_destroyed[labeled].astype(np.float64)
    # Standardize using structure stats
    mu = np.nanmean(x_struct, axis=0)
    sd = np.nanstd(x_struct, axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    x_norm = np.clip((np.nan_to_num(x_struct, nan=0.0) - mu) / sd, -8.0, 8.0)

    # Blend ground-truth binary targets with calibrated Arm 6 OOF probabilities for smooth landscape fit
    y_target = 0.5 * y_bin + 0.5 * np.asarray(arm6_probs[labeled], dtype=np.float64)
    model = PureNumpyLogistic(l2_reg=2.0, max_iter=35).fit(x_norm, y_target)
    w = model.coef_
    assert w is not None

    layers = [
        s2_sar_dem.grid_dnbr,
        s2_sar_dem.grid_rdnbr,
        s2_sar_dem.grid_rbr,
        s2_sar_dem.grid_dndvi,
        s2_sar_dem.grid_dndmi,
        s2_sar_dem.grid_clay_s2_cos_dist,
        s2_sar_dem.grid_dvh_db,
        s2_sar_dem.grid_drvi,
    ]
    z = np.full(s2_sar_dem.grid_dnbr.shape, model.intercept_, dtype=np.float32)
    for j, arr in enumerate(layers):
        normed = np.clip((np.nan_to_num(arr, nan=0.0) - float(mu[j])) / float(sd[j]), -8.0, 8.0)
        z += float(w[j]) * normed.astype(np.float32)

    sev = (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)
    return np.where(s2_sar_dem.grid_valid_mask, sev, 0.0).astype(np.float32)


def _write_severity_cog(
    severity_01: np.ndarray,
    valid_mask: np.ndarray,
    grid: Any,
    out_path: Path,
) -> Path:
    """Write compact 8-bit DEFLATE tiled Cloud-Optimized GeoTIFF (0=nodata, 1..255=severity)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quant = np.clip(np.round(severity_01 * 254.0), 0, 254).astype(np.uint8) + 1
    out_u8 = np.where(valid_mask, quant, 0).astype(np.uint8)

    profile = {
        "driver": "GTiff",
        "height": grid.height,
        "width": grid.width,
        "count": 1,
        "dtype": "uint8",
        "crs": grid.crs,
        "transform": grid.transform,
        "nodata": 0,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "DEFLATE",
        "predictor": 2,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(out_u8, 1)
        dst.update_tags(
            scale="0.00393700787",
            offset="-0.00393700787",
            description="Multi-Modal Calibrated Burn Severity (1..255 maps to 0.0..1.0; 0=nodata)",
            process_id=PROCESS_ID,
        )
    return out_path


def execute(context: GpContextProtocol) -> GpResult:
    """Execute `honua.geoai.wildfire_multimodal_fusion` pack end-to-end."""
    workdir = Path(context.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    params = context.params
    seed = int(params.get("seed", 42))
    n_bootstrap = int(params.get("n_bootstrap", 1000))
    naip_pca_k = int(params.get("naip_pca_components", 32))
    s2_pca_k = int(params.get("s2_pca_components", 16))
    use_sklearn = bool(params.get("use_sklearn", True))
    extract_s2_chips = bool(params.get("extract_structure_s2_chips", True))
    subpatch_upsample_factor = int(
        params.get("subpatch_upsample_factor", DEFAULT_SUBPATCH_UPSAMPLE_FACTOR)
    )
    if subpatch_upsample_factor not in (1, 2, 4):
        return GpResult.failed(
            f"Invalid subpatch_upsample_factor={subpatch_upsample_factor}; expected one of (1, 2, 4)."
        )
    try:
        token_pooling = resolve_token_pooling_mode(
            params.get("token_pooling", TokenPoolingMode.CTR1_PLUS_RING)
        )
    except ValueError as exc:
        return GpResult.failed(str(exc))
    placebo_shift_m = float(params.get("placebo_shift_m", 0.0))
    if placebo_shift_m < 0.0 or placebo_shift_m > 500.0:
        return GpResult.failed(
            f"Invalid placebo_shift_m={placebo_shift_m}; expected value in [0.0, 500.0]."
        )
    require_native_bf16 = bool(params.get("require_native_bf16", True))

    # Resolve & verify Clay v1.5 weights (fail-closed if present!)
    expected_sha = str(params.get("weights_sha256", CLAY_V15_CHECKPOINT_SHA256))
    models_dir = Path(params["models_dir"]) if params.get("models_dir") else None
    weights_path, weights_sha = resolve_model_weights(
        models_dir=models_dir,
        filename_glob="clay*.ckpt",
        expected_sha256=expected_sha,
        require_verified=True,
    )
    encoder = MultiSensorClayEncoder(weights_path=weights_path, weights_sha256=weights_sha)
    rt = encoder.runtime_info()
    hw_info = assess_bf16_hardware(
        device="cuda:0" if encoder._cuda else "cpu",
        require_native_bf16=require_native_bf16,
    )

    # Optional second independent foundation model (DOFA-Large, Arm 7) when weights staged
    dofa_weights = (
        Path(params["dofa_weights_path"])
        if params.get("dofa_weights_path")
        else (
            (models_dir or Path("/work/models")) / "DOFA_ViT_large_e100.pth"
            if ((models_dir or Path("/work/models")) / "DOFA_ViT_large_e100.pth").is_file()
            else None
        )
    )
    dofa_encoder = DofaNaipEncoder(weights_path=dofa_weights) if dofa_weights is not None else None

    prov = ProvenanceBuilder(
        process_id=PROCESS_ID,
        model_id=rt.model_id,
        model_weights_sha256=rt.weights_sha256,
        compute_device=f"{rt.backend} @ {rt.device}",
    )

    context.progress.report(5.0, "Loading CAL FIRE DINS structures and spatial CV folds")
    t0 = prov.start_timer()
    structures_path = _resolve_input_path(
        context, "structures_path", ("czu_dins_structures.parquet", "structures.parquet")
    )
    if structures_path is None or not structures_path.is_file():
        return GpResult.failed("Missing required input: structures_path (czu_dins_structures.parquet).")

    gdf, xs_utm, ys_utm = _extract_structures_dataframe(structures_path, seed=seed)
    lons = gdf.geometry.x.to_numpy(dtype=np.float64)
    lats = gdf.geometry.y.to_numpy(dtype=np.float64)
    prov.record_step(
        step_id="load_structures",
        name="Load CAL FIRE DINS structures & verify 1 km spatial blocks",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "n_structures": int(len(gdf)),
            "n_unique_blocks": int(gdf["block_id"].nunique()),
            "n_labeled_binary": int(np.sum(np.isin(gdf["label_destroyed"].to_numpy(), (0, 1)))),
        },
    )

    # Load optional STAC manifest
    manifest: dict[str, Any] = {}
    manifest_path = _resolve_input_path(
        context, "stac_manifest_path", ("czu_stac_manifest.json", "stac_manifest.json")
    )
    if manifest_path is not None and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    dem_path = _resolve_input_path(context, "dem_path", ("czu_dem_10m.tif", "dem.tif"))
    perimeter_path = _resolve_input_path(
        context, "perimeter_path", ("czu_mtbs_perimeter.parquet", "perimeter.parquet")
    )
    mtbs_sev_path = _resolve_input_path(
        context, "mtbs_severity_path", ("czu_mtbs_severity.tif", "mtbs_severity.tif")
    )
    lidar_hag_path = _resolve_input_path(
        context,
        "lidar_hag_path",
        ("czu_canopy_height_10m.tif", "czu_lidar_hag_2m.tif", "czu_lidar_hag.tif", "lidar_hag.tif"),
    )
    landfire_multiband_path = _resolve_input_path(
        context,
        "landfire_path",
        ("czu_landfire_lf2016_30m.tif", "landfire_lf2016.tif"),
    )
    wirc_dfmc_path = _resolve_input_path(
        context, "wirc_dfmc_path", ("czu_wirc_dfmc_2020_08.nc", "wirc_dfmc.nc")
    )
    hrrr_weather_path = _resolve_input_path(
        context, "hrrr_weather_path", ("czu_hrrr_norcal_202008.nc", "hrrr_weather.nc")
    )
    landfire_paths: dict[str, Path] = {}
    for lf_k in ("cc", "cbd", "ch", "fbfm40"):
        lp = _resolve_input_path(
            context,
            f"landfire_{lf_k}_path",
            (f"czu_landfire_{lf_k}.tif", f"lf2016_{lf_k}.tif"),
        )
        if lp is not None and lp.is_file():
            landfire_paths[lf_k] = lp

    aoi_bounds = tuple(
        map(float, params.get("aoi_bounds_wgs84", DEFAULT_CZU_BOUNDS_WGS84))
    )
    grid_res_m = float(params.get("grid_res_m", 10.0))
    grid = build_canonical_grid(aoi_bounds, res_m=grid_res_m)  # type: ignore[arg-type]

    signer = None if params.get("_offline_overrides") else PlanetaryComputerSigner()
    overrides: dict[str, Any] = dict(params.get("_offline_overrides") or {})

    # Step 2: 0.6 m 4-band NAIP Clay v1.5 (and optional DOFA-Large) + radiometrics
    context.progress.report(20.0, "Extracting 0.6 m NAIP Clay v1.5 Dual-Ring embeddings & radiometrics")
    t0 = prov.start_timer()
    naip_pre_tiles, naip_pre_dt = _normalize_naip_tiles(manifest, "pre")
    naip_post_tiles, naip_post_dt = _normalize_naip_tiles(manifest, "post")
    naip_feats = extract_naip_structure_features(
        lons,
        lats,
        pre_tiles=naip_pre_tiles,
        post_tiles=naip_post_tiles,
        encoder=encoder,
        pre_datetime=naip_pre_dt,
        post_datetime=naip_post_dt,
        signer=signer,
        batch_size=int(params.get("naip_batch_size", 16)),
        pre_chips_override=overrides.get("naip_pre_chips"),
        post_chips_override=overrides.get("naip_post_chips"),
        dofa_encoder=dofa_encoder,
    )
    dofa_enabled = bool(dofa_encoder is not None and dofa_encoder.available)
    if dofa_encoder is not None:
        del dofa_encoder
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    prov.record_step(
        step_id="extract_naip_clay",
        name="Extract 0.6 m 4-band NAIP Clay v1.5 Dual-Ring (+ optional DOFA-Large) features",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "naip_valid_count": int(np.sum(naip_feats.naip_valid)),
            "pre_tiles_used": naip_feats.n_pre_tiles_used,
            "post_tiles_used": naip_feats.n_post_tiles_used,
            "pre_datetime": naip_pre_dt,
            "post_datetime": naip_post_dt,
            "dofa_enabled": dofa_enabled,
            "peak_vram_mb": encoder.peak_vram_mb(),
        },
    )

    # Step 3: 10 m Sentinel-2 (spectral + 10-band Clay v1.5) + Sentinel-1 SAR + 3DEP/LiDAR/LANDFIRE
    context.progress.report(50.0, "Extracting 10 m Sentinel-2, Sentinel-1 SAR, 3DEP DEM & LiDAR HAG")
    t0 = prov.start_timer()
    s2_pre_items, s2_pre_dt = _normalize_s2_items(manifest, "pre")
    s2_post_items, s2_post_dt = _normalize_s2_items(manifest, "post")
    s1_pre_items, s1_post_items, s1_collection = _normalize_s1_items(manifest)
    dem_sec = manifest.get("usgs_3dep_10m") or manifest.get("dem") or manifest.get("3dep") or []
    if isinstance(dem_sec, dict):
        dem_items = [dem_sec["item"]] if "item" in dem_sec else [dem_sec]
    else:
        dem_items = list(dem_sec)

    lidar_sec = manifest.get("usgs_3dep_lidar_hag_2m") or manifest.get("3dep_lidar_hag") or manifest.get("lidar_hag") or []
    if isinstance(lidar_sec, dict):
        lidar_hag_items = lidar_sec.get("items") or lidar_sec.get("tiles") or []
    else:
        lidar_hag_items = list(lidar_sec)

    s2_sar_dem = extract_s2_sar_dem_features(
        lons,
        lats,
        grid=grid,
        encoder=encoder,
        s2_pre_items=s2_pre_items,
        s2_post_items=s2_post_items,
        s1_pre_items=s1_pre_items,
        s1_post_items=s1_post_items,
        s1_collection=s1_collection,
        dem_path=dem_path,
        dem_items=dem_items,
        lidar_hag_path=lidar_hag_path,
        lidar_hag_items=lidar_hag_items,
        landfire_paths=landfire_paths or None,
        landfire_multiband_path=landfire_multiband_path,
        signer=signer,
        s2_pre_datetime=s2_pre_dt,
        s2_post_datetime=s2_post_dt,
        extract_structure_s2_chips=extract_s2_chips,
        extract_structure_s1_chips=bool(params.get("extract_structure_s1_chips", extract_s2_chips)),
        subpatch_upsample_factor=subpatch_upsample_factor,
        token_pooling=token_pooling,
        placebo_shift_m=placebo_shift_m,
        require_native_bf16=require_native_bf16,
        s2_pre_override=overrides.get("s2_pre"),
        s2_post_override=overrides.get("s2_post"),
        s2_pre_scl_override=overrides.get("s2_pre_scl"),
        s2_post_scl_override=overrides.get("s2_post_scl"),
        sar_override=overrides.get("sar"),
        dem_override=overrides.get("dem"),
    )
    prov.record_step(
        step_id="extract_s2_sar_dem",
        name="Extract aligned 10 m Sentinel-2 (PB04+ BOA + 4x sub-patch Clay), Sentinel-1 SAR, and 3DEP DEM",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "grid_shape": [grid.height, grid.width],
            "grid_res_m": grid.res_m,
            "s2_pre_items": len(s2_pre_items),
            "s2_post_items": len(s2_post_items),
            "s1_pre_items": len(s1_pre_items),
            "s1_post_items": len(s1_post_items),
            "s2_subpatch_config": s2_sar_dem.s2_subpatch_config,
            "peak_vram_mb": encoder.peak_vram_mb(),
        },
    )

    # Step 4: Deterministic 6-arm 1 km spatial-block 5-fold CV
    context.progress.report(72.0, "Running 6-arm 1 km spatial-block 5-fold CV & paired block-bootstrap")
    t0 = prov.start_timer()
    id_col = next(
        (c for c in ("OBJECTID", "structure_id", "GLOBALID", "id") if c in gdf.columns),
        None,
    )
    struct_ids = (
        gdf[id_col].astype(str).to_numpy()
        if id_col is not None
        else np.array([f"CZU-{i:05d}" for i in range(len(gdf))], dtype=object)
    )
    dmg_col = next(
        (c for c in ("DAMAGE", "damage", "damage_raw") if c in gdf.columns),
        None,
    )
    dmg_raw = (
        gdf[dmg_col].fillna("Unknown").astype(str).to_numpy()
        if dmg_col is not None
        else np.where(gdf["label_destroyed"].to_numpy() == 1, "Destroyed (>50%)", "No Damage")
    )

    ft = MultimodalFeatureTable(
        structure_ids=struct_ids,
        lons=lons,
        lats=lats,
        xs_utm=xs_utm,
        ys_utm=ys_utm,
        block_ids=gdf["block_id"].to_numpy(),
        spatial_folds=gdf["spatial_fold"].to_numpy(dtype=np.int64),
        label_destroyed=gdf["label_destroyed"].to_numpy(dtype=np.int64),
        damage_raw=dmg_raw,
        emb_naip_diff=(naip_feats.emb_roof_post - naip_feats.emb_roof_pre).astype(np.float32),
        clay_naip_cos_dist=naip_feats.clay_naip_cos_dist,
        clay_naip_roof_cos_dist=naip_feats.clay_naip_roof_cos_dist,
        clay_naip_ring_cos_dist=naip_feats.clay_naip_ring_cos_dist,
        clay_naip_nbhd_cos_dist=naip_feats.clay_naip_nbhd_cos_dist,
        clay_naip_l2_diff=naip_feats.clay_naip_l2_diff,
        naip_dnir=naip_feats.naip_dnir,
        naip_dndvi=naip_feats.naip_dndvi,
        naip_rgb_l1=naip_feats.naip_rgb_l1,
        naip_texture_shift=naip_feats.naip_texture_shift,
        naip_ring_dnir=naip_feats.naip_ring_dnir,
        naip_ring_dndvi=naip_feats.naip_ring_dndvi,
        naip_ring_rgb_l1=naip_feats.naip_ring_rgb_l1,
        naip_valid=naip_feats.naip_valid,
        emb_s2_diff=(s2_sar_dem.emb_s2_post - s2_sar_dem.emb_s2_pre).astype(np.float32),
        clay_s2_cos_dist=s2_sar_dem.clay_s2_cos_dist,
        dnbr=s2_sar_dem.dnbr,
        rdnbr=s2_sar_dem.rdnbr,
        rbr=s2_sar_dem.rbr,
        dndvi=s2_sar_dem.dndvi,
        dndmi=s2_sar_dem.dndmi,
        dswir2=s2_sar_dem.dswir2,
        pre_ndvi=s2_sar_dem.pre_ndvi,
        post_ndvi=s2_sar_dem.post_ndvi,
        scl_cloud_frac=s2_sar_dem.scl_cloud_frac,
        dvh_db=s2_sar_dem.dvh_db,
        dvv_db=s2_sar_dem.dvv_db,
        dvh_vv_ratio=s2_sar_dem.dvh_vv_ratio,
        drvi=s2_sar_dem.drvi,
        pre_vh_db=s2_sar_dem.pre_vh_db,
        clay_s1_cos_dist=s2_sar_dem.clay_s1_cos_dist,
        elevation_m=s2_sar_dem.elevation_m,
        slope_deg=s2_sar_dem.slope_deg,
        aspect_sin=s2_sar_dem.aspect_sin,
        aspect_cos=s2_sar_dem.aspect_cos,
        tpi_90m=s2_sar_dem.tpi_90m,
        lidar_hag_m=s2_sar_dem.lidar_hag_m,
        lidar_hag_ring_m=s2_sar_dem.lidar_hag_ring_m,
        lf_cc=s2_sar_dem.lf_cc,
        lf_cbd=s2_sar_dem.lf_cbd,
        lf_ch=s2_sar_dem.lf_ch,
        lf_fbfm40=s2_sar_dem.lf_fbfm40,
        dofa_naip_cos_dist=naip_feats.dofa_naip_cos_dist,
        dofa_naip_roof_cos_dist=naip_feats.dofa_naip_roof_cos_dist,
        dofa_emb_roof_diff=naip_feats.dofa_emb_roof_diff,
    )

    eval_out = run_spatial_cv_ablation(
        ft,
        seed=seed,
        n_bootstrap=n_bootstrap,
        naip_pca_k=naip_pca_k,
        s2_pca_k=s2_pca_k,
        use_sklearn=use_sklearn,
    )

    # PhD-panel coarse spatial-block CV sensitivity check (3 km blocks matching HRRR 3 km scale)
    coarse_3km_blocks = compute_spatial_block_ids(xs_utm, ys_utm, block_size_m=3000.0)
    if len(set(str(b) for b in coarse_3km_blocks)) >= 5:
        from dataclasses import replace

        coarse_3km_folds = assign_stratified_spatial_folds(
            coarse_3km_blocks, ft.label_destroyed, n_splits=5, seed=seed
        )
        ft_3km = replace(ft, block_ids=coarse_3km_blocks, spatial_folds=coarse_3km_folds)
        eval_3km = run_spatial_cv_ablation(
            ft_3km,
            seed=seed,
            n_bootstrap=min(500, n_bootstrap),
            naip_pca_k=naip_pca_k,
            s2_pca_k=s2_pca_k,
            use_sklearn=use_sklearn,
        )
        eval_out.scorecard["coarse_3km_spatial_cv_sensitivity"] = {
            "block_size_m": 3000.0,
            "n_spatial_blocks_labeled": eval_3km.scorecard["protocol"]["n_spatial_blocks_labeled"],
            "arms": {
                k: {
                    "roc_auc": v["roc_auc"],
                    "pr_auc": v["pr_auc"],
                    "f1": v["f1"],
                    "brier_score": v["brier_score"],
                    "roc_auc_ci95": v["bootstrap"]["roc_auc_ci95"],
                    "p_value_roc_auc_vs_dnbr": v["bootstrap"]["p_value_roc_auc_vs_dnbr"],
                }
                for k, v in eval_3km.scorecard["arms"].items()
            },
        }
    prov.record_step(
        step_id="spatial_cv_ablation",
        name="6-arm deterministic 1 km spatial-block 5-fold CV & paired block-bootstrap",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "arm1_dnbr_roc_auc": eval_out.scorecard["arms"]["arm1_s2_dnbr"]["roc_auc"],
            "arm6_fused_roc_auc": eval_out.scorecard["arms"]["arm6_multimodal_fusion"]["roc_auc"],
            "arm6_fused_f1": eval_out.scorecard["arms"]["arm6_multimodal_fusion"]["f1"],
            "arm6_brier": eval_out.scorecard["arms"]["arm6_multimodal_fusion"]["brier_score"],
            "p_value_vs_dnbr": eval_out.scorecard["arms"]["arm6_multimodal_fusion"]["bootstrap"][
                "p_value_roc_auc_vs_dnbr"
            ],
        },
    )

    # Step 4b: H5 Pure Pre-Fire Predictive Hindcast (H5a Structure Vulnerability + H5b MTBS High Severity)
    context.progress.report(80.0, "Running H5 pure pre-fire predictive hindcast (ZERO post-fire features)")
    t0 = prov.start_timer()
    wirc_pts = sample_wirc_dfmc_points(lons, lats, wirc_dfmc_path, band_index_1based=361)
    hrrr_pts = sample_hrrr_weather_points(lons, lats, hrrr_weather_path)
    h5_bundle = H5PrefireStructureBundle(
        lons=lons,
        lats=lats,
        block_ids=ft.block_ids,
        spatial_folds=ft.spatial_folds,
        label_destroyed=ft.label_destroyed,
        elevation_m=ft.elevation_m,
        slope_deg=ft.slope_deg,
        aspect_sin=ft.aspect_sin,
        aspect_cos=ft.aspect_cos,
        tpi_90m=ft.tpi_90m,
        lf_fbfm40=s2_sar_dem.lf_fbfm40,
        lf_cc=s2_sar_dem.lf_cc,
        lf_cbd=s2_sar_dem.lf_cbd,
        lf_ch=s2_sar_dem.lf_ch,
        wirc_1h_fm=wirc_pts["wirc_1h_fm"],
        wirc_10h_fm=wirc_pts["wirc_10h_fm"],
        wirc_100h_fm=wirc_pts["wirc_100h_fm"],
        wirc_1000h_fm=wirc_pts["wirc_1000h_fm"],
        hrrr_wind_ms=hrrr_pts["hrrr_wind_ms"],
        hrrr_gust_ms=hrrr_pts["hrrr_gust_ms"],
        hrrr_t2m_c=hrrr_pts["hrrr_t2m_c"],
        hrrr_rh_pct=hrrr_pts["hrrr_rh_pct"],
        hrrr_ffwi=hrrr_pts["hrrr_ffwi"],
        pre_ndvi=ft.pre_ndvi,
        pre_vh_db=ft.pre_vh_db,
        lidar_hag_m=s2_sar_dem.lidar_hag_m,
        lidar_hag_ring_m=s2_sar_dem.lidar_hag_ring_m,
        emb_naip_roof_pre=naip_feats.emb_roof_pre,
        emb_naip_ring_pre=naip_feats.emb_ring_pre,
        emb_naip_nbhd_pre=naip_feats.emb_nbhd_pre,
        dofa_emb_roof_pre=naip_feats.dofa_emb_roof_pre,
    )
    # Persist compact float16 extracted feature & embedding archive for <15s local CPU re-scoring
    if bool(params.get("save_extracted_features_npz", False)):
        npz_payload: dict[str, Any] = {
            "structure_ids": struct_ids.astype(str),
            "lons": lons.astype(np.float64),
            "lats": lats.astype(np.float64),
            "xs_utm": xs_utm.astype(np.float64),
            "ys_utm": ys_utm.astype(np.float64),
            "block_ids": ft.block_ids.astype(str),
            "spatial_folds": ft.spatial_folds.astype(np.int32),
            "label_destroyed": ft.label_destroyed.astype(np.int32),
            "damage_raw": dmg_raw.astype(str),
            "emb_naip_roof_pre": naip_feats.emb_roof_pre.astype(np.float16),
            "emb_naip_roof_post": naip_feats.emb_roof_post.astype(np.float16),
            "emb_naip_ring_pre": naip_feats.emb_ring_pre.astype(np.float16),
            "emb_naip_nbhd_pre": naip_feats.emb_nbhd_pre.astype(np.float16),
            "emb_s2_diff": ft.emb_s2_diff.astype(np.float16),
            "clay_naip_cos_dist": ft.clay_naip_cos_dist,
            "clay_naip_roof_cos_dist": naip_feats.clay_naip_roof_cos_dist,
            "clay_naip_ring_cos_dist": naip_feats.clay_naip_ring_cos_dist,
            "clay_naip_nbhd_cos_dist": naip_feats.clay_naip_nbhd_cos_dist,
            "clay_naip_l2_diff": ft.clay_naip_l2_diff,
            "naip_dnir": ft.naip_dnir,
            "naip_dndvi": ft.naip_dndvi,
            "naip_rgb_l1": ft.naip_rgb_l1,
            "naip_texture_shift": ft.naip_texture_shift,
            "naip_ring_dnir": ft.naip_ring_dnir,
            "naip_ring_dndvi": ft.naip_ring_dndvi,
            "naip_ring_rgb_l1": ft.naip_ring_rgb_l1,
            "naip_valid": ft.naip_valid,
            "clay_s2_cos_dist": ft.clay_s2_cos_dist,
            "clay_s1_cos_dist": s2_sar_dem.clay_s1_cos_dist,
            "dnbr": ft.dnbr,
            "rdnbr": ft.rdnbr,
            "rbr": ft.rbr,
            "dndvi": ft.dndvi,
            "dndmi": ft.dndmi,
            "dswir2": ft.dswir2,
            "pre_ndvi": ft.pre_ndvi,
            "post_ndvi": ft.post_ndvi,
            "scl_cloud_frac": ft.scl_cloud_frac,
            "dvh_db": ft.dvh_db,
            "dvv_db": ft.dvv_db,
            "dvh_vv_ratio": ft.dvh_vv_ratio,
            "drvi": ft.drvi,
            "pre_vh_db": ft.pre_vh_db,
            "elevation_m": ft.elevation_m,
            "slope_deg": ft.slope_deg,
            "aspect_sin": ft.aspect_sin,
            "aspect_cos": ft.aspect_cos,
            "tpi_90m": ft.tpi_90m,
            "lidar_hag_m": s2_sar_dem.lidar_hag_m,
            "lidar_hag_ring_m": s2_sar_dem.lidar_hag_ring_m,
            "lf_cc": s2_sar_dem.lf_cc,
            "lf_cbd": s2_sar_dem.lf_cbd,
            "lf_ch": s2_sar_dem.lf_ch,
            "lf_fbfm40": s2_sar_dem.lf_fbfm40,
            "wirc_1h_fm": wirc_pts["wirc_1h_fm"],
            "wirc_10h_fm": wirc_pts["wirc_10h_fm"],
            "wirc_100h_fm": wirc_pts["wirc_100h_fm"],
            "wirc_1000h_fm": wirc_pts["wirc_1000h_fm"],
            "hrrr_wind_ms": hrrr_pts["hrrr_wind_ms"],
            "hrrr_gust_ms": hrrr_pts["hrrr_gust_ms"],
            "hrrr_t2m_c": hrrr_pts["hrrr_t2m_c"],
            "hrrr_rh_pct": hrrr_pts["hrrr_rh_pct"],
            "hrrr_ffwi": hrrr_pts["hrrr_ffwi"],
        }
        if naip_feats.dofa_emb_roof_pre is not None and naip_feats.dofa_emb_roof_diff is not None:
            npz_payload["dofa_emb_roof_pre"] = naip_feats.dofa_emb_roof_pre.astype(np.float16)
            npz_payload["dofa_emb_roof_diff"] = naip_feats.dofa_emb_roof_diff.astype(np.float16)
            npz_payload["dofa_naip_cos_dist"] = naip_feats.dofa_naip_cos_dist
            npz_payload["dofa_naip_roof_cos_dist"] = naip_feats.dofa_naip_roof_cos_dist
        np.savez_compressed(workdir / "czu_extracted_features.npz", **npz_payload)
        # Checkpoint-upload extracted GPU features immediately so GPU work is never lost on timeout
        npz_put = params.get("_checkpoint_npz_put_url")
        if npz_put:
            try:
                import subprocess

                subprocess.run(
                    ["curl", "-fsS", "-X", "PUT", "-T", str(workdir / "czu_extracted_features.npz"), str(npz_put)],
                    check=True,
                )
                print("[czu-gpu] Checkpoint-uploaded czu_extracted_features.npz to S3!", flush=True)
            except Exception as exc:
                print(f"[czu-gpu] WARN: checkpoint npz upload failed ({exc})", flush=True)

    # STRICT Pre-Ignition (<= Aug 16 00Z ONLY — ZERO Aug 18-19 HRRR event weather!)
    h5a_res = run_h5a_prefire_structure_hindcast(
        h5_bundle,
        include_event_weather=False,
        seed=seed,
        n_bootstrap=n_bootstrap,
        use_sklearn=use_sklearn,
    )
    # PhD-panel trap controls:
    #   (1) Strictly INSIDE official CZU perimeter (1 km & 3 km coarse blocks, ZERO event weather)
    #   (2) Event-weather-conditioned (+ Aug 18-19 HRRR, explicitly labeled non-pre-ignition!)
    h5a_inside_perim_1km: dict[str, Any] = {"available": False, "reason": "perimeter_path not provided"}
    h5a_inside_perim_3km: dict[str, Any] = {"available": False, "reason": "perimeter_path not provided"}
    h5a_inside_event_weather: dict[str, Any] = {"available": False, "reason": "perimeter_path not provided"}
    if perimeter_path is not None and perimeter_path.is_file():
        perim_union = gpd.read_parquet(perimeter_path).to_crs("EPSG:32610").geometry.union_all()
        from shapely.geometry import Point as ShapelyPoint

        inside_mask = np.array(
            [perim_union.contains(ShapelyPoint(float(x), float(y))) for x, y in zip(xs_utm, ys_utm)],
            dtype=bool,
        )
        h5a_inside_perim_1km = run_h5a_prefire_structure_hindcast(
            h5_bundle,
            subset_mask=inside_mask,
            include_event_weather=False,
            seed=seed,
            n_bootstrap=n_bootstrap,
            use_sklearn=use_sklearn,
        )
        h5a_inside_perim_1km["subset_description"] = (
            "Strictly structures INSIDE official CZU burn perimeter, PRE-IGNITION ONLY (<= Aug 16 00Z, 1 km blocks)"
        )
        h5a_inside_perim_3km = run_h5a_prefire_structure_hindcast(
            h5_bundle,
            subset_mask=inside_mask,
            block_size_override_m=3000.0,
            xs_utm=xs_utm,
            ys_utm=ys_utm,
            include_event_weather=False,
            seed=seed,
            n_bootstrap=n_bootstrap,
            use_sklearn=use_sklearn,
        )
        h5a_inside_perim_3km["subset_description"] = (
            "Strictly structures INSIDE official CZU burn perimeter, PRE-IGNITION ONLY (<= Aug 16 00Z, coarse 3 km blocks)"
        )
        h5a_inside_event_weather = run_h5a_prefire_structure_hindcast(
            h5_bundle,
            subset_mask=inside_mask,
            include_event_weather=True,
            seed=seed,
            n_bootstrap=min(500, n_bootstrap),
            use_sklearn=use_sklearn,
        )
        h5a_inside_event_weather["subset_description"] = (
            "EVENT-WEATHER-CONDITIONED (NOT pre-ignition): inside-perimeter structures + Aug 18-19 HRRR blow-up weather"
        )

    h5b_res: dict[str, Any] = {"available": False, "reason": "mtbs_severity_path not provided"}
    h5b_event_res: dict[str, Any] = {"available": False, "reason": "mtbs_severity_path not provided"}
    if mtbs_sev_path is not None and mtbs_sev_path.is_file():
        h5b_res = run_h5b_prefire_mtbs_high_severity_hindcast(
            mtbs_severity_path=mtbs_sev_path,
            dem_path=dem_path,
            canopy_height_path=lidar_hag_path,
            landfire_path=landfire_multiband_path,
            wirc_nc_path=wirc_dfmc_path,
            hrrr_nc_path=hrrr_weather_path,
            grid_pre_ndvi=s2_sar_dem.grid_pre_ndvi,
            grid_pre_vh_db=s2_sar_dem.grid_pre_vh_db,
            grid_transform=grid.transform,
            grid_crs=grid.crs,
            stride_px=6,
            include_event_weather=False,
            seed=seed,
            n_bootstrap=n_bootstrap,
            use_sklearn=use_sklearn,
        )
        h5b_event_res = run_h5b_prefire_mtbs_high_severity_hindcast(
            mtbs_severity_path=mtbs_sev_path,
            dem_path=dem_path,
            canopy_height_path=lidar_hag_path,
            landfire_path=landfire_multiband_path,
            wirc_nc_path=wirc_dfmc_path,
            hrrr_nc_path=hrrr_weather_path,
            grid_pre_ndvi=s2_sar_dem.grid_pre_ndvi,
            grid_pre_vh_db=s2_sar_dem.grid_pre_vh_db,
            grid_transform=grid.transform,
            grid_crs=grid.crs,
            stride_px=6,
            include_event_weather=True,
            seed=seed,
            n_bootstrap=min(500, n_bootstrap),
            use_sklearn=use_sklearn,
        )
    h5_scorecard = {
        "schemaVersion": "honua.czu.h5_prefire_hindcast.v2",
        "protocol": {
            "seed": int(seed),
            "n_bootstrap": int(n_bootstrap),
            "cv_strategy": "1km_and_3km_utm_spatial_block_stratified_kfold",
            "strict_pre_ignition_cutoff_utc": "2020-08-16T00:00:00Z",
            "wirc_dfmc_available": bool(wirc_dfmc_path is not None and wirc_dfmc_path.is_file()),
            "hrrr_event_weather_separated": True,
            "dofa_prefire_available": bool(naip_feats.dofa_emb_roof_pre is not None),
        },
        "h5a_all_structures_pre_ignition": h5a_res,
        "h5a_inside_perimeter_only_1km_pre_ignition": h5a_inside_perim_1km,
        "h5a_inside_perimeter_only_3km_pre_ignition": h5a_inside_perim_3km,
        "h5a_inside_perimeter_event_weather_conditioned": h5a_inside_event_weather,
        "h5b_mtbs_high_severity_pre_ignition": h5b_res,
        "h5b_mtbs_high_severity_event_weather_conditioned": h5b_event_res,
    }
    h5_scorecard_path = workdir / "h5_prefire_hindcast_scorecard.json"
    h5_scorecard_path.write_text(json.dumps(h5_scorecard, indent=2), encoding="utf-8")
    prov.record_step(
        step_id="h5_prefire_hindcast",
        name="H5 pure pre-fire predictive hindcast (H5a structures + H5b MTBS high severity)",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "h5a_baseline_roc_auc": h5a_res["arms"]["h5a_baseline_landfire_topo_weather"]["roc_auc"],
            "h5a_clay_lidar_roc_auc": h5a_res["arms"]["h5a_plus_lidar_naip_clay"]["roc_auc"],
            "h5b_available": bool(h5b_res.get("available")),
        },
    )

    # Step 5: Full-footprint 10 m burn severity COG + landscape perimeter IoU/F1
    context.progress.report(85.0, "Building 10 m fused burn severity COG & landscape perimeter validation")
    t0 = prov.start_timer()
    grid_sev = _build_full_grid_fused_severity(
        s2_sar_dem, ft, eval_out.arm_probs_all["arm6_multimodal_fusion"]
    )
    sev_tif_path = workdir / "czu_fused_burn_severity.tif"
    _write_severity_cog(grid_sev, s2_sar_dem.grid_valid_mask, grid, sev_tif_path)

    landscape_metrics: dict[str, Any] = {}
    if perimeter_path is not None and perimeter_path.is_file():
        perim_gdf = gpd.read_parquet(perimeter_path).to_crs(grid.crs)
        perim_mask = ~geometry_mask(
            perim_gdf.geometry,
            out_shape=(grid.height, grid.width),
            transform=grid.transform,
            invert=False,
        )
        mtbs_arr: np.ndarray | None = None
        if mtbs_sev_path is not None and mtbs_sev_path.is_file():
            mtbs_arr = np.zeros((grid.height, grid.width), dtype=np.int32)
            with rasterio.open(mtbs_sev_path) as msrc:
                reproject(
                    source=rasterio.band(msrc, 1),
                    destination=mtbs_arr,
                    src_transform=msrc.transform,
                    src_crs=msrc.crs,
                    dst_transform=grid.transform,
                    dst_crs=grid.crs,
                    resampling=Resampling.nearest,
                )
        landscape_metrics = evaluate_landscape_perimeter(
            grid_sev, s2_sar_dem.grid_dnbr, s2_sar_dem.grid_valid_mask, perim_mask, mtbs_severity=mtbs_arr
        )
    elif overrides.get("perimeter_mask") is not None:
        landscape_metrics = evaluate_landscape_perimeter(
            grid_sev,
            s2_sar_dem.grid_dnbr,
            s2_sar_dem.grid_valid_mask,
            np.asarray(overrides["perimeter_mask"], dtype=bool),
            mtbs_severity=overrides.get("mtbs_severity"),
        )
    eval_out.scorecard["landscape_perimeter"] = landscape_metrics
    prov.record_step(
        step_id="landscape_burn_severity",
        name="Emit 10 m fused burn severity COG & official perimeter IoU/F1",
        duration_ms=prov.elapsed_ms(t0),
        details=landscape_metrics,
    )

    # Step 6: Render 0.6 m NAIP pre/post RGB JPEG orthos over Boulder Creek / Bonny Doon WUI core
    context.progress.report(92.0, "Rendering 0.6 m NAIP pre/post Boulder Creek WUI RGB JPEG mosaics")
    t0 = prov.start_timer()
    ortho_bounds = tuple(
        map(float, params.get("wui_ortho_bounds_wgs84", DEFAULT_BOULDER_CREEK_ORTHO_BOUNDS))
    )
    ortho_size_px = int(params.get("wui_ortho_size_px", 3072))
    pre_jpg_path = workdir / "boulder_creek_naip_pre.jpg"
    post_jpg_path = workdir / "boulder_creek_naip_post.jpg"
    ortho_meta: dict[str, Any] = {}
    if naip_pre_tiles and naip_post_tiles and not overrides:
        ortho_meta["pre"] = render_naip_ortho_jpeg(
            naip_pre_tiles,
            bounds_wgs84=ortho_bounds,  # type: ignore[arg-type]
            out_path=pre_jpg_path,
            size_px=ortho_size_px,
            signer=signer,
        )
        ortho_meta["post"] = render_naip_ortho_jpeg(
            naip_post_tiles,
            bounds_wgs84=ortho_bounds,  # type: ignore[arg-type]
            out_path=post_jpg_path,
            size_px=ortho_size_px,
            signer=signer,
        )
    else:
        # Offline/synthetic run: emit valid lightweight placeholder JPEGs from synthetic chips
        from .features_naip_clay import _write_rgb_jpeg

        demo_pre = np.full((3, 256, 256), 90, dtype=np.uint8)
        demo_pre[1] = 135
        demo_post = np.full((3, 256, 256), 75, dtype=np.uint8)
        demo_post[0] = 110
        _write_rgb_jpeg(demo_pre, pre_jpg_path, quality=85)
        _write_rgb_jpeg(demo_post, post_jpg_path, quality=85)
        ortho_meta = {
            "pre": {"path": str(pre_jpg_path), "width": 256, "height": 256, "synthetic": True},
            "post": {"path": str(post_jpg_path), "width": 256, "height": 256, "synthetic": True},
        }
    prov.record_step(
        step_id="render_naip_orthos",
        name="Render 0.6 m NAIP pre/post RGB JPEG ortho mosaics",
        duration_ms=prov.elapsed_ms(t0),
        details=ortho_meta,
    )

    # Step 7: Write czu_fused_structures.parquet, ablation_scorecard.json, trace.json, provenance.json
    context.progress.report(97.0, "Writing governed GeoParquet, scorecard, and 3-layer provenance")
    out_gdf = gdf.copy()
    out_gdf["structure_id"] = struct_ids
    out_gdf["lon"] = lons.astype(np.float64)
    out_gdf["lat"] = lats.astype(np.float64)
    out_gdf["canopy_stratum"] = eval_out.canopy_stratum_all
    out_gdf["clay_naip_cos_dist"] = ft.clay_naip_cos_dist
    out_gdf["clay_naip_roof_cos_dist"] = naip_feats.clay_naip_roof_cos_dist
    out_gdf["clay_naip_ring_cos_dist"] = naip_feats.clay_naip_ring_cos_dist
    out_gdf["clay_naip_nbhd_cos_dist"] = naip_feats.clay_naip_nbhd_cos_dist
    out_gdf["clay_naip_l2_diff"] = ft.clay_naip_l2_diff
    out_gdf["clay_s1_cos_dist"] = s2_sar_dem.clay_s1_cos_dist
    out_gdf["lidar_hag_m"] = s2_sar_dem.lidar_hag_m
    out_gdf["lidar_hag_ring_m"] = s2_sar_dem.lidar_hag_ring_m
    out_gdf["lf_cc"] = s2_sar_dem.lf_cc
    out_gdf["lf_cbd"] = s2_sar_dem.lf_cbd
    out_gdf["lf_ch"] = s2_sar_dem.lf_ch
    out_gdf["lf_fbfm40"] = s2_sar_dem.lf_fbfm40
    if naip_feats.dofa_naip_roof_cos_dist is not None:
        out_gdf["dofa_naip_cos_dist"] = naip_feats.dofa_naip_cos_dist
        out_gdf["dofa_naip_roof_cos_dist"] = naip_feats.dofa_naip_roof_cos_dist
    out_gdf["naip_dnir"] = ft.naip_dnir
    out_gdf["naip_dndvi"] = ft.naip_dndvi
    out_gdf["naip_rgb_l1"] = ft.naip_rgb_l1
    out_gdf["naip_texture_shift"] = ft.naip_texture_shift
    out_gdf["naip_ring_dndvi"] = ft.naip_ring_dndvi
    out_gdf["naip_valid"] = ft.naip_valid
    out_gdf["dnbr"] = ft.dnbr
    out_gdf["rdnbr"] = ft.rdnbr
    out_gdf["rbr"] = ft.rbr
    out_gdf["dndvi"] = ft.dndvi
    out_gdf["dndmi"] = ft.dndmi
    out_gdf["dswir2"] = ft.dswir2
    out_gdf["pre_ndvi"] = ft.pre_ndvi
    out_gdf["post_ndvi"] = ft.post_ndvi
    out_gdf["scl_cloud_frac"] = ft.scl_cloud_frac
    out_gdf["clay_s2_cos_dist"] = ft.clay_s2_cos_dist
    out_gdf["dvh_db"] = ft.dvh_db
    out_gdf["dvv_db"] = ft.dvv_db
    out_gdf["dvh_vv_ratio"] = ft.dvh_vv_ratio
    out_gdf["drvi"] = ft.drvi
    out_gdf["pre_vh_db"] = ft.pre_vh_db
    out_gdf["elevation_m"] = ft.elevation_m
    out_gdf["slope_deg"] = ft.slope_deg
    out_gdf["aspect_sin"] = ft.aspect_sin
    out_gdf["aspect_cos"] = ft.aspect_cos
    out_gdf["tpi_90m"] = ft.tpi_90m

    for arm_k, probs in eval_out.arm_probs_all.items():
        out_gdf[f"prob_{arm_k}"] = probs
    out_gdf["fused_prob"] = eval_out.arm_probs_all["arm6_multimodal_fusion"]
    out_gdf["fused_pred"] = (out_gdf["fused_prob"] >= eval_out.arm6_threshold).astype(np.int8)
    out_gdf["conformal_set_90pct"] = eval_out.conformal_set_all

    # TP / TN / FP / FN / Unlabeled outcome tag for immediate 3D/2D viewer pin coloring
    y_all = ft.label_destroyed
    pred_all = out_gdf["fused_pred"].to_numpy()
    outcome = np.full(len(out_gdf), "UNLABELED", dtype=object)
    outcome[(y_all == 1) & (pred_all == 1)] = "TP"
    outcome[(y_all == 0) & (pred_all == 0)] = "TN"
    outcome[(y_all == 0) & (pred_all == 1)] = "FP"
    outcome[(y_all == 1) & (pred_all == 0)] = "FN"
    out_gdf["eval_outcome"] = outcome
    out_gdf["lineage_model_sha256"] = rt.weights_sha256[:16]

    structs_out_path = workdir / "czu_fused_structures.parquet"
    out_gdf.to_parquet(structs_out_path, index=False)

    # Attach runtime & ortho metadata into ablation_scorecard.json
    eval_out.scorecard["runtime"] = {
        "backend": rt.backend,
        "device": rt.device,
        "model_id": rt.model_id,
        "weights_sha256": rt.weights_sha256,
        "geonemo_space_id": rt.geonemo_space_id,
        "peak_vram_mb": encoder.peak_vram_mb(),
        "hardware_preference": DEFAULT_GEONEMO_HARDWARE_PREFERENCE.to_dict(),
        "hardware_assessment": hw_info,
        "s2_subpatch_config": s2_sar_dem.s2_subpatch_config,
    }
    eval_out.scorecard["wui_ortho_mosaics"] = ortho_meta

    scorecard_path = workdir / "ablation_scorecard.json"
    scorecard_path.write_text(json.dumps(eval_out.scorecard, indent=2), encoding="utf-8")

    trace_path = workdir / "trace.json"
    prov.write_trace(trace_path)

    artifact_paths = {
        "ablation_scorecard.json": scorecard_path,
        "h5_prefire_hindcast_scorecard.json": h5_scorecard_path,
        "czu_fused_structures.parquet": structs_out_path,
        "czu_fused_burn_severity.tif": sev_tif_path,
        "boulder_creek_naip_pre.jpg": pre_jpg_path,
        "boulder_creek_naip_post.jpg": post_jpg_path,
        "trace.json": trace_path,
    }
    prov_path = workdir / "provenance.json"
    prov.write_provenance(
        prov_path,
        inputs={
            "structures_path": str(structures_path.name),
            "stac_manifest_path": str(manifest_path.name) if manifest_path else None,
            "aoi_bounds_wgs84": list(aoi_bounds),
            "wui_ortho_bounds_wgs84": list(ortho_bounds),
            "seed": seed,
            "n_bootstrap": n_bootstrap,
            "subpatch_upsample_factor": subpatch_upsample_factor,
            "token_pooling": token_pooling.value,
            "placebo_shift_m": placebo_shift_m,
            "s2_physical_gsd_m": S2_PHYSICAL_GSD_M,
            "require_native_bf16": require_native_bf16,
        },
        summary={
            "n_structures": int(len(out_gdf)),
            "n_labeled_binary": eval_out.scorecard["protocol"]["n_labeled_binary"],
            "arm1_dnbr_roc_auc": eval_out.scorecard["arms"]["arm1_s2_dnbr"]["roc_auc"],
            "arm6_fused_roc_auc": eval_out.scorecard["arms"]["arm6_multimodal_fusion"]["roc_auc"],
            "arm6_fused_pr_auc": eval_out.scorecard["arms"]["arm6_multimodal_fusion"]["pr_auc"],
            "arm6_fused_f1": eval_out.scorecard["arms"]["arm6_multimodal_fusion"]["f1"],
            "arm6_brier_score": eval_out.scorecard["arms"]["arm6_multimodal_fusion"]["brier_score"],
            "p_value_roc_auc_vs_dnbr": eval_out.scorecard["arms"]["arm6_multimodal_fusion"][
                "bootstrap"
            ]["p_value_roc_auc_vs_dnbr"],
            "landscape_perimeter": landscape_metrics,
        },
        artifact_paths=artifact_paths,
    )
    artifact_paths["provenance.json"] = prov_path

    for name, path in artifact_paths.items():
        if path.is_file():
            context.output.add_artifact(name, path)

    context.progress.report(100.0, "Completed CZU multi-modal wildfire fusion evaluation")
    return GpResult.succeeded(
        f"Evaluated {eval_out.scorecard['protocol']['n_labeled_binary']} labeled structures across "
        f"6 arms (Arm 6 ROC-AUC={eval_out.scorecard['arms']['arm6_multimodal_fusion']['roc_auc']:.4f} "
        f"vs Arm 1 dNBR={eval_out.scorecard['arms']['arm1_s2_dnbr']['roc_auc']:.4f})."
    )
