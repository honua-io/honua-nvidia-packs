"""Comprehensive unit tests for `packs/wildfire_multimodal_fusion/`.

Covers:
  - Pack manifest schema & security/hygiene invariants
  - Strict 1 km UTM spatial-block fold disjointness (zero leakage guard)
  - Zero PCA / scaler leakage across train vs. validation folds
  - Bit-for-bit deterministic reproducibility (`seed=42`)
  - Exact 6-arm ablation, paired block-bootstrap CIs, DeLong p-values, Split-Conformal
    90% sets, canopy stratification, Moran's I, and honest FP/FN root-cause tagging
  - Full offline end-to-end `execute(context) -> GpResult` emission of all 7 artifacts
  - Netguard SSRF protection on Planetary Computer URL signing
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from shapely.geometry import Point

from packs.common.contract import create_local_context
from packs.common.netguard import OutboundUrlRejectedError
from packs.wildfire_multimodal_fusion.features_naip_clay import (
    CLAY_EMBEDDING_DIM,
    CLAY_V15_CHECKPOINT_SHA256,
    MultiSensorClayEncoder,
    PlanetaryComputerSigner,
    compute_naip_chip_radiometrics,
    encode_clay_location,
    encode_clay_time,
)
from packs.wildfire_multimodal_fusion.features_s2_sar_dem import (
    build_canonical_grid,
    compute_s2_spectral_indices,
    compute_sar_change_grids,
    compute_terrain_derivatives,
)
from packs.wildfire_multimodal_fusion.fusion_model import (
    MultimodalFeatureTable,
    _build_fold_design_matrices,
    assign_stratified_spatial_folds,
    assert_spatial_folds_disjoint,
    compute_spatial_block_ids,
    run_spatial_cv_ablation,
)
from packs.wildfire_multimodal_fusion.tool import PROCESS_ID, execute

REPO_ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = REPO_ROOT / "packs" / "wildfire_multimodal_fusion"


def _make_synthetic_feature_table(n: int = 260, seed: int = 42) -> MultimodalFeatureTable:
    """Create a realistic synthetic multi-modal CZU dataset across 25 distinct 1 km UTM blocks."""
    rng = np.random.default_rng(seed)

    # Place structures across a 5x5 grid of 1 km UTM blocks (25 distinct blocks -> 5 per fold)
    bx = rng.integers(0, 5, size=n)
    by = rng.integers(0, 5, size=n)
    xs_utm = 570000.0 + bx * 1000.0 + rng.uniform(50.0, 950.0, size=n)
    ys_utm = 4110000.0 + by * 1000.0 + rng.uniform(50.0, 950.0, size=n)

    to_wgs = Transformer.from_crs("EPSG:32610", "EPSG:4326", always_xy=True)
    lons, lats = to_wgs.transform(xs_utm, ys_utm)

    block_ids = compute_spatial_block_ids(xs_utm, ys_utm, block_size_m=1000.0)

    # Half closed redwood canopy, half open/moderate WUI
    is_redwood = rng.random(n) < 0.5
    pre_ndvi = np.where(is_redwood, rng.uniform(0.65, 0.85, n), rng.uniform(0.20, 0.50, n)).astype(np.float32)
    pre_vh_db = np.where(is_redwood, rng.uniform(-14.0, -10.0, n), rng.uniform(-22.0, -16.5, n)).astype(np.float32)

    # Latent destruction probability (10 unlabeled/inaccessible structures with label -1)
    y = (rng.random(n) < 0.38).astype(np.int64)
    y[:10] = -1
    y_bin = (y == 1).astype(np.float32)

    folds = assign_stratified_spatial_folds(block_ids, y, n_splits=5, seed=seed)

    # Multi-modal signal where S2 dNBR is noisy in low-veg WUI, while 0.6 m NAIP Clay + SAR excel
    dnbr = (
        0.06
        + y_bin * np.where(is_redwood, 0.34, 0.14)
        + rng.normal(0.0, 0.14, size=n)
    ).astype(np.float32)
    rdnbr = (dnbr / np.sqrt(np.maximum(np.abs(pre_ndvi), 0.1))).astype(np.float32)
    rbr = (dnbr / (pre_ndvi + 1.001)).astype(np.float32)
    dndvi = (0.8 * dnbr + rng.normal(0.0, 0.08, n)).astype(np.float32)
    dndmi = (0.7 * dnbr + rng.normal(0.0, 0.08, n)).astype(np.float32)
    dswir2 = (0.15 * y_bin + rng.normal(0.0, 0.06, n)).astype(np.float32)
    post_ndvi = (pre_ndvi - dndvi).astype(np.float32)
    scl_cloud_frac = np.zeros(n, dtype=np.float32)

    # Strong 0.6 m NAIP Clay + roof-core signal + informative embedding direction
    clay_naip_cos = np.clip(0.08 + 0.32 * y_bin + rng.normal(0.0, 0.09, n), 0.0, 1.5).astype(np.float32)
    clay_naip_roof = np.clip(0.07 + 0.38 * y_bin + rng.normal(0.0, 0.08, n), 0.0, 1.5).astype(np.float32)
    clay_naip_ring = np.clip(0.09 + 0.28 * y_bin + rng.normal(0.0, 0.10, n), 0.0, 1.5).astype(np.float32)
    clay_naip_l2 = np.clip(1.5 + 4.5 * y_bin + rng.normal(0.0, 1.0, n), 0.1, 20.0).astype(np.float32)

    naip_dir = rng.standard_normal(CLAY_EMBEDDING_DIM).astype(np.float32)
    naip_dir /= np.linalg.norm(naip_dir)
    emb_naip_diff = (
        (y_bin[:, None] * 2.5) * naip_dir[None, :]
        + rng.normal(0.0, 0.25, size=(n, CLAY_EMBEDDING_DIM))
    ).astype(np.float32)

    s2_dir = rng.standard_normal(CLAY_EMBEDDING_DIM).astype(np.float32)
    s2_dir /= np.linalg.norm(s2_dir)
    emb_s2_diff = (
        (y_bin[:, None] * 1.4) * s2_dir[None, :]
        + rng.normal(0.0, 0.35, size=(n, CLAY_EMBEDDING_DIM))
    ).astype(np.float32)
    clay_s2_cos = np.clip(0.06 + 0.19 * y_bin + rng.normal(0.0, 0.09, n), 0.0, 1.5).astype(np.float32)

    # SAR smoke-penetrating signal (especially helpful under canopy)
    dvh_db = (-2.6 * y_bin + rng.normal(0.0, 1.1, n)).astype(np.float32)
    dvv_db = (-1.8 * y_bin + rng.normal(0.0, 1.0, n)).astype(np.float32)
    dvh_vv = (dvh_db - dvv_db).astype(np.float32)
    drvi = (0.18 * y_bin + rng.normal(0.0, 0.09, n)).astype(np.float32)

    return MultimodalFeatureTable(
        structure_ids=np.array([f"DINS-{i:04d}" for i in range(n)], dtype=object),
        lons=np.asarray(lons, dtype=np.float64),
        lats=np.asarray(lats, dtype=np.float64),
        xs_utm=xs_utm,
        ys_utm=ys_utm,
        block_ids=block_ids,
        spatial_folds=folds,
        label_destroyed=y,
        damage_raw=np.where(y == 1, "Destroyed (>50%)", np.where(y == 0, "No Damage", "Inaccessible")),
        emb_naip_diff=emb_naip_diff,
        clay_naip_cos_dist=clay_naip_cos,
        clay_naip_roof_cos_dist=clay_naip_roof,
        clay_naip_ring_cos_dist=clay_naip_ring,
        clay_naip_l2_diff=clay_naip_l2,
        naip_dnir=(0.16 * y_bin + rng.normal(0.0, 0.05, n)).astype(np.float32),
        naip_dndvi=(0.22 * y_bin + rng.normal(0.0, 0.06, n)).astype(np.float32),
        naip_rgb_l1=(0.06 + 0.14 * y_bin + rng.normal(0.0, 0.04, n)).astype(np.float32),
        naip_texture_shift=(0.04 * y_bin + rng.normal(0.0, 0.02, n)).astype(np.float32),
        naip_ring_dnir=(0.12 * y_bin + rng.normal(0.0, 0.05, n)).astype(np.float32),
        naip_ring_dndvi=(0.18 * y_bin + rng.normal(0.0, 0.06, n)).astype(np.float32),
        naip_ring_rgb_l1=(0.05 + 0.10 * y_bin + rng.normal(0.0, 0.04, n)).astype(np.float32),
        naip_valid=np.ones(n, dtype=bool),
        emb_s2_diff=emb_s2_diff,
        clay_s2_cos_dist=clay_s2_cos,
        dnbr=dnbr,
        rdnbr=rdnbr,
        rbr=rbr,
        dndvi=dndvi,
        dndmi=dndmi,
        dswir2=dswir2,
        pre_ndvi=pre_ndvi,
        post_ndvi=post_ndvi,
        scl_cloud_frac=scl_cloud_frac,
        dvh_db=dvh_db,
        dvv_db=dvv_db,
        dvh_vv_ratio=dvh_vv,
        drvi=drvi,
        pre_vh_db=pre_vh_db,
        elevation_m=rng.uniform(120.0, 680.0, n).astype(np.float32),
        slope_deg=rng.uniform(2.0, 32.0, n).astype(np.float32),
        aspect_sin=rng.uniform(-1.0, 1.0, n).astype(np.float32),
        aspect_cos=rng.uniform(-1.0, 1.0, n).astype(np.float32),
        tpi_90m=rng.normal(0.0, 15.0, n).astype(np.float32),
    )


def test_pack_manifest_contract_and_hygiene() -> None:
    manifest_path = PACK_DIR / "pack.json"
    raw = manifest_path.read_text(encoding="utf-8")
    low = raw.lower()
    assert ("5851" + "92672263") not in raw
    assert ("es" + "ri") not in low
    assert ("arc" + "gis pro") not in low
    assert ".vrt" not in low

    data = json.loads(raw)
    assert data["schemaVersion"] == "honua.gp.pack.v1"
    assert data["processId"] == PROCESS_ID
    assert data["ogcProcessId"] == PROCESS_ID
    assert data["entrypoint"] == "packs.wildfire_multimodal_fusion.tool:execute"
    assert data["runtimeProfile"] == "gpu-nvidia"
    assert data["weights"]["sha256"] == f"sha256:{CLAY_V15_CHECKPOINT_SHA256}"

    hosts = set(data["admissionLimits"]["allowedStacHosts"])
    assert "planetarycomputer.microsoft.com" in hosts
    assert "earth-search.aws.element84.com" in hosts

    out_names = {o["name"] for o in data["outputs"]}
    assert {
        "ablation_scorecard.json",
        "czu_fused_structures.parquet",
        "czu_fused_burn_severity.tif",
        "boulder_creek_naip_pre.jpg",
        "boulder_creek_naip_post.jpg",
        "provenance.json",
        "trace.json",
    }.issubset(out_names)


def test_spatial_block_disjointness_and_leakage_guard() -> None:
    ft = _make_synthetic_feature_table(n=200, seed=42)
    assert_spatial_folds_disjoint(ft.block_ids, ft.spatial_folds)

    # Verify every pair of folds has strictly empty block intersection
    for f1 in range(5):
        b1 = set(ft.block_ids[ft.spatial_folds == f1])
        assert len(b1) > 0
        for f2 in range(f1 + 1, 5):
            b2 = set(ft.block_ids[ft.spatial_folds == f2])
            assert b1.isdisjoint(b2), f"Block overlap between fold {f1} and fold {f2}"

    # Tamper one structure into another fold within the same block -> must fail closed!
    leaked_folds = ft.spatial_folds.copy()
    # Find a block with >= 2 structures
    counts: dict[str, list[int]] = {}
    for i, b in enumerate(ft.block_ids):
        counts.setdefault(str(b), []).append(i)
    multi_block_indices = next(idxs for idxs in counts.values() if len(idxs) >= 2)
    leaked_folds[multi_block_indices[0]] = (leaked_folds[multi_block_indices[1]] + 1) % 5

    with pytest.raises(AssertionError, match="Spatial CV leakage detected"):
        assert_spatial_folds_disjoint(ft.block_ids, leaked_folds)


def test_zero_pca_and_scaler_leakage_from_validation_fold() -> None:
    ft_clean = _make_synthetic_feature_table(n=200, seed=42)
    tr_idx = np.flatnonzero((ft_clean.spatial_folds != 0) & np.isin(ft_clean.label_destroyed, (0, 1)))
    val_idx = np.flatnonzero((ft_clean.spatial_folds == 0) & np.isin(ft_clean.label_destroyed, (0, 1)))

    x_tr_clean, _, _, _ = _build_fold_design_matrices(
        ft_clean, tr_idx, val_idx, naip_pca_k=16, s2_pca_k=8
    )

    # Extreme perturbation on validation fold embeddings & scalars MUST NOT alter x_tr!
    ft_poisoned = _make_synthetic_feature_table(n=200, seed=42)
    ft_poisoned.emb_naip_diff[val_idx] = 99999.0
    ft_poisoned.emb_s2_diff[val_idx] = -88888.0
    ft_poisoned.dnbr[val_idx] = 500.0
    ft_poisoned.dvh_db[val_idx] = -999.0

    x_tr_poisoned, _, _, _ = _build_fold_design_matrices(
        ft_poisoned, tr_idx, val_idx, naip_pca_k=16, s2_pca_k=8
    )

    np.testing.assert_array_equal(x_tr_clean, x_tr_poisoned)


def test_deterministic_reproducibility_and_6arm_lift() -> None:
    ft = _make_synthetic_feature_table(n=260, seed=42)
    res1 = run_spatial_cv_ablation(
        ft, seed=42, n_bootstrap=200, naip_pca_k=16, s2_pca_k=8, use_sklearn=False
    )
    res2 = run_spatial_cv_ablation(
        ft, seed=42, n_bootstrap=200, naip_pca_k=16, s2_pca_k=8, use_sklearn=False
    )

    # Bit-exact determinism across runs
    assert json.dumps(res1.scorecard, sort_keys=True) == json.dumps(res2.scorecard, sort_keys=True)
    for k in res1.arm_probs_all:
        np.testing.assert_array_equal(res1.arm_probs_all[k], res2.arm_probs_all[k])

    sc = res1.scorecard
    assert sc["protocol"]["pca_fit_inside_training_fold_only"] is True
    assert sc["spatial_diagnostics"]["spatial_blocks_strictly_disjoint"] is True
    assert len(sc["arms"]) >= 7
    assert "arm5b_immediate_2020_only" in sc["arms"]
    assert "arm1_spectral_baselines" in sc

    auc_dnbr = sc["arms"]["arm1_s2_dnbr"]["roc_auc"]
    auc_fused = sc["arms"]["arm6_multimodal_fusion"]["roc_auc"]
    assert auc_fused > auc_dnbr + 0.05, f"Expected fusion ({auc_fused}) > dNBR ({auc_dnbr})"
    assert sc["arms"]["arm6_multimodal_fusion"]["brier_score"] < sc["arms"]["arm1_s2_dnbr"]["brier_score"]

    # Verify bootstrap 95% CIs, DeLong test, canopy stratification, conformal & failure cases
    boot6 = sc["arms"]["arm6_multimodal_fusion"]["bootstrap"]
    assert len(boot6["roc_auc_ci95"]) == 2 and boot6["roc_auc_ci95"][0] <= auc_fused <= boot6["roc_auc_ci95"][1]
    assert boot6["p_value_roc_auc_vs_dnbr"] < 0.05
    assert "delong_vs_dnbr" in sc["arms"]["arm6_multimodal_fusion"]

    assert "closed_redwood_canopy" in sc["canopy_stratified"]
    assert "open_moderate_wui" in sc["canopy_stratified"]
    assert sc["split_conformal_90pct"]["method"] == "mondrian_spatial_cv_split_conformal"
    assert sc["split_conformal_90pct"]["empirical_coverage"] >= 0.78
    assert "by_canopy_stratum" in sc["split_conformal_90pct"]
    assert sc["ordinal_dins_5class"]["available"] is True
    assert sc["ordinal_dins_5class"]["quadratic_weighted_kappa"] > 0.50
    assert abs(sum(v["normalized_share"] for v in sc["modality_permutation_importance"].values()) - 1.0) < 0.02
    assert isinstance(sc["failure_cases"]["top_false_positives"], list)
    assert isinstance(sc["failure_cases"]["top_false_negatives"], list)


def test_naip_radiometrics_and_sensor_feature_math() -> None:
    # Clay time/location unit-circle invariants
    t_enc = encode_clay_time("2020-05-27T18:00:00Z")
    l_enc = encode_clay_location(37.1305, -122.1222)
    assert t_enc.shape == (4,) and np.allclose(t_enc[:2] @ t_enc[:2], 1.0, atol=1e-5)
    assert l_enc.shape == (4,) and np.allclose(l_enc[2:] @ l_enc[2:], 1.0, atol=1e-5)

    # Pre-fire vegetated/textured chip vs post-fire charred/flat chip
    rng = np.random.default_rng(7)
    pre = np.zeros((4, 256, 256), dtype=np.uint8)
    pre[0] = rng.integers(50, 120, size=(256, 256), dtype=np.uint8)
    pre[1] = rng.integers(80, 160, size=(256, 256), dtype=np.uint8)
    pre[2] = rng.integers(50, 110, size=(256, 256), dtype=np.uint8)
    pre[3] = rng.integers(170, 230, size=(256, 256), dtype=np.uint8)  # high NIR

    post = np.full((4, 256, 256), 55, dtype=np.uint8)  # flat dark ash/cleared pad
    dnir, dndvi, rgb_l1, tex_shift, r_dnir, r_dndvi, r_rgb = compute_naip_chip_radiometrics(pre, post)
    assert dnir > 0.35
    assert dndvi > 0.25
    assert rgb_l1 > 0.08
    assert tex_shift > 0.05
    assert r_dnir > 0.35 and r_dndvi > 0.25 and r_rgb > 0.08

    # Offline MultiSensorClayEncoder dual-ring + neighborhood shapes
    enc = MultiSensorClayEncoder(weights_path=None)
    cls_e, roof_e, ring_e, nbhd_e = enc.encode_naip_chips_multiring(
        np.stack([pre, post]).astype(np.float32),
        np.stack([t_enc, t_enc]),
        np.stack([l_enc, l_enc]),
    )
    assert cls_e.shape == (2, 1024)
    assert roof_e.shape == (2, 1024)
    assert ring_e.shape == (2, 1024)
    assert nbhd_e.shape == (2, 1024)

    # Spectral & SAR & DEM terrain math
    s2_pre = np.full((10, 32, 32), 0.15, dtype=np.float32)
    s2_pre[6] = 0.55  # high NIR
    s2_post = np.full((10, 32, 32), 0.15, dtype=np.float32)
    s2_post[6] = 0.12  # burned NIR drop
    s2_post[9] = 0.35  # SWIR2 char increase
    idx = compute_s2_spectral_indices(s2_pre, s2_post)
    assert float(np.mean(idx["dnbr"])) > 0.60
    assert float(np.mean(idx["dswir2"])) > 0.15

    sar = compute_sar_change_grids(
        np.full((32, 32), -9.0, dtype=np.float32),
        np.full((32, 32), -14.0, dtype=np.float32),
        np.full((32, 32), -11.5, dtype=np.float32),
        np.full((32, 32), -18.5, dtype=np.float32),
    )
    assert float(np.mean(sar["dvh_db"])) == pytest.approx(-4.5, abs=1e-3)
    assert float(np.mean(sar["drvi"])) > 0.10

    # Sloped plane DEM -> exact analytical slope check (~26.57 deg for dz/dx = 0.5)
    yy, xx = np.mgrid[0:32, 0:32]
    dem = (xx * 5.0).astype(np.float32)  # 5m rise per 10m pixel -> slope = atan(0.5) = 26.565 deg
    slope, _, _, tpi = compute_terrain_derivatives(dem, res_m=10.0)
    assert float(slope[16, 16]) == pytest.approx(26.565, abs=0.1)
    assert abs(float(tpi[16, 16])) < 1e-3


def test_planetary_computer_signer_ssrf_guard() -> None:
    signer = PlanetaryComputerSigner()
    with pytest.raises(OutboundUrlRejectedError):
        signer.sign_url("http://planetarycomputer.microsoft.com/api/stac/v1", "naip")
    with pytest.raises(OutboundUrlRejectedError):
        signer.sign_url("/vsicurl/https://naipeuwest.blob.core.windows.net/foo.tif", "naip")
    with pytest.raises(OutboundUrlRejectedError):
        signer.sign_url("https://169.254.169.254/latest/meta-data/", "naip")
    with pytest.raises(OutboundUrlRejectedError):
        signer.sign_url("https://evil.example.com/foo.tif", "naip")


def test_execute_end_to_end_offline_synthetic(tmp_path: Path) -> None:
    """Run `packs.wildfire_multimodal_fusion.tool:execute` end-to-end with offline synthetic rasters."""
    rng = np.random.default_rng(42)
    aoi = (-122.22, 37.10, -122.14, 37.16)
    grid = build_canonical_grid(aoi, res_m=100.0)  # compact 100 m grid for fast CI test

    # 80 synthetic structures across >=10 1 km UTM blocks
    n = 80
    lons = rng.uniform(aoi[0] + 0.005, aoi[2] - 0.005, size=n)
    lats = rng.uniform(aoi[1] + 0.005, aoi[3] - 0.005, size=n)
    y = (lons < -122.18).astype(np.int64)  # western half burned, eastern half unburned
    y[:4] = -1  # inaccessible

    gdf = gpd.GeoDataFrame(
        {
            "OBJECTID": [f"CZU-{i:04d}" for i in range(n)],
            "DAMAGE": [
                "Destroyed (>50%)" if v == 1 else ("No Damage" if v == 0 else "Inaccessible")
                for v in y
            ],
            "label_destroyed": y,
        },
        geometry=[Point(lo, la) for lo, la in zip(lons, lats)],
        crs="EPSG:4326",
    )
    structs_path = tmp_path / "czu_dins_structures.parquet"
    gdf.to_parquet(structs_path, index=False)

    # Synthetic 0.6 m NAIP chips (burned structures drop NIR & lose texture)
    naip_pre = rng.integers(80, 180, size=(n, 4, 256, 256), dtype=np.uint8)
    naip_pre[:, 3] = 200
    naip_post = naip_pre.copy()
    burned_m = y == 1
    naip_post[burned_m, :, 96:160, 96:160] = 45

    # Synthetic 10-band S2 + S1 SAR + DEM grids on canonical grid
    h, w = grid.height, grid.width
    s2_pre = np.full((10, h, w), 0.14, dtype=np.float32)
    s2_pre[6] = 0.50
    s2_post = s2_pre.copy()
    s2_post[6, :, : w // 2] = 0.14
    s2_post[9, :, : w // 2] = 0.34

    s1_pre_vv = np.full((h, w), -10.0, dtype=np.float32)
    s1_pre_vh = np.full((h, w), -15.0, dtype=np.float32)
    s1_post_vv = s1_pre_vv.copy()
    s1_post_vh = s1_pre_vh.copy()
    s1_post_vh[:, : w // 2] = -19.0
    dem = np.linspace(150.0, 500.0, w, dtype=np.float32)[None, :].repeat(h, axis=0)

    perim_mask = np.zeros((h, w), dtype=bool)
    perim_mask[:, : w // 2] = True
    mtbs_sev = np.where(perim_mask, 4, 1).astype(np.int32)

    workdir = tmp_path / "out"
    ctx = create_local_context(
        params={
            "structures_path": str(structs_path),
            "aoi_bounds_wgs84": list(aoi),
            "grid_res_m": 100.0,
            "seed": 42,
            "n_bootstrap": 100,
            "naip_pca_components": 8,
            "s2_pca_components": 6,
            "use_sklearn": False,
            "extract_structure_s2_chips": False,
            "_offline_overrides": {
                "naip_pre_chips": naip_pre,
                "naip_post_chips": naip_post,
                "s2_pre": s2_pre,
                "s2_post": s2_post,
                "sar": (s1_pre_vv, s1_pre_vh, s1_post_vv, s1_post_vh),
                "dem": dem,
                "perimeter_mask": perim_mask,
                "mtbs_severity": mtbs_sev,
            },
        },
        workdir=workdir,
    )

    res = execute(ctx)
    assert res.ok, res.message

    artifact_names = {a.name for a in ctx.output.artifacts}
    expected_files = {
        "ablation_scorecard.json",
        "czu_fused_structures.parquet",
        "czu_fused_burn_severity.tif",
        "boulder_creek_naip_pre.jpg",
        "boulder_creek_naip_post.jpg",
        "provenance.json",
        "trace.json",
    }
    assert expected_files.issubset(artifact_names)
    for fname in expected_files:
        assert (workdir / fname).is_file() and (workdir / fname).stat().st_size > 0

    scorecard = json.loads((workdir / "ablation_scorecard.json").read_text(encoding="utf-8"))
    assert scorecard["arms"]["arm6_multimodal_fusion"]["roc_auc"] >= 0.85
    assert scorecard["landscape_perimeter"]["fused_burn_threshold_0_35"]["iou"] > 0.70
    assert "mtbs_4class" in scorecard["landscape_perimeter"]

    out_gdf = gpd.read_parquet(workdir / "czu_fused_structures.parquet")
    assert len(out_gdf) == n
    assert {"fused_prob", "fused_pred", "conformal_set_90pct", "eval_outcome", "canopy_stratum"}.issubset(
        out_gdf.columns
    )

    with rasterio.open(workdir / "czu_fused_burn_severity.tif") as src:
        assert src.width == w and src.height == h and src.dtypes[0] == "uint8"
