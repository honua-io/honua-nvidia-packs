"""Comprehensive unit tests for 4x sub-patch GeoNeMo Clay v1.5 unlock & ESA PB04+ BOA harmonization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from shapely.geometry import Point

from packs.common.clay_multisensor import (
    DEFAULT_GEONEMO_HARDWARE_PREFERENCE,
    S2_PHYSICAL_GSD_M,
    VIT_CENTER_PATCH_GEOMETRIC_PX,
    VIT_CENTER_PATCH_RC,
    ClayMultiSensorEncoder,
    TokenPoolingMode,
    UnsupportedGpuPrecisionError,
    apply_spatial_shift_placebo,
    assess_bf16_hardware,
    build_subpatch_token_masks,
    compute_subpixel_grid_coords,
    detect_s2_processing_baseline,
    extract_subpatch_crops,
    harmonize_s2_boa_reflectance,
    needs_s2_boa_offset_subtraction,
    pool_subpatch_tokens,
    upsample_subpatch_chips,
)
from packs.common.contract import create_local_context
from packs.wildfire_multimodal_fusion.features_naip_clay import MultiSensorClayEncoder
from packs.wildfire_multimodal_fusion.features_s2_sar_dem import (
    _read_s2_stack_to_grid,
    build_canonical_grid,
    extract_s2_sar_dem_features,
)
from packs.wildfire_multimodal_fusion.tool import execute

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Exact sub-pixel centering math (<= 0.5 output px of ViT patch (15, 15) center)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dr,dc",
    [
        (0.0, 0.0),
        (0.25, -0.35),
        (-0.50, 0.50),
        (0.49, 0.49),
        (-0.125, 0.375),
    ],
)
def test_4x_subpatch_upsample_exact_centering_and_torch_numpy_parity(dr: float, dc: float) -> None:
    """Building centroid (36 + dr, 36 + dc) in 72x72 must map within <= 0.5 px of (123.5, 123.5)."""
    yy, xx = np.meshgrid(np.arange(72, dtype=np.float32), np.arange(72, dtype=np.float32), indexing="ij")
    ramp = np.stack([yy, xx], axis=0)[None, ...]  # (1, 2, 72, 72)
    offsets = np.array([[dr, dc]], dtype=np.float32)

    up_torch = upsample_subpatch_chips(
        ramp, subpx_offsets=offsets, upsample_factor=4, out_size=256, device="cpu", use_torch=True
    )
    up_numpy = upsample_subpatch_chips(
        ramp, subpx_offsets=offsets, upsample_factor=4, out_size=256, use_torch=False
    )

    assert up_torch.shape == (1, 2, 256, 256)
    assert up_numpy.shape == (1, 2, 256, 256)
    np.testing.assert_allclose(up_torch, up_numpy, atol=1e-4, rtol=0.0)

    # Geometric center (123.5, 123.5) of ViT patch (15, 15) = [120:128, 120:128] is the exact
    # midpoint of the 4 pixels (123, 123), (123, 124), (124, 123), (124, 124).
    sampled_y = float(np.mean(up_torch[0, 0, 123:125, 123:125]))
    sampled_x = float(np.mean(up_torch[0, 1, 123:125, 123:125]))
    # Convert input-pixel error to output pixels (x4): must be << 0.5 output px (exact 0.0!)
    err_out_y = abs(sampled_y - (36.0 + dr)) * 4.0
    err_out_x = abs(sampled_x - (36.0 + dc)) * 4.0
    assert err_out_y <= 1e-3
    assert err_out_x <= 1e-3

    # Verify Gaussian peak placed at (36 + dr, 36 + dc) peaks strictly within <= 0.5 px of (123.5, 123.5)
    sigma = 1.5
    gauss = np.exp(-0.5 * (((yy - (36.0 + dr)) ** 2 + (xx - (36.0 + dc)) ** 2) / (sigma**2)))
    peak_chip = gauss[None, None, :, :].astype(np.float32)
    up_peak = upsample_subpatch_chips(
        peak_chip, subpx_offsets=offsets, upsample_factor=4, out_size=256, device="cpu"
    )[0, 0]

    # Sub-pixel intensity centroid around peak window [116:132, 116:132]
    win = up_peak[116:132, 116:132]
    wy, wx = np.meshgrid(np.arange(116, 132, dtype=np.float64), np.arange(116, 132, dtype=np.float64), indexing="ij")
    cy = float(np.sum(wy * win) / np.sum(win))
    cx = float(np.sum(wx * win) / np.sum(win))
    dist_px = float(np.hypot(cy - VIT_CENTER_PATCH_GEOMETRIC_PX, cx - VIT_CENTER_PATCH_GEOMETRIC_PX))
    assert dist_px <= 0.5, f"Centroid ({cy:.3f}, {cx:.3f}) exceeded 0.5 px from (123.5, 123.5): {dist_px:.3f}"
    # Peak pixel must land strictly inside ViT patch (15, 15) = [120..127, 120..127]
    py_max, px_max = np.unravel_index(int(np.argmax(up_peak)), up_peak.shape)
    assert 120 <= py_max <= 127 and 120 <= px_max <= 127


def test_compute_subpixel_grid_coords_roundtrip() -> None:
    transform = Affine(10.0, 0.0, 500000.0, 0.0, -10.0, 4200000.0)
    # Pixel (20, 35) has center at (500000 + 35.5*10, 4200000 - 20.5*10) = (500355, 4199795)
    # Add sub-pixel offset dr=+0.3 (-3 m in y), dc=-0.4 (-4 m in x)
    xs = np.array([500355.0 - 4.0, 500005.0 + 2.5])
    ys = np.array([4199795.0 - 3.0, 4199995.0 - 4.5])
    rr, cc, subpx, row_f, col_f = compute_subpixel_grid_coords(xs, ys, transform, height=100, width=100)
    assert rr.tolist() == [20, 0]
    assert cc.tolist() == [35, 0]
    np.testing.assert_allclose(subpx[0], [0.3, -0.4], atol=1e-5)
    np.testing.assert_allclose(subpx[1], [0.45, 0.25], atol=1e-5)
    np.testing.assert_allclose(row_f, rr + subpx[:, 0], atol=1e-5)
    np.testing.assert_allclose(col_f, cc + subpx[:, 1], atol=1e-5)


# ---------------------------------------------------------------------------
# 2. ESA Sentinel-2 PB >= 04.00 -1000 BOA harmonization & no-double-subtract guard
# ---------------------------------------------------------------------------


def test_s2_boa_harmonization_pb04_vs_pre_pb04_and_no_double_subtract() -> None:
    raw_dn = np.array(
        [[[0.0, 1000.0, 1250.0, 3500.0], [950.0, 1050.0, 15500.0, np.nan]]],
        dtype=np.float32,
    )

    # 1. Pre-PB04 (PB 02.14 / _N0214_): preserved untouched (except nodata/clip)
    assert detect_s2_processing_baseline(scene_id="S2A_MSIL2A_20200618T185921_N0214_R013_T10SEG") == pytest.approx(2.14)
    assert not needs_s2_boa_offset_subtraction(processing_baseline="02.14")
    out_pre, aud_pre = harmonize_s2_boa_reflectance(
        raw_dn, processing_baseline="02.14", scale="dn_10000", return_audit=True
    )
    assert aud_pre.subtracted_1000 is False
    assert aud_pre.processing_baseline == pytest.approx(2.14)
    np.testing.assert_allclose(
        out_pre,
        np.array([[[0.0, 1000.0, 1250.0, 3500.0], [950.0, 1050.0, 15000.0, 0.0]]], dtype=np.float32),
    )

    # 2. Uncorrected PB >= 04.00 (e.g. Planetary Computer PB 05.11 without boa_offset_applied)
    pc_item = {
        "id": "S2B_MSIL2A_20250112T183719_N0511_R027_T11SLT",
        "properties": {"s2:processing_baseline": "05.11"},
    }
    assert needs_s2_boa_offset_subtraction(stac_item=pc_item) is True
    out_pb04, aud_pb04 = harmonize_s2_boa_reflectance(
        raw_dn, stac_item=pc_item, scale="dn_10000", return_audit=True
    )
    assert aud_pb04.subtracted_1000 is True
    assert aud_pb04.boa_warning_high_blue is False
    # 0 -> 0 (nodata preserved), 1000 -> 1.0 (min positive floor), 950 -> 1.0, 1250 -> 250, 3500 -> 2500
    np.testing.assert_allclose(
        out_pb04,
        np.array([[[0.0, 1.0, 250.0, 2500.0], [1.0, 50.0, 14500.0, 0.0]]], dtype=np.float32),
    )

    # 3. Already-applied PB >= 04.00 (Element84 earthsearch:boa_offset_applied=True) -> NO DOUBLE-SUBTRACT!
    e84_item = {
        "id": "S2B_11SLT_20250112_0_L2A",
        "properties": {
            "s2:processing_baseline": "05.11",
            "earthsearch:boa_offset_applied": True,
        },
    }
    assert needs_s2_boa_offset_subtraction(stac_item=e84_item) is False
    already_harm = np.array([[[0.0, 120.0, 250.0, 2500.0]]], dtype=np.float32)
    out_e84, aud_e84 = harmonize_s2_boa_reflectance(
        already_harm, stac_item=e84_item, scale="dn_10000", return_audit=True
    )
    assert aud_e84.subtracted_1000 is False
    assert aud_e84.boa_offset_applied_flag is True
    assert aud_e84.boa_warning_high_blue is False
    np.testing.assert_array_equal(out_e84, already_harm)

    # 4. Explicit boa_offset_applied=True overrides even when PB >= 4.0 is passed
    out_guard = harmonize_s2_boa_reflectance(
        already_harm, processing_baseline=5.11, boa_offset_applied=True, scale="dn_10000"
    )
    np.testing.assert_array_equal(out_guard, already_harm)

    # 5. Reflectance [0, 1] auto-scale (-0.1 offset) + dark-pixel blue warning when uncorrected
    refl_pb04 = np.array([[[0.0, 0.125, 0.350]]], dtype=np.float32)
    out_refl, aud_refl = harmonize_s2_boa_reflectance(
        refl_pb04, processing_baseline="04.00", scale="auto", return_audit=True
    )
    assert aud_refl.detected_scale == "reflectance_0_1"
    assert aud_refl.subtracted_1000 is True
    np.testing.assert_allclose(out_refl, np.array([[[0.0, 0.025, 0.250]]], dtype=np.float32), atol=1e-6)

    # Uncorrected PB04+ blue values (> 1000 DN) when treated as pre-PB04 trigger high-blue warning
    _, aud_warn = harmonize_s2_boa_reflectance(
        np.full((1, 8, 8), 1150.0, dtype=np.float32),
        processing_baseline="03.00",
        scale="dn_10000",
        return_audit=True,
    )
    assert aud_warn.boa_warning_high_blue is True


def test_read_s2_stack_to_grid_harmonizes_pb04_without_double_subtract(tmp_path: Path) -> None:
    """Verify production `_read_s2_stack_to_grid` applies PB04+ -1000 cleanly without double-subtracting."""
    aoi = (-122.20, 37.12, -122.18, 37.14)
    grid = build_canonical_grid(aoi, res_m=100.0)
    band_tif = tmp_path / "band.tif"
    scl_tif = tmp_path / "scl.tif"

    with rasterio.open(
        band_tif,
        "w",
        driver="GTiff",
        height=grid.height,
        width=grid.width,
        count=1,
        dtype="uint16",
        crs=grid.crs,
        transform=grid.transform,
        nodata=0,
    ) as dst:
        dst.write(np.full((1, grid.height, grid.width), 2500, dtype=np.uint16))

    with rasterio.open(
        scl_tif,
        "w",
        driver="GTiff",
        height=grid.height,
        width=grid.width,
        count=1,
        dtype="uint8",
        crs=grid.crs,
        transform=grid.transform,
        nodata=0,
    ) as dst:
        dst.write(np.full((1, grid.height, grid.width), 4, dtype=np.uint8))

    assets = {
        k: {"href": str(band_tif), "raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
        for k in ("blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16", "swir22")
    }
    assets["scl"] = {"href": str(scl_tif)}

    # Case A: Uncorrected PB05.11 -> 2500 DN - 1000 DN = 1500 DN -> 0.15 reflectance (NOT 0.05!)
    item_raw_pb04 = {"id": "S2A_T10SEG_N0511", "properties": {"s2:processing_baseline": "05.11"}, "assets": assets}
    stack_a, _ = _read_s2_stack_to_grid([item_raw_pb04], grid, signer=None)
    np.testing.assert_allclose(stack_a, 0.15, atol=1e-4)

    # Case B: Element84 boa_offset_applied=True -> 2500 DN stays 0.25 reflectance (no double subtract!)
    item_e84 = {
        "id": "S2A_T10SEG_N0511",
        "properties": {"s2:processing_baseline": "05.11", "earthsearch:boa_offset_applied": True},
        "assets": assets,
    }
    stack_b, _ = _read_s2_stack_to_grid([item_e84], grid, signer=None)
    np.testing.assert_allclose(stack_b, 0.25, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Spatial-token pooling modes (`ctr1`, `ring3`, `ctr1_minus_ring`, `ctr2x2`, `ctr1_plus_ring`)
# ---------------------------------------------------------------------------


def test_subpatch_token_pooling_shapes_and_exact_identities() -> None:
    masks = build_subpatch_token_masks(32, 32)
    assert int(masks["ctr1"].sum()) == 1
    assert bool(masks["ctr1"][VIT_CENTER_PATCH_RC]) is True
    assert int(masks["ring3"].sum()) == 8
    assert not np.any(masks["ctr1"] & masks["ring3"])
    assert int(masks["ctr2x2"].sum()) == 4
    assert bool(masks["ctr2x2"][15, 15]) and bool(masks["ctr2x2"][16, 16])

    b, d = 3, 16
    rng = np.random.default_rng(123)
    v_cls = rng.standard_normal((b, d)).astype(np.float32)
    v_ctr = rng.standard_normal((b, d)).astype(np.float32)
    v_ring = rng.standard_normal((b, d)).astype(np.float32)

    spatial = np.zeros((b, 32, 32, d), dtype=np.float32)
    spatial[:, masks["ring3"], :] = v_ring[:, None, :]
    spatial[:, 15, 15, :] = v_ctr
    tokens = np.concatenate([v_cls[:, None, :], spatial.reshape(b, 1024, d)], axis=1)

    pooled = pool_subpatch_tokens(tokens, physical_gsd_m=10.0, upsample_factor=4, patch_size=8)
    assert pooled.patch_grid_shape == (32, 32)
    assert pooled.center_patch_rc == (15, 15)
    assert pooled.physical_gsd_m == pytest.approx(10.0)
    assert pooled.upsample_factor == 4
    assert pooled.effective_patch_m == pytest.approx(20.0)

    assert pooled.cls.shape == (b, d)
    assert pooled.ctr1.shape == (b, d)
    assert pooled.ring3.shape == (b, d)
    assert pooled.ctr1_minus_ring.shape == (b, d)
    assert pooled.ctr2x2.shape == (b, d)

    np.testing.assert_allclose(pooled.cls, v_cls, atol=1e-6)
    np.testing.assert_allclose(pooled.ctr1, v_ctr, atol=1e-6)
    np.testing.assert_allclose(pooled.ring3, v_ring, atol=1e-6)
    np.testing.assert_allclose(pooled.ctr1_minus_ring, pooled.ctr1 - pooled.ring3, atol=1e-6)
    # ctr2x2 averages (15,15)=v_ctr and 3 neighbors (15,16),(16,15),(16,16)=v_ring
    np.testing.assert_allclose(pooled.ctr2x2, (v_ctr + 3.0 * v_ring) / 4.0, atol=1e-6)

    joint = pooled.select(TokenPoolingMode.CTR1_PLUS_RING)
    assert joint.shape == (b, 2 * d)
    np.testing.assert_allclose(joint, np.concatenate([v_ctr, v_ring], axis=-1), atol=1e-6)
    np.testing.assert_allclose(pooled.select("ctr1_minus_ring"), v_ctr - v_ring, atol=1e-6)
    np.testing.assert_allclose(pooled.select("ctr2x2"), pooled.ctr2x2, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. True gsd=10.0 metadata, 100 m shift placebo, & BF16 hardware preference
# ---------------------------------------------------------------------------


def test_clay_multisensor_4x_subpatch_passes_true_gsd_10m(tmp_path: Path) -> None:
    ckpt = tmp_path / "clay-v1.5.ckpt"
    ckpt.write_bytes(b"mock-clay-v1.5")
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()

    recorded: list[dict[str, Any]] = []

    class _FakeClayModel:
        def encode_tokens(self, datacube: dict[str, Any]) -> np.ndarray:
            recorded.append(datacube)
            px = datacube["pixels"]
            if hasattr(px, "detach"):
                px = px.detach().cpu().numpy()
            b, _, h, w = px.shape
            return np.ones((b, 1 + (h // 8) * (w // 8), 32), dtype=np.float32)

    enc = ClayMultiSensorEncoder(
        weights_path=ckpt,
        expected_sha256=sha,
        device="cpu",
        embed_dim=32,
        claymodel_encoder_factory=lambda p, d: _FakeClayModel(),
    )

    chips_72 = np.full((2, 10, 72, 72), 2500.0, dtype=np.float32)
    res = enc.encode_s2_subpatch(
        chips_72,
        subpx_offsets=np.array([[0.2, -0.3], [-0.1, 0.4]], dtype=np.float32),
        subpatch_upsample_factor=4,
        token_pooling="ctr1_plus_ring",
        processing_baseline="05.11",
        boa_offset_applied=False,
        auto_scale=False,
        require_native_bf16=True,  # Passes cleanly on CPU; enforces BF16 on CUDA
    )
    assert len(recorded) == 1
    gsd_passed = recorded[0]["gsd"]
    if hasattr(gsd_passed, "detach"):
        gsd_passed = float(gsd_passed.detach().cpu().item())
    assert float(gsd_passed) == pytest.approx(S2_PHYSICAL_GSD_M)
    px_passed = recorded[0]["pixels"]
    if hasattr(px_passed, "detach"):
        px_passed = px_passed.detach().cpu().numpy()
    assert px_passed.shape == (2, 10, 256, 256)
    assert res.boa_audit is not None and res.boa_audit.subtracted_1000 is True
    assert res.subpatch is not None
    assert res.subpatch.effective_patch_m == pytest.approx(20.0)
    assert res.pooled_embeddings is not None and res.pooled_embeddings.shape == (2, 64)


def test_100m_spatial_shift_placebo_collapses_localized_burn_signal() -> None:
    """Shifting 100 m East moves the focal 20 m patch off a localized burned roof onto unburned ground."""
    rows_sh, cols_sh, lons_sh, lats_sh = apply_spatial_shift_placebo(
        np.array([40, 40]),
        np.array([40, 95]),
        np.array([-122.18, -122.15]),
        np.array([37.13, 37.13]),
        width=100,
        shift_m=100.0,
        gsd_m=10.0,
    )
    assert rows_sh.tolist() == [40, 40]
    assert cols_sh.tolist() == [50, 85]  # +10 px East when room, -10 px West near East edge
    assert lons_sh[0] > -122.18 and lons_sh[1] < -122.15

    # Build a 10 m canonical grid with a localized 20 m burn scar right at the center structure
    aoi = (-122.19, 37.12, -122.17, 37.14)
    grid = build_canonical_grid(aoi, res_m=10.0)
    h, w = grid.height, grid.width
    s2_pre = np.full((10, h, w), 0.15, dtype=np.float32)
    s2_pre[6] = 0.55  # NIR
    s2_post = s2_pre.copy()
    # Burn a 3x3 (30 m) patch right at grid center (h//2, w//2); leave +100 m East unburned!
    cr, cc = h // 2, w // 2
    s2_post[6, cr - 1 : cr + 2, cc - 1 : cc + 2] = 0.08
    s2_post[9, cr - 1 : cr + 2, cc - 1 : cc + 2] = 0.42

    from pyproj import Transformer

    cx_utm = grid.transform.c + (cc + 0.5) * grid.transform.a
    cy_utm = grid.transform.f + (cr + 0.5) * grid.transform.e
    lon_c, lat_c = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform(cx_utm, cy_utm)

    enc = MultiSensorClayEncoder(weights_path=None)
    # Use matched timestamps to isolate pure spatial-pixel localization under +100 m shift
    real_f = extract_s2_sar_dem_features(
        np.array([lon_c]),
        np.array([lat_c]),
        grid=grid,
        encoder=enc,
        s2_pre_datetime="2025-01-12T18:30:00Z",
        s2_post_datetime="2025-01-12T18:30:00Z",
        extract_structure_s2_chips=True,
        extract_structure_s1_chips=False,
        subpatch_upsample_factor=4,
        token_pooling="ctr1_plus_ring",
        placebo_shift_m=0.0,
        s2_pre_override=s2_pre,
        s2_post_override=s2_post,
        sar_override=(
            np.full((h, w), -10.0, dtype=np.float32),
            np.full((h, w), -15.0, dtype=np.float32),
            np.full((h, w), -10.0, dtype=np.float32),
            np.full((h, w), -15.0, dtype=np.float32),
        ),
        dem_override=np.full((h, w), 200.0, dtype=np.float32),
    )
    shift_f = extract_s2_sar_dem_features(
        np.array([lon_c]),
        np.array([lat_c]),
        grid=grid,
        encoder=enc,
        s2_pre_datetime="2025-01-12T18:30:00Z",
        s2_post_datetime="2025-01-12T18:30:00Z",
        extract_structure_s2_chips=True,
        extract_structure_s1_chips=False,
        subpatch_upsample_factor=4,
        token_pooling="ctr1_plus_ring",
        placebo_shift_m=100.0,
        s2_pre_override=s2_pre,
        s2_post_override=s2_post,
        sar_override=(
            np.full((h, w), -10.0, dtype=np.float32),
            np.full((h, w), -15.0, dtype=np.float32),
            np.full((h, w), -10.0, dtype=np.float32),
            np.full((h, w), -15.0, dtype=np.float32),
        ),
        dem_override=np.full((h, w), 200.0, dtype=np.float32),
    )
    assert real_f.emb_s2_pre.shape == (1, 2048)
    assert real_f.clay_s2_ctr1_cos_dist is not None and shift_f.clay_s2_ctr1_cos_dist is not None
    # True centered focal token detects strong burn change; +100 m shift sees zero change!
    assert float(real_f.clay_s2_ctr1_cos_dist[0]) > 0.01
    assert float(shift_f.clay_s2_ctr1_cos_dist[0]) < 1e-5
    assert float(real_f.clay_s2_ctr1_cos_dist[0]) > float(shift_f.clay_s2_ctr1_cos_dist[0])


def test_bf16_hardware_preference_enforcement(monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_GEONEMO_HARDWARE_PREFERENCE.t4_speedup_factor == pytest.approx(21.6)
    cpu_info = assess_bf16_hardware(device="cpu", require_native_bf16=True)
    assert cpu_info["is_cuda"] is False
    assert cpu_info["recommended_dtype"] == "float32"

    # Simulate a CUDA Turing T4 (sm_75, no native BF16)
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)

    warn_info = assess_bf16_hardware(device="cuda:0", require_native_bf16=False)
    assert warn_info["t4_penalty_warning"] is True
    assert warn_info["native_bf16_supported"] is False

    with pytest.raises(UnsupportedGpuPrecisionError, match="21.6x slower"):
        assess_bf16_hardware(device="cuda:0", require_native_bf16=True)

    # Simulate an NVIDIA A10G (sm_86, native BF16 supported)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA A10G")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (8, 6))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    a10g_info = assess_bf16_hardware(device="cuda:0", require_native_bf16=True)
    assert a10g_info["native_bf16_supported"] is True
    assert a10g_info["recommended_dtype"] == "bfloat16"
    assert a10g_info["t4_penalty_warning"] is False


# ---------------------------------------------------------------------------
# 5. Pack wiring (`pack.json` + `tool.py`) & Skills Catalog SHA-256 parity
# ---------------------------------------------------------------------------


def test_wildfire_multimodal_pack_exposes_4x_subpatch_params_and_executes(tmp_path: Path) -> None:
    pack_json = json.loads(
        (REPO_ROOT / "packs" / "wildfire_multimodal_fusion" / "pack.json").read_text(encoding="utf-8")
    )
    hw = pack_json["hardwarePreference"]
    assert hw["preferredPrecision"] == "bf16"
    assert hw["requireNativeBf16"] is True
    assert hw["t4SpeedupFactor"] == pytest.approx(21.6)
    assert "NVIDIA A10G" in hw["preferredGpuFamilies"]
    assert "NVIDIA L4" in hw["preferredGpuFamilies"]

    param_map = {p["name"]: p for p in pack_json["parameters"]}
    assert param_map["subpatch_upsample_factor"]["default"] == 4
    assert param_map["token_pooling"]["default"] == "ctr1_plus_ring"
    assert {"ctr1_plus_ring", "ctr1", "cls"}.issubset(set(param_map["token_pooling"]["allowedValues"]))

    # Execute end-to-end with 4x sub-patch S2 chips enabled on compact synthetic grid
    rng = np.random.default_rng(7)
    aoi = (-122.22, 37.10, -122.14, 37.16)
    grid = build_canonical_grid(aoi, res_m=100.0)
    n = 40
    lons = rng.uniform(aoi[0] + 0.005, aoi[2] - 0.005, size=n)
    lats = rng.uniform(aoi[1] + 0.005, aoi[3] - 0.005, size=n)
    y = (lons < -122.18).astype(np.int64)

    gdf = gpd.GeoDataFrame(
        {
            "OBJECTID": [f"S-{i:03d}" for i in range(n)],
            "DAMAGE": ["Destroyed (>50%)" if v == 1 else "No Damage" for v in y],
            "label_destroyed": y,
        },
        geometry=[Point(lo, la) for lo, la in zip(lons, lats)],
        crs="EPSG:4326",
    )
    structs_path = tmp_path / "structs.parquet"
    gdf.to_parquet(structs_path, index=False)

    naip_pre = rng.integers(80, 180, size=(n, 4, 256, 256), dtype=np.uint8)
    naip_post = naip_pre.copy()
    naip_post[y == 1, :, 96:160, 96:160] = 40

    h, w = grid.height, grid.width
    s2_pre = np.full((10, h, w), 0.14, dtype=np.float32)
    s2_pre[6] = 0.50
    s2_post = s2_pre.copy()
    s2_post[6, :, : w // 2] = 0.12
    s2_post[9, :, : w // 2] = 0.36

    workdir = tmp_path / "run_4x"
    ctx = create_local_context(
        params={
            "structures_path": str(structs_path),
            "aoi_bounds_wgs84": list(aoi),
            "grid_res_m": 100.0,
            "seed": 42,
            "n_bootstrap": 100,
            "naip_pca_components": 6,
            "s2_pca_components": 6,
            "use_sklearn": False,
            "extract_structure_s2_chips": True,
            "extract_structure_s1_chips": False,
            "subpatch_upsample_factor": 4,
            "token_pooling": "ctr1_plus_ring",
            "placebo_shift_m": 0.0,
            "_offline_overrides": {
                "naip_pre_chips": naip_pre,
                "naip_post_chips": naip_post,
                "s2_pre": s2_pre,
                "s2_post": s2_post,
                "sar": (
                    np.full((h, w), -10.0, dtype=np.float32),
                    np.full((h, w), -15.0, dtype=np.float32),
                    np.full((h, w), -10.0, dtype=np.float32),
                    np.full((h, w), -18.0, dtype=np.float32),
                ),
                "dem": np.full((h, w), 250.0, dtype=np.float32),
            },
        },
        workdir=workdir,
    )
    res = execute(ctx)
    assert res.ok, res.message

    scorecard = json.loads((workdir / "ablation_scorecard.json").read_text(encoding="utf-8"))
    assert scorecard["runtime"]["s2_subpatch_config"]["subpatch_upsample_factor"] == 4
    assert scorecard["runtime"]["s2_subpatch_config"]["token_pooling"] == "ctr1_plus_ring"
    assert scorecard["runtime"]["s2_subpatch_config"]["physical_gsd_m"] == pytest.approx(10.0)
    assert scorecard["runtime"]["s2_subpatch_config"]["effective_vit_patch_m"] == pytest.approx(20.0)
    assert scorecard["runtime"]["hardware_preference"]["preferredPrecision"] == "bf16"

    prov = json.loads((workdir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["inputs"]["subpatch_upsample_factor"] == 4
    assert prov["inputs"]["token_pooling"] == "ctr1_plus_ring"
    assert prov["inputs"]["s2_physical_gsd_m"] == pytest.approx(10.0)

    # Verify invalid parameter fails closed
    bad_ctx = create_local_context(
        params={"structures_path": str(structs_path), "subpatch_upsample_factor": 3},
        workdir=tmp_path / "bad_run",
    )
    bad_res = execute(bad_ctx)
    assert not bad_res.ok and "subpatch_upsample_factor" in bad_res.message


def test_extract_subpatch_crops_centers_integer_pixel_at_half() -> None:
    stack = np.arange(10 * 50 * 50, dtype=np.float32).reshape(10, 50, 50)
    crops = extract_subpatch_crops(stack, np.array([25, 0]), np.array([30, 49]), crop_size=72)
    assert crops.shape == (2, 10, 72, 72)
    np.testing.assert_array_equal(crops[0, :, 36, 36], stack[:, 25, 30])
    np.testing.assert_array_equal(crops[1, :, 36, 36], stack[:, 0, 49])


def test_postfire_skill_contains_audited_4x_recipe_and_catalog_sha_parity() -> None:
    skill_md = REPO_ROOT / "skills" / "geonemo-postfire-triage" / "SKILL.md"
    catalog = json.loads((REPO_ROOT / "skills" / "catalog.json").read_text(encoding="utf-8"))
    entry = next(s for s in catalog["skills"] if s["name"] == "geonemo-postfire-triage")

    actual_sha = hashlib.sha256(skill_md.read_bytes()).hexdigest()
    assert entry["skillMdSha256"] == actual_sha

    text = skill_md.read_text(encoding="utf-8")
    for required in (
        "72x72",
        "256x256",
        "(123.5, 123.5)",
        "gsd = 10.0",
        "PB >= 04.00",
        "earthsearch:boa_offset_applied",
        "15%",
        "61.7%",
        "No pre-containment auto-clear",
        "True FNR",
        "FOR",
        "Affected",
        "Minor",
        "21.6x",
    ):
        assert required in text, f"Missing audited guidance token {required!r} in SKILL.md"
