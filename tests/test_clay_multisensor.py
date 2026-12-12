"""Unit tests for ``packs.common.clay_multisensor`` (RS-06)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from packs.common.clay_multisensor import (
    CLAY_SENSOR_PROFILES,
    ClayMultiSensorEncoder,
    DualRingPoolingConfig,
    SensorKind,
    build_dual_ring_masks,
    encode_latlon_sincos,
    encode_time_sincos,
    pool_dual_ring_tokens,
    resolve_sensor_profile,
)
from packs.common.weights import WeightsVerificationError


def test_sensor_profiles_match_official_clay_v15_metadata() -> None:
    naip = resolve_sensor_profile("naip")
    assert naip.kind is SensorKind.NAIP
    assert naip.band_names == ("red", "green", "blue", "nir")
    assert naip.gsd_m == pytest.approx(0.6)
    assert naip.mean == pytest.approx((110.16, 115.41, 98.15, 139.04))
    assert naip.std == pytest.approx((47.23, 39.82, 35.43, 49.86))
    assert naip.waves_um == pytest.approx((0.65, 0.56, 0.48, 0.842))

    s1 = resolve_sensor_profile("sentinel-1-rtc")
    assert s1.kind is SensorKind.SENTINEL1
    assert s1.band_names == ("vv", "vh")
    assert s1.gsd_m == pytest.approx(10.0)
    assert s1.mean == pytest.approx((-12.113, -18.673))
    assert s1.std == pytest.approx((8.314, 8.017))
    assert s1.waves_um == pytest.approx((3.5, 4.0))

    s2 = resolve_sensor_profile("s2")
    assert s2.kind is SensorKind.SENTINEL2
    assert s2.num_bands == 10
    assert s2.gsd_m == pytest.approx(10.0)

    with pytest.raises(ValueError, match="Unsupported Clay sensor"):
        resolve_sensor_profile("landsat-unsupported")


def test_time_and_latlon_sincos_encoding() -> None:
    t = encode_time_sincos("2020-05-27T18:00:00Z")
    assert t.shape == (4,)
    assert t.dtype == np.float32
    assert np.isclose(t[0] ** 2 + t[1] ** 2, 1.0, atol=1e-5)
    assert np.isclose(t[2] ** 2 + t[3] ** 2, 1.0, atol=1e-5)

    ll = encode_latlon_sincos(37.15, -122.20)
    assert ll.shape == (4,)
    assert np.isclose(ll[0] ** 2 + ll[1] ** 2, 1.0, atol=1e-5)
    assert np.isclose(ll[2] ** 2 + ll[3] ** 2, 1.0, atol=1e-5)


def test_dual_ring_masks_and_pooling_on_06m_naip_32x32_grid() -> None:
    masks = build_dual_ring_masks(32, 32, gsd_m=0.6, patch_size=8)
    # Disjoint concentric rings
    assert not np.any(masks["roof_core"] & masks["defensible_ring"])
    assert not np.any(masks["roof_core"] & masks["neighborhood_ring"])
    assert not np.any(masks["defensible_ring"] & masks["neighborhood_ring"])
    # On 32x32 @ 4.8m/token, roof_radius_m=10m selects exact center 4x4 = 16 tokens (corner dist ~10.18m -> 12 tokens)
    assert 4 <= int(masks["roof_core"].sum()) <= 16
    assert int(masks["defensible_ring"].sum()) > int(masks["roof_core"].sum())
    assert int(masks["neighborhood_ring"].sum()) > int(masks["defensible_ring"].sum())

    # Construct synthetic tokens where each ring has a distinct constant vector!
    dim = 16
    spatial = np.zeros((2, 32, 32, dim), dtype=np.float32)
    spatial[:, masks["roof_core"], :] = 1.0
    spatial[:, masks["defensible_ring"], :] = 2.0
    spatial[:, masks["neighborhood_ring"], :] = 3.0
    cls = np.full((2, 1, dim), 4.0, dtype=np.float32)
    tokens = np.concatenate([cls, spatial.reshape(2, 1024, dim)], axis=1)

    pooled = pool_dual_ring_tokens(tokens, gsd_m=0.6, patch_size=8)
    assert pooled.patch_grid_shape == (32, 32)
    assert np.allclose(pooled.cls, 4.0)
    assert np.allclose(pooled.roof_core, 1.0)
    assert np.allclose(pooled.defensible_ring, 2.0)
    assert np.allclose(pooled.neighborhood_ring, 3.0)
    assert pooled.concatenated().shape == (2, 4 * dim)

    normed = pooled.l2_normalized()
    assert np.allclose(np.linalg.norm(normed.roof_core, axis=-1), 1.0, atol=1e-5)


def test_dual_ring_masks_coarse_10m_s2_non_empty_fallback() -> None:
    masks = build_dual_ring_masks(8, 8, gsd_m=10.0, patch_size=8)
    for name, mask in masks.items():
        assert int(mask.sum()) >= 1, f"Mask {name} must never be empty on coarse GSD."


def test_offline_multisensor_encoding_naip_s2_s1() -> None:
    rng = np.random.default_rng(42)
    encoder = ClayMultiSensorEncoder(embed_dim=64)

    # 4-band 0.6 m NAIP uint8 with dual-ring pooling
    naip_chips = rng.integers(0, 256, size=(3, 4, 64, 64), dtype=np.uint8)
    naip_res = encoder.encode("naip", naip_chips, return_spatial_tokens=True, dual_ring=True)
    assert naip_res.sensor is SensorKind.NAIP
    assert naip_res.backend == "offline-patch-token-fallback-naip"
    assert naip_res.cls_embeddings.shape == (3, 64)
    assert naip_res.spatial_tokens is not None
    assert naip_res.spatial_tokens.shape == (3, 64, 64)  # 8x8 patch grid
    assert naip_res.dual_ring is not None
    assert naip_res.dual_ring.concatenated().shape == (3, 256)

    # 10-band Sentinel-2 [0, 1] reflectance with auto_scale
    s2_chips = rng.uniform(0.0, 0.5, size=(2, 10, 64, 64)).astype(np.float32)
    s2_res = encoder.encode("sentinel2", s2_chips, auto_scale=True)
    assert s2_res.cls_embeddings.shape == (2, 64)

    # 2-band Sentinel-1 SAR dB
    s1_chips = rng.normal(-15.0, 5.0, size=(2, 2, 64, 64)).astype(np.float32)
    s1_res = encoder.encode("sentinel1", s1_chips, dual_ring=True)
    assert s1_res.cls_embeddings.shape == (2, 64)
    assert s1_res.dual_ring is not None


def test_backend_dispatch_never_sends_naip_or_s1_to_geonemo_clay_encoder(tmp_path: Path) -> None:
    ckpt = tmp_path / "clay-v1.5.ckpt"
    ckpt_bytes = b"mock-clay-v1.5-checkpoint"
    ckpt.write_bytes(ckpt_bytes)
    ckpt_sha = hashlib.sha256(ckpt_bytes).hexdigest()

    geonemo_calls: list[dict[str, Any]] = []
    claymodel_calls: list[dict[str, Any]] = []

    class _FakeGeoNeMoClay:
        space_id = "geonemo.clay.v1.5.s2.test"

        def encode(self, batch: dict[str, Any]) -> np.ndarray:
            pixels = batch["pixels"]
            if pixels.shape[1] != 10:
                raise ValueError("PIXELS must have shape [B,10,256,256]")
            geonemo_calls.append(batch)
            return np.ones((pixels.shape[0], 32), dtype=np.float32) * 7.0

    class _FakeClayModel:
        def encode_tokens(self, datacube: dict[str, Any]) -> np.ndarray:
            pixels = datacube["pixels"]
            if hasattr(pixels, "detach"):
                pixels = pixels.detach().cpu().numpy()
            claymodel_calls.append(datacube)
            b, _, h, w = pixels.shape
            n_patches = (h // 8) * (w // 8)
            return np.ones((b, 1 + n_patches, 32), dtype=np.float32) * 3.0

    # Fail closed on bad SHA-256!
    with pytest.raises(WeightsVerificationError):
        ClayMultiSensorEncoder(
            weights_path=ckpt,
            expected_sha256="0" * 64,
            geonemo_encoder_factory=lambda p, d: _FakeGeoNeMoClay(),
            claymodel_encoder_factory=lambda p, d: _FakeClayModel(),
        )

    encoder = ClayMultiSensorEncoder(
        weights_path=ckpt,
        expected_sha256=ckpt_sha,
        device="cpu",
        embed_dim=32,
        geonemo_encoder_factory=lambda p, d: _FakeGeoNeMoClay(),
        claymodel_encoder_factory=lambda p, d: _FakeClayModel(),
    )

    info = encoder.runtime_info()
    assert info.weights_sha256 == ckpt_sha
    assert info.geonemo_available is True
    assert info.claymodel_available is True
    assert info.geonemo_space_id == "geonemo.clay.v1.5.s2.test"

    # 1. S2 CLS-only routes to GeoNeMo ClayEncoder (preserves official SPACE_ID)
    s2 = np.full((2, 10, 64, 64), 0.2, dtype=np.float32)
    r_s2 = encoder.encode("sentinel2", s2, auto_scale=True)
    assert len(geonemo_calls) == 1
    assert len(claymodel_calls) == 0
    assert r_s2.geonemo_space_id == "geonemo.clay.v1.5.s2.test"
    assert np.allclose(r_s2.cls_embeddings, 7.0)
    # Verified auto_scale promoted 0.2 -> 2000.0 BOA for GeoNeMo
    assert np.allclose(geonemo_calls[0]["pixels"], 2000.0)

    # 2. 4-band NAIP uint8 routes to claymodel EmbeddingEncoder (NEVER GeoNeMo!)
    naip = np.full((2, 4, 64, 64), 128, dtype=np.uint8)
    r_naip = encoder.encode("naip", naip, dual_ring=True)
    assert len(geonemo_calls) == 1
    assert len(claymodel_calls) == 1
    assert r_naip.dual_ring is not None
    assert np.allclose(r_naip.dual_ring.roof_core, 3.0)
    # Verify official NAIP wavelengths & GSD were passed to claymodel
    waves_passed = claymodel_calls[0]["waves"]
    if hasattr(waves_passed, "detach"):
        waves_passed = waves_passed.detach().cpu().numpy()
    assert np.allclose(waves_passed, CLAY_SENSOR_PROFILES[SensorKind.NAIP].waves_um)

    # 3. 2-band S1 SAR dB routes to claymodel EmbeddingEncoder (NEVER GeoNeMo!)
    s1 = np.full((1, 2, 64, 64), -12.0, dtype=np.float32)
    r_s1 = encoder.encode("sentinel1", s1)
    assert len(geonemo_calls) == 1
    assert len(claymodel_calls) == 2
    assert r_s1.cls_embeddings.shape == (1, 32)

    # 4. S2 with dual_ring=True routes to claymodel (so spatial tokens are available!)
    r_s2_ring = encoder.encode("sentinel2", s2, dual_ring=True, auto_scale=True)
    assert len(geonemo_calls) == 1
    assert len(claymodel_calls) == 3
    assert r_s2_ring.dual_ring is not None


def test_validation_errors_on_bad_band_count_or_config() -> None:
    encoder = ClayMultiSensorEncoder(embed_dim=32)
    with pytest.raises(ValueError, match="requires 4 bands"):
        encoder.encode("naip", np.zeros((1, 10, 64, 64), dtype=np.float32))

    with pytest.raises(ValueError, match="divisible by patch_size"):
        encoder.encode("naip", np.zeros((1, 4, 65, 64), dtype=np.float32))

    with pytest.raises(ValueError, match="Dual-ring radii"):
        DualRingPoolingConfig(roof_radius_m=30.0, defensible_radius_m=10.0, neighborhood_radius_m=65.0)
