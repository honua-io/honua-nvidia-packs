"""0.6 m 4-band NAIP feature extraction + NVIDIA GeoNeMo Clay v1.5 multi-sensor encoder.

Uses unmodified NVIDIA GeoNeMo `ClayEncoder` (`clay-v1.5.ckpt`, SHA-256 verified)
and its underlying dynamic-wavelength/dynamic-GSD `EmbeddingEncoder` natively on:
  - 0.6 m 4-band USDA NAIP (`blue=0.493, green=0.560, red=0.665, nir=0.842` um, `gsd=0.6`)
  - 10 m 10-band Sentinel-2 L2A (`B02..B12`, `gsd=10.0`)

In offline unit tests without the 5.16 GB checkpoint, falls back cleanly to a
deterministic 1024-dim multi-scale spatial-spectral patch encoder and reports the
exact backend honestly in `provenance.json`.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from ..common.clay_multisensor import (
    CLAY_SENSOR_PROFILES,
    DEFAULT_SUBPATCH_UPSAMPLE_FACTOR,
    S2_PHYSICAL_GSD_M,
    SensorKind,
    SubPatchEmbeddings,
    _offline_patch_token_encode,
    assess_bf16_hardware,
    pool_subpatch_tokens,
    upsample_subpatch_chips,
)
from ..common.netguard import (
    fetch_allowed_json_bytes,
    hardened_gdal_env,
    reject_vsi_prefix,
    validate_outbound_https_url,
)

# Official Clay v1.5 checkpoint SHA-256 (matching `geonemo.packs.clay.profile.CHECKPOINT_SHA256`)
CLAY_V15_CHECKPOINT_SHA256 = "21432069250b9b3f9a65ffd0071c5ad56b793247285ab0604edf7f531d4798d0"

# Canonical 4-band NAIP specification matching official Clay v1.5 `configs/metadata.yaml`:
# band_order = (red, green, blue, nir) directly matching USDA NAIP COG bands (1, 2, 3, 4)
NAIP_BAND_ORDER = ("red", "green", "blue", "nir")
NAIP_WAVELENGTHS_UM = (0.65, 0.56, 0.48, 0.842)
NAIP_MEAN_DN = (110.16, 115.41, 98.15, 139.04)
NAIP_STD_DN = (47.23, 39.82, 35.43, 49.86)
NAIP_GSD_M = 0.6

# Official Clay v1.5 `configs/metadata.yaml` Sentinel-1 SAR RTC stats (`vv`, `vh` in dB)
S1_WAVELENGTHS_UM = (3.5, 4.0)
S1_MEAN_DB = (-12.113, -18.673)
S1_STD_DB = (8.314, 8.017)
S1_GSD_M = 10.0

CLAY_CHIP_SIZE = 256
CLAY_EMBEDDING_DIM = 1024

DEFAULT_MULTIMODAL_ALLOWED_HOSTS: tuple[str, ...] = (
    "planetarycomputer.microsoft.com",
    "earth-search.aws.element84.com",
    "sentinel-cogs.s3.us-west-2.amazonaws.com",
    "naipeuwest.blob.core.windows.net",
    "sentinel1euwest.blob.core.windows.net",
    "sentinel1euwestrtc.blob.core.windows.net",
    "sentinel2l2a01.blob.core.windows.net",
    "ai4edataeuwest.blob.core.windows.net",
    "usgseuropewest.blob.core.windows.net",
    "usgslidareuwest.blob.core.windows.net",
    "landsateuwest.blob.core.windows.net",
)


@dataclass(frozen=True)
class ClayRuntimeInfo:
    backend: str
    device: str
    model_id: str
    weights_sha256: str
    geonemo_space_id: str | None = None
    peak_vram_mb: float = 0.0


@dataclass
class NaipStructureFeatures:
    """Extracted 0.6 m NAIP radiometric + 1024-dim Clay v1.5 CLS & Dual-Ring spatial-token features."""

    emb_pre: np.ndarray  # (N, 1024) float32 (global CLS token)
    emb_post: np.ndarray  # (N, 1024) float32 (global CLS token)
    emb_roof_pre: np.ndarray  # (N, 1024) float32 (center 4x4 = 19.2m roof-core tokens)
    emb_roof_post: np.ndarray  # (N, 1024) float32 (center 4x4 = 19.2m roof-core tokens)
    emb_ring_pre: np.ndarray  # (N, 1024) float32 (Zone 0/1 10-30m pre-fire tokens for H5a)
    emb_nbhd_pre: np.ndarray  # (N, 1024) float32 (Neighborhood 30-53m pre-fire tokens for H5a)
    clay_naip_cos_dist: np.ndarray  # (N,) float32 (global CLS cosine distance)
    clay_naip_roof_cos_dist: np.ndarray  # (N,) float32 (center 4x4 = 19.2m roof-core token cos dist)
    clay_naip_ring_cos_dist: np.ndarray  # (N,) float32 (Zone 0/1 10-30m ring token cos dist)
    clay_naip_nbhd_cos_dist: np.ndarray  # (N,) float32 (Neighborhood 30-65m ember ring cos dist)
    clay_naip_l2_diff: np.ndarray  # (N,) float32
    naip_dnir: np.ndarray  # (N,) float32
    naip_dndvi: np.ndarray  # (N,) float32
    naip_rgb_l1: np.ndarray  # (N,) float32
    naip_texture_shift: np.ndarray  # (N,) float32
    naip_ring_dnir: np.ndarray  # (N,) float32 (10-30m Zone 0/1 defensible-space ring)
    naip_ring_dndvi: np.ndarray  # (N,) float32 (10-30m Zone 0/1 defensible-space ring)
    naip_ring_rgb_l1: np.ndarray  # (N,) float32 (10-30m Zone 0/1 defensible-space ring)
    naip_valid: np.ndarray  # (N,) bool
    n_pre_tiles_used: int = 0
    n_post_tiles_used: int = 0
    # Optional second independent foundation model (DOFA-Large, Arm 7 & H5a)
    dofa_naip_cos_dist: np.ndarray | None = None
    dofa_naip_roof_cos_dist: np.ndarray | None = None
    dofa_emb_roof_pre: np.ndarray | None = None  # (N, 1024) float32 (May 2020 pre-fire only!)
    dofa_emb_roof_diff: np.ndarray | None = None  # (N, 1024) float32


def parse_utc(dt_str: str) -> datetime:
    cleaned = str(dt_str).strip().replace("Z", "+00:00")
    if len(cleaned) == 10:
        cleaned = f"{cleaned}T18:00:00+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def encode_clay_time(dt_value: str | datetime) -> np.ndarray:
    """Exact GeoNeMo Clay UTC time encoding: sin/cos of ISO week/52 and hour/24."""
    dt = parse_utc(dt_value) if isinstance(dt_value, str) else dt_value
    dt = dt.astimezone(timezone.utc)
    week = dt.isocalendar().week * 2.0 * math.pi / 52.0
    hour = dt.hour * 2.0 * math.pi / 24.0
    return np.asarray(
        (math.sin(week), math.cos(week), math.sin(hour), math.cos(hour)),
        dtype=np.float32,
    )


def encode_clay_location(latitude: float, longitude: float) -> np.ndarray:
    """Exact GeoNeMo Clay WGS84 location encoding: sin/cos of lat/lon radians."""
    lat = math.radians(float(latitude))
    lon = math.radians(float(longitude))
    return np.asarray(
        (math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)),
        dtype=np.float32,
    )


class PlanetaryComputerSigner:
    """Netguard-hardened Planetary Computer SAS token signer with per-collection cache."""

    def __init__(self, allowed_hosts: tuple[str, ...] = DEFAULT_MULTIMODAL_ALLOWED_HOSTS) -> None:
        self._allowed_hosts = allowed_hosts
        self._cache: dict[str, tuple[str, float]] = {}

    def get_token(self, collection: str) -> str:
        now = time.time()
        cached = self._cache.get(collection)
        if cached is not None and cached[1] - now > 120.0:
            return cached[0]
        url = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}"
        raw = fetch_allowed_json_bytes(url, allowed_hosts=self._allowed_hosts, timeout=30.0)
        payload = json.loads(raw.decode("utf-8"))
        token = str(payload["token"])
        expiry_str = str(payload.get("msft:expiry", ""))
        expiry_ts = parse_utc(expiry_str).timestamp() if expiry_str else (now + 1800.0)
        self._cache[collection] = (token, expiry_ts)
        return token

    def sign_url(self, url: str, collection: str) -> str:
        raw = str(url).strip()
        reject_vsi_prefix(raw)
        if "://" not in raw:
            return raw
        validate_outbound_https_url(raw, allowed_hosts=self._allowed_hosts, resolve_dns=False)
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        if host.endswith(".blob.core.windows.net") and "sig=" not in parsed.query:
            token = self.get_token(collection)
            sep = "&" if parsed.query else "?"
            return f"{raw}{sep}{token}"
        return raw


class MultiSensorClayEncoder:
    """Shared NVIDIA GeoNeMo `ClayEncoder` supporting 0.6 m 4-band NAIP & 10 m 10-band S2."""

    def __init__(
        self,
        *,
        weights_path: Path | None = None,
        weights_sha256: str = "no-local-checkpoint-deterministic-patch-encoder",
        device: str | None = None,
    ) -> None:
        self.weights_path = weights_path
        self.weights_sha256 = weights_sha256
        self._torch = None
        self._cuda = False
        self._geonemo_encoder = None
        self.geonemo_space_id: str | None = None
        self.backend = "deterministic-spatial-spectral-patch-cpu"
        self.device = "cpu"
        self.model_id = "clay-v1.5-multimodal"

        # Precomputed tensors for NAIP native 0.6m 4-band & S1 10m 2-band encoding
        self._naip_mean = None
        self._naip_std = None
        self._naip_waves = None
        self._naip_gsd = None
        self._s1_mean = None
        self._s1_std = None
        self._s1_waves = None
        self._s1_gsd = None

        self._try_init(device=device)

    def _try_init(self, *, device: str | None = None) -> None:
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError:
            return

        self._torch = torch
        use_cuda = (device is None and torch.cuda.is_available()) or (
            device is not None and device.startswith("cuda") and torch.cuda.is_available()
        )
        self._cuda = bool(use_cuda)
        if self._cuda:
            self.device = f"cuda:0 ({torch.cuda.get_device_name(0)})"
            self.backend = "torch-cuda-deterministic-patch-encoder"
        else:
            self.device = "cpu (torch)"
            self.backend = "torch-cpu-deterministic-patch-encoder"

        if self.weights_path is not None and self.weights_path.is_file():
            try:
                from geonemo.packs.clay.encoder import ClayEncoder  # type: ignore[import-not-found]
                from geonemo.packs.clay.profile import (  # type: ignore[import-not-found]
                    CHECKPOINT_SHA256,
                    SPACE_ID,
                )

                dev_str = device or ("cuda:0" if self._cuda else "cpu")
                self._geonemo_encoder = ClayEncoder(self.weights_path, device=dev_str)
                self.geonemo_space_id = SPACE_ID
                self.weights_sha256 = CHECKPOINT_SHA256
                self.backend = (
                    "nvidia-geonemo-clay-v1.5-cuda"
                    if self._cuda
                    else "nvidia-geonemo-clay-v1.5-cpu"
                )
                dev = self._geonemo_encoder.device
                self._naip_mean = torch.tensor(NAIP_MEAN_DN, device=dev, dtype=torch.float32)[
                    None, :, None, None
                ]
                self._naip_std = torch.tensor(NAIP_STD_DN, device=dev, dtype=torch.float32)[
                    None, :, None, None
                ]
                self._naip_waves = torch.tensor(
                    NAIP_WAVELENGTHS_UM, device=dev, dtype=torch.float32
                )
                self._naip_gsd = torch.tensor(NAIP_GSD_M, device=dev, dtype=torch.float32)
                self._s1_mean = torch.tensor(S1_MEAN_DB, device=dev, dtype=torch.float32)[
                    None, :, None, None
                ]
                self._s1_std = torch.tensor(S1_STD_DB, device=dev, dtype=torch.float32)[
                    None, :, None, None
                ]
                self._s1_waves = torch.tensor(S1_WAVELENGTHS_UM, device=dev, dtype=torch.float32)
                self._s1_gsd = torch.tensor(S1_GSD_M, device=dev, dtype=torch.float32)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to initialize NVIDIA GeoNeMo ClayEncoder from {self.weights_path}: {exc}"
                ) from exc

    @property
    def is_real_geonemo_clay(self) -> bool:
        return self._geonemo_encoder is not None

    def peak_vram_mb(self) -> float:
        if self._torch is not None and self._cuda:  # pragma: no cover
            return round(float(self._torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
        return 0.0

    def runtime_info(self) -> ClayRuntimeInfo:
        return ClayRuntimeInfo(
            backend=self.backend,
            device=self.device,
            model_id=self.model_id,
            weights_sha256=self.weights_sha256,
            geonemo_space_id=self.geonemo_space_id,
            peak_vram_mb=self.peak_vram_mb(),
        )

    def encode_naip_chips_multiring(
        self,
        chips_rgbn: np.ndarray,
        times: np.ndarray,
        latlons: np.ndarray,
        *,
        gsd: float = NAIP_GSD_M,
        batch_size: int = 16,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Encode (N, 4, 256, 256) NAIP chips [R,G,B,NIR] -> (cls, roof_core, zone01_ring, nbhd_ring).

        Extracts ALL 4 scales in ONE forward pass (zero extra GPU cost!):
          - `cls`: global CLS token (153.6 m context)
          - `roof_core`: center 4x4 tokens (19.2 m x 19.2 m building footprint)
          - `zone01_ring`: 12x12 minus 4x4 annulus (~10-29 m CAL FIRE Zone 0/1 defensible space)
          - `nbhd_ring`: 22x22 minus 12x12 annulus (~29-53 m neighborhood ember/spread context)
        """
        if chips_rgbn.ndim != 4 or chips_rgbn.shape[1:] != (4, CLAY_CHIP_SIZE, CLAY_CHIP_SIZE):
            raise ValueError(
                f"Expected NAIP chips shape (N, 4, 256, 256); got {chips_rgbn.shape}."
            )
        n = chips_rgbn.shape[0]
        if n == 0:
            z = np.zeros((0, CLAY_EMBEDDING_DIM), dtype=np.float32)
            return z, z.copy(), z.copy(), z.copy()

        if self._geonemo_encoder is not None:
            from einops import repeat  # type: ignore[import-not-found]

            torch = self._torch
            assert torch is not None
            dev = self._geonemo_encoder.device
            enc = self._geonemo_encoder.model
            gsd_t = (
                self._naip_gsd
                if abs(gsd - NAIP_GSD_M) < 1e-6
                else torch.tensor(float(gsd), device=dev, dtype=torch.float32)
            )
            g = enc.grid_size  # 32 for 256x256 patch_size=8
            roof_mask = torch.zeros((g, g), dtype=torch.bool, device=dev)
            roof_mask[g // 2 - 2 : g // 2 + 2, g // 2 - 2 : g // 2 + 2] = True
            inner12 = torch.zeros((g, g), dtype=torch.bool, device=dev)
            inner12[g // 2 - 6 : g // 2 + 6, g // 2 - 6 : g // 2 + 6] = True
            ring_mask = inner12 & (~roof_mask)
            inner22 = torch.zeros((g, g), dtype=torch.bool, device=dev)
            inner22[g // 2 - 11 : g // 2 + 11, g // 2 - 11 : g // 2 + 11] = True
            nbhd_mask = inner22 & (~inner12)

            out_cls = np.empty((n, CLAY_EMBEDDING_DIM), dtype=np.float32)
            out_roof = np.empty((n, CLAY_EMBEDDING_DIM), dtype=np.float32)
            out_ring = np.empty((n, CLAY_EMBEDDING_DIM), dtype=np.float32)
            out_nbhd = np.empty((n, CLAY_EMBEDDING_DIM), dtype=np.float32)

            use_amp = self._cuda
            amp_dtype = (
                torch.bfloat16
                if (use_amp and torch.cuda.is_bf16_supported())
                else torch.float16
            )
            t_enc0 = time.perf_counter()
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                px = np.nan_to_num(
                    chips_rgbn[start:end], nan=0.0, posinf=255.0, neginf=0.0
                ).astype(np.float32)
                cube_px = (torch.from_numpy(px).to(dev) - self._naip_mean) / self._naip_std
                t_t = torch.from_numpy(times[start:end].astype(np.float32)).to(dev)
                ll_t = torch.from_numpy(latlons[start:end].astype(np.float32)).to(dev)

                with torch.inference_mode():
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        patches, _ = enc.to_patch_embed(cube_px, self._naip_waves)
                        patches = enc.add_encodings(patches, t_t, ll_t, gsd_t)
                        cls_tokens = repeat(enc.cls_token, "1 1 D -> B 1 D", B=cube_px.shape[0])
                        tokens = enc.transformer(torch.cat((cls_tokens, patches), dim=1))
                    cls_e = tokens[:, 0, :].float()
                    spatial = tokens[:, 1:, :].float().reshape(cube_px.shape[0], g, g, -1)
                    roof_e = spatial[:, roof_mask, :].mean(dim=1)
                    ring_e = spatial[:, ring_mask, :].mean(dim=1)
                    nbhd_e = spatial[:, nbhd_mask, :].mean(dim=1)

                    cls_np = cls_e.cpu().numpy()
                    roof_np = roof_e.cpu().numpy()
                    ring_np = ring_e.cpu().numpy()
                    nbhd_np = nbhd_e.cpu().numpy()

                if not (np.isfinite(cls_np).all() and np.isfinite(roof_np).all()):
                    # Deterministic FP32 fallback for any numerical edge batch
                    with torch.inference_mode():
                        patches, _ = enc.to_patch_embed(cube_px, self._naip_waves)
                        patches = enc.add_encodings(patches, t_t, ll_t, gsd_t)
                        cls_tokens = repeat(enc.cls_token, "1 1 D -> B 1 D", B=cube_px.shape[0])
                        tokens = enc.transformer(torch.cat((cls_tokens, patches), dim=1))
                        cls_np = tokens[:, 0, :].float().cpu().numpy()
                        spatial = tokens[:, 1:, :].float().reshape(cube_px.shape[0], g, g, -1)
                        roof_np = spatial[:, roof_mask, :].mean(dim=1).cpu().numpy()
                        ring_np = spatial[:, ring_mask, :].mean(dim=1).cpu().numpy()
                        nbhd_np = spatial[:, nbhd_mask, :].mean(dim=1).cpu().numpy()
                out_cls[start:end] = cls_np
                out_roof[start:end] = roof_np
                out_ring[start:end] = ring_np
                out_nbhd[start:end] = nbhd_np
                if end == n or (end % max(batch_size * 100, 1200) < batch_size):
                    dt = max(0.1, time.perf_counter() - t_enc0)
                    print(
                        f"[clay-naip] encoded {end}/{n} chips ({end / dt:.1f} chips/s)",
                        flush=True,
                    )
            return out_cls, out_roof, out_ring, out_nbhd

        # Offline deterministic fallback: distinct projections for full chip, center, zone01, nbhd
        cls_fb = _deterministic_patch_embed(chips_rgbn / 255.0, seed=101)
        roof_fb = _deterministic_patch_embed(
            chips_rgbn[:, :, 112:144, 112:144] / 255.0, seed=103
        )
        ring_fb = _deterministic_patch_embed(
            chips_rgbn[:, :, 80:176, 80:176] / 255.0, seed=107
        )
        nbhd_fb = _deterministic_patch_embed(
            chips_rgbn[:, :, 40:216, 40:216] / 255.0, seed=109
        )
        return cls_fb, roof_fb, ring_fb, nbhd_fb

    def encode_naip_chips(
        self,
        chips_rgbn: np.ndarray,
        times: np.ndarray,
        latlons: np.ndarray,
        *,
        gsd: float = NAIP_GSD_M,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Encode (N, 4, 256, 256) float32 NAIP chips [R,G,B,NIR] in 0-255 DN -> (N, 1024) CLS emb."""
        cls_emb, _, _, _ = self.encode_naip_chips_multiring(
            chips_rgbn, times, latlons, gsd=gsd, batch_size=batch_size
        )
        return cls_emb

    def encode_s1_chips(
        self,
        chips_vv_vh_db: np.ndarray,
        times: np.ndarray,
        latlons: np.ndarray,
        *,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Encode (N, 2, 256, 256) float32 Sentinel-1 SAR chips [VV_dB, VH_dB] -> (N, 1024) float32."""
        if chips_vv_vh_db.ndim != 4 or chips_vv_vh_db.shape[1:] != (2, CLAY_CHIP_SIZE, CLAY_CHIP_SIZE):
            raise ValueError(
                f"Expected Sentinel-1 chips shape (N, 2, 256, 256); got {chips_vv_vh_db.shape}."
            )
        n = chips_vv_vh_db.shape[0]
        if n == 0:
            return np.zeros((0, CLAY_EMBEDDING_DIM), dtype=np.float32)

        if self._geonemo_encoder is not None:
            torch = self._torch
            assert torch is not None
            dev = self._geonemo_encoder.device
            use_amp = self._cuda
            amp_dtype = (
                torch.bfloat16
                if (use_amp and torch.cuda.is_bf16_supported())
                else torch.float16
            )
            out = np.empty((n, CLAY_EMBEDDING_DIM), dtype=np.float32)
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                px = np.nan_to_num(
                    chips_vv_vh_db[start:end], nan=-18.0, posinf=10.0, neginf=-40.0
                ).astype(np.float32)
                cube = {
                    "pixels": (torch.from_numpy(px).to(dev) - self._s1_mean) / self._s1_std,
                    "time": torch.from_numpy(times[start:end].astype(np.float32)).to(dev),
                    "latlon": torch.from_numpy(latlons[start:end].astype(np.float32)).to(dev),
                    "waves": self._s1_waves,
                    "gsd": self._s1_gsd,
                }
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        emb = self._geonemo_encoder.model(cube).float().cpu().numpy()
                if not np.isfinite(emb).all():
                    with torch.inference_mode():
                        emb = self._geonemo_encoder.model(cube).float().cpu().numpy()
                out[start:end] = emb
            return out

        return _deterministic_patch_embed((chips_vv_vh_db + 40.0) / 50.0, seed=303)

    def encode_s2_chips(
        self,
        chips_10band: np.ndarray,
        times: np.ndarray,
        latlons: np.ndarray,
        *,
        batch_size: int = 4,
    ) -> np.ndarray:
        """Encode (N, 10, 256, 256) float32 Sentinel-2 chips (10000*BOA) -> (N, 1024) float32."""
        if chips_10band.ndim != 4 or chips_10band.shape[1:] != (10, CLAY_CHIP_SIZE, CLAY_CHIP_SIZE):
            raise ValueError(
                f"Expected Sentinel-2 chips shape (N, 10, 256, 256); got {chips_10band.shape}."
            )
        n = chips_10band.shape[0]
        if n == 0:
            return np.zeros((0, CLAY_EMBEDDING_DIM), dtype=np.float32)

        if self._geonemo_encoder is not None:
            # GeoNeMo `ClayEncoder.encode()` validates MAX_BATCH = 4
            eff_bs = min(max(1, int(batch_size)), 4)
            out = np.empty((n, CLAY_EMBEDDING_DIM), dtype=np.float32)
            for start in range(0, n, eff_bs):
                end = min(start + eff_bs, n)
                px = np.nan_to_num(
                    chips_10band[start:end], nan=0.0, posinf=15000.0, neginf=0.0
                ).astype(np.float32)
                emb = self._geonemo_encoder.encode(
                    px,
                    times[start:end].astype(np.float32),
                    latlons[start:end].astype(np.float32),
                )
                out[start:end] = emb
            return out

        return _deterministic_patch_embed(chips_10band / 10000.0, seed=202)

    def encode_s2_subpatch_chips(
        self,
        chips_10band: np.ndarray,
        times: np.ndarray,
        latlons: np.ndarray,
        *,
        subpx_offsets: np.ndarray | None = None,
        subpatch_upsample_factor: int = DEFAULT_SUBPATCH_UPSAMPLE_FACTOR,
        physical_gsd_m: float = S2_PHYSICAL_GSD_M,
        batch_size: int = 64,
        require_native_bf16: bool = False,
    ) -> SubPatchEmbeddings:
        """Encode 10-band Sentinel-2 chips with 4x sub-patch upsampling & spatial-token pooling.

        When ``subpatch_upsample_factor > 1`` (default ``4``), compact native crops (e.g. ``72x72``)
        are bilinearly upsampled onto ``256x256`` centered on ViT patch ``(15, 15)`` center
        ``(123.5, 123.5)`` via ``F.grid_sample(..., align_corners=False)`` while passing **true
        physical ``gsd=10.0`` m** metadata to Clay v1.5, returning ``cls``, ``ctr1``, ``ring3``,
        ``ctr1_minus_ring``, and ``ctr2x2`` in a single forward pass.
        """
        arr = np.asarray(chips_10band, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[1] != 10:
            raise ValueError(f"Expected Sentinel-2 chips shape (N, 10, H, W); got {arr.shape}.")
        if subpatch_upsample_factor < 1:
            raise ValueError(
                f"subpatch_upsample_factor must be >= 1; got {subpatch_upsample_factor}."
            )

        assess_bf16_hardware(
            device="cuda:0" if self._cuda else "cpu",
            require_native_bf16=require_native_bf16,
        )

        n = arr.shape[0]
        if n == 0:
            z = np.zeros((0, CLAY_EMBEDDING_DIM), dtype=np.float32)
            return SubPatchEmbeddings(
                cls=z,
                ctr1=z.copy(),
                ring3=z.copy(),
                ctr1_minus_ring=z.copy(),
                ctr2x2=z.copy(),
                patch_grid_shape=(32, 32),
                center_patch_rc=(15, 15),
                physical_gsd_m=float(physical_gsd_m),
                upsample_factor=int(subpatch_upsample_factor),
                effective_patch_m=(8.0 * float(physical_gsd_m)) / float(subpatch_upsample_factor),
            )

        if subpatch_upsample_factor > 1 or arr.shape[2:] != (CLAY_CHIP_SIZE, CLAY_CHIP_SIZE):
            chips_256 = upsample_subpatch_chips(
                arr,
                subpx_offsets=subpx_offsets,
                upsample_factor=subpatch_upsample_factor,
                out_size=CLAY_CHIP_SIZE,
                device="cuda:0" if self._cuda else "cpu",
            )
        else:
            chips_256 = arr

        s2_profile = CLAY_SENSOR_PROFILES[SensorKind.SENTINEL2]

        if self._geonemo_encoder is not None:
            from einops import repeat  # type: ignore[import-not-found]

            torch = self._torch
            assert torch is not None
            dev = self._geonemo_encoder.device
            enc = self._geonemo_encoder.model
            g = enc.grid_size  # 32 for 256x256 patch_size=8

            mean_t = torch.tensor(s2_profile.mean, device=dev, dtype=torch.float32)[None, :, None, None]
            std_t = torch.tensor(s2_profile.std, device=dev, dtype=torch.float32)[None, :, None, None]
            waves_t = torch.tensor(s2_profile.waves_um, device=dev, dtype=torch.float32)
            gsd_t = torch.tensor(float(physical_gsd_m), device=dev, dtype=torch.float32)

            ctr2_mask = torch.zeros((g, g), dtype=torch.bool, device=dev)
            ctr2_mask[15:17, 15:17] = True
            ring3_mask = torch.zeros((g, g), dtype=torch.bool, device=dev)
            ring3_mask[14:17, 14:17] = True
            ring3_mask[15, 15] = False

            out_cls = np.empty((n, CLAY_EMBEDDING_DIM), dtype=np.float32)
            out_ctr1 = np.empty((n, CLAY_EMBEDDING_DIM), dtype=np.float32)
            out_ring3 = np.empty((n, CLAY_EMBEDDING_DIM), dtype=np.float32)
            out_ctr2 = np.empty((n, CLAY_EMBEDDING_DIM), dtype=np.float32)

            use_amp = self._cuda
            amp_dtype = (
                torch.bfloat16
                if (use_amp and torch.cuda.is_bf16_supported())
                else torch.float16
            )
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                px = np.nan_to_num(
                    chips_256[start:end], nan=0.0, posinf=15000.0, neginf=0.0
                ).astype(np.float32)
                cube_px = (torch.from_numpy(px).to(dev) - mean_t) / std_t
                t_t = torch.from_numpy(times[start:end].astype(np.float32)).to(dev)
                ll_t = torch.from_numpy(latlons[start:end].astype(np.float32)).to(dev)

                with torch.inference_mode():
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        patches, _ = enc.to_patch_embed(cube_px, waves_t)
                        patches = enc.add_encodings(patches, t_t, ll_t, gsd_t)
                        cls_tokens = repeat(enc.cls_token, "1 1 D -> B 1 D", B=cube_px.shape[0])
                        tokens = enc.transformer(torch.cat((cls_tokens, patches), dim=1))
                    cls_e = tokens[:, 0, :].float()
                    spatial = tokens[:, 1:, :].float().reshape(cube_px.shape[0], g, g, -1)
                    out_cls[start:end] = cls_e.cpu().numpy()
                    out_ctr1[start:end] = spatial[:, 15, 15, :].cpu().numpy()
                    out_ring3[start:end] = spatial[:, ring3_mask, :].mean(dim=1).cpu().numpy()
                    out_ctr2[start:end] = spatial[:, ctr2_mask, :].mean(dim=1).cpu().numpy()

            return SubPatchEmbeddings(
                cls=out_cls,
                ctr1=out_ctr1,
                ring3=out_ring3,
                ctr1_minus_ring=(out_ctr1 - out_ring3).astype(np.float32, copy=False),
                ctr2x2=out_ctr2,
                patch_grid_shape=(g, g),
                center_patch_rc=(15, 15),
                physical_gsd_m=float(physical_gsd_m),
                upsample_factor=int(subpatch_upsample_factor),
                effective_patch_m=(8.0 * float(physical_gsd_m)) / float(subpatch_upsample_factor),
            )

        # Offline deterministic patch-token fallback: localized 32x32 ViT patch grid
        normalized = s2_profile.normalize(chips_256, auto_scale=False)
        tokens = _offline_patch_token_encode(
            normalized,
            s2_profile,
            times.astype(np.float32),
            latlons.astype(np.float32),
            embed_dim=CLAY_EMBEDDING_DIM,
        )
        return pool_subpatch_tokens(
            tokens,
            physical_gsd_m=float(physical_gsd_m),
            upsample_factor=int(subpatch_upsample_factor),
            patch_size=s2_profile.patch_size,
            grid_shape=(CLAY_CHIP_SIZE // s2_profile.patch_size, CLAY_CHIP_SIZE // s2_profile.patch_size),
            has_cls_token=True,
        )


def _deterministic_patch_embed(chips_norm: np.ndarray, *, seed: int = 101) -> np.ndarray:
    """Offline fallback: deterministic 1024-dim multi-scale spatial-spectral embedding.

    Preserves exact (N, 1024) float32 output geometry, sensitivity to center vs. context
    spectral/texture change, and strict bit-for-bit determinism for offline CI tests.
    """
    n, c, h, w = chips_norm.shape
    x = np.nan_to_num(chips_norm, nan=0.0, posinf=2.0, neginf=0.0).astype(np.float32)

    # Extract multi-scale spatial pooled descriptors: center 32x32, mid 96x96, full 256x256, 4x4 grid
    cy, cx = h // 2, w // 2
    center = x[:, :, max(0, cy - 16) : min(h, cy + 16), max(0, cx - 16) : min(w, cx + 16)]
    mid = x[:, :, max(0, cy - 48) : min(h, cy + 48), max(0, cx - 48) : min(w, cx + 48)]

    c_mean = center.mean(axis=(2, 3))
    c_std = center.std(axis=(2, 3))
    m_mean = mid.mean(axis=(2, 3))
    m_std = mid.std(axis=(2, 3))
    f_mean = x.mean(axis=(2, 3))
    f_std = x.std(axis=(2, 3))

    # Gradient energy in center & full chip
    gx = np.abs(np.diff(center, axis=3, prepend=center[:, :, :, :1])).mean(axis=(2, 3))
    gy = np.abs(np.diff(center, axis=2, prepend=center[:, :, :1, :])).mean(axis=(2, 3))

    # 4x4 coarse grid means -> (N, C*16)
    gh = max(1, h // 4)
    gw = max(1, w // 4)
    grid = x[:, :, : gh * 4, : gw * 4].reshape(n, c, 4, gh, 4, gw).mean(axis=(3, 5)).reshape(n, c * 16)

    raw_feat = np.concatenate([c_mean, c_std, m_mean, m_std, f_mean, f_std, gx, gy, grid], axis=1)
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((raw_feat.shape[1], CLAY_EMBEDDING_DIM)).astype(np.float32)
    proj /= math.sqrt(float(raw_feat.shape[1]))
    emb = raw_feat @ proj
    return emb.astype(np.float32)


def compute_naip_chip_radiometrics(
    pre_chip_bgrn: np.ndarray,
    post_chip_bgrn: np.ndarray,
    *,
    inner_px: int = 32,
    outer_px: int = 96,
) -> tuple[float, float, float, float, float, float, float]:
    """Compute roof-center (inner 32x32 = 19.2m) + Zone 0/1 defensible-space ring (10-30m) features.

    Returns:
        (naip_dnir, naip_dndvi, naip_rgb_l1, naip_texture_shift,
         naip_ring_dnir, naip_ring_dndvi, naip_ring_rgb_l1)
    """
    _, h, w = pre_chip_bgrn.shape
    half = min(inner_px // 2, h // 2, w // 2)
    r0, r1 = h // 2 - half, h // 2 + half
    c0, c1 = w // 2 - half, w // 2 + half

    pre = pre_chip_bgrn[:, r0:r1, c0:c1].astype(np.float32) / 255.0
    post = post_chip_bgrn[:, r0:r1, c0:c1].astype(np.float32) / 255.0

    # Band indices: 0=red, 1=green, 2=blue, 3=nir (exact NAIP COG band order)
    pre_red, pre_nir = pre[0], pre[3]
    post_red, post_nir = post[0], post[3]

    naip_dnir = float(np.mean(pre_nir) - np.mean(post_nir))

    pre_ndvi = (pre_nir - pre_red) / np.maximum(pre_nir + pre_red, 1e-5)
    post_ndvi = (post_nir - post_red) / np.maximum(post_nir + post_red, 1e-5)
    naip_dndvi = float(np.mean(pre_ndvi) - np.mean(post_ndvi))

    naip_rgb_l1 = float(np.mean(np.abs(post[:3] - pre[:3])))

    # Grayscale spatial gradient magnitude shift (pre - post): sharp roofs -> flat ash/cleared pads
    pre_gray = 0.299 * pre[0] + 0.587 * pre[1] + 0.114 * pre[2]
    post_gray = 0.299 * post[0] + 0.587 * post[1] + 0.114 * post[2]

    def _grad_energy(g: np.ndarray) -> float:
        gy = np.diff(g, axis=0, prepend=g[:1, :])
        gx = np.diff(g, axis=1, prepend=g[:, :1])
        return float(np.mean(np.sqrt(gx * gx + gy * gy)))

    naip_texture_shift = _grad_energy(pre_gray) - _grad_energy(post_gray)

    # Zone 0/1 defensible-space annular ring (~10 m to 29 m around structure center)
    ohalf = min(outer_px // 2, h // 2, w // 2)
    or0, or1 = h // 2 - ohalf, h // 2 + ohalf
    oc0, oc1 = w // 2 - ohalf, w // 2 + ohalf
    pre_out = pre_chip_bgrn[:, or0:or1, oc0:oc1].astype(np.float32) / 255.0
    post_out = post_chip_bgrn[:, or0:or1, oc0:oc1].astype(np.float32) / 255.0
    ring_mask = np.ones((or1 - or0, oc1 - oc0), dtype=bool)
    ir0 = max(0, r0 - or0)
    ir1 = min(or1 - or0, r1 - or0)
    ic0 = max(0, c0 - oc0)
    ic1 = min(oc1 - oc0, c1 - oc0)
    ring_mask[ir0:ir1, ic0:ic1] = False
    if np.any(ring_mask):
        r_pre_nir = pre_out[3][ring_mask]
        r_post_nir = post_out[3][ring_mask]
        r_pre_red = pre_out[0][ring_mask]
        r_post_red = post_out[0][ring_mask]
        naip_ring_dnir = float(np.mean(r_pre_nir) - np.mean(r_post_nir))
        r_pre_ndvi = (r_pre_nir - r_pre_red) / np.maximum(r_pre_nir + r_pre_red, 1e-5)
        r_post_ndvi = (r_post_nir - r_post_red) / np.maximum(r_post_nir + r_post_red, 1e-5)
        naip_ring_dndvi = float(np.mean(r_pre_ndvi) - np.mean(r_post_ndvi))
        naip_ring_rgb_l1 = float(np.mean(np.abs(post_out[:3][:, ring_mask] - pre_out[:3][:, ring_mask])))
    else:
        naip_ring_dnir = naip_dnir
        naip_ring_dndvi = naip_dndvi
        naip_ring_rgb_l1 = naip_rgb_l1

    return (
        naip_dnir,
        naip_dndvi,
        naip_rgb_l1,
        naip_texture_shift,
        naip_ring_dnir,
        naip_ring_dndvi,
        naip_ring_rgb_l1,
    )


def _extract_chips_from_naip_tiles(
    lons: np.ndarray,
    lats: np.ndarray,
    tile_entries: list[dict[str, Any]],
    *,
    signer: PlanetaryComputerSigner | None = None,
    chip_size: int = CLAY_CHIP_SIZE,
    collection: str = "naip",
    max_download_workers: int = 10,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract (N, 4, 256, 256) uint8 [R,G,B,NIR] chips from NAIP COGs using concurrent tile downloads."""
    import subprocess
    import tempfile
    import threading

    n = len(lons)
    chips = np.zeros((n, 4, chip_size, chip_size), dtype=np.uint8)
    valid = np.zeros(n, dtype=bool)
    half = chip_size // 2
    lock = threading.Lock()

    # Pre-warm SAS token once on main thread
    if signer is not None:
        signer.get_token(collection)

    # Pre-filter candidate tiles that overlap at least 1 structure
    active_entries: list[tuple[int, dict[str, Any], np.ndarray]] = []
    for ti, entry in enumerate(tile_entries):
        bbox = entry.get("bbox")
        if bbox is not None and len(bbox) == 4:
            b_minx, b_miny, b_maxx, b_maxy = map(float, bbox)
            cand_mask = (
                (lons >= b_minx - 0.003)
                & (lons <= b_maxx + 0.003)
                & (lats >= b_miny - 0.003)
                & (lats <= b_maxy + 0.003)
            )
            if not np.any(cand_mask):
                continue
            cand_idx = np.flatnonzero(cand_mask)
        else:
            cand_idx = np.arange(n)
        active_entries.append((ti, entry, cand_idx))

    tiles_used_count = [0]

    def _process_one_tile(item: tuple[int, dict[str, Any], np.ndarray]) -> None:
        ti, entry, cand_idx = item
        t_tile0 = time.perf_counter()
        href = str(entry["href"])
        signed = signer.sign_url(href, collection) if signer is not None else href
        tmp_tif: Path | None = None
        try:
            with hardened_gdal_env():
                with rasterio.open(signed) as src:
                    tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                    xs, ys = tf.transform(lons[cand_idx], lats[cand_idx])
                    rows_f, cols_f = rasterio.transform.rowcol(src.transform, xs, ys, op=round)
                    rows_arr = np.asarray(rows_f, dtype=np.int64)
                    cols_arr = np.asarray(cols_f, dtype=np.int64)

                    in_tile = (
                        (rows_arr >= -half)
                        & (rows_arr < src.height + half)
                        & (cols_arr >= -half)
                        & (cols_arr < src.width + half)
                    )
                    if not np.any(in_tile):
                        return

                    hit_indices = cand_idx[in_tile]
                    hit_rows = rows_arr[in_tile]
                    hit_cols = cols_arr[in_tile]
                    band_indices = (1, 2, 3, 4) if src.count >= 4 else (1, 2, 3, 1)

                    if len(hit_indices) <= 20:
                        # Sparse tile: fast direct range reads without downloading full COG
                        local_patches = []
                        for idx, rr, cc in zip(hit_indices, hit_rows, hit_cols):
                            win = Window(cc - half, rr - half, chip_size, chip_size)
                            patch = src.read(band_indices, window=win, boundless=True, fill_value=0)
                            local_patches.append((idx, patch))
                    else:
                        local_patches = []

                if len(hit_indices) > 20 and signed.startswith("https://"):
                    tmp_tif = Path(tempfile.gettempdir()) / f"naip_tile_{ti}_{os.getpid()}.tif"
                    subprocess.run(
                        [
                            "curl",
                            "-fsS",
                            "--max-redirs",
                            "0",
                            "--retry",
                            "3",
                            "-o",
                            str(tmp_tif),
                            signed,
                        ],
                        check=True,
                    )
                    with rasterio.open(tmp_tif) as local_src:
                        for idx, rr, cc in zip(hit_indices, hit_rows, hit_cols):
                            win = Window(cc - half, rr - half, chip_size, chip_size)
                            patch = local_src.read(
                                band_indices, window=win, boundless=True, fill_value=0
                            )
                            local_patches.append((idx, patch))
                elif len(hit_indices) > 20:
                    # Local non-https file
                    with rasterio.open(signed) as local_src:
                        for idx, rr, cc in zip(hit_indices, hit_rows, hit_cols):
                            win = Window(cc - half, rr - half, chip_size, chip_size)
                            patch = local_src.read(
                                band_indices, window=win, boundless=True, fill_value=0
                            )
                            local_patches.append((idx, patch))

            with lock:
                tiles_used_count[0] += 1
                t_num = tiles_used_count[0]
                for idx, patch in local_patches:
                    dst_slice = chips[idx]
                    empty = np.all(dst_slice == 0, axis=0)
                    if np.any(empty):
                        dst_slice[:, empty] = patch[:, empty]
                        if np.any(patch > 0):
                            valid[idx] = True
            print(
                f"[naip-io] tile #{t_num}/{len(active_entries)} ({entry.get('id', '?')}): "
                f"{len(hit_indices)} structs in {time.perf_counter() - t_tile0:.1f}s",
                flush=True,
            )
        finally:
            if tmp_tif is not None and tmp_tif.is_file():
                tmp_tif.unlink()

    t_all0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, min(max_download_workers, len(active_entries)))) as pool:
        list(pool.map(_process_one_tile, active_entries))
    print(
        f"[naip-io] Finished {tiles_used_count[0]} tiles ({int(np.sum(valid))}/{n} valid) "
        f"in {time.perf_counter() - t_all0:.1f}s",
        flush=True,
    )
    return chips, valid, tiles_used_count[0]


def extract_naip_structure_features(
    lons: np.ndarray,
    lats: np.ndarray,
    *,
    pre_tiles: list[dict[str, Any]],
    post_tiles: list[dict[str, Any]],
    encoder: MultiSensorClayEncoder,
    pre_datetime: str = "2020-05-27T18:00:00Z",
    post_datetime: str = "2022-05-19T18:00:00Z",
    signer: PlanetaryComputerSigner | None = None,
    batch_size: int = 16,
    pre_chips_override: np.ndarray | None = None,
    post_chips_override: np.ndarray | None = None,
    dofa_encoder: Any = None,
) -> NaipStructureFeatures:
    """Extract 0.6 m 4-band NAIP Clay v1.5 (and optional DOFA-Large) embeddings + radiometrics."""
    lons_arr = np.asarray(lons, dtype=np.float64)
    lats_arr = np.asarray(lats, dtype=np.float64)
    n = len(lons_arr)

    if pre_chips_override is not None and post_chips_override is not None:
        pre_chips = np.asarray(pre_chips_override, dtype=np.uint8)
        post_chips = np.asarray(post_chips_override, dtype=np.uint8)
        pre_valid = np.any(pre_chips > 0, axis=(1, 2, 3))
        post_valid = np.any(post_chips > 0, axis=(1, 2, 3))
        n_pre_tiles = 1
        n_post_tiles = 1
    else:
        pre_chips, pre_valid, n_pre_tiles = _extract_chips_from_naip_tiles(
            lons_arr, lats_arr, pre_tiles, signer=signer
        )
        post_chips, post_valid, n_post_tiles = _extract_chips_from_naip_tiles(
            lons_arr, lats_arr, post_tiles, signer=signer
        )

    naip_valid = pre_valid & post_valid

    # Build per-structure time and location encodings for Clay v1.5
    t_pre = np.repeat(encode_clay_time(pre_datetime)[None, :], n, axis=0)
    t_post = np.repeat(encode_clay_time(post_datetime)[None, :], n, axis=0)
    latlons = np.stack(
        [encode_clay_location(float(la), float(lo)) for la, lo in zip(lats_arr, lons_arr)],
        axis=0,
    ).astype(np.float32)

    # Encode pre & post 256x256 @ 0.6m chips through Clay v1.5 (CLS + Roof + Zone 0/1 + Neighborhood!)
    emb_pre, emb_roof_pre, emb_ring_pre, emb_nbhd_pre = encoder.encode_naip_chips_multiring(
        pre_chips.astype(np.float32), t_pre, latlons, gsd=NAIP_GSD_M, batch_size=batch_size
    )
    emb_post, emb_roof_post, emb_ring_post, emb_nbhd_post = encoder.encode_naip_chips_multiring(
        post_chips.astype(np.float32), t_post, latlons, gsd=NAIP_GSD_M, batch_size=batch_size
    )

    def _cos_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6)
        bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-6)
        return np.clip(1.0 - np.sum(an * bn, axis=1), 0.0, 2.0).astype(np.float32)

    cos_dist = _cos_dist(emb_pre, emb_post)
    roof_cos_dist = _cos_dist(emb_roof_pre, emb_roof_post)
    ring_cos_dist = _cos_dist(emb_ring_pre, emb_ring_post)
    nbhd_cos_dist = _cos_dist(emb_nbhd_pre, emb_nbhd_post)
    l2_diff = np.linalg.norm(emb_roof_post - emb_roof_pre, axis=1).astype(np.float32)

    # Optional second independent foundation model (DOFA-Large, MIT/CC-BY-4.0) on same NAIP chips!
    dofa_cos: np.ndarray | None = None
    dofa_roof_cos: np.ndarray | None = None
    dofa_roof_pre: np.ndarray | None = None
    dofa_roof_diff: np.ndarray | None = None
    if dofa_encoder is not None and getattr(dofa_encoder, "available", False):
        dg_pre, dr_pre = dofa_encoder.encode_naip_chips(pre_chips, batch_size=max(16, batch_size))
        dg_post, dr_post = dofa_encoder.encode_naip_chips(post_chips, batch_size=max(16, batch_size))
        dofa_cos = _cos_dist(dg_pre, dg_post)
        dofa_roof_cos = _cos_dist(dr_pre, dr_post)
        dofa_roof_pre = dr_pre.astype(np.float32)
        dofa_roof_diff = (dr_post - dr_pre).astype(np.float32)

    # Radiometric & texture shifts on inner 32x32 px (19.2 m) + Zone 0/1 defensible-space ring
    naip_dnir = np.zeros(n, dtype=np.float32)
    naip_dndvi = np.zeros(n, dtype=np.float32)
    naip_rgb_l1 = np.zeros(n, dtype=np.float32)
    naip_texture_shift = np.zeros(n, dtype=np.float32)
    naip_ring_dnir = np.zeros(n, dtype=np.float32)
    naip_ring_dndvi = np.zeros(n, dtype=np.float32)
    naip_ring_rgb_l1 = np.zeros(n, dtype=np.float32)

    for i in range(n):
        if naip_valid[i]:
            (
                dnir,
                dndvi,
                rgb_l1,
                tex,
                r_dnir,
                r_dndvi,
                r_rgb_l1,
            ) = compute_naip_chip_radiometrics(pre_chips[i], post_chips[i])
            naip_dnir[i] = dnir
            naip_dndvi[i] = dndvi
            naip_rgb_l1[i] = rgb_l1
            naip_texture_shift[i] = tex
            naip_ring_dnir[i] = r_dnir
            naip_ring_dndvi[i] = r_dndvi
            naip_ring_rgb_l1[i] = r_rgb_l1

    return NaipStructureFeatures(
        emb_pre=emb_pre,
        emb_post=emb_post,
        emb_roof_pre=emb_roof_pre,
        emb_roof_post=emb_roof_post,
        emb_ring_pre=emb_ring_pre,
        emb_nbhd_pre=emb_nbhd_pre,
        clay_naip_cos_dist=cos_dist,
        clay_naip_roof_cos_dist=roof_cos_dist,
        clay_naip_ring_cos_dist=ring_cos_dist,
        clay_naip_nbhd_cos_dist=nbhd_cos_dist,
        clay_naip_l2_diff=l2_diff,
        naip_dnir=naip_dnir,
        naip_dndvi=naip_dndvi,
        naip_rgb_l1=naip_rgb_l1,
        naip_texture_shift=naip_texture_shift,
        naip_ring_dnir=naip_ring_dnir,
        naip_ring_dndvi=naip_ring_dndvi,
        naip_ring_rgb_l1=naip_ring_rgb_l1,
        naip_valid=naip_valid,
        n_pre_tiles_used=n_pre_tiles,
        n_post_tiles_used=n_post_tiles,
        dofa_naip_cos_dist=dofa_cos,
        dofa_naip_roof_cos_dist=dofa_roof_cos,
        dofa_emb_roof_pre=dofa_roof_pre,
        dofa_emb_roof_diff=dofa_roof_diff,
    )


def render_naip_ortho_jpeg(
    tile_entries: list[dict[str, Any]],
    *,
    bounds_wgs84: tuple[float, float, float, float],
    out_path: Path,
    size_px: int = 3072,
    signer: PlanetaryComputerSigner | None = None,
    collection: str = "naip",
    quality: int = 90,
) -> dict[str, Any]:
    """Render a crisp RGB JPEG ortho mosaic over a WGS84 bounding box from 0.6 m NAIP COGs."""
    min_lon, min_lat, max_lon, max_lat = map(float, bounds_wgs84)
    # Compute output height preserving geographic aspect ratio at mid-latitude
    mid_lat = 0.5 * (min_lat + max_lat)
    aspect = ((max_lon - min_lon) * math.cos(math.radians(mid_lat))) / max(max_lat - min_lat, 1e-6)
    if aspect >= 1.0:
        width = int(size_px)
        height = max(256, int(round(size_px / aspect)))
    else:
        height = int(size_px)
        width = max(256, int(round(size_px * aspect)))

    dst_transform = Affine(
        (max_lon - min_lon) / width,
        0.0,
        min_lon,
        0.0,
        -(max_lat - min_lat) / height,
        max_lat,
    )
    mosaic = np.zeros((3, height, width), dtype=np.uint8)
    # Use GDAL overview-aware nearest/average downsampled reads (10x faster over HTTPS COGs!)
    # since 3072 px across ~11 km is ~3.5 m/px (~6x coarser than 0.6 m native NAIP -> hits COG overview 4x/8x!)
    matching_entries = [
        e
        for e in tile_entries
        if not (
            e.get("bbox")
            and len(e["bbox"]) == 4
            and (
                e["bbox"][2] < min_lon
                or e["bbox"][0] > max_lon
                or e["bbox"][3] < min_lat
                or e["bbox"][1] > max_lat
            )
        )
    ]

    with hardened_gdal_env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for entry in matching_entries:
            href = str(entry["href"])
            signed = signer.sign_url(href, collection) if signer is not None else href
            with rasterio.open(signed) as src:
                sb = transform_bounds("EPSG:4326", src.crs, min_lon, min_lat, max_lon, max_lat)
                win = from_bounds(*sb, transform=src.transform)
                win = win.round_offsets().round_lengths().intersection(
                    Window(0, 0, src.width, src.height)
                )
                if win.width <= 0 or win.height <= 0:
                    continue
                # Compute proportional target pixel dims for this tile's overlap so GDAL reads COG overviews!
                tile_w_deg = min(max_lon, float(entry["bbox"][2])) - max(min_lon, float(entry["bbox"][0])) if entry.get("bbox") else (max_lon - min_lon)
                tile_h_deg = min(max_lat, float(entry["bbox"][3])) - max(min_lat, float(entry["bbox"][1])) if entry.get("bbox") else (max_lat - min_lat)
                out_w = max(64, min(int(win.width), int(round(width * max(0.05, tile_w_deg / max(max_lon - min_lon, 1e-6)))) + 16))
                out_h = max(64, min(int(win.height), int(round(height * max(0.05, tile_h_deg / max(max_lat - min_lat, 1e-6)))) + 16))
                src_rgb = src.read(
                    (1, 2, 3),
                    window=win,
                    out_shape=(3, out_h, out_w),
                    resampling=Resampling.average,
                )
                src_win_tf = rasterio.windows.transform(win, src.transform)
                scaled_tf = src_win_tf * Affine.scale(win.width / out_w, win.height / out_h)

                warped = np.zeros((3, height, width), dtype=np.uint8)
                for b in range(3):
                    reproject(
                        source=src_rgb[b],
                        destination=warped[b],
                        src_transform=scaled_tf,
                        src_crs=src.crs,
                        src_nodata=0,
                        dst_transform=dst_transform,
                        dst_crs="EPSG:4326",
                        dst_nodata=0,
                        resampling=Resampling.bilinear,
                    )
                empty = np.all(mosaic == 0, axis=0)
                has_data = np.any(warped > 0, axis=0)
                fill = empty & has_data
                mosaic[:, fill] = warped[:, fill]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_rgb_jpeg(mosaic, out_path, quality=quality)

    valid_pct = round(100.0 * float(np.mean(np.any(mosaic > 0, axis=0))), 2)
    return {
        "path": str(out_path),
        "width": width,
        "height": height,
        "bounds_wgs84": [min_lon, min_lat, max_lon, max_lat],
        "valid_pct": valid_pct,
        "size_bytes": out_path.stat().st_size,
    }


def _write_rgb_jpeg(rgb_chw: np.ndarray, out_path: Path, *, quality: int = 90) -> None:
    """Write (3, H, W) uint8 RGB array to JPEG via PIL if installed, else GDAL/rasterio JPEG."""
    try:
        from PIL import Image  # type: ignore[import-not-found]

        img = Image.fromarray(np.transpose(rgb_chw, (1, 2, 0)), mode="RGB")
        img.save(out_path, format="JPEG", quality=quality, optimize=True)
        return
    except ImportError:
        pass

    _, h, w = rgb_chw.shape
    with rasterio.open(
        out_path,
        "w",
        driver="JPEG",
        height=h,
        width=w,
        count=3,
        dtype="uint8",
        quality=quality,
    ) as dst:
        dst.write(rgb_chw)
    # Clean up GDAL aux XML sidecar if emitted alongside JPEG
    aux_xml = Path(f"{out_path}.aux.xml")
    if aux_xml.is_file():
        aux_xml.unlink()


def parallel_sign_urls(
    urls: list[str],
    collection: str,
    signer: PlanetaryComputerSigner,
    *,
    max_workers: int = 4,
) -> list[str]:
    """Batch-sign Planetary Computer URLs cleanly."""
    signer.get_token(collection)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(lambda u: signer.sign_url(u, collection), urls))
