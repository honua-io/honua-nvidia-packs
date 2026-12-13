"""Unified multi-sensor Clay v1.5 adapter with dual-ring spatial-token pooling.

Solves RS-06: upstream NVIDIA GeoNeMo ``ClayEncoder`` hardcodes 10-band Sentinel-2 L2A
normalization/wavelengths and raises ``ValueError("PIXELS must have shape [B,10,256,256]")``
on 4-band 0.6 m NAIP uint8 or 2-band 10 m Sentinel-1 SAR dB chips.

This module provides a single clean interface (``ClayMultiSensorEncoder``) that:
  - Routes 10-band Sentinel-2 L2A CLS embeddings through unmodified GeoNeMo
    ``geonemo.packs.clay.encoder.ClayEncoder`` (preserving official ``SPACE_ID``).
  - Routes 4-band 0.6 m NAIP (``R,G,B,NIR`` uint8 0..255 scale) and 2-band 10 m
    Sentinel-1 SAR (``VV,VH`` dB scale), plus any spatial-token / dual-ring
    extraction across all sensors, through ``claymodel`` ``EmbeddingEncoder`` on the
    exact same SHA-256-verified ``clay-v1.5.ckpt``.
  - Implements CAL FIRE PRC 4291 / AB 3074-aligned **Dual-Ring Spatial-Token Pooling**
    (``roof_core`` <= 10 m, ``defensible_ring`` 10–30 m, ``neighborhood_ring`` 30–65 m)
    over the ``32x32`` ViT patch grid (``4.8 m x 4.8 m`` per token on 0.6 m NAIP) in
    the exact same forward pass (zero extra GPU inference cost).
  - Falls back deterministically to an offline patch-token encoder when no checkpoint
    or GPU packages are installed, reporting exact backend & ``weights_sha256`` honestly.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from .geonemo_subpatch import (
    DEFAULT_CLAY_CHIP_SIZE,
    DEFAULT_CLAY_PATCH_SIZE,
    DEFAULT_GEONEMO_HARDWARE_PREFERENCE,
    DEFAULT_PLACEBO_SHIFT_M,
    DEFAULT_SUBPATCH_CROP_SIZE,
    DEFAULT_SUBPATCH_UPSAMPLE_FACTOR,
    S2_BLUE_DARK_PIXEL_WARNING_DN,
    S2_BOA_OFFSET_DN,
    S2_BOA_OFFSET_REFLECTANCE,
    S2_PB04_BASELINE,
    S2_PHYSICAL_GSD_M,
    T4_TO_AMPERE_SPEEDUP,
    VIT_CENTER_PATCH_GEOMETRIC_PX,
    VIT_CENTER_PATCH_RC,
    GeoNeMoHardwarePreference,
    S2BoaAudit,
    SubPatchEmbeddings,
    TokenPoolingMode,
    UnsupportedGpuPrecisionError,
    apply_spatial_shift_placebo,
    assess_bf16_hardware,
    build_subpatch_token_masks,
    compute_subpixel_grid_coords,
    cosine_distance_rows,
    detect_s2_processing_baseline,
    extract_subpatch_crops,
    harmonize_s2_boa_reflectance,
    needs_s2_boa_offset_subtraction,
    pool_subpatch_tokens,
    resolve_token_pooling_mode,
    upsample_subpatch_chips,
)
from .weights import verify_checkpoint_sha256


class SensorKind(str, Enum):
    """Canonical EO sensors supported by ``ClayMultiSensorEncoder``."""

    SENTINEL2 = "sentinel2"
    NAIP = "naip"
    SENTINEL1 = "sentinel1"


@dataclass(frozen=True)
class SensorProfile:
    """Official Clay v1.5 radiometry, wavelength, and GSD profile for a sensor."""

    kind: SensorKind
    band_names: tuple[str, ...]
    gsd_m: float
    waves_um: tuple[float, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]
    value_scale: str
    patch_size: int = 8

    @property
    def num_bands(self) -> int:
        return len(self.band_names)

    def normalize(self, chips: np.ndarray, *, auto_scale: bool = False) -> np.ndarray:
        """Standardize ``[B, C, H, W]`` chips using this sensor's official Clay v1.5 stats."""
        arr = np.asarray(chips, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[1] != self.num_bands:
            raise ValueError(
                f"Sensor {self.kind.value!r} requires [B, {self.num_bands}, H, W] chips; "
                f"got shape {arr.shape}."
            )
        if auto_scale and self.kind is SensorKind.SENTINEL2:
            # Promote [0, 1] surface reflectance to 10000x BOA when caller requests auto_scale.
            finite = arr[np.isfinite(arr)]
            if finite.size > 0 and float(np.nanpercentile(finite, 99)) <= 2.5:
                arr = arr * 10000.0
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        mean = np.asarray(self.mean, dtype=np.float32).reshape(1, self.num_bands, 1, 1)
        std = np.asarray(self.std, dtype=np.float32).reshape(1, self.num_bands, 1, 1)
        return (arr - mean) / std


# Official Clay v1.5 metadata profiles (verified against GeoNeMo `packs/clay/profile.py`
# and `Clay-foundation/model/configs/metadata.yaml`).
CLAY_SENSOR_PROFILES: dict[SensorKind, SensorProfile] = {
    SensorKind.SENTINEL2: SensorProfile(
        kind=SensorKind.SENTINEL2,
        band_names=(
            "blue",
            "green",
            "red",
            "rededge1",
            "rededge2",
            "rededge3",
            "nir",
            "nir08",
            "swir16",
            "swir22",
        ),
        gsd_m=10.0,
        waves_um=(0.493, 0.560, 0.665, 0.704, 0.740, 0.783, 0.842, 0.865, 1.610, 2.190),
        mean=(1105.0, 1355.0, 1552.0, 1887.0, 2422.0, 2630.0, 2743.0, 2785.0, 2388.0, 1835.0),
        std=(1809.0, 1757.0, 1888.0, 1870.0, 1877.0, 1897.0, 1889.0, 1865.0, 1454.0, 1347.0),
        value_scale="boa_10000",
    ),
    SensorKind.NAIP: SensorProfile(
        kind=SensorKind.NAIP,
        band_names=("red", "green", "blue", "nir"),
        gsd_m=0.6,
        waves_um=(0.65, 0.56, 0.48, 0.842),
        mean=(110.16, 115.41, 98.15, 139.04),
        std=(47.23, 39.82, 35.43, 49.86),
        value_scale="uint8_255",
    ),
    SensorKind.SENTINEL1: SensorProfile(
        kind=SensorKind.SENTINEL1,
        band_names=("vv", "vh"),
        gsd_m=10.0,
        waves_um=(3.5, 4.0),
        mean=(-12.113, -18.673),
        std=(8.314, 8.017),
        value_scale="sar_db",
    ),
}

_SENSOR_ALIASES: dict[str, SensorKind] = {
    "s2": SensorKind.SENTINEL2,
    "sentinel2": SensorKind.SENTINEL2,
    "sentinel-2": SensorKind.SENTINEL2,
    "sentinel-2-l2a": SensorKind.SENTINEL2,
    "naip": SensorKind.NAIP,
    "naip_06m": SensorKind.NAIP,
    "s1": SensorKind.SENTINEL1,
    "sentinel1": SensorKind.SENTINEL1,
    "sentinel-1": SensorKind.SENTINEL1,
    "sentinel-1-rtc": SensorKind.SENTINEL1,
}


def resolve_sensor_profile(sensor: str | SensorKind) -> SensorProfile:
    """Resolve a sensor name or enum to its canonical ``SensorProfile``."""
    if isinstance(sensor, SensorKind):
        return CLAY_SENSOR_PROFILES[sensor]
    key = str(sensor).strip().lower()
    if key not in _SENSOR_ALIASES:
        supported = ", ".join(sorted(k.value for k in CLAY_SENSOR_PROFILES))
        raise ValueError(f"Unsupported Clay sensor {sensor!r}; expected one of: {supported}.")
    return CLAY_SENSOR_PROFILES[_SENSOR_ALIASES[key]]


@dataclass(frozen=True)
class DualRingPoolingConfig:
    """Concentric ring radii (in meters) for ViT spatial-token pooling."""

    roof_radius_m: float = 10.0
    defensible_radius_m: float = 30.0
    neighborhood_radius_m: float = 65.0

    def __post_init__(self) -> None:
        if not (0.0 < self.roof_radius_m < self.defensible_radius_m < self.neighborhood_radius_m):
            raise ValueError(
                "Dual-ring radii must satisfy 0 < roof_radius_m < defensible_radius_m "
                f"< neighborhood_radius_m; got {self}."
            )


@dataclass(frozen=True)
class DualRingEmbedding:
    """Multi-scale pooled embeddings from a single Clay v1.5 ViT forward pass."""

    cls: np.ndarray
    roof_core: np.ndarray
    defensible_ring: np.ndarray
    neighborhood_ring: np.ndarray
    patch_grid_shape: tuple[int, int]
    token_counts: dict[str, int]

    def concatenated(self) -> np.ndarray:
        """Return ``[B, 4 * D]`` concatenation of ``[cls, roof_core, defensible_ring, neighborhood_ring]``."""
        return np.concatenate(
            [self.cls, self.roof_core, self.defensible_ring, self.neighborhood_ring],
            axis=-1,
        ).astype(np.float32, copy=False)

    def l2_normalized(self, eps: float = 1e-8) -> DualRingEmbedding:
        """Return a copy with each embedding head L2-normalized along the feature axis."""

        def _norm(x: np.ndarray) -> np.ndarray:
            denom = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)
            return (x / denom).astype(np.float32, copy=False)

        return DualRingEmbedding(
            cls=_norm(self.cls),
            roof_core=_norm(self.roof_core),
            defensible_ring=_norm(self.defensible_ring),
            neighborhood_ring=_norm(self.neighborhood_ring),
            patch_grid_shape=self.patch_grid_shape,
            token_counts=dict(self.token_counts),
        )


@dataclass(frozen=True)
class ClayRuntimeInfo:
    """Honest runtime & provenance summary for ``ClayMultiSensorEncoder``."""

    device: str
    weights_sha256: str
    geonemo_available: bool
    geonemo_space_id: str | None
    claymodel_available: bool
    embed_dim: int


@dataclass(frozen=True)
class ClayEncodeResult:
    """Unified output returned by ``ClayMultiSensorEncoder.encode``."""

    sensor: SensorKind
    backend: str
    cls_embeddings: np.ndarray
    spatial_tokens: np.ndarray | None = None
    dual_ring: DualRingEmbedding | None = None
    geonemo_space_id: str | None = None
    subpatch: SubPatchEmbeddings | None = None
    pooled_embeddings: np.ndarray | None = None
    boa_audit: S2BoaAudit | None = None
    hardware_info: dict[str, Any] | None = None


def encode_time_sincos(dt: str | datetime) -> np.ndarray:
    """Encode a UTC timestamp into Clay's 4-dim ``[sin(week), cos(week), sin(hour), cos(hour)]``."""
    if isinstance(dt, str):
        parsed = datetime.fromisoformat(dt.replace("Z", "+00:00"))
    else:
        parsed = dt
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)

    week = parsed.isocalendar().week
    week_rad = 2.0 * math.pi * (float(week) / 52.0)
    hour_rad = 2.0 * math.pi * (float(parsed.hour) / 24.0)
    return np.array(
        [math.sin(week_rad), math.cos(week_rad), math.sin(hour_rad), math.cos(hour_rad)],
        dtype=np.float32,
    )


def encode_latlon_sincos(lat: float, lon: float) -> np.ndarray:
    """Encode WGS84 lat/lon (degrees) into Clay's 4-dim ``[sin(lat), cos(lat), sin(lon), cos(lon)]``."""
    lat_rad = math.radians(float(lat))
    lon_rad = math.radians(float(lon))
    return np.array(
        [math.sin(lat_rad), math.cos(lat_rad), math.sin(lon_rad), math.cos(lon_rad)],
        dtype=np.float32,
    )


def build_dual_ring_masks(
    grid_h: int,
    grid_w: int,
    *,
    gsd_m: float,
    patch_size: int = 8,
    config: DualRingPoolingConfig | None = None,
) -> dict[str, np.ndarray]:
    """Compute boolean ``(grid_h, grid_w)`` masks for roof, defensible, and neighborhood rings.

    On a 256x256 0.6 m NAIP chip with ``patch_size=8`` (``32x32`` grid, ``4.8 m``/token),
    default radii ``(10 m, 30 m, 65 m)`` select:
      - ``roof_core``: center ``4x4`` tokens (~19.2 m span)
      - ``defensible_ring``: 10–30 m annulus (Zone 0/1 defensible space)
      - ``neighborhood_ring``: 30–65 m annulus (neighborhood ember context)

    For coarser sensors (e.g., 10 m Sentinel-2 where one patch token is 80 m wide),
    guarantees non-empty fallback rings via concentric grid shells so pooling never
    produces NaNs.
    """
    if grid_h < 2 or grid_w < 2:
        raise ValueError(f"Spatial token grid must be at least 2x2; got ({grid_h}, {grid_w}).")
    if gsd_m <= 0 or patch_size <= 0:
        raise ValueError(f"gsd_m and patch_size must be positive; got gsd_m={gsd_m}, patch_size={patch_size}.")

    cfg = config or DualRingPoolingConfig()
    token_m = float(gsd_m) * float(patch_size)

    ys = (np.arange(grid_h, dtype=np.float32) + 0.5 - grid_h / 2.0) * token_m
    xs = (np.arange(grid_w, dtype=np.float32) + 0.5 - grid_w / 2.0) * token_m
    dist_m = np.hypot(ys[:, None], xs[None, :])

    roof = dist_m <= cfg.roof_radius_m
    defensible = (dist_m > cfg.roof_radius_m) & (dist_m <= cfg.defensible_radius_m)
    neighborhood = (dist_m > cfg.defensible_radius_m) & (dist_m <= cfg.neighborhood_radius_m)

    # Guarantee non-empty rings on coarse-GSD grids (e.g., 10 m S2 where token_m = 80 m).
    if not np.any(roof):
        min_d = float(dist_m.min())
        roof = dist_m <= (min_d + 1e-4)
    if not np.any(defensible):
        outside_roof = dist_m[~roof]
        if outside_roof.size > 0:
            next_d = float(outside_roof.min())
            defensible = (~roof) & (dist_m <= next_d + token_m * 0.5)
        else:
            defensible = roof.copy()
    if not np.any(neighborhood):
        outside_inner = dist_m[~(roof | defensible)]
        if outside_inner.size > 0:
            neighborhood = ~(roof | defensible)
        else:
            neighborhood = defensible.copy()

    return {
        "roof_core": roof,
        "defensible_ring": defensible,
        "neighborhood_ring": neighborhood,
    }


def pool_dual_ring_tokens(
    tokens: np.ndarray,
    *,
    gsd_m: float,
    patch_size: int = 8,
    grid_shape: tuple[int, int] | None = None,
    has_cls_token: bool = True,
    config: DualRingPoolingConfig | None = None,
) -> DualRingEmbedding:
    """Pool ViT patch tokens ``[B, 1 + H_p*W_p, D]`` into CLS + 3 concentric spatial rings."""
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D tokens [B, N, D]; got shape {arr.shape}.")

    batch_size, n_tokens, dim = arr.shape
    if has_cls_token:
        if n_tokens < 5:
            raise ValueError(f"Expected at least 5 tokens (CLS + >=2x2 patches); got {n_tokens}.")
        cls_emb = arr[:, 0, :].copy()
        spatial_flat = arr[:, 1:, :]
    else:
        if n_tokens < 4:
            raise ValueError(f"Expected at least 4 spatial tokens (>=2x2); got {n_tokens}.")
        spatial_flat = arr
        cls_emb = spatial_flat.mean(axis=1)

    n_spatial = spatial_flat.shape[1]
    if grid_shape is None:
        side = int(round(math.sqrt(n_spatial)))
        if side * side != n_spatial:
            raise ValueError(
                f"Spatial token count {n_spatial} is not a square; pass explicit grid_shape=(H_p, W_p)."
            )
        grid_h, grid_w = side, side
    else:
        grid_h, grid_w = grid_shape
        if grid_h * grid_w != n_spatial:
            raise ValueError(
                f"grid_shape={grid_shape} does not match {n_spatial} spatial tokens."
            )

    grid = spatial_flat.reshape(batch_size, grid_h, grid_w, dim)
    masks = build_dual_ring_masks(
        grid_h,
        grid_w,
        gsd_m=gsd_m,
        patch_size=patch_size,
        config=config,
    )

    roof_emb = grid[:, masks["roof_core"], :].mean(axis=1)
    defensible_emb = grid[:, masks["defensible_ring"], :].mean(axis=1)
    neighborhood_emb = grid[:, masks["neighborhood_ring"], :].mean(axis=1)

    return DualRingEmbedding(
        cls=cls_emb.astype(np.float32, copy=False),
        roof_core=roof_emb.astype(np.float32, copy=False),
        defensible_ring=defensible_emb.astype(np.float32, copy=False),
        neighborhood_ring=neighborhood_emb.astype(np.float32, copy=False),
        patch_grid_shape=(grid_h, grid_w),
        token_counts={name: int(mask.sum()) for name, mask in masks.items()},
    )


def _offline_patch_token_encode(
    normalized_chips: np.ndarray,
    profile: SensorProfile,
    time_vec: np.ndarray,
    latlon_vec: np.ndarray,
    *,
    embed_dim: int = 1024,
) -> np.ndarray:
    """Deterministic NumPy patch-token encoder for offline tests without Clay checkpoint."""
    batch_size, channels, h, w = normalized_chips.shape
    p = profile.patch_size
    if h % p != 0 or w % p != 0:
        raise ValueError(
            f"Chip spatial dimensions ({h}, {w}) must be divisible by patch_size={p}."
        )
    gh, gw = h // p, w // p
    # Reshape to [B, gh, gw, C, p, p] and compute per-patch mean & std features.
    reshaped = normalized_chips.reshape(batch_size, channels, gh, p, gw, p)
    patches = reshaped.transpose(0, 2, 4, 1, 3, 5).reshape(batch_size, gh * gw, channels, p * p)
    patch_mean = patches.mean(axis=-1)  # [B, N, C]
    patch_std = patches.std(axis=-1)  # [B, N, C]
    patch_max = patches.max(axis=-1)  # [B, N, C]
    raw_feat = np.concatenate([patch_mean, patch_std, patch_max], axis=-1)  # [B, N, 3C]

    # Condition on wavelength + time + location via deterministic orthogonal-ish projection.
    meta = np.concatenate([time_vec, latlon_vec], axis=-1)  # [B, 8]
    meta_expanded = np.broadcast_to(meta[:, None, :], (batch_size, gh * gw, 8))
    combined = np.concatenate([raw_feat, meta_expanded], axis=-1).astype(np.float32)

    seed = abs(hash((profile.kind.value, channels, embed_dim))) % (2**32)
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((combined.shape[-1], embed_dim)).astype(np.float32)
    proj /= math.sqrt(float(combined.shape[-1]))

    spatial_tokens = np.tanh(combined @ proj)  # [B, N, embed_dim]
    cls_token = spatial_tokens.mean(axis=1, keepdims=True)  # [B, 1, embed_dim]
    return np.concatenate([cls_token, spatial_tokens], axis=1).astype(np.float32, copy=False)


class ClayMultiSensorEncoder:
    """Unified multi-sensor Clay v1.5 encoder wrapping GeoNeMo + ``claymodel``."""

    def __init__(
        self,
        *,
        weights_path: str | Path | None = None,
        expected_sha256: str | None = None,
        require_verified: bool = True,
        device: str | None = None,
        embed_dim: int = 1024,
        geonemo_encoder_factory: Callable[[Path, str], Any] | None = None,
        claymodel_encoder_factory: Callable[[Path, str], Any] | None = None,
    ) -> None:
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive; got {embed_dim}.")

        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.embed_dim = int(embed_dim)
        self.weights_sha256 = "no-local-checkpoint-offline-patch-encoder"
        self.geonemo_space_id: str | None = None
        self._geonemo_encoder: Any = None
        self._claymodel_encoder: Any = None
        self._torch: Any = None
        self._device = device or self._detect_device()

        if self.weights_path is not None:
            if require_verified:
                self.weights_sha256 = verify_checkpoint_sha256(self.weights_path, expected_sha256)
            else:
                if not self.weights_path.is_file():
                    raise FileNotFoundError(f"Model checkpoint file does not exist: {self.weights_path}")
                from .provenance import sha256_file

                self.weights_sha256 = sha256_file(self.weights_path)

            self._init_backends(
                geonemo_encoder_factory=geonemo_encoder_factory,
                claymodel_encoder_factory=claymodel_encoder_factory,
            )

    def _detect_device(self) -> str:
        try:
            import torch  # type: ignore[import-not-found]

            self._torch = torch
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _init_backends(
        self,
        *,
        geonemo_encoder_factory: Callable[[Path, str], Any] | None,
        claymodel_encoder_factory: Callable[[Path, str], Any] | None,
    ) -> None:
        assert self.weights_path is not None

        # 1. GeoNeMo ClayEncoder (10-band Sentinel-2 L2A canonical CLS path)
        if geonemo_encoder_factory is not None:
            self._geonemo_encoder = geonemo_encoder_factory(self.weights_path, self._device)
            self.geonemo_space_id = getattr(
                self._geonemo_encoder,
                "space_id",
                "geonemo.clay.v1.5.s2",
            )
        else:
            try:
                from geonemo.packs.clay.encoder import ClayEncoder  # type: ignore[import-not-found]
                from geonemo.packs.clay.profile import SPACE_ID  # type: ignore[import-not-found]

                self._geonemo_encoder = ClayEncoder(self.weights_path, device=self._device)
                self.geonemo_space_id = SPACE_ID
            except ImportError:
                self._geonemo_encoder = None

        # 2. claymodel EmbeddingEncoder (multi-sensor NAIP / S1 / spatial-token path)
        if claymodel_encoder_factory is not None:
            self._claymodel_encoder = claymodel_encoder_factory(self.weights_path, self._device)
        else:
            try:
                from claymodel.finetune.embedder.factory import (  # type: ignore[import-not-found]
                    EmbeddingEncoder,
                )

                enc = EmbeddingEncoder(ckpt_path=str(self.weights_path), device=self._device)
                if hasattr(enc, "eval"):
                    enc.eval()
                self._claymodel_encoder = enc
            except ImportError:
                self._claymodel_encoder = None

    def runtime_info(self) -> ClayRuntimeInfo:
        """Return honest backend/checkpoint status for provenance logging."""
        return ClayRuntimeInfo(
            device=self._device,
            weights_sha256=self.weights_sha256,
            geonemo_available=self._geonemo_encoder is not None,
            geonemo_space_id=self.geonemo_space_id,
            claymodel_available=self._claymodel_encoder is not None,
            embed_dim=self.embed_dim,
        )

    def _prepare_batch_metadata(
        self,
        batch_size: int,
        *,
        datetimes: str | datetime | Sequence[str | datetime],
        latitudes: float | Sequence[float],
        longitudes: float | Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(datetimes, (str, datetime)):
            dt_list = [datetimes] * batch_size
        else:
            dt_list = list(datetimes)
            if len(dt_list) != batch_size:
                raise ValueError(f"Expected {batch_size} datetimes; got {len(dt_list)}.")

        if isinstance(latitudes, (int, float, np.floating, np.integer)):
            lat_list = [float(latitudes)] * batch_size
        else:
            lat_list = [float(v) for v in latitudes]
            if len(lat_list) != batch_size:
                raise ValueError(f"Expected {batch_size} latitudes; got {len(lat_list)}.")

        if isinstance(longitudes, (int, float, np.floating, np.integer)):
            lon_list = [float(longitudes)] * batch_size
        else:
            lon_list = [float(v) for v in longitudes]
            if len(lon_list) != batch_size:
                raise ValueError(f"Expected {batch_size} longitudes; got {len(lon_list)}.")

        time_arr = np.stack([encode_time_sincos(dt) for dt in dt_list], axis=0)
        latlon_arr = np.stack(
            [encode_latlon_sincos(lat, lon) for lat, lon in zip(lat_list, lon_list, strict=True)],
            axis=0,
        )
        return time_arr, latlon_arr

    def _encode_via_geonemo_s2(
        self,
        raw_chips: np.ndarray,
        time_arr: np.ndarray,
        latlon_arr: np.ndarray,
        *,
        auto_scale: bool,
        batch_size: int,
    ) -> np.ndarray:
        assert self._geonemo_encoder is not None
        scaled = np.asarray(raw_chips, dtype=np.float32)
        if auto_scale:
            finite = scaled[np.isfinite(scaled)]
            if finite.size > 0 and float(np.nanpercentile(finite, 99)) <= 2.5:
                scaled = scaled * 10000.0
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=15000.0, neginf=0.0)

        outputs: list[np.ndarray] = []
        for start in range(0, scaled.shape[0], batch_size):
            end = start + batch_size
            batch = {
                "pixels": scaled[start:end],
                "time": time_arr[start:end],
                "latlon": latlon_arr[start:end],
            }
            if hasattr(self._geonemo_encoder, "encode"):
                emb = self._geonemo_encoder.encode(batch)
            else:
                emb = self._geonemo_encoder(batch)
            if hasattr(emb, "detach"):
                emb = emb.detach().cpu().numpy()
            outputs.append(np.asarray(emb, dtype=np.float32))
        return np.concatenate(outputs, axis=0)

    def _encode_via_claymodel(
        self,
        normalized_chips: np.ndarray,
        profile: SensorProfile,
        time_arr: np.ndarray,
        latlon_arr: np.ndarray,
        *,
        batch_size: int,
    ) -> np.ndarray:
        assert self._claymodel_encoder is not None
        waves = np.asarray(profile.waves_um, dtype=np.float32)
        gsd = np.float32(profile.gsd_m)

        outputs: list[np.ndarray] = []
        for start in range(0, normalized_chips.shape[0], batch_size):
            end = start + batch_size
            if self._torch is not None:
                torch = self._torch
                datacube = {
                    "pixels": torch.from_numpy(normalized_chips[start:end]).to(self._device),
                    "time": torch.from_numpy(time_arr[start:end]).to(self._device),
                    "latlon": torch.from_numpy(latlon_arr[start:end]).to(self._device),
                    "waves": torch.from_numpy(waves).to(self._device),
                    "gsd": torch.tensor(gsd, dtype=torch.float32, device=self._device),
                }
                with torch.no_grad():
                    out = self._call_claymodel_encoder(datacube)
                if hasattr(out, "detach"):
                    out = out.detach().cpu().numpy()
            else:
                datacube = {
                    "pixels": normalized_chips[start:end],
                    "time": time_arr[start:end],
                    "latlon": latlon_arr[start:end],
                    "waves": waves,
                    "gsd": gsd,
                }
                out = self._call_claymodel_encoder(datacube)
                if hasattr(out, "detach"):
                    out = out.detach().cpu().numpy()
            outputs.append(np.asarray(out, dtype=np.float32))
        return np.concatenate(outputs, axis=0)

    def _call_claymodel_encoder(self, datacube: dict[str, Any]) -> Any:
        enc = self._claymodel_encoder
        if hasattr(enc, "encode_tokens"):
            return enc.encode_tokens(datacube)
        if hasattr(enc, "model") and hasattr(enc.model, "encoder"):
            out = enc.model.encoder(datacube)
            return out[0] if isinstance(out, tuple) else out
        out = enc(datacube)
        return out[0] if isinstance(out, tuple) else out

    def encode(
        self,
        sensor: str | SensorKind,
        chips: np.ndarray,
        *,
        datetimes: str | datetime | Sequence[str | datetime] = "2020-05-27T18:00:00Z",
        latitudes: float | Sequence[float] = 37.15,
        longitudes: float | Sequence[float] = -122.20,
        return_spatial_tokens: bool = False,
        dual_ring: bool = False,
        dual_ring_config: DualRingPoolingConfig | None = None,
        auto_scale: bool = False,
        batch_size: int = 32,
        subpatch_upsample_factor: int = 1,
        subpx_offsets: np.ndarray | None = None,
        subpatch_out_size: int = DEFAULT_CLAY_CHIP_SIZE,
        token_pooling: str | TokenPoolingMode | None = None,
        processing_baseline: float | str | None = None,
        boa_offset_applied: bool | None = None,
        stac_item: dict[str, Any] | None = None,
        require_native_bf16: bool = False,
    ) -> ClayEncodeResult:
        """Encode ``[B, C, H, W]`` (or single ``[C, H, W]``) chips for S2, NAIP, or S1 SAR.

        When ``subpatch_upsample_factor > 1`` (e.g. ``4`` for 10 m Sentinel-2 parcel triage),
        compact native crops (e.g. ``72x72``) are bilinearly upsampled on-GPU (or CPU fallback)
        via ``F.grid_sample(..., align_corners=False)`` so building centroids map to
        ``(123.5, 123.5)`` (exact center of ViT patch ``(15, 15)``) while passing the **true
        physical ``gsd_m``** (``10.0`` m for Sentinel-2) to Clay v1.5.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1; got {batch_size}.")
        if subpatch_upsample_factor < 1:
            raise ValueError(
                f"subpatch_upsample_factor must be >= 1; got {subpatch_upsample_factor}."
            )

        hw_info = assess_bf16_hardware(
            device=self._device,
            require_native_bf16=require_native_bf16,
        )
        pooling_mode = (
            resolve_token_pooling_mode(token_pooling) if token_pooling is not None else None
        )

        profile = resolve_sensor_profile(sensor)
        arr = np.asarray(chips, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        if arr.ndim != 4:
            raise ValueError(f"Expected 3D [C,H,W] or 4D [B,C,H,W] chips; got shape {arr.shape}.")
        if arr.shape[1] != profile.num_bands:
            raise ValueError(
                f"Sensor {profile.kind.value!r} requires {profile.num_bands} bands "
                f"{profile.band_names}; got {arr.shape[1]}."
            )

        boa_audit: S2BoaAudit | None = None
        if profile.kind is SensorKind.SENTINEL2 and (
            processing_baseline is not None
            or boa_offset_applied is not None
            or stac_item is not None
        ):
            harmonized = harmonize_s2_boa_reflectance(
                arr,
                processing_baseline=processing_baseline,
                boa_offset_applied=boa_offset_applied,
                stac_item=stac_item,
                scale="auto",
                return_audit=True,
            )
            assert isinstance(harmonized, tuple)
            arr, boa_audit = harmonized

        if subpatch_upsample_factor > 1:
            arr = upsample_subpatch_chips(
                arr,
                subpx_offsets=subpx_offsets,
                upsample_factor=subpatch_upsample_factor,
                out_size=subpatch_out_size,
                device=self._device,
            )

        batch_n, _, h, w = arr.shape
        if h % profile.patch_size != 0 or w % profile.patch_size != 0:
            raise ValueError(
                f"Chip height/width ({h}, {w}) must be divisible by patch_size={profile.patch_size}."
            )

        time_arr, latlon_arr = self._prepare_batch_metadata(
            batch_n,
            datetimes=datetimes,
            latitudes=latitudes,
            longitudes=longitudes,
        )

        need_subpatch_pool = pooling_mode is not None or subpatch_upsample_factor > 1
        need_tokens = bool(return_spatial_tokens or dual_ring or need_subpatch_pool)

        # Path 1: Sentinel-2 CLS-only -> canonical NVIDIA GeoNeMo ClayEncoder (NEVER used for NAIP/S1).
        if (
            profile.kind is SensorKind.SENTINEL2
            and not need_tokens
            and self._geonemo_encoder is not None
        ):
            cls_emb = self._encode_via_geonemo_s2(
                arr,
                time_arr,
                latlon_arr,
                auto_scale=auto_scale,
                batch_size=batch_size,
            )
            return ClayEncodeResult(
                sensor=profile.kind,
                backend=f"nvidia-geonemo-clay-v1.5-{self._device}",
                cls_embeddings=cls_emb,
                spatial_tokens=None,
                dual_ring=None,
                geonemo_space_id=self.geonemo_space_id,
                subpatch=None,
                pooled_embeddings=cls_emb,
                boa_audit=boa_audit,
                hardware_info=hw_info,
            )

        # Normalize using exact per-sensor Clay v1.5 radiometry stats (keeping true physical gsd_m!).
        normalized = profile.normalize(arr, auto_scale=auto_scale)

        # Path 2: claymodel EmbeddingEncoder (supports NAIP, S1, and S2 full token grids).
        if self._claymodel_encoder is not None:
            raw_out = self._encode_via_claymodel(
                normalized,
                profile,
                time_arr,
                latlon_arr,
                batch_size=batch_size,
            )
            backend_name = f"claymodel-v1.5-{profile.kind.value}-{self._device}"
            if raw_out.ndim == 2:
                if need_tokens:
                    raise RuntimeError(
                        "Configured claymodel encoder returned 2D CLS embeddings [B, D] "
                        "without spatial tokens [B, 1+N, D], cannot compute spatial-token pooling."
                    )
                return ClayEncodeResult(
                    sensor=profile.kind,
                    backend=backend_name,
                    cls_embeddings=raw_out,
                    spatial_tokens=None,
                    dual_ring=None,
                    subpatch=None,
                    pooled_embeddings=raw_out,
                    boa_audit=boa_audit,
                    hardware_info=hw_info,
                )
            tokens = raw_out
        else:
            # Path 3: Honest offline deterministic patch-token encoder.
            tokens = _offline_patch_token_encode(
                normalized,
                profile,
                time_arr,
                latlon_arr,
                embed_dim=self.embed_dim,
            )
            backend_name = f"offline-patch-token-fallback-{profile.kind.value}"

        cls_emb = tokens[:, 0, :].astype(np.float32, copy=False)
        spatial_tokens = (
            tokens[:, 1:, :].astype(np.float32, copy=False) if return_spatial_tokens else None
        )
        grid_h = h // profile.patch_size
        grid_w = w // profile.patch_size

        dual_ring_emb: DualRingEmbedding | None = None
        if dual_ring:
            dual_ring_emb = pool_dual_ring_tokens(
                tokens,
                gsd_m=profile.gsd_m,
                patch_size=profile.patch_size,
                grid_shape=(grid_h, grid_w),
                has_cls_token=True,
                config=dual_ring_config,
            )

        subpatch_emb: SubPatchEmbeddings | None = None
        pooled_emb: np.ndarray | None = None
        if need_subpatch_pool and grid_h >= 4 and grid_w >= 4:
            subpatch_emb = pool_subpatch_tokens(
                tokens,
                physical_gsd_m=profile.gsd_m,
                upsample_factor=subpatch_upsample_factor,
                patch_size=profile.patch_size,
                grid_shape=(grid_h, grid_w),
                has_cls_token=True,
            )
            pooled_emb = (
                subpatch_emb.select(pooling_mode)
                if pooling_mode is not None
                else subpatch_emb.ctr1
            )

        return ClayEncodeResult(
            sensor=profile.kind,
            backend=backend_name,
            cls_embeddings=cls_emb,
            spatial_tokens=spatial_tokens,
            dual_ring=dual_ring_emb,
            geonemo_space_id=None,
            subpatch=subpatch_emb,
            pooled_embeddings=pooled_emb,
            boa_audit=boa_audit,
            hardware_info=hw_info,
        )

    def encode_s2_subpatch(
        self,
        chips: np.ndarray,
        *,
        subpx_offsets: np.ndarray | None = None,
        subpatch_upsample_factor: int = DEFAULT_SUBPATCH_UPSAMPLE_FACTOR,
        token_pooling: str | TokenPoolingMode = TokenPoolingMode.CTR1_PLUS_RING,
        datetimes: str | datetime | Sequence[str | datetime] = "2020-06-18T18:59:21Z",
        latitudes: float | Sequence[float] = 37.15,
        longitudes: float | Sequence[float] = -122.20,
        processing_baseline: float | str | None = None,
        boa_offset_applied: bool | None = None,
        stac_item: dict[str, Any] | None = None,
        auto_scale: bool = True,
        batch_size: int = 64,
        require_native_bf16: bool = True,
    ) -> ClayEncodeResult:
        """High-level 4x sub-patch Sentinel-2 parcel triage encoder passing true ``gsd=10.0`` m."""
        return self.encode(
            SensorKind.SENTINEL2,
            chips,
            datetimes=datetimes,
            latitudes=latitudes,
            longitudes=longitudes,
            auto_scale=auto_scale,
            batch_size=batch_size,
            subpatch_upsample_factor=subpatch_upsample_factor,
            subpx_offsets=subpx_offsets,
            subpatch_out_size=DEFAULT_CLAY_CHIP_SIZE,
            token_pooling=token_pooling,
            processing_baseline=processing_baseline,
            boa_offset_applied=boa_offset_applied,
            stac_item=stac_item,
            require_native_bf16=require_native_bf16,
        )


__all__ = [
    "CLAY_SENSOR_PROFILES",
    "DEFAULT_CLAY_CHIP_SIZE",
    "DEFAULT_CLAY_PATCH_SIZE",
    "DEFAULT_GEONEMO_HARDWARE_PREFERENCE",
    "DEFAULT_PLACEBO_SHIFT_M",
    "DEFAULT_SUBPATCH_CROP_SIZE",
    "DEFAULT_SUBPATCH_UPSAMPLE_FACTOR",
    "S2_BLUE_DARK_PIXEL_WARNING_DN",
    "S2_BOA_OFFSET_DN",
    "S2_BOA_OFFSET_REFLECTANCE",
    "S2_PB04_BASELINE",
    "S2_PHYSICAL_GSD_M",
    "T4_TO_AMPERE_SPEEDUP",
    "VIT_CENTER_PATCH_GEOMETRIC_PX",
    "VIT_CENTER_PATCH_RC",
    "ClayEncodeResult",
    "ClayMultiSensorEncoder",
    "ClayRuntimeInfo",
    "DualRingEmbedding",
    "DualRingPoolingConfig",
    "GeoNeMoHardwarePreference",
    "S2BoaAudit",
    "SensorKind",
    "SensorProfile",
    "SubPatchEmbeddings",
    "TokenPoolingMode",
    "UnsupportedGpuPrecisionError",
    "apply_spatial_shift_placebo",
    "assess_bf16_hardware",
    "build_dual_ring_masks",
    "build_subpatch_token_masks",
    "compute_subpixel_grid_coords",
    "cosine_distance_rows",
    "detect_s2_processing_baseline",
    "encode_latlon_sincos",
    "encode_time_sincos",
    "extract_subpatch_crops",
    "harmonize_s2_boa_reflectance",
    "needs_s2_boa_offset_subtraction",
    "pool_dual_ring_tokens",
    "pool_subpatch_tokens",
    "resolve_sensor_profile",
    "resolve_token_pooling_mode",
    "upsample_subpatch_chips",
]
