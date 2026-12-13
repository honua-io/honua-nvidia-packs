"""Zero-retraining 4x sub-patch GeoNeMo (Clay v1.5) unlock and ESA PB04+ BOA harmonization.

Implements the audited Wave 2 / Wave 3 10 m Sentinel-2 sub-patch architecture for
NVIDIA GeoNeMo ``ClayEncoder`` v1.5 without retraining:

  1. **ESA Sentinel-2 ``PB >= 04.00`` ``-1000`` BOA Offset Harmonization**
     (``harmonize_s2_boa_reflectance``): subtracts the ``+1000`` DN radiometric offset
     introduced in ESA Processing Baseline ``04.00`` (Jan 2022) while preserving
     pre-PB04 scenes AND never double-subtracting scenes already harmonized by the
     catalog (e.g. ``earthsearch:boa_offset_applied == True``), plus a dark-pixel
     blue-band guard (``blue_dn_p01 > 850``).
  2. **4x On-GPU (with CPU fallback) ``F.grid_sample(..., align_corners=False)``
     Sub-Patch Crop & Upsample** (``extract_subpatch_crops``,
     ``upsample_subpatch_chips``): crops compact ``72x72`` native 10 m windows and
     upsamples ``4x`` to ``256x256`` centered so each building centroid maps directly
     to the geometric center ``(123.5, 123.5)`` of ViT patch ``(15, 15)``
     (``[120:128, 120:128]``), shrinking effective ViT patch size from ``80 m``
     (above the ``P_ViT / D_roof ~= 3.5`` phase transition) down to ``20 m`` while
     passing **true physical ``gsd = 10.0`` m** metadata to Clay v1.5.
  3. **Exact Spatial-Token Pooling Modes & 100 m Shift Placebo**
     (``pool_subpatch_tokens``, ``apply_spatial_shift_placebo``): extracts ``cls``,
     ``ctr1`` (exact ``1x1`` building-centered token at ``(15, 15)``), ``ring3``
     (8-token ``3x3`` surround ring excluding center), ``ctr1_minus_ring``
     (contrastive ``ctr1 - ring3``), ``ctr1_plus_ring`` (joint ``[ctr1, ring3]``),
     and ``ctr2x2`` in a single forward pass, plus a built-in ``100 m`` spatial-shift
     placebo for independent localization verification.
  4. **Native BF16 / Ampere-or-Ada Hardware Preference**
     (``GeoNeMoHardwarePreference``, ``assess_bf16_hardware``): documents and enforces
     native BF16 GPUs (NVIDIA A10G / L4, compute capability ``>= 8.0``, ``~63.9 chips/s``)
     over Turing T4 (``2.96 chips/s``, ``21.6x`` slower).

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

S2_BOA_OFFSET_DN: float = 1000.0
S2_BOA_OFFSET_REFLECTANCE: float = 0.1
S2_PB04_BASELINE: float = 4.0
S2_BLUE_DARK_PIXEL_WARNING_DN: float = 850.0
S2_PHYSICAL_GSD_M: float = 10.0

DEFAULT_SUBPATCH_UPSAMPLE_FACTOR: int = 4
DEFAULT_SUBPATCH_CROP_SIZE: int = 72
DEFAULT_CLAY_CHIP_SIZE: int = 256
DEFAULT_CLAY_PATCH_SIZE: int = 8
VIT_CENTER_PATCH_RC: tuple[int, int] = (15, 15)
# Exact geometric center of ViT patch (15, 15) spanning pixel indices [120..127]
VIT_CENTER_PATCH_GEOMETRIC_PX: float = 123.5
DEFAULT_PLACEBO_SHIFT_M: float = 100.0
T4_TO_AMPERE_SPEEDUP: float = 21.6

_PB_FILENAME_RE = re.compile(r"_N(\d{2})(\d{2})_")


class UnsupportedGpuPrecisionError(RuntimeError):
    """Raised when native BF16 is required on a CUDA GPU lacking native BF16 (e.g. T4)."""


class TokenPoolingMode(str, Enum):
    """Canonical spatial-token pooling modes for GeoNeMo Clay v1.5 parcel triage."""

    CLS = "cls"
    CTR1 = "ctr1"
    RING3 = "ring3"
    CTR1_MINUS_RING = "ctr1_minus_ring"
    CTR1_PLUS_RING = "ctr1_plus_ring"
    CTR2X2 = "ctr2x2"


_TOKEN_POOLING_ALIASES: dict[str, TokenPoolingMode] = {
    "cls": TokenPoolingMode.CLS,
    "ctr1": TokenPoolingMode.CTR1,
    "1x1": TokenPoolingMode.CTR1,
    "center_1x1": TokenPoolingMode.CTR1,
    "ring3": TokenPoolingMode.RING3,
    "ring_3x3": TokenPoolingMode.RING3,
    "ctr1_minus_ring": TokenPoolingMode.CTR1_MINUS_RING,
    "ctr1-ring": TokenPoolingMode.CTR1_MINUS_RING,
    "ctr1-ring3": TokenPoolingMode.CTR1_MINUS_RING,
    "center_minus_ring": TokenPoolingMode.CTR1_MINUS_RING,
    "ctr1_plus_ring": TokenPoolingMode.CTR1_PLUS_RING,
    "ctr1+ring": TokenPoolingMode.CTR1_PLUS_RING,
    "ctr1+ring3": TokenPoolingMode.CTR1_PLUS_RING,
    "ctr2": TokenPoolingMode.CTR2X2,
    "ctr2x2": TokenPoolingMode.CTR2X2,
    "2x2": TokenPoolingMode.CTR2X2,
}


def resolve_token_pooling_mode(mode: str | TokenPoolingMode) -> TokenPoolingMode:
    """Resolve a pooling mode string or enum to its canonical ``TokenPoolingMode``."""
    if isinstance(mode, TokenPoolingMode):
        return mode
    key = str(mode).strip().lower()
    if key not in _TOKEN_POOLING_ALIASES:
        supported = ", ".join(m.value for m in TokenPoolingMode)
        raise ValueError(f"Unsupported token_pooling mode {mode!r}; expected one of: {supported}.")
    return _TOKEN_POOLING_ALIASES[key]


# ---------------------------------------------------------------------------
# Hardware preference (BF16 / A10G-or-L4 vs Turing T4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeoNeMoHardwarePreference:
    """Documented & enforceable hardware preference for 4x sub-patch GeoNeMo Clay v1.5."""

    preferred_precision: str = "bf16"
    require_native_bf16: bool = True
    min_compute_capability: tuple[int, int] = (8, 0)
    preferred_gpu_families: tuple[str, ...] = (
        "NVIDIA A10G",
        "NVIDIA L4",
        "NVIDIA A100",
        "NVIDIA H100",
    )
    preferred_instance_types: tuple[str, ...] = (
        "g5.xlarge",
        "g5.2xlarge",
        "g6.xlarge",
        "g6.2xlarge",
    )
    avoid_gpu_families: tuple[str, ...] = ("NVIDIA T4",)
    t4_speedup_factor: float = T4_TO_AMPERE_SPEEDUP

    def to_dict(self) -> dict[str, Any]:
        return {
            "preferredPrecision": self.preferred_precision,
            "requireNativeBf16": self.require_native_bf16,
            "minComputeCapability": f"{self.min_compute_capability[0]}.{self.min_compute_capability[1]}",
            "preferredGpuFamilies": list(self.preferred_gpu_families),
            "preferredInstanceTypes": list(self.preferred_instance_types),
            "avoidGpuFamilies": list(self.avoid_gpu_families),
            "t4SpeedupFactor": self.t4_speedup_factor,
        }


DEFAULT_GEONEMO_HARDWARE_PREFERENCE = GeoNeMoHardwarePreference()


def assess_bf16_hardware(
    *,
    device: str | None = None,
    require_native_bf16: bool = False,
    preference: GeoNeMoHardwarePreference = DEFAULT_GEONEMO_HARDWARE_PREFERENCE,
) -> dict[str, Any]:
    """Inspect runtime GPU BF16 capability and optionally fail-closed on non-BF16 CUDA GPUs.

    On CPU (offline tests / CPU fallback), returns ``recommended_dtype="float32"`` without
    raising. On CUDA GPUs lacking native BF16 (e.g. Turing T4 sm_75, which runs 21.6x slower
    than Ampere A10G/Ada L4), raises ``UnsupportedGpuPrecisionError`` when
    ``require_native_bf16=True``.
    """
    dev_str = (device or "cpu").strip().lower()
    is_cuda_req = dev_str.startswith("cuda")
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return {
            "device": dev_str,
            "is_cuda": False,
            "gpu_name": None,
            "compute_capability": None,
            "native_bf16_supported": False,
            "recommended_dtype": "float32",
            "t4_penalty_warning": False,
            "preference": preference.to_dict(),
        }

    cuda_avail = bool(torch.cuda.is_available())
    use_cuda = cuda_avail and (is_cuda_req or device is None)
    if not use_cuda:
        return {
            "device": "cpu",
            "is_cuda": False,
            "gpu_name": None,
            "compute_capability": None,
            "native_bf16_supported": False,
            "recommended_dtype": "float32",
            "t4_penalty_warning": False,
            "preference": preference.to_dict(),
        }

    dev_idx = 0
    if ":" in dev_str:
        try:
            dev_idx = int(dev_str.split(":", 1)[1])
        except ValueError:
            dev_idx = 0
    gpu_name = str(torch.cuda.get_device_name(dev_idx))
    major, minor = torch.cuda.get_device_capability(dev_idx)
    cc = (int(major), int(minor))
    bf16_ok = bool(cc >= preference.min_compute_capability and torch.cuda.is_bf16_supported())
    t4_warning = not bf16_ok

    if require_native_bf16 and not bf16_ok:
        raise UnsupportedGpuPrecisionError(
            f"CUDA device {gpu_name!r} (sm_{major}{minor}) does not support native BF16 "
            f"(requires compute capability >= {preference.min_compute_capability[0]}."
            f"{preference.min_compute_capability[1]}, e.g. NVIDIA A10G or L4; "
            f"Turing T4 runs {preference.t4_speedup_factor:.1f}x slower)."
        )

    return {
        "device": f"cuda:{dev_idx}",
        "is_cuda": True,
        "gpu_name": gpu_name,
        "compute_capability": f"{major}.{minor}",
        "native_bf16_supported": bf16_ok,
        "recommended_dtype": "bfloat16" if bf16_ok else "float16",
        "t4_penalty_warning": t4_warning,
        "preference": preference.to_dict(),
    }


# ---------------------------------------------------------------------------
# ESA Sentinel-2 PB >= 04.00 -1000 BOA Offset Harmonization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class S2BoaAudit:
    """Radiometric provenance and dark-pixel verification for Sentinel-2 BOA harmonization."""

    processing_baseline: float
    boa_offset_applied_flag: bool | None
    subtracted_1000: bool
    detected_scale: str
    blue_dn_p01: float | None
    blue_dn_p50: float | None
    boa_warning_high_blue: bool


def detect_s2_processing_baseline(
    stac_item: Mapping[str, Any] | None = None,
    *,
    scene_id: str | None = None,
    processing_baseline: float | str | None = None,
) -> float:
    """Detect ESA Sentinel-2 Processing Baseline (e.g. ``4.0``, ``5.11``) from metadata or ID."""
    if processing_baseline is not None:
        try:
            return float(str(processing_baseline).strip())
        except ValueError:
            pass

    texts: list[str] = []
    if scene_id:
        texts.append(str(scene_id))

    if stac_item is not None:
        props = stac_item.get("properties")
        if isinstance(props, Mapping):
            pb_raw = props.get("s2:processing_baseline")
            if pb_raw is not None:
                try:
                    return float(str(pb_raw).strip())
                except ValueError:
                    pass
        pb_top = stac_item.get("s2:processing_baseline")
        if pb_top is not None:
            try:
                return float(str(pb_top).strip())
            except ValueError:
                pass
        if stac_item.get("id"):
            texts.append(str(stac_item["id"]))
        assets = stac_item.get("assets")
        if isinstance(assets, Mapping):
            for asset in assets.values():
                if isinstance(asset, Mapping) and asset.get("href"):
                    texts.append(str(asset["href"]))
                    break
                if isinstance(asset, str) and asset:
                    texts.append(asset)
                    break

    for txt in texts:
        m = _PB_FILENAME_RE.search(txt)
        if m:
            return float(f"{int(m.group(1))}.{m.group(2)}")
    return 0.0


def _resolve_boa_offset_applied_flag(
    boa_offset_applied: bool | None,
    stac_item: Mapping[str, Any] | None,
) -> bool | None:
    if boa_offset_applied is not None:
        return bool(boa_offset_applied)
    if stac_item is None:
        return None
    props = stac_item.get("properties")
    if isinstance(props, Mapping):
        if "earthsearch:boa_offset_applied" in props:
            return bool(props["earthsearch:boa_offset_applied"])
        if "boa_offset_applied" in props:
            return bool(props["boa_offset_applied"])
    if "earthsearch:boa_offset_applied" in stac_item:
        return bool(stac_item["earthsearch:boa_offset_applied"])
    if "boa_offset_applied" in stac_item:
        return bool(stac_item["boa_offset_applied"])
    return None


def needs_s2_boa_offset_subtraction(
    *,
    processing_baseline: float | str | None = None,
    boa_offset_applied: bool | None = None,
    stac_item: Mapping[str, Any] | None = None,
    scene_id: str | None = None,
) -> bool:
    """Return True iff ESA PB >= 04.00 AND the ``-1000`` BOA offset has NOT already been applied."""
    applied_flag = _resolve_boa_offset_applied_flag(boa_offset_applied, stac_item)
    if applied_flag is True:
        return False
    pb = detect_s2_processing_baseline(
        stac_item,
        scene_id=scene_id,
        processing_baseline=processing_baseline,
    )
    return pb >= S2_PB04_BASELINE


def harmonize_s2_boa_reflectance(
    pixels: np.ndarray,
    *,
    processing_baseline: float | str | None = None,
    boa_offset_applied: bool | None = None,
    stac_item: Mapping[str, Any] | None = None,
    scene_id: str | None = None,
    scale: str = "auto",
    nodata_value: float = 0.0,
    min_positive_dn: float = 1.0,
    max_dn: float = 15000.0,
    blue_band_index: int = 0,
    return_audit: bool = False,
) -> np.ndarray | tuple[np.ndarray, S2BoaAudit]:
    """Harmonize Sentinel-2 L2A reflectance across pre-PB04 and PB >= 04.00 scenes.

    Rules:
      - If ``boa_offset_applied`` (or ``stac_item["properties"]["earthsearch:boa_offset_applied"]``)
        is ``True``, NEVER double-subtract ``-1000``!
      - If ``processing_baseline >= 4.0`` (detected via explicit arg, ``s2:processing_baseline``,
        or ``_N(\\d{2})(\\d{2})_`` in scene ID/href) and NOT already applied, subtract ``1000.0``
        DN (or ``0.1`` reflectance on ``[0, 1]`` scale) from valid positive pixels, flooring
        positive pixels at ``min_positive_dn`` while keeping nodata (``<= nodata_value``) at ``0``.
      - Pre-PB04 scenes (``PB < 4.0``) are preserved without offset subtraction.

    Supports ``[H, W]``, ``[C, H, W]``, or ``[B, C, H, W]`` arrays in either ``dn_10000``
    (``0..15000``) or ``reflectance_0_1`` (``0..1.5``) scale (auto-detected when ``scale="auto"``).
    """
    arr = np.asarray(pixels, dtype=np.float32)
    finite = np.isfinite(arr)
    valid = finite & (arr > float(nodata_value))

    scale_key = str(scale).strip().lower()
    if scale_key == "auto":
        if np.any(valid):
            p99 = float(np.percentile(arr[valid], 99))
            detected_scale = "reflectance_0_1" if p99 <= 2.5 else "dn_10000"
        else:
            detected_scale = "dn_10000"
    elif scale_key in ("dn_10000", "dn", "boa_10000"):
        detected_scale = "dn_10000"
    elif scale_key in ("reflectance_0_1", "reflectance", "0_1"):
        detected_scale = "reflectance_0_1"
    else:
        raise ValueError(
            f"Unsupported scale {scale!r}; expected 'auto', 'dn_10000', or 'reflectance_0_1'."
        )

    pb = detect_s2_processing_baseline(
        stac_item,
        scene_id=scene_id,
        processing_baseline=processing_baseline,
    )
    applied_flag = _resolve_boa_offset_applied_flag(boa_offset_applied, stac_item)
    subtract = (applied_flag is not True) and (pb >= S2_PB04_BASELINE)

    if detected_scale == "dn_10000":
        offset = S2_BOA_OFFSET_DN
        floor_pos = float(min_positive_dn)
        hi_clip = float(max_dn)
        dn_factor = 1.0
    else:
        offset = S2_BOA_OFFSET_REFLECTANCE
        floor_pos = float(min_positive_dn) / 10000.0
        hi_clip = float(max_dn) / 10000.0
        dn_factor = 10000.0

    if subtract:
        out = np.where(valid, np.maximum(arr - offset, floor_pos), 0.0).astype(np.float32)
    else:
        out = np.where(valid, arr, 0.0).astype(np.float32)
    np.clip(out, 0.0, hi_clip, out=out)

    if not return_audit:
        return out

    # Dark-pixel blue-band audit (B02): corrected scenes typically have blue_dn_p01 < 500
    if out.ndim == 4 and 0 <= blue_band_index < out.shape[1]:
        blue_vals = out[:, blue_band_index, :, :]
    elif out.ndim == 3 and 0 <= blue_band_index < out.shape[0]:
        blue_vals = out[blue_band_index, :, :]
    else:
        blue_vals = out
    blue_pos = blue_vals[blue_vals > 0.0] * dn_factor
    if blue_pos.size > 0:
        p01_blue = round(float(np.percentile(blue_pos, 1)), 2)
        p50_blue = round(float(np.percentile(blue_pos, 50)), 2)
        warn_high_blue = bool(p01_blue > S2_BLUE_DARK_PIXEL_WARNING_DN)
    else:
        p01_blue = None
        p50_blue = None
        warn_high_blue = False

    audit = S2BoaAudit(
        processing_baseline=pb,
        boa_offset_applied_flag=applied_flag,
        subtracted_1000=subtract,
        detected_scale=detected_scale,
        blue_dn_p01=p01_blue,
        blue_dn_p50=p50_blue,
        boa_warning_high_blue=warn_high_blue,
    )
    return out, audit


# ---------------------------------------------------------------------------
# Sub-Pixel Coordinates, Crop Extraction, 100 m Shift Placebo & 4x Upsampling
# ---------------------------------------------------------------------------


def compute_subpixel_grid_coords(
    xs: np.ndarray,
    ys: np.ndarray,
    transform: Any,
    *,
    height: int | None = None,
    width: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert projected ``(xs, ys)`` to integer pixel indices and ``[-0.5, 0.5]`` sub-pixel offsets.

    Uses pixel-center convention where pixel ``(0, 0)`` has center at
    ``transform * (0.5, 0.5)``, matching ``rasterio`` and PyTorch ``grid_sample(..., align_corners=False)``.

    Returns:
        ``(rows_int, cols_int, subpx_offsets [N, 2], row_f, col_f)`` where
        ``subpx_offsets[:, 0] = row_f - rows_int`` and ``subpx_offsets[:, 1] = col_f - cols_int``.
    """
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    inv = ~transform
    col_corner = inv.a * x_arr + inv.b * y_arr + inv.c
    row_corner = inv.d * x_arr + inv.e * y_arr + inv.f
    col_f = np.asarray(col_corner, dtype=np.float64) - 0.5
    row_f = np.asarray(row_corner, dtype=np.float64) - 0.5

    rows_int = np.rint(row_f).astype(np.int64)
    cols_int = np.rint(col_f).astype(np.int64)
    if height is not None:
        rows_int = np.clip(rows_int, 0, max(0, int(height) - 1))
    if width is not None:
        cols_int = np.clip(cols_int, 0, max(0, int(width) - 1))

    dr = row_f - rows_int.astype(np.float64)
    dc = col_f - cols_int.astype(np.float64)
    subpx = np.column_stack([dr, dc]).astype(np.float32)
    return rows_int, cols_int, subpx, row_f, col_f


def apply_spatial_shift_placebo(
    rows: np.ndarray,
    cols: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    *,
    width: int,
    shift_m: float = DEFAULT_PLACEBO_SHIFT_M,
    gsd_m: float = S2_PHYSICAL_GSD_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shift structure centers East by ``shift_m`` (default 100 m) for localization placebo testing.

    Shifts West when ``col + shift_px >= width`` so shifted crops stay inside the raster grid,
    and updates WGS84 longitudes by the corresponding geodesic meter offset so location
    metadata matches the shifted patch with zero self-attention overlap with the true roof.
    """
    rows_arr = np.asarray(rows, dtype=np.int64).copy()
    cols_arr = np.asarray(cols, dtype=np.int64)
    lons_arr = np.asarray(lons, dtype=np.float64)
    lats_arr = np.asarray(lats, dtype=np.float64).copy()

    if shift_m <= 0.0:
        return rows_arr, cols_arr.copy(), lons_arr.copy(), lats_arr
    if gsd_m <= 0.0:
        raise ValueError(f"gsd_m must be positive; got {gsd_m}.")

    shift_px = max(1, int(round(float(shift_m) / float(gsd_m))))
    go_east = (cols_arr + shift_px) < int(width)
    cols_sh = np.where(go_east, cols_arr + shift_px, np.maximum(cols_arr - shift_px, 0)).astype(
        np.int64
    )
    cos_lat = np.maximum(np.cos(np.radians(lats_arr)), 1e-4)
    dlon = float(shift_m) / (111320.0 * cos_lat)
    lons_sh = np.where(go_east, lons_arr + dlon, lons_arr - dlon).astype(np.float64)
    return rows_arr, cols_sh, lons_sh, lats_arr


def extract_subpatch_crops(
    stack: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    crop_size: int = DEFAULT_SUBPATCH_CROP_SIZE,
    pad_mode: str = "edge",
) -> np.ndarray:
    """Extract compact ``[N, C, crop_size, crop_size]`` native-resolution crops around ``(rows, cols)``.

    Index ``crop_size // 2`` (``36`` for ``72x72``) aligns exactly with integer pixel
    ``(rows[i], cols[i])`` in ``stack``.
    """
    arr = np.asarray(stack, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D raster stack [C, H, W]; got shape {arr.shape}.")
    if crop_size < 8 or crop_size % 2 != 0:
        raise ValueError(f"crop_size must be an even integer >= 8; got {crop_size}.")

    c, h, w = arr.shape
    rows_arr = np.asarray(rows, dtype=np.int64)
    cols_arr = np.asarray(cols, dtype=np.int64)
    n = len(rows_arr)
    if n != len(cols_arr):
        raise ValueError(f"rows ({n}) and cols ({len(cols_arr)}) must have the same length.")
    if n == 0:
        return np.zeros((0, c, crop_size, crop_size), dtype=np.float32)

    half = crop_size // 2
    padded = np.pad(arr, ((0, 0), (half, half), (half, half)), mode=pad_mode)
    chips = np.empty((n, c, crop_size, crop_size), dtype=np.float32)
    for idx in range(n):
        ri = int(np.clip(rows_arr[idx], 0, h - 1)) + half
        ci = int(np.clip(cols_arr[idx], 0, w - 1)) + half
        chips[idx] = padded[:, ri - half : ri + half, ci - half : ci + half]
    return chips


def _bilinear_grid_sample_numpy(
    chips: np.ndarray,
    py_coord: np.ndarray,
    px_coord: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy exact match for ``F.grid_sample(..., mode='bilinear', padding_mode='border', align_corners=False)``."""
    b, c, h_in, w_in = chips.shape
    out_h, out_w = py_coord.shape[1], py_coord.shape[2]
    y_c = np.clip(py_coord, 0.0, float(h_in - 1))
    x_c = np.clip(px_coord, 0.0, float(w_in - 1))

    y0 = np.floor(y_c).astype(np.int64)
    x0 = np.floor(x_c).astype(np.int64)
    y1 = np.minimum(y0 + 1, h_in - 1)
    x1 = np.minimum(x0 + 1, w_in - 1)

    wy = (y_c - y0).astype(np.float32)[:, None, :, :]
    wx = (x_c - x0).astype(np.float32)[:, None, :, :]

    out = np.empty((b, c, out_h, out_w), dtype=np.float32)
    for bi in range(b):
        img = chips[bi]  # [C, H_in, W_in]
        v00 = img[:, y0[bi], x0[bi]]
        v01 = img[:, y0[bi], x1[bi]]
        v10 = img[:, y1[bi], x0[bi]]
        v11 = img[:, y1[bi], x1[bi]]
        top = v00 * (1.0 - wx[bi]) + v01 * wx[bi]
        bot = v10 * (1.0 - wx[bi]) + v11 * wx[bi]
        out[bi] = top * (1.0 - wy[bi]) + bot * wy[bi]
    return out


def upsample_subpatch_chips(
    chips: np.ndarray,
    *,
    subpx_offsets: np.ndarray | None = None,
    upsample_factor: int = DEFAULT_SUBPATCH_UPSAMPLE_FACTOR,
    out_size: int = DEFAULT_CLAY_CHIP_SIZE,
    target_center_px: float = VIT_CENTER_PATCH_GEOMETRIC_PX,
    device: str | None = None,
    use_torch: bool = True,
) -> np.ndarray:
    """Bilinearly upsample ``[B, C, H_in, W_in]`` (e.g. ``72x72``) crops to ``[B, C, 256, 256]``.

    Centers the sub-pixel building centroid ``(H_in/2 + dr, W_in/2 + dc)`` directly at
    output coordinate ``(target_center_px, target_center_px)`` — by default ``(123.5, 123.5)``,
    the exact geometric center of ViT patch ``(15, 15) = [120:128, 120:128]`` (0.0 px error;
    strictly within 0.5 output px of ``(123.5, 123.5)``).

    Uses PyTorch ``F.grid_sample(..., mode="bilinear", padding_mode="border", align_corners=False)``
    on GPU (or CPU) when available, with an exact pure-NumPy CPU fallback.
    """
    if upsample_factor < 1:
        raise ValueError(f"upsample_factor must be >= 1; got {upsample_factor}.")
    if out_size < 16 or out_size % DEFAULT_CLAY_PATCH_SIZE != 0:
        raise ValueError(
            f"out_size must be a multiple of {DEFAULT_CLAY_PATCH_SIZE} >= 16; got {out_size}."
        )

    arr = np.asarray(chips, dtype=np.float32)
    squeeze_batch = False
    if arr.ndim == 3:
        arr = arr[None, ...]
        squeeze_batch = True
    if arr.ndim != 4:
        raise ValueError(f"Expected 3D [C,H,W] or 4D [B,C,H,W] chips; got shape {arr.shape}.")

    b, _, h_in, w_in = arr.shape
    if b == 0:
        empty = np.zeros((0, arr.shape[1], out_size, out_size), dtype=np.float32)
        return empty[0] if squeeze_batch else empty

    if subpx_offsets is None:
        dr_np = np.zeros((b, 1, 1), dtype=np.float32)
        dc_np = np.zeros((b, 1, 1), dtype=np.float32)
    else:
        off = np.asarray(subpx_offsets, dtype=np.float32)
        if off.ndim == 1 and off.shape == (2,) and b == 1:
            off = off[None, :]
        if off.shape != (b, 2):
            raise ValueError(f"subpx_offsets must have shape ({b}, 2); got {off.shape}.")
        dr_np = off[:, 0][:, None, None]
        dc_np = off[:, 1][:, None, None]

    arr_clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    center_y = float(h_in) / 2.0
    center_x = float(w_in) / 2.0
    scale = float(upsample_factor)

    if use_torch:
        try:
            import torch  # type: ignore[import-not-found]
            import torch.nn.functional as F  # type: ignore[import-not-found]

            dev_str = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
            dev = torch.device(dev_str)
            lin = (torch.arange(out_size, device=dev, dtype=torch.float32) - float(target_center_px)) / scale
            gy_base, gx_base = torch.meshgrid(lin, lin, indexing="ij")

            px_t = torch.from_numpy(arr_clean).to(dev)
            dr_t = torch.from_numpy(dr_np).to(dev)
            dc_t = torch.from_numpy(dc_np).to(dev)

            py_coord = center_y + dr_t + gy_base[None, :, :]
            px_coord = center_x + dc_t + gx_base[None, :, :]
            norm_y = 2.0 * (py_coord + 0.5) / float(h_in) - 1.0
            norm_x = 2.0 * (px_coord + 0.5) / float(w_in) - 1.0
            grid = torch.stack((norm_x, norm_y), dim=-1)
            with torch.inference_mode():
                up_t = F.grid_sample(
                    px_t,
                    grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                )
            out = up_t.detach().cpu().numpy().astype(np.float32, copy=False)
            return out[0] if squeeze_batch else out
        except ImportError:
            pass

    # Pure-NumPy CPU fallback (bit-consistent with F.grid_sample align_corners=False)
    lin_np = (np.arange(out_size, dtype=np.float32) - float(target_center_px)) / scale
    gy_np, gx_np = np.meshgrid(lin_np, lin_np, indexing="ij")
    py_np = center_y + dr_np + gy_np[None, :, :]
    px_np = center_x + dc_np + gx_np[None, :, :]
    out_np = _bilinear_grid_sample_numpy(arr_clean, py_np, px_np)
    return out_np[0] if squeeze_batch else out_np


# ---------------------------------------------------------------------------
# Spatial-Token Pooling (`ctr1`, `ring3`, `ctr1_minus_ring`, `ctr2x2`, `cls`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubPatchEmbeddings:
    """All building-centered spatial-token heads extracted from one Clay v1.5 forward pass."""

    cls: np.ndarray
    ctr1: np.ndarray
    ring3: np.ndarray
    ctr1_minus_ring: np.ndarray
    ctr2x2: np.ndarray
    patch_grid_shape: tuple[int, int]
    center_patch_rc: tuple[int, int]
    physical_gsd_m: float
    upsample_factor: int
    effective_patch_m: float

    def select(self, mode: str | TokenPoolingMode) -> np.ndarray:
        """Select a single pooling head or joint concatenation by ``TokenPoolingMode``."""
        resolved = resolve_token_pooling_mode(mode)
        if resolved is TokenPoolingMode.CLS:
            return self.cls
        if resolved is TokenPoolingMode.CTR1:
            return self.ctr1
        if resolved is TokenPoolingMode.RING3:
            return self.ring3
        if resolved is TokenPoolingMode.CTR1_MINUS_RING:
            return self.ctr1_minus_ring
        if resolved is TokenPoolingMode.CTR2X2:
            return self.ctr2x2
        if resolved is TokenPoolingMode.CTR1_PLUS_RING:
            return np.concatenate([self.ctr1, self.ring3], axis=-1).astype(np.float32, copy=False)
        raise ValueError(f"Unhandled token pooling mode: {resolved}")

    def ctr1_plus_contrastive(self) -> np.ndarray:
        """Return ``[B, 2*D]`` concatenation ``[ctr1, ctr1_minus_ring]``."""
        return np.concatenate([self.ctr1, self.ctr1_minus_ring], axis=-1).astype(
            np.float32, copy=False
        )


def build_subpatch_token_masks(
    grid_h: int = 32,
    grid_w: int = 32,
    *,
    center_patch_rc: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Build exact boolean ``(grid_h, grid_w)`` masks for ``ctr1``, ``ring3``, and ``ctr2x2``."""
    if grid_h < 4 or grid_w < 4:
        raise ValueError(f"Patch grid must be at least 4x4 for ring3 pooling; got ({grid_h}, {grid_w}).")
    cr, cc = (
        center_patch_rc
        if center_patch_rc is not None
        else (grid_h // 2 - 1, grid_w // 2 - 1)
    )
    if not (1 <= cr < grid_h - 1 and 1 <= cc < grid_w - 1):
        raise ValueError(
            f"center_patch_rc={(cr, cc)} must have >= 1 token margin inside ({grid_h}, {grid_w})."
        )

    ctr1 = np.zeros((grid_h, grid_w), dtype=bool)
    ctr1[cr, cc] = True

    ring3 = np.zeros((grid_h, grid_w), dtype=bool)
    ring3[cr - 1 : cr + 2, cc - 1 : cc + 2] = True
    ring3[cr, cc] = False

    ctr2x2 = np.zeros((grid_h, grid_w), dtype=bool)
    ctr2x2[cr : cr + 2, cc : cc + 2] = True

    return {"ctr1": ctr1, "ring3": ring3, "ctr2x2": ctr2x2}


def pool_subpatch_tokens(
    tokens: np.ndarray,
    *,
    physical_gsd_m: float = S2_PHYSICAL_GSD_M,
    upsample_factor: int = DEFAULT_SUBPATCH_UPSAMPLE_FACTOR,
    patch_size: int = DEFAULT_CLAY_PATCH_SIZE,
    grid_shape: tuple[int, int] | None = None,
    has_cls_token: bool = True,
    center_patch_rc: tuple[int, int] | None = None,
) -> SubPatchEmbeddings:
    """Pool ViT tokens ``[B, 1 + H_p*W_p, D]`` into ``cls``, ``ctr1``, ``ring3``, ``ctr1_minus_ring``, and ``ctr2x2``.

    On a standard ``256x256`` Clay v1.5 chip (``patch_size=8``, ``32x32`` token grid) with
    ``4x`` upsampling of 10 m Sentinel-2:
      - ``center_patch_rc`` defaults to ``(15, 15)`` (pixels ``[120:128, 120:128]``)
      - ``ctr1`` extracts token ``(15, 15)`` (effective ``20 m x 20 m`` footprint)
      - ``ring3`` averages the 8 immediate surround tokens ``[14:17, 14:17] \\ {(15, 15)}``
      - ``ctr1_minus_ring`` equals ``ctr1 - ring3`` (contrastive focal-vs-surround token)
      - ``ctr2x2`` averages ``[15:17, 15:17]`` (4 tokens, effective ``40 m x 40 m``)
      - ``physical_gsd_m`` stays ``10.0`` m (true physical optical GSD passed to Clay v1.5)
    """
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D tokens [B, N, D]; got shape {arr.shape}.")
    if physical_gsd_m <= 0.0 or upsample_factor < 1 or patch_size < 1:
        raise ValueError(
            f"physical_gsd_m ({physical_gsd_m}), upsample_factor ({upsample_factor}), "
            f"and patch_size ({patch_size}) must be positive."
        )

    batch_size, n_tokens, dim = arr.shape
    if has_cls_token:
        if n_tokens < 17:
            raise ValueError(f"Expected at least 17 tokens (CLS + >=4x4 grid); got {n_tokens}.")
        cls_emb = arr[:, 0, :].copy()
        spatial_flat = arr[:, 1:, :]
    else:
        if n_tokens < 16:
            raise ValueError(f"Expected at least 16 spatial tokens (>=4x4 grid); got {n_tokens}.")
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

    cr, cc = (
        center_patch_rc
        if center_patch_rc is not None
        else (grid_h // 2 - 1, grid_w // 2 - 1)
    )
    masks = build_subpatch_token_masks(grid_h, grid_w, center_patch_rc=(cr, cc))
    grid = spatial_flat.reshape(batch_size, grid_h, grid_w, dim)

    ctr1 = grid[:, cr, cc, :].astype(np.float32, copy=True)
    ring3 = grid[:, masks["ring3"], :].mean(axis=1).astype(np.float32, copy=False)
    ctr1_minus_ring = (ctr1 - ring3).astype(np.float32, copy=False)
    ctr2x2 = grid[:, masks["ctr2x2"], :].mean(axis=1).astype(np.float32, copy=False)
    effective_patch_m = (float(patch_size) * float(physical_gsd_m)) / float(upsample_factor)

    return SubPatchEmbeddings(
        cls=cls_emb.astype(np.float32, copy=False),
        ctr1=ctr1,
        ring3=ring3,
        ctr1_minus_ring=ctr1_minus_ring,
        ctr2x2=ctr2x2,
        patch_grid_shape=(grid_h, grid_w),
        center_patch_rc=(cr, cc),
        physical_gsd_m=float(physical_gsd_m),
        upsample_factor=int(upsample_factor),
        effective_patch_m=effective_patch_m,
    )


def cosine_distance_rows(a: np.ndarray, b: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Compute row-wise cosine distance ``1 - cos(a, b)`` clipped to ``[0, 2]``."""
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    an = a32 / np.maximum(np.linalg.norm(a32, axis=-1, keepdims=True), eps)
    bn = b32 / np.maximum(np.linalg.norm(b32, axis=-1, keepdims=True), eps)
    return np.clip(1.0 - np.sum(an * bn, axis=-1), 0.0, 2.0).astype(np.float32)


__all__ = [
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
    "GeoNeMoHardwarePreference",
    "S2BoaAudit",
    "SubPatchEmbeddings",
    "TokenPoolingMode",
    "UnsupportedGpuPrecisionError",
    "apply_spatial_shift_placebo",
    "assess_bf16_hardware",
    "build_subpatch_token_masks",
    "compute_subpixel_grid_coords",
    "cosine_distance_rows",
    "detect_s2_processing_baseline",
    "extract_subpatch_crops",
    "harmonize_s2_boa_reflectance",
    "needs_s2_boa_offset_subtraction",
    "pool_subpatch_tokens",
    "resolve_token_pooling_mode",
    "upsample_subpatch_chips",
]
