"""GPU-accelerated raster math kernels in PyTorch CUDA/CPU.

Implements three tiled, NoData-safe vectorized pixel-wise raster operations:
  1. ``raster.spectral-index``: fused GPU indices (``ndvi``, ``ndwi``, ``ndbi``,
     ``savi``, ``evi``, ``nbr``, ``dnbr``, ``ndmi``) with zero-denominator and
     NoData guards, supporting either multi-band COGs or separate per-role rasters.
  2. ``raster.reclassify``: vectorized range/exact lookup table via
     ``torch.bucketize`` (fast path for monotonic non-overlapping ranges) and
     masked bounds with strict NoData preservation and ``RESAMPLING="NEAREST"``.
  3. ``raster.map-algebra``: strict safe Python ``ast.parse`` whitelist compiler
     (ZERO ``eval()``/``exec()``) lowered directly to vectorized PyTorch tensor ops.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import ast
import contextlib
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch

from .io_tiling import (
    DEFAULT_TILE_PX,
    TiledCogWriter,
    gdal_vsicurl_env,
    iter_raster_tiles,
    read_gpu_peak_vram_mb,
    read_tile_bands_float32,
    read_tile_float32,
    reset_gpu_peak_memory,
    resolve_torch_device,
    sync_device,
    validate_band,
    validate_north_up_transform,
    validate_raster_source,
)

RASTER_MATH_FLOAT32_NODATA = -9999.0
ZERO_DENOM_EPS = 1e-12

SUPPORTED_SPECTRAL_INDICES: frozenset[str] = frozenset(
    {"ndvi", "ndwi", "ndbi", "savi", "evi", "nbr", "dnbr", "ndmi"}
)
SUPPORTED_RECLASSIFY_DTYPES: frozenset[str] = frozenset(
    {"float32", "uint8", "int16", "uint16", "int32"}
)
DEFAULT_NODATA_BY_DTYPE: dict[str, int | float] = {
    "float32": RASTER_MATH_FLOAT32_NODATA,
    "uint8": 255,
    "int16": -9999,
    "uint16": 65535,
    "int32": -9999,
}

MAX_MAP_ALGEBRA_EXPR_LENGTH = 2048
MAX_MAP_ALGEBRA_AST_NODES = 256
MAX_MAP_ALGEBRA_AST_DEPTH = 32
_BAND_REF_RE = re.compile(r"^[bB]([1-9][0-9]*)$")


class UnsafeMapAlgebraExpressionError(ValueError):
    """Raised when a ``raster.map-algebra`` expression violates the strict AST whitelist."""


@dataclass(frozen=True)
class RasterMathRunStats:
    """Summary metrics and GPU telemetry from a tiled raster math run."""

    operation: str
    output_path: Path
    width: int
    height: int
    output_dtype: str
    tiles_processed: int
    tile_px: int
    pixels_total: int
    valid_pixels: int
    nodata_pixels: int
    compute_ms: float
    io_ms: float
    total_ms: float
    throughput_mpix_per_s: float
    device: str
    device_name: str
    peak_vram_mb: float
    codec_backend: str = "gdal-mt-cpu"
    details: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# 1. `raster.spectral-index`
# ---------------------------------------------------------------------------


def _to_f32_and_bool(
    arr: np.ndarray | torch.Tensor,
    valid: np.ndarray | torch.Tensor,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(arr, torch.Tensor):
        t = arr.to(device=dev, dtype=torch.float32)
    else:
        t = torch.as_tensor(np.asarray(arr, dtype=np.float32), dtype=torch.float32, device=dev)
    if isinstance(valid, torch.Tensor):
        v = valid.to(device=dev, dtype=torch.bool)
    else:
        v = torch.as_tensor(np.asarray(valid, dtype=bool), dtype=torch.bool, device=dev)
    if t.ndim != 2 or v.shape != t.shape:
        raise ValueError(f"Expected matching 2D arrays; got arr={tuple(t.shape)}, valid={tuple(v.shape)}.")
    return torch.where(v, t, torch.zeros((), dtype=torch.float32, device=dev)), v


def _safe_norm_diff(
    a: torch.Tensor,
    b: torch.Tensor,
    valid: torch.Tensor,
    eps: float = ZERO_DENOM_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    denom = a + b
    ok = valid & (torch.abs(denom) > eps)
    safe_denom = torch.where(ok, denom, torch.ones_like(denom))
    val = (a - b) / safe_denom
    ok = ok & torch.isfinite(val)
    return torch.where(ok, val, torch.zeros_like(val)), ok


def _resolve_role_key(bands: Mapping[str, Any], *aliases: str) -> str:
    for key in aliases:
        if key in bands and bands[key] is not None:
            return key
    raise ValueError(f"Missing required spectral band role (expected one of {aliases}).")


def required_spectral_roles(index: str, available_keys: set[str] | None = None) -> list[tuple[str, tuple[str, ...]]]:
    """Return ordered ``(canonical_role, aliases)`` needed for ``index``."""
    idx = index.strip().lower()
    if idx not in SUPPORTED_SPECTRAL_INDICES:
        raise ValueError(
            f"Unsupported spectral index {index!r}; expected one of {sorted(SUPPORTED_SPECTRAL_INDICES)}."
        )
    if idx in {"ndvi", "savi"}:
        return [("nir", ("nir",)), ("red", ("red",))]
    if idx == "ndwi":
        return [("green", ("green",)), ("nir", ("nir",))]
    if idx == "ndbi":
        return [("swir", ("swir", "swir1")), ("nir", ("nir",))]
    if idx == "evi":
        return [("nir", ("nir",)), ("red", ("red",)), ("blue", ("blue",))]
    if idx == "nbr":
        return [("nir", ("nir",)), ("swir2", ("swir2", "swir"))]
    if idx == "ndmi":
        return [("nir", ("nir",)), ("swir1", ("swir1", "swir"))]
    # dnbr supports either (pre_nbr, post_nbr) OR (pre_nir, pre_swir2, post_nir, post_swir2)
    keys = available_keys or set()
    if "pre_nbr" in keys or "post_nbr" in keys:
        return [("pre_nbr", ("pre_nbr",)), ("post_nbr", ("post_nbr",))]
    return [
        ("pre_nir", ("pre_nir",)),
        ("pre_swir2", ("pre_swir2", "pre_swir")),
        ("post_nir", ("post_nir",)),
        ("post_swir2", ("post_swir2", "post_swir")),
    ]


def compute_spectral_index_tile_torch(
    index: str,
    bands: Mapping[str, np.ndarray | torch.Tensor],
    valids: Mapping[str, np.ndarray | torch.Tensor],
    *,
    savi_l: float = 0.5,
    evi_g: float = 2.5,
    evi_c1: float = 6.0,
    evi_c2: float = 7.5,
    evi_l: float = 1.0,
    eps: float = ZERO_DENOM_EPS,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a fused GPU spectral index tile with zero-denominator and NoData guards."""
    idx = index.strip().lower()
    if idx not in SUPPORTED_SPECTRAL_INDICES:
        raise ValueError(
            f"Unsupported spectral index {index!r}; expected one of {sorted(SUPPORTED_SPECTRAL_INDICES)}."
        )
    if idx == "savi" and not (0.0 <= float(savi_l) <= 1.0):
        raise ValueError(f"SAVI soil factor L must be in [0, 1]; got {savi_l}.")

    dev = torch.device(device) if device is not None else torch.device("cpu")
    norm_bands = {k.strip().lower(): v for k, v in bands.items()}
    norm_valids = {k.strip().lower(): v for k, v in valids.items()}

    def _get(*aliases: str) -> tuple[torch.Tensor, torch.Tensor]:
        key = _resolve_role_key(norm_bands, *aliases)
        if key not in norm_valids:
            raise ValueError(f"Missing valid mask for spectral band role {key!r}.")
        return _to_f32_and_bool(norm_bands[key], norm_valids[key], dev)

    if idx == "ndvi":
        nir, v_nir = _get("nir")
        red, v_red = _get("red")
        return _safe_norm_diff(nir, red, v_nir & v_red, eps=eps)

    if idx == "ndwi":
        green, v_g = _get("green")
        nir, v_nir = _get("nir")
        return _safe_norm_diff(green, nir, v_g & v_nir, eps=eps)

    if idx == "ndbi":
        swir, v_s = _get("swir", "swir1")
        nir, v_nir = _get("nir")
        return _safe_norm_diff(swir, nir, v_s & v_nir, eps=eps)

    if idx == "nbr":
        nir, v_nir = _get("nir")
        swir2, v_s2 = _get("swir2", "swir")
        return _safe_norm_diff(nir, swir2, v_nir & v_s2, eps=eps)

    if idx == "ndmi":
        nir, v_nir = _get("nir")
        swir1, v_s1 = _get("swir1", "swir")
        return _safe_norm_diff(nir, swir1, v_nir & v_s1, eps=eps)

    if idx == "savi":
        nir, v_nir = _get("nir")
        red, v_red = _get("red")
        l_val = float(savi_l)
        denom = nir + red + l_val
        ok = v_nir & v_red & (torch.abs(denom) > eps)
        safe_denom = torch.where(ok, denom, torch.ones_like(denom))
        val = ((nir - red) / safe_denom) * (1.0 + l_val)
        ok = ok & torch.isfinite(val)
        return torch.where(ok, val, torch.zeros_like(val)), ok

    if idx == "evi":
        nir, v_nir = _get("nir")
        red, v_red = _get("red")
        blue, v_blue = _get("blue")
        # Evaluate subtractive EVI denominator in float64 to avoid cancellation near 0
        nir64 = nir.to(torch.float64)
        red64 = red.to(torch.float64)
        blue64 = blue.to(torch.float64)
        denom = nir64 + float(evi_c1) * red64 - float(evi_c2) * blue64 + float(evi_l)
        ok = v_nir & v_red & v_blue & (torch.abs(denom) > eps)
        safe_denom = torch.where(ok, denom, torch.ones_like(denom))
        val = (float(evi_g) * ((nir64 - red64) / safe_denom)).to(torch.float32)
        ok = ok & torch.isfinite(val)
        return torch.where(ok, val, torch.zeros_like(val)), ok

    # dnbr
    if "pre_nbr" in norm_bands and "post_nbr" in norm_bands:
        pre_nbr, v_pre = _get("pre_nbr")
        post_nbr, v_post = _get("post_nbr")
        val = pre_nbr - post_nbr
        ok = v_pre & v_post & torch.isfinite(val)
        return torch.where(ok, val, torch.zeros_like(val)), ok

    pre_nir, v_pnir = _get("pre_nir")
    pre_swir2, v_ps2 = _get("pre_swir2", "pre_swir")
    post_nir, v_qnir = _get("post_nir")
    post_swir2, v_qs2 = _get("post_swir2", "post_swir")
    nbr_pre, ok_pre = _safe_norm_diff(pre_nir, pre_swir2, v_pnir & v_ps2, eps=eps)
    nbr_post, ok_post = _safe_norm_diff(post_nir, post_swir2, v_qnir & v_qs2, eps=eps)
    val = nbr_pre - nbr_post
    ok = ok_pre & ok_post & torch.isfinite(val)
    return torch.where(ok, val, torch.zeros_like(val)), ok


def run_spectral_index_tiled(
    output_path: str | Path,
    *,
    index: str,
    source: str | Path | None = None,
    band_map: Mapping[str, int] | None = None,
    role_sources: Mapping[str, str | Path] | None = None,
    savi_l: float = 0.5,
    nodata: float = RASTER_MATH_FLOAT32_NODATA,
    tile_px: int = DEFAULT_TILE_PX,
    device: str = "auto",
    compression: str = "DEFLATE",
    as_cog: bool = True,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
    workdir: Path | None = None,
    inputs: Mapping[str, Path] | None = None,
    strict_local: bool | None = None,
    progress_cb: Any = None,
    cancellation: Any = None,
) -> RasterMathRunStats:
    """Execute tiled ``raster.spectral-index`` from a multi-band COG or per-role rasters."""
    idx = index.strip().lower()
    if idx not in SUPPORTED_SPECTRAL_INDICES:
        raise ValueError(
            f"Unsupported spectral index {index!r}; expected one of {sorted(SUPPORTED_SPECTRAL_INDICES)}."
        )
    if idx == "savi" and not (0.0 <= float(savi_l) <= 1.0):
        raise ValueError(f"SAVI soil factor L must be in [0, 1]; got {savi_l}.")

    norm_role_sources = {k.strip().lower(): v for k, v in (role_sources or {}).items() if v is not None}
    norm_band_map = {k.strip().lower(): int(v) for k, v in (band_map or {}).items() if v is not None}
    available_keys = set(norm_role_sources.keys()) | set(norm_band_map.keys())
    role_specs = required_spectral_roles(idx, available_keys=available_keys)

    use_separate_sources = bool(norm_role_sources)
    if not use_separate_sources and source is None:
        raise ValueError(
            "raster.spectral-index requires either a multi-band 'source' with 'band_map' "
            "or separate per-role rasters (e.g. 'nir', 'red')."
        )

    torch_device, dev_tel = resolve_torch_device(device)
    reset_gpu_peak_memory(torch_device)

    out_path = Path(output_path)
    t_total0 = time.perf_counter()
    io_ms = 0.0
    compute_ms = 0.0
    valid_pixels = 0
    tiles_processed = 0
    codec_backend = "gdal-mt-cpu"

    with contextlib.ExitStack() as stack:
        stack.enter_context(gdal_vsicurl_env())
        role_datasets: dict[str, tuple[rasterio.DatasetReader, int]] = {}

        if use_separate_sources:
            for canonical, aliases in role_specs:
                matched_key = _resolve_role_key(norm_role_sources, *aliases)
                resolved = validate_raster_source(
                    norm_role_sources[matched_key],
                    allowed_hosts=allowed_hosts,
                    workdir=workdir,
                    inputs=inputs,
                    strict_local=strict_local,
                )
                ds = stack.enter_context(rasterio.open(resolved))
                role_band = norm_band_map.get(matched_key, norm_band_map.get(canonical, 1))
                role_datasets[canonical] = (ds, validate_band(ds, role_band))
            ref_ds = next(iter(role_datasets.values()))[0]
            height, width = int(ref_ds.height), int(ref_ds.width)
            transform = ref_ds.transform
            crs = ref_ds.crs
            validate_north_up_transform(transform)
            for canonical, (ds, _) in role_datasets.items():
                if int(ds.height) != height or int(ds.width) != width:
                    raise ValueError(
                        f"Band role {canonical!r} dimensions ({ds.height}x{ds.width}) "
                        f"do not match reference ({height}x{width})."
                    )
        else:
            assert source is not None
            resolved = validate_raster_source(
                source,
                allowed_hosts=allowed_hosts,
                workdir=workdir,
                inputs=inputs,
                strict_local=strict_local,
            )
            ds = stack.enter_context(rasterio.open(resolved))
            height, width = int(ds.height), int(ds.width)
            transform = ds.transform
            crs = ds.crs
            validate_north_up_transform(transform)
            for pos, (canonical, aliases) in enumerate(role_specs, start=1):
                matched_b: int | None = None
                for alias in aliases:
                    if alias in norm_band_map:
                        matched_b = norm_band_map[alias]
                        break
                if matched_b is None:
                    if ds.count >= len(role_specs):
                        matched_b = pos
                    else:
                        raise ValueError(
                            f"Missing band index for spectral role {canonical!r} in band_map."
                        )
                role_datasets[canonical] = (ds, validate_band(ds, matched_b))

        tiles = list(iter_raster_tiles(height, width, transform, tile_px=tile_px, halo_px=0))
        total_tiles = len(tiles)

        with TiledCogWriter(
            out_path,
            height=height,
            width=width,
            dtype="float32",
            crs=crs,
            transform=transform,
            nodata=float(nodata),
            compression=compression,
            as_cog=as_cog,
            resampling="AVERAGE",
            tags={
                "honua_operation": "raster.spectral-index",
                "spectral_index": idx,
                "compute_device": dev_tel.device_str,
            },
        ) as writer:
            codec_backend = writer.codec_backend
            with torch.inference_mode():
                nodata_scalar = torch.full((), float(nodata), dtype=torch.float32, device=torch_device)
                for tile_idx, tile in enumerate(tiles):
                    if cancellation is not None:
                        cancellation.raise_if_cancelled()

                    t_io0 = time.perf_counter()
                    tile_bands: dict[str, np.ndarray] = {}
                    tile_valids: dict[str, np.ndarray] = {}
                    for canonical, (ds_role, b_idx) in role_datasets.items():
                        arr, val = read_tile_float32(ds_role, tile.core_window, band=b_idx)
                        tile_bands[canonical] = arr
                        tile_valids[canonical] = val
                    io_ms += (time.perf_counter() - t_io0) * 1000.0

                    t_cmp0 = time.perf_counter()
                    out_t, valid_out_t = compute_spectral_index_tile_torch(
                        idx,
                        tile_bands,
                        tile_valids,
                        savi_l=savi_l,
                        device=torch_device,
                    )
                    core_out_t = torch.where(valid_out_t, out_t, nodata_scalar)
                    valid_pixels += int(valid_out_t.sum().item())
                    sync_device(torch_device)
                    compute_ms += (time.perf_counter() - t_cmp0) * 1000.0

                    t_io1 = time.perf_counter()
                    writer.write_window(core_out_t.detach().cpu().numpy(), tile.core_window)
                    io_ms += (time.perf_counter() - t_io1) * 1000.0

                    tiles_processed += 1
                    if progress_cb is not None:
                        pct = 10.0 + 80.0 * ((tile_idx + 1) / max(1, total_tiles))
                        progress_cb(pct, f"raster.spectral-index ({idx}) {tile.tile_id} ({tile_idx + 1}/{total_tiles})")

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    pixels_total = height * width
    throughput = (pixels_total / 1e6) / max(compute_ms / 1000.0, 1e-9)
    peak_vram = read_gpu_peak_vram_mb(torch_device)

    return RasterMathRunStats(
        operation="raster.spectral-index",
        output_path=out_path,
        width=width,
        height=height,
        output_dtype="float32",
        tiles_processed=tiles_processed,
        tile_px=tile_px,
        pixels_total=pixels_total,
        valid_pixels=valid_pixels,
        nodata_pixels=pixels_total - valid_pixels,
        compute_ms=round(compute_ms, 2),
        io_ms=round(io_ms, 2),
        total_ms=round(total_ms, 2),
        throughput_mpix_per_s=round(throughput, 2),
        device=dev_tel.device_str,
        device_name=dev_tel.device_name,
        peak_vram_mb=peak_vram,
        codec_backend=codec_backend,
        details={"index": idx, "roles": [r[0] for r in role_specs]},
    )


# ---------------------------------------------------------------------------
# 2. `raster.reclassify`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReclassifyRule:
    """One range ``[lo, hi)`` (or inclusive ``hi``) or exact-value remap entry."""

    output: float
    exact: float | None = None
    lo: float | None = None
    hi: float | None = None
    inclusive_max: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.output)):
            raise ValueError(f"Reclassify output value must be finite; got {self.output!r}.")
        if self.exact is not None:
            if not math.isfinite(float(self.exact)):
                raise ValueError(f"Reclassify exact key must be finite; got {self.exact!r}.")
        else:
            if self.lo is None or self.hi is None:
                raise ValueError("Reclassify range rule must define both 'lo' and 'hi'.")
            if not (math.isfinite(float(self.lo)) and math.isfinite(float(self.hi))):
                raise ValueError(f"Reclassify range bounds must be finite; got ({self.lo!r}, {self.hi!r}).")
            if float(self.hi) <= float(self.lo):
                raise ValueError(f"Reclassify range must have lo < hi; got {self.lo}..{self.hi}.")


def _parse_finite_float(raw: Any, label: str) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number; got {raw!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{label} must be a finite number; got {raw!r}.")
    return val


def parse_reclassify_rules(remap: str | Sequence[Any] | Mapping[Any, Any]) -> tuple[ReclassifyRule, ...]:
    """Parse ``remap`` table string (``lo..hi:val; exact:val``), list of rules, or exact dict."""
    if isinstance(remap, str):
        entries = [part.strip() for part in remap.split(";") if part.strip()]
        if not entries:
            raise ValueError("'remap' must list at least one 'key:value' entry separated by ';'.")
        rules: list[ReclassifyRule] = []
        for entry in entries:
            if ":" not in entry:
                raise ValueError(f"Remap entry {entry!r} must have the form 'value:newValue' or 'lo..hi:newValue'.")
            key_part, val_part = entry.split(":", 1)
            key_part = key_part.strip()
            val_part = val_part.strip()
            if not key_part or not val_part:
                raise ValueError(f"Remap entry {entry!r} must have non-empty key and output value.")
            out_val = _parse_finite_float(val_part, f"remap output in {entry!r}")
            if ".." in key_part:
                lo_raw, hi_raw = key_part.split("..", 1)
                lo = _parse_finite_float(lo_raw.strip(), f"range lower bound in {entry!r}")
                hi = _parse_finite_float(hi_raw.strip(), f"range upper bound in {entry!r}")
                rules.append(ReclassifyRule(output=out_val, lo=lo, hi=hi, inclusive_max=False))
            else:
                exact = _parse_finite_float(key_part, f"exact key in {entry!r}")
                rules.append(ReclassifyRule(output=out_val, exact=exact))
        return tuple(rules)

    if isinstance(remap, Mapping):
        if not remap:
            raise ValueError("'remap' mapping must contain at least one entry.")
        rules = [
            ReclassifyRule(
                exact=_parse_finite_float(k, "remap exact key"),
                output=_parse_finite_float(v, "remap output value"),
            )
            for k, v in remap.items()
        ]
        return tuple(rules)

    rules = []
    for item in remap:
        if isinstance(item, ReclassifyRule):
            rules.append(item)
        elif isinstance(item, Mapping):
            out_raw = item.get("value", item.get("to", item.get("output")))
            out_val = _parse_finite_float(out_raw, "remap rule output")
            if "exact" in item and item["exact"] is not None:
                rules.append(
                    ReclassifyRule(
                        exact=_parse_finite_float(item["exact"], "remap rule exact"),
                        output=out_val,
                    )
                )
            else:
                lo_raw = item.get("min", item.get("lo"))
                hi_raw = item.get("max", item.get("hi"))
                inc = bool(item.get("inclusive_max", False))
                rules.append(
                    ReclassifyRule(
                        lo=_parse_finite_float(lo_raw, "remap rule min/lo"),
                        hi=_parse_finite_float(hi_raw, "remap rule max/hi"),
                        output=out_val,
                        inclusive_max=inc,
                    )
                )
        else:
            raise ValueError(f"Unsupported remap rule entry: {item!r}.")
    if not rules:
        raise ValueError("'remap' must contain at least one rule.")
    return tuple(rules)


def _can_use_bucketize_fastpath(rules: Sequence[ReclassifyRule]) -> bool:
    """Return True when all rules are monotonic, non-overlapping half-open ``[lo, hi)`` ranges."""
    if not rules:
        return False
    prev_hi = float("-inf")
    for r in rules:
        if r.exact is not None or r.inclusive_max or r.lo is None or r.hi is None:
            return False
        if float(r.lo) < prev_hi:
            return False
        prev_hi = float(r.hi)
    return True


def compute_reclassify_tile_torch(
    z_tile: np.ndarray | torch.Tensor,
    valid_tile: np.ndarray | torch.Tensor,
    rules: Sequence[ReclassifyRule] | str | Mapping[Any, Any],
    *,
    default_value: float | None = None,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reclassify a raster tile on GPU/CPU with ``torch.bucketize`` + masked bounds."""
    parsed_rules = (
        tuple(rules)
        if (isinstance(rules, (list, tuple)) and all(isinstance(r, ReclassifyRule) for r in rules))
        else parse_reclassify_rules(rules)
    )
    if default_value is not None and not math.isfinite(float(default_value)):
        raise ValueError(f"default_value must be finite; got {default_value!r}.")

    dev = torch.device(device) if device is not None else torch.device("cpu")
    z_t, v_t = _to_f32_and_bool(z_tile, valid_tile, dev)
    if z_t.numel() == 0:
        return z_t, v_t

    if default_value is not None:
        out = torch.full_like(z_t, float(default_value))
    else:
        out = z_t.clone()

    if _can_use_bucketize_fastpath(parsed_rules):
        lo_t = torch.tensor([float(r.lo) for r in parsed_rules], dtype=torch.float32, device=dev)  # type: ignore[arg-type]
        hi_t = torch.tensor([float(r.hi) for r in parsed_rules], dtype=torch.float32, device=dev)  # type: ignore[arg-type]
        val_t = torch.tensor([float(r.output) for r in parsed_rules], dtype=torch.float32, device=dev)
        bin_idx = torch.bucketize(z_t, lo_t, right=True) - 1
        in_bounds = (bin_idx >= 0) & (bin_idx < len(parsed_rules))
        safe_idx = torch.clamp(bin_idx, min=0, max=len(parsed_rules) - 1)
        matched = v_t & in_bounds & (z_t >= lo_t[safe_idx]) & (z_t < hi_t[safe_idx])
        out = torch.where(matched, val_t[safe_idx], out)
    else:
        # Evaluate right-to-left so first matching rule wins (matches Honua GDAL reclassify)
        for rule in reversed(parsed_rules):
            if rule.exact is not None:
                cond = z_t == float(rule.exact)
            else:
                assert rule.lo is not None and rule.hi is not None
                if rule.inclusive_max:
                    cond = (z_t >= float(rule.lo)) & (z_t <= float(rule.hi))
                else:
                    cond = (z_t >= float(rule.lo)) & (z_t < float(rule.hi))
            out = torch.where(v_t & cond, torch.full_like(out, float(rule.output)), out)

    out = torch.where(v_t, out, torch.zeros((), dtype=torch.float32, device=dev))
    return out, v_t


def _cast_output_tensor(
    values: torch.Tensor,
    valid: torch.Tensor,
    output_dtype: str,
    nodata: int | float,
) -> torch.Tensor:
    dtype_map = {
        "float32": torch.float32,
        "uint8": torch.uint8,
        "int16": torch.int16,
        "uint16": torch.int32,  # torch has limited uint16 support on some builds; convert via numpy
        "int32": torch.int32,
    }
    if output_dtype == "float32":
        nd = torch.full((), float(nodata), dtype=torch.float32, device=values.device)
        return torch.where(valid, values, nd)
    if output_dtype == "uint8":
        clamped = torch.clamp(torch.round(values), min=0.0, max=255.0).to(torch.uint8)
        nd = torch.full((), int(nodata), dtype=torch.uint8, device=values.device)
        return torch.where(valid, clamped, nd)
    if output_dtype == "int16":
        clamped = torch.clamp(torch.round(values), min=-32768.0, max=32767.0).to(torch.int16)
        nd = torch.full((), int(nodata), dtype=torch.int16, device=values.device)
        return torch.where(valid, clamped, nd)
    if output_dtype == "uint16":
        clamped = torch.clamp(torch.round(values), min=0.0, max=65535.0).to(torch.int32)
        nd = torch.full((), int(nodata), dtype=torch.int32, device=values.device)
        return torch.where(valid, clamped, nd)
    clamped = torch.round(values).to(dtype_map[output_dtype])
    nd = torch.full((), int(nodata), dtype=dtype_map[output_dtype], device=values.device)
    return torch.where(valid, clamped, nd)


def run_reclassify_tiled(
    source: str | Path,
    output_path: str | Path,
    *,
    remap: str | Sequence[Any] | Mapping[Any, Any],
    band: int = 1,
    default_value: float | None = None,
    output_dtype: str = "float32",
    nodata: float | int | None = None,
    tile_px: int = DEFAULT_TILE_PX,
    device: str = "auto",
    compression: str = "DEFLATE",
    as_cog: bool = True,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
    workdir: Path | None = None,
    inputs: Mapping[str, Path] | None = None,
    strict_local: bool | None = None,
    progress_cb: Any = None,
    cancellation: Any = None,
) -> RasterMathRunStats:
    """Execute tiled ``raster.reclassify`` and write a categorical COG (``RESAMPLING="NEAREST"``)."""
    dtype_norm = output_dtype.strip().lower()
    if dtype_norm not in SUPPORTED_RECLASSIFY_DTYPES:
        raise ValueError(
            f"Unsupported output_dtype {output_dtype!r}; expected one of {sorted(SUPPORTED_RECLASSIFY_DTYPES)}."
        )
    parsed_rules = parse_reclassify_rules(remap)
    out_nodata = DEFAULT_NODATA_BY_DTYPE[dtype_norm] if nodata is None else nodata

    resolved_src = validate_raster_source(
        source,
        allowed_hosts=allowed_hosts,
        workdir=workdir,
        inputs=inputs,
        strict_local=strict_local,
    )
    torch_device, dev_tel = resolve_torch_device(device)
    reset_gpu_peak_memory(torch_device)

    out_path = Path(output_path)
    t_total0 = time.perf_counter()
    io_ms = 0.0
    compute_ms = 0.0
    valid_pixels = 0
    tiles_processed = 0
    codec_backend = "gdal-mt-cpu"

    with gdal_vsicurl_env(), rasterio.open(resolved_src) as src:
        band = validate_band(src, band)
        height = int(src.height)
        width = int(src.width)
        transform = src.transform
        validate_north_up_transform(transform)

        tiles = list(iter_raster_tiles(height, width, transform, tile_px=tile_px, halo_px=0))
        total_tiles = len(tiles)

        with TiledCogWriter(
            out_path,
            height=height,
            width=width,
            dtype=dtype_norm,
            crs=src.crs,
            transform=transform,
            nodata=out_nodata,
            compression=compression,
            as_cog=as_cog,
            resampling="NEAREST",
            tags={
                "honua_operation": "raster.reclassify",
                "rule_count": str(len(parsed_rules)),
                "bucketize_fastpath": str(_can_use_bucketize_fastpath(parsed_rules)).lower(),
                "compute_device": dev_tel.device_str,
            },
        ) as writer:
            codec_backend = writer.codec_backend
            with torch.inference_mode():
                for idx, tile in enumerate(tiles):
                    if cancellation is not None:
                        cancellation.raise_if_cancelled()

                    t_io0 = time.perf_counter()
                    z_np, valid_np = read_tile_float32(src, tile.core_window, band=band)
                    io_ms += (time.perf_counter() - t_io0) * 1000.0

                    t_cmp0 = time.perf_counter()
                    val_t, valid_out_t = compute_reclassify_tile_torch(
                        z_np,
                        valid_np,
                        parsed_rules,
                        default_value=default_value,
                        device=torch_device,
                    )
                    core_out_t = _cast_output_tensor(val_t, valid_out_t, dtype_norm, out_nodata)
                    valid_pixels += int(valid_out_t.sum().item())
                    sync_device(torch_device)
                    compute_ms += (time.perf_counter() - t_cmp0) * 1000.0

                    t_io1 = time.perf_counter()
                    writer.write_window(core_out_t.detach().cpu().numpy().astype(dtype_norm, copy=False), tile.core_window)
                    io_ms += (time.perf_counter() - t_io1) * 1000.0

                    tiles_processed += 1
                    if progress_cb is not None:
                        pct = 10.0 + 80.0 * ((idx + 1) / max(1, total_tiles))
                        progress_cb(pct, f"raster.reclassify {tile.tile_id} ({idx + 1}/{total_tiles})")

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    pixels_total = height * width
    throughput = (pixels_total / 1e6) / max(compute_ms / 1000.0, 1e-9)
    peak_vram = read_gpu_peak_vram_mb(torch_device)

    return RasterMathRunStats(
        operation="raster.reclassify",
        output_path=out_path,
        width=width,
        height=height,
        output_dtype=dtype_norm,
        tiles_processed=tiles_processed,
        tile_px=tile_px,
        pixels_total=pixels_total,
        valid_pixels=valid_pixels,
        nodata_pixels=pixels_total - valid_pixels,
        compute_ms=round(compute_ms, 2),
        io_ms=round(io_ms, 2),
        total_ms=round(total_ms, 2),
        throughput_mpix_per_s=round(throughput, 2),
        device=dev_tel.device_str,
        device_name=dev_tel.device_name,
        peak_vram_mb=peak_vram,
        codec_backend=codec_backend,
        details={
            "ruleCount": len(parsed_rules),
            "bucketizeFastpath": _can_use_bucketize_fastpath(parsed_rules),
        },
    )


# ---------------------------------------------------------------------------
# 3. `raster.map-algebra` (Strict safe Python `ast.parse` whitelist compiler)
# ---------------------------------------------------------------------------

_ALLOWED_FUNCTIONS_ARITY: dict[str, tuple[int, int | None]] = {
    "abs": (1, 1),
    "sqrt": (1, 1),
    "log": (1, 1),
    "exp": (1, 1),
    "sin": (1, 1),
    "cos": (1, 1),
    "min": (2, None),
    "max": (2, None),
    "minimum": (2, None),
    "maximum": (2, None),
    "clip": (3, 3),
    "where": (3, 3),
}

_ALLOWED_BINOPS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub, ast.Invert)
_ALLOWED_CMPOPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


@dataclass(frozen=True)
class CompiledMapAlgebra:
    """Validated AST representation for ``raster.map-algebra`` (ZERO ``eval``/``exec``)."""

    expression: str
    tree: ast.Expression
    referenced_bands: frozenset[int]
    num_bands: int


def _parse_band_identifier(name: str, num_bands: int) -> int:
    """Resolve ``b1..bN`` (or single uppercase ``A..Z``) to a 1-based band index."""
    if "_" in name:
        raise UnsafeMapAlgebraExpressionError(
            f"Disallowed identifier {name!r}: underscores are forbidden in map-algebra expressions."
        )
    m = _BAND_REF_RE.match(name)
    if m is not None:
        idx = int(m.group(1))
        if idx < 1 or idx > num_bands:
            raise UnsafeMapAlgebraExpressionError(
                f"Band reference {name!r} is out of range for raster with {num_bands} band(s)."
            )
        return idx
    if len(name) == 1 and "A" <= name <= "Z":
        idx = ord(name) - ord("A") + 1
        if idx > num_bands:
            raise UnsafeMapAlgebraExpressionError(
                f"Band variable {name!r} is out of range for raster with {num_bands} band(s)."
            )
        return idx
    raise UnsafeMapAlgebraExpressionError(
        f"Disallowed identifier {name!r}; expected band reference b1..b{num_bands} (or A..Z)."
    )


def compile_map_algebra_expression(expression: str, num_bands: int) -> CompiledMapAlgebra:
    """Parse and strictly whitelist-validate a ``raster.map-algebra`` expression via ``ast.parse``.

    Strictly allows ONLY:
      - Arithmetic operators: ``+``, ``-``, ``*``, ``/``, ``**`` (and ``&``, ``|``, ``~`` on masks)
      - Comparisons: ``<``, ``<=``, ``>``, ``>=``, ``==``, ``!=``
      - Safe functions: ``min``, ``max`` (``minimum``, ``maximum``), ``abs``, ``clip``,
        ``sqrt``, ``log``, ``exp``, ``where``, ``sin``, ``cos``
      - Band references: ``b1..bN`` (case-insensitive) and single uppercase ``A..Z``
      - Finite numeric literals (``int`` / ``float``)

    Rejects attribute access, indexing, imports, lambdas, comprehensions, strings,
    dunder identifiers, keyword arguments, and any function outside the whitelist.
    Never calls ``eval()`` or ``exec()``.
    """
    if num_bands < 1:
        raise ValueError(f"num_bands must be >= 1; got {num_bands}.")
    if not isinstance(expression, str) or not expression.strip():
        raise UnsafeMapAlgebraExpressionError("Map-algebra expression must be a non-empty string.")
    expr = expression.strip()
    if len(expr) > MAX_MAP_ALGEBRA_EXPR_LENGTH:
        raise UnsafeMapAlgebraExpressionError(
            f"Map-algebra expression exceeds maximum length ({MAX_MAP_ALGEBRA_EXPR_LENGTH} chars)."
        )

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise UnsafeMapAlgebraExpressionError(f"Invalid map-algebra syntax: {exc.msg}") from exc

    referenced: set[int] = set()
    node_count = 0

    def _validate(node: ast.AST, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > MAX_MAP_ALGEBRA_AST_NODES:
            raise UnsafeMapAlgebraExpressionError(
                f"Map-algebra expression exceeds maximum AST complexity ({MAX_MAP_ALGEBRA_AST_NODES} nodes)."
            )
        if depth > MAX_MAP_ALGEBRA_AST_DEPTH:
            raise UnsafeMapAlgebraExpressionError(
                f"Map-algebra expression exceeds maximum nesting depth ({MAX_MAP_ALGEBRA_AST_DEPTH})."
            )

        if isinstance(node, ast.Expression):
            _validate(node.body, depth + 1)
            return

        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise UnsafeMapAlgebraExpressionError(
                    f"Only finite numeric literals are permitted; got {type(val).__name__}."
                )
            if not math.isfinite(float(val)):
                raise UnsafeMapAlgebraExpressionError("Non-finite numeric literals are not permitted.")
            return

        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                raise UnsafeMapAlgebraExpressionError("Assignment targets are not permitted.")
            referenced.add(_parse_band_identifier(node.id, num_bands))
            return

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARYOPS):
                raise UnsafeMapAlgebraExpressionError(
                    f"Disallowed unary operator {type(node.op).__name__}."
                )
            _validate(node.operand, depth + 1)
            return

        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise UnsafeMapAlgebraExpressionError(
                    f"Disallowed binary operator {type(node.op).__name__}."
                )
            _validate(node.left, depth + 1)
            _validate(node.right, depth + 1)
            return

        if isinstance(node, ast.Compare):
            if not node.ops or not node.comparators:
                raise UnsafeMapAlgebraExpressionError("Malformed comparison expression.")
            for op in node.ops:
                if not isinstance(op, _ALLOWED_CMPOPS):
                    raise UnsafeMapAlgebraExpressionError(
                        f"Disallowed comparison operator {type(op).__name__}."
                    )
            _validate(node.left, depth + 1)
            for comp in node.comparators:
                _validate(comp, depth + 1)
            return

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise UnsafeMapAlgebraExpressionError(
                    "Only direct calls to whitelisted functions are permitted (no attribute/subscript calls)."
                )
            if node.keywords:
                raise UnsafeMapAlgebraExpressionError("Keyword arguments are not permitted in map-algebra calls.")
            fn_name = node.func.id
            if fn_name not in _ALLOWED_FUNCTIONS_ARITY:
                raise UnsafeMapAlgebraExpressionError(
                    f"Function {fn_name!r} is not in the map-algebra allowlist."
                )
            min_args, max_args = _ALLOWED_FUNCTIONS_ARITY[fn_name]
            n_args = len(node.args)
            if n_args < min_args or (max_args is not None and n_args > max_args):
                raise UnsafeMapAlgebraExpressionError(
                    f"Function {fn_name!r} received {n_args} argument(s); expected "
                    f"{min_args}" + ("" if max_args == min_args else f"..{max_args or 'N'}") + "."
                )
            for arg in node.args:
                if isinstance(arg, ast.Starred):
                    raise UnsafeMapAlgebraExpressionError("Starred arguments are not permitted.")
                _validate(arg, depth + 1)
            return

        raise UnsafeMapAlgebraExpressionError(
            f"Disallowed Python syntax node {type(node).__name__} in map-algebra expression."
        )

    _validate(tree, 0)
    if not referenced:
        raise UnsafeMapAlgebraExpressionError(
            "Map-algebra expression must reference at least one band variable (e.g. b1 or A)."
        )

    return CompiledMapAlgebra(
        expression=expr,
        tree=tree,
        referenced_bands=frozenset(referenced),
        num_bands=num_bands,
    )


def evaluate_map_algebra_tile_torch(
    compiled: CompiledMapAlgebra,
    band_tiles: Mapping[int, np.ndarray | torch.Tensor],
    valid_tiles: Mapping[int, np.ndarray | torch.Tensor],
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lower a validated ``CompiledMapAlgebra`` AST directly to vectorized PyTorch tensor ops."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    tensors: dict[int, torch.Tensor] = {}
    combined_valid: torch.Tensor | None = None
    ref_shape: tuple[int, int] | None = None

    for b_idx in sorted(compiled.referenced_bands):
        if b_idx not in band_tiles or b_idx not in valid_tiles:
            raise ValueError(f"Missing tile array or valid mask for referenced band b{b_idx}.")
        t, v = _to_f32_and_bool(band_tiles[b_idx], valid_tiles[b_idx], dev)
        if ref_shape is None:
            ref_shape = (int(t.shape[0]), int(t.shape[1]))
            combined_valid = v
        else:
            if tuple(t.shape) != ref_shape:
                raise ValueError(f"Band b{b_idx} shape {tuple(t.shape)} does not match {ref_shape}.")
            assert combined_valid is not None
            combined_valid = combined_valid & v
        tensors[b_idx] = t

    assert ref_shape is not None and combined_valid is not None
    if ref_shape[0] == 0 or ref_shape[1] == 0:
        return torch.empty(ref_shape, dtype=torch.float32, device=dev), torch.empty(
            ref_shape, dtype=torch.bool, device=dev
        )

    def _as_tensor(val: torch.Tensor | float) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            return val
        return torch.full(ref_shape, float(val), dtype=torch.float32, device=dev)

    def _as_float(val: torch.Tensor | float) -> torch.Tensor | float:
        if isinstance(val, torch.Tensor) and val.dtype == torch.bool:
            return val.to(torch.float32)
        return val

    def _eval(node: ast.AST) -> torch.Tensor | float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)

        if isinstance(node, ast.Constant):
            return float(node.value)  # type: ignore[arg-type]

        if isinstance(node, ast.Name):
            b_idx = _parse_band_identifier(node.id, compiled.num_bands)
            return tensors[b_idx]

        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +_as_float(operand)
            if isinstance(node.op, ast.USub):
                return -_as_float(operand)
            if isinstance(node.op, ast.Invert):
                t_op = _as_tensor(operand)
                if t_op.dtype != torch.bool:
                    raise UnsafeMapAlgebraExpressionError("Bitwise '~' is only permitted on boolean comparisons.")
                return ~t_op
            raise UnsafeMapAlgebraExpressionError(f"Unsupported unary op {type(node.op).__name__}.")

        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, (ast.BitAnd, ast.BitOr)):
                lt = _as_tensor(left)
                rt = _as_tensor(right)
                if lt.dtype != torch.bool or rt.dtype != torch.bool:
                    raise UnsafeMapAlgebraExpressionError(
                        "Logical '&' and '|' operators require boolean comparison operands."
                    )
                return (lt & rt) if isinstance(node.op, ast.BitAnd) else (lt | rt)

            lf = _as_float(left)
            rf = _as_float(right)
            if isinstance(node.op, ast.Add):
                return lf + rf
            if isinstance(node.op, ast.Sub):
                return lf - rf
            if isinstance(node.op, ast.Mult):
                return lf * rf
            if isinstance(node.op, ast.Div):
                return _as_tensor(lf) / _as_tensor(rf)
            if isinstance(node.op, ast.Pow):
                return torch.pow(_as_tensor(lf), rf)
            raise UnsafeMapAlgebraExpressionError(f"Unsupported binary op {type(node.op).__name__}.")

        if isinstance(node, ast.Compare):
            cur = _as_float(_eval(node.left))
            acc: torch.Tensor | None = None
            for op, comp_node in zip(node.ops, node.comparators):
                nxt = _as_float(_eval(comp_node))
                lt = _as_tensor(cur)
                rt = _as_tensor(nxt)
                if isinstance(op, ast.Lt):
                    res = lt < rt
                elif isinstance(op, ast.LtE):
                    res = lt <= rt
                elif isinstance(op, ast.Gt):
                    res = lt > rt
                elif isinstance(op, ast.GtE):
                    res = lt >= rt
                elif isinstance(op, ast.Eq):
                    res = lt == rt
                elif isinstance(op, ast.NotEq):
                    res = lt != rt
                else:
                    raise UnsafeMapAlgebraExpressionError(f"Unsupported comparison {type(op).__name__}.")
                acc = res if acc is None else (acc & res)
                cur = nxt
            assert acc is not None
            return acc

        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            fn = node.func.id
            args = [_eval(a) for a in node.args]
            if fn == "abs":
                return torch.abs(_as_tensor(_as_float(args[0])))
            if fn == "sqrt":
                return torch.sqrt(_as_tensor(_as_float(args[0])))
            if fn == "log":
                return torch.log(_as_tensor(_as_float(args[0])))
            if fn == "exp":
                return torch.exp(_as_tensor(_as_float(args[0])))
            if fn == "sin":
                return torch.sin(_as_tensor(_as_float(args[0])))
            if fn == "cos":
                return torch.cos(_as_tensor(_as_float(args[0])))
            if fn in {"min", "minimum"}:
                acc_t = _as_tensor(_as_float(args[0]))
                for extra in args[1:]:
                    acc_t = torch.minimum(acc_t, _as_tensor(_as_float(extra)))
                return acc_t
            if fn in {"max", "maximum"}:
                acc_t = _as_tensor(_as_float(args[0]))
                for extra in args[1:]:
                    acc_t = torch.maximum(acc_t, _as_tensor(_as_float(extra)))
                return acc_t
            if fn == "clip":
                x_t = _as_tensor(_as_float(args[0]))
                lo_t = _as_tensor(_as_float(args[1]))
                hi_t = _as_tensor(_as_float(args[2]))
                return torch.clamp(x_t, min=lo_t, max=hi_t)
            if fn == "where":
                cond_t = _as_tensor(args[0])
                cond_b = cond_t if cond_t.dtype == torch.bool else (cond_t != 0.0)
                x_t = _as_tensor(_as_float(args[1]))
                y_t = _as_tensor(_as_float(args[2]))
                return torch.where(cond_b, x_t, y_t)
            raise UnsafeMapAlgebraExpressionError(f"Unsupported function {fn!r}.")

        raise UnsafeMapAlgebraExpressionError(f"Unsupported AST node {type(node).__name__}.")

    raw_result = _eval(compiled.tree)
    result_t = _as_tensor(_as_float(raw_result)).to(dtype=torch.float32)
    valid_out = combined_valid & torch.isfinite(result_t)
    clean_out = torch.where(valid_out, result_t, torch.zeros((), dtype=torch.float32, device=dev))
    return clean_out, valid_out


def run_map_algebra_tiled(
    output_path: str | Path,
    *,
    expression: str,
    source: str | Path | None = None,
    sources: Sequence[str | Path] | None = None,
    output_dtype: str = "float32",
    nodata: float | int | None = None,
    tile_px: int = DEFAULT_TILE_PX,
    device: str = "auto",
    compression: str = "DEFLATE",
    as_cog: bool = True,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
    workdir: Path | None = None,
    inputs: Mapping[str, Path] | None = None,
    strict_local: bool | None = None,
    progress_cb: Any = None,
    cancellation: Any = None,
) -> RasterMathRunStats:
    """Execute tiled ``raster.map-algebra`` via safe AST lowering to PyTorch ops."""
    dtype_norm = output_dtype.strip().lower()
    if dtype_norm not in SUPPORTED_RECLASSIFY_DTYPES:
        raise ValueError(
            f"Unsupported output_dtype {output_dtype!r}; expected one of {sorted(SUPPORTED_RECLASSIFY_DTYPES)}."
        )
    out_nodata = DEFAULT_NODATA_BY_DTYPE[dtype_norm] if nodata is None else nodata

    source_list = list(sources) if sources else []
    if not source_list and source is None:
        raise ValueError("raster.map-algebra requires either 'source' or 'sources'.")

    torch_device, dev_tel = resolve_torch_device(device)
    reset_gpu_peak_memory(torch_device)

    out_path = Path(output_path)
    t_total0 = time.perf_counter()
    io_ms = 0.0
    compute_ms = 0.0
    valid_pixels = 0
    tiles_processed = 0
    codec_backend = "gdal-mt-cpu"

    with contextlib.ExitStack() as stack:
        stack.enter_context(gdal_vsicurl_env())
        multi_file_datasets: list[rasterio.DatasetReader] = []
        single_ds: rasterio.DatasetReader | None = None

        if source_list:
            for src_item in source_list:
                resolved = validate_raster_source(
                    src_item,
                    allowed_hosts=allowed_hosts,
                    workdir=workdir,
                    inputs=inputs,
                    strict_local=strict_local,
                )
                multi_file_datasets.append(stack.enter_context(rasterio.open(resolved)))
            ref_ds = multi_file_datasets[0]
            height, width = int(ref_ds.height), int(ref_ds.width)
            transform = ref_ds.transform
            crs = ref_ds.crs
            validate_north_up_transform(transform)
            for idx_ds, ds_i in enumerate(multi_file_datasets[1:], start=2):
                if int(ds_i.height) != height or int(ds_i.width) != width:
                    raise ValueError(
                        f"Source raster #{idx_ds} dimensions ({ds_i.height}x{ds_i.width}) "
                        f"do not match source #1 ({height}x{width})."
                    )
            num_bands = len(multi_file_datasets)
        else:
            assert source is not None
            resolved = validate_raster_source(
                source,
                allowed_hosts=allowed_hosts,
                workdir=workdir,
                inputs=inputs,
                strict_local=strict_local,
            )
            single_ds = stack.enter_context(rasterio.open(resolved))
            height, width = int(single_ds.height), int(single_ds.width)
            transform = single_ds.transform
            crs = single_ds.crs
            validate_north_up_transform(transform)
            num_bands = int(single_ds.count)

        compiled = compile_map_algebra_expression(expression, num_bands=num_bands)
        ref_bands_sorted = sorted(compiled.referenced_bands)
        tiles = list(iter_raster_tiles(height, width, transform, tile_px=tile_px, halo_px=0))
        total_tiles = len(tiles)

        with TiledCogWriter(
            out_path,
            height=height,
            width=width,
            dtype=dtype_norm,
            crs=crs,
            transform=transform,
            nodata=out_nodata,
            compression=compression,
            as_cog=as_cog,
            resampling="AVERAGE",
            tags={
                "honua_operation": "raster.map-algebra",
                "referenced_bands": ",".join(f"b{b}" for b in ref_bands_sorted),
                "compute_device": dev_tel.device_str,
            },
        ) as writer:
            codec_backend = writer.codec_backend
            with torch.inference_mode():
                for idx, tile in enumerate(tiles):
                    if cancellation is not None:
                        cancellation.raise_if_cancelled()

                    t_io0 = time.perf_counter()
                    if single_ds is not None:
                        band_tiles, valid_tiles = read_tile_bands_float32(
                            single_ds, tile.core_window, ref_bands_sorted
                        )
                    else:
                        band_tiles = {}
                        valid_tiles = {}
                        for b_idx in ref_bands_sorted:
                            arr, val = read_tile_float32(
                                multi_file_datasets[b_idx - 1], tile.core_window, band=1
                            )
                            band_tiles[b_idx] = arr
                            valid_tiles[b_idx] = val
                    io_ms += (time.perf_counter() - t_io0) * 1000.0

                    t_cmp0 = time.perf_counter()
                    val_t, valid_out_t = evaluate_map_algebra_tile_torch(
                        compiled, band_tiles, valid_tiles, device=torch_device
                    )
                    core_out_t = _cast_output_tensor(val_t, valid_out_t, dtype_norm, out_nodata)
                    valid_pixels += int(valid_out_t.sum().item())
                    sync_device(torch_device)
                    compute_ms += (time.perf_counter() - t_cmp0) * 1000.0

                    t_io1 = time.perf_counter()
                    writer.write_window(
                        core_out_t.detach().cpu().numpy().astype(dtype_norm, copy=False),
                        tile.core_window,
                    )
                    io_ms += (time.perf_counter() - t_io1) * 1000.0

                    tiles_processed += 1
                    if progress_cb is not None:
                        pct = 10.0 + 80.0 * ((idx + 1) / max(1, total_tiles))
                        progress_cb(pct, f"raster.map-algebra {tile.tile_id} ({idx + 1}/{total_tiles})")

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    pixels_total = height * width
    throughput = (pixels_total / 1e6) / max(compute_ms / 1000.0, 1e-9)
    peak_vram = read_gpu_peak_vram_mb(torch_device)

    return RasterMathRunStats(
        operation="raster.map-algebra",
        output_path=out_path,
        width=width,
        height=height,
        output_dtype=dtype_norm,
        tiles_processed=tiles_processed,
        tile_px=tile_px,
        pixels_total=pixels_total,
        valid_pixels=valid_pixels,
        nodata_pixels=pixels_total - valid_pixels,
        compute_ms=round(compute_ms, 2),
        io_ms=round(io_ms, 2),
        total_ms=round(total_ms, 2),
        throughput_mpix_per_s=round(throughput, 2),
        device=dev_tel.device_str,
        device_name=dev_tel.device_name,
        peak_vram_mb=peak_vram,
        codec_backend=codec_backend,
        details={"referencedBands": [f"b{b}" for b in ref_bands_sorted]},
    )


__all__ = [
    "CompiledMapAlgebra",
    "RASTER_MATH_FLOAT32_NODATA",
    "RasterMathRunStats",
    "ReclassifyRule",
    "SUPPORTED_RECLASSIFY_DTYPES",
    "SUPPORTED_SPECTRAL_INDICES",
    "UnsafeMapAlgebraExpressionError",
    "ZERO_DENOM_EPS",
    "compile_map_algebra_expression",
    "compute_reclassify_tile_torch",
    "compute_spectral_index_tile_torch",
    "evaluate_map_algebra_tile_torch",
    "parse_reclassify_rules",
    "required_spectral_roles",
    "run_map_algebra_tiled",
    "run_reclassify_tiled",
    "run_spectral_index_tiled",
]
