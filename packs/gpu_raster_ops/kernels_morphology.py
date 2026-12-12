"""GPU-accelerated focal surface morphology kernels in PyTorch CUDA/CPU.

Implements three tiled, halo-accurate, NoData-safe focal DEM morphology operations:
  - ``surface.rugosity-tri``: Riley et al. (1999) Terrain Ruggedness Index via ``F.unfold``
  - ``surface.rugosity-tpi``: Topographic Position Index via masked neighborhood mean
    with configurable ``window_radius >= 1`` and exact ``halo_px = window_radius``
  - ``surface.roughness``: ``max - min`` over the 3x3 valid neighborhood via ``F.unfold``

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from .io_tiling import (
    DEFAULT_HILLSHADE_HALO_PX,
    DEFAULT_TILE_PX,
    TiledCogWriter,
    gdal_vsicurl_env,
    iter_raster_tiles,
    read_gpu_peak_vram_mb,
    read_tile_float32,
    reset_gpu_peak_memory,
    resolve_torch_device,
    sync_device,
    validate_band,
    validate_north_up_transform,
    validate_raster_source,
)

MORPHOLOGY_FLOAT32_NODATA = -9999.0


@dataclass(frozen=True)
class MorphologyRunStats:
    """Summary metrics and GPU telemetry from a tiled focal morphology run."""

    operation: str
    output_path: Path
    width: int
    height: int
    output_dtype: str
    tiles_processed: int
    tile_px: int
    halo_px: int
    window_radius: int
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


def _prepare_2d_tensors(
    z_tile: np.ndarray | torch.Tensor,
    valid_tile: np.ndarray | torch.Tensor,
    device: torch.device | str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.device]:
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if isinstance(z_tile, torch.Tensor):
        z_t = z_tile.to(device=dev, dtype=torch.float32)
    else:
        z_t = torch.as_tensor(np.asarray(z_tile, dtype=np.float32), dtype=torch.float32, device=dev)
    if isinstance(valid_tile, torch.Tensor):
        v_t = valid_tile.to(device=dev, dtype=torch.bool)
    else:
        v_t = torch.as_tensor(np.asarray(valid_tile, dtype=bool), dtype=torch.bool, device=dev)
    if z_t.ndim != 2 or v_t.shape != z_t.shape:
        raise ValueError(f"Expected matching 2D arrays; got z={tuple(z_t.shape)}, valid={tuple(v_t.shape)}.")
    return z_t, v_t, dev


def compute_tri_tile_torch(
    z_tile: np.ndarray | torch.Tensor,
    valid_tile: np.ndarray | torch.Tensor,
    *,
    compute_edges: bool = False,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Riley Terrain Ruggedness Index (3x3 ``F.unfold`` + NoData mask).

    Formula (Riley et al. 1999 / GDAL ``gdaldem TRI``):
      ``TRI(c) = sqrt(sum_{i in 8 neighbors} (z_i - z_c)^2)``

    When ``compute_edges=False`` (default), any 3x3 window containing a NoData or
    out-of-bounds pixel is marked invalid (strict NoData propagation matching
    ``gdaldem TRI``). When ``compute_edges=True``, valid neighbors are summed and
    scaled by ``8 / n_valid_neighbors`` whenever the center pixel and at least one
    neighbor are valid.
    """
    z_t, v_t, dev = _prepare_2d_tensors(z_tile, valid_tile, device)
    h, w = z_t.shape
    if h == 0 or w == 0:
        return torch.empty((h, w), dtype=torch.float32, device=dev), torch.empty(
            (h, w), dtype=torch.bool, device=dev
        )

    z_clean = torch.where(v_t, z_t, torch.zeros((), dtype=torch.float32, device=dev))
    z_pad = F.pad(z_clean.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=0.0)
    v_pad = F.pad(v_t.to(torch.float32).unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=0.0)

    z_patches = F.unfold(z_pad, kernel_size=3)[0]  # (9, H*W)
    v_patches = F.unfold(v_pad, kernel_size=3)[0] > 0.5  # (9, H*W)

    z_center = z_patches[4:5, :]
    v_center = v_patches[4, :]
    diff = z_patches - z_center
    sq_diff = torch.where(v_patches, diff * diff, torch.zeros((), dtype=torch.float32, device=dev))
    sum_sq = sq_diff.sum(dim=0)

    if compute_edges:
        neighbor_count = v_patches.to(torch.float32).sum(dim=0) - v_center.to(torch.float32)
        valid_flat = v_center & (neighbor_count > 0.5)
        scaled_sq = sum_sq * (8.0 / torch.clamp(neighbor_count, min=1.0))
        tri_flat = torch.sqrt(torch.clamp(scaled_sq, min=0.0))
    else:
        valid_flat = v_patches.all(dim=0)
        tri_flat = torch.sqrt(torch.clamp(sum_sq, min=0.0))

    valid_out = valid_flat.reshape(h, w)
    tri = torch.where(valid_out, tri_flat.reshape(h, w), torch.zeros((), dtype=torch.float32, device=dev))
    return tri, valid_out


def compute_tpi_tile_torch(
    z_tile: np.ndarray | torch.Tensor,
    valid_tile: np.ndarray | torch.Tensor,
    *,
    window_radius: int = 1,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Topographic Position Index via masked neighborhood mean.

    Formula:
      ``TPI(c) = z_c - mean(valid neighbors in (2R+1)x(2R+1) window excluding c)``

    Supports arbitrary ``window_radius >= 1`` (default ``1`` for 3x3). Uses a
    tile-mean shift to preserve ``< 1e-4`` float32 accuracy on high-elevation DEMs.
    Output is valid wherever the center pixel is valid and at least one neighbor in
    the window is valid.
    """
    r = int(window_radius)
    if r < 1:
        raise ValueError(f"window_radius must be >= 1; got {window_radius}.")

    z_t, v_t, dev = _prepare_2d_tensors(z_tile, valid_tile, device)
    h, w = z_t.shape
    if h == 0 or w == 0:
        return torch.empty((h, w), dtype=torch.float32, device=dev), torch.empty(
            (h, w), dtype=torch.bool, device=dev
        )

    if not bool(v_t.any().item()):
        return torch.zeros((h, w), dtype=torch.float32, device=dev), torch.zeros(
            (h, w), dtype=torch.bool, device=dev
        )

    k = 2 * r + 1
    z_clean = torch.where(v_t, z_t, torch.zeros((), dtype=torch.float32, device=dev))

    if r <= 3:
        # Subtract center pixel BEFORE summing neighbors (TPI = -mean(z_i - z_c))
        # so float32 elevation baselines cancel identically with zero tile-seam drift.
        z_pad = F.pad(z_clean.unsqueeze(0).unsqueeze(0), (r, r, r, r), mode="constant", value=0.0)
        v_pad = F.pad(v_t.to(torch.float32).unsqueeze(0).unsqueeze(0), (r, r, r, r), mode="constant", value=0.0)
        z_patches = F.unfold(z_pad, kernel_size=k)[0]  # (k*k, H*W)
        v_patches = F.unfold(v_pad, kernel_size=k)[0] > 0.5
        center_idx = (k * k) // 2
        v_patches = v_patches.clone()
        v_patches[center_idx, :] = False
        z_center = z_patches[center_idx : center_idx + 1, :]
        diff = torch.where(
            v_patches, z_patches - z_center, torch.zeros((), dtype=torch.float32, device=dev)
        )
        neighbor_cnt = v_patches.to(torch.float32).sum(dim=0).reshape(h, w)
        valid_out = v_t & (neighbor_cnt > 0.5)
        tpi_raw = -diff.sum(dim=0).reshape(h, w) / torch.clamp(neighbor_cnt, min=1.0)
        tpi = torch.where(valid_out, tpi_raw, torch.zeros((), dtype=torch.float32, device=dev))
        return tpi, valid_out

    # For larger radii (R > 3), separable O(R) box sum in float64 preserves
    # exact seam-free precision independent of tile elevation mean.
    z_64 = torch.where(v_t, z_t.to(torch.float64), torch.zeros((), dtype=torch.float64, device=dev))
    v_64 = v_t.to(torch.float64)
    k_row = torch.ones((1, 1, 1, k), dtype=torch.float64, device=dev)
    k_col = torch.ones((1, 1, k, 1), dtype=torch.float64, device=dev)
    sum_box = F.conv2d(F.conv2d(z_64.unsqueeze(0).unsqueeze(0), k_row, padding=(0, r)), k_col, padding=(r, 0))[0, 0]
    cnt_box = F.conv2d(F.conv2d(v_64.unsqueeze(0).unsqueeze(0), k_row, padding=(0, r)), k_col, padding=(r, 0))[0, 0]
    neighbor_sum = sum_box - z_64
    neighbor_cnt = cnt_box - v_64

    valid_out = v_t & (neighbor_cnt > 0.5)
    tpi_64 = z_64 - neighbor_sum / torch.clamp(neighbor_cnt, min=1.0)
    tpi = torch.where(valid_out, tpi_64.to(torch.float32), torch.zeros((), dtype=torch.float32, device=dev))
    return tpi, valid_out


def compute_roughness_tile_torch(
    z_tile: np.ndarray | torch.Tensor,
    valid_tile: np.ndarray | torch.Tensor,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute surface roughness (``max - min`` over 3x3 valid neighborhood)."""
    z_t, v_t, dev = _prepare_2d_tensors(z_tile, valid_tile, device)
    h, w = z_t.shape
    if h == 0 or w == 0:
        return torch.empty((h, w), dtype=torch.float32, device=dev), torch.empty(
            (h, w), dtype=torch.bool, device=dev
        )

    z_clean = torch.where(v_t, z_t, torch.zeros((), dtype=torch.float32, device=dev))
    z_pad = F.pad(z_clean.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=0.0)
    v_pad = F.pad(v_t.to(torch.float32).unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=0.0)

    z_patches = F.unfold(z_pad, kernel_size=3)[0]  # (9, H*W)
    v_patches = F.unfold(v_pad, kernel_size=3)[0] > 0.5  # (9, H*W)

    valid_out = v_patches[4, :].reshape(h, w)
    neg_inf = torch.full((), float("-inf"), dtype=torch.float32, device=dev)
    pos_inf = torch.full((), float("inf"), dtype=torch.float32, device=dev)

    z_max = torch.amax(torch.where(v_patches, z_patches, neg_inf), dim=0)
    z_min = torch.amin(torch.where(v_patches, z_patches, pos_inf), dim=0)
    rough_flat = z_max - z_min
    rough = torch.where(valid_out, rough_flat.reshape(h, w), torch.zeros((), dtype=torch.float32, device=dev))
    return rough, valid_out


def _run_morphology_tiled(
    *,
    operation: str,
    source: str | Path,
    output_path: str | Path,
    band: int,
    window_radius: int,
    tile_px: int,
    halo_px: int,
    device: str,
    compression: str,
    as_cog: bool,
    allowed_hosts: list[str] | tuple[str, ...] | None,
    workdir: Path | None,
    inputs: Mapping[str, Path] | None,
    strict_local: bool | None,
    progress_cb: Any,
    cancellation: Any,
    tags: dict[str, str],
    tile_fn: Any,
) -> MorphologyRunStats:
    if window_radius < 1:
        raise ValueError(f"{operation} requires window_radius >= 1; got {window_radius}.")
    if halo_px < window_radius:
        raise ValueError(
            f"{operation} requires halo_px >= window_radius ({window_radius}) for seam-free tiles; got {halo_px}."
        )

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

        tiles = list(iter_raster_tiles(height, width, transform, tile_px=tile_px, halo_px=halo_px))
        total_tiles = len(tiles)
        full_tags = {
            **tags,
            "honua_operation": operation,
            "window_radius": str(window_radius),
            "compute_device": dev_tel.device_str,
        }

        with TiledCogWriter(
            out_path,
            height=height,
            width=width,
            dtype="float32",
            crs=src.crs,
            transform=transform,
            nodata=MORPHOLOGY_FLOAT32_NODATA,
            compression=compression,
            as_cog=as_cog,
            resampling="AVERAGE",
            tags=full_tags,
        ) as writer:
            codec_backend = writer.codec_backend
            with torch.inference_mode():
                nodata_scalar = torch.full(
                    (), MORPHOLOGY_FLOAT32_NODATA, dtype=torch.float32, device=torch_device
                )
                for idx, tile in enumerate(tiles):
                    if cancellation is not None:
                        cancellation.raise_if_cancelled()

                    t_io0 = time.perf_counter()
                    z_np, valid_np = read_tile_float32(src, tile.read_window, band=band)
                    io_ms += (time.perf_counter() - t_io0) * 1000.0

                    t_cmp0 = time.perf_counter()
                    val_t, valid_out_t = tile_fn(z_np, valid_np, device=torch_device)
                    r_slice, c_slice = tile.core_slice_in_read
                    core_val = val_t[r_slice, c_slice]
                    core_valid = valid_out_t[r_slice, c_slice]
                    core_out_t = torch.where(core_valid, core_val, nodata_scalar)

                    valid_pixels += int(core_valid.sum().item())
                    sync_device(torch_device)
                    compute_ms += (time.perf_counter() - t_cmp0) * 1000.0

                    t_io1 = time.perf_counter()
                    writer.write_window(core_out_t.detach().cpu().numpy(), tile.core_window)
                    io_ms += (time.perf_counter() - t_io1) * 1000.0

                    tiles_processed += 1
                    if progress_cb is not None:
                        pct = 10.0 + 80.0 * ((idx + 1) / max(1, total_tiles))
                        progress_cb(pct, f"{operation} {tile.tile_id} ({idx + 1}/{total_tiles})")

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    pixels_total = height * width
    throughput = (pixels_total / 1e6) / max(compute_ms / 1000.0, 1e-9)
    peak_vram = read_gpu_peak_vram_mb(torch_device)

    return MorphologyRunStats(
        operation=operation,
        output_path=out_path,
        width=width,
        height=height,
        output_dtype="float32",
        tiles_processed=tiles_processed,
        tile_px=tile_px,
        halo_px=halo_px,
        window_radius=window_radius,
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
    )


def run_tri_tiled(
    source: str | Path,
    output_path: str | Path,
    *,
    band: int = 1,
    compute_edges: bool = False,
    tile_px: int = DEFAULT_TILE_PX,
    halo_px: int = DEFAULT_HILLSHADE_HALO_PX,
    device: str = "auto",
    compression: str = "DEFLATE",
    as_cog: bool = True,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
    workdir: Path | None = None,
    inputs: Mapping[str, Path] | None = None,
    strict_local: bool | None = None,
    progress_cb: Any = None,
    cancellation: Any = None,
) -> MorphologyRunStats:
    """Execute tiled Riley Terrain Ruggedness Index (``surface.rugosity-tri``)."""
    return _run_morphology_tiled(
        operation="surface.rugosity-tri",
        source=source,
        output_path=output_path,
        band=band,
        window_radius=1,
        tile_px=tile_px,
        halo_px=halo_px,
        device=device,
        compression=compression,
        as_cog=as_cog,
        allowed_hosts=allowed_hosts,
        workdir=workdir,
        inputs=inputs,
        strict_local=strict_local,
        progress_cb=progress_cb,
        cancellation=cancellation,
        tags={"algorithm": "riley", "compute_edges": str(bool(compute_edges)).lower()},
        tile_fn=lambda z_np, v_np, device: compute_tri_tile_torch(
            z_np, v_np, compute_edges=compute_edges, device=device
        ),
    )


def run_tpi_tiled(
    source: str | Path,
    output_path: str | Path,
    *,
    band: int = 1,
    window_radius: int = 1,
    tile_px: int = DEFAULT_TILE_PX,
    halo_px: int | None = None,
    device: str = "auto",
    compression: str = "DEFLATE",
    as_cog: bool = True,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
    workdir: Path | None = None,
    inputs: Mapping[str, Path] | None = None,
    strict_local: bool | None = None,
    progress_cb: Any = None,
    cancellation: Any = None,
) -> MorphologyRunStats:
    """Execute tiled Topographic Position Index (``surface.rugosity-tpi``)."""
    r = int(window_radius)
    if r < 1:
        raise ValueError(f"surface.rugosity-tpi requires window_radius >= 1; got {window_radius}.")
    eff_halo = r if halo_px is None else int(halo_px)
    return _run_morphology_tiled(
        operation="surface.rugosity-tpi",
        source=source,
        output_path=output_path,
        band=band,
        window_radius=r,
        tile_px=tile_px,
        halo_px=eff_halo,
        device=device,
        compression=compression,
        as_cog=as_cog,
        allowed_hosts=allowed_hosts,
        workdir=workdir,
        inputs=inputs,
        strict_local=strict_local,
        progress_cb=progress_cb,
        cancellation=cancellation,
        tags={"algorithm": "masked_mean_tpi"},
        tile_fn=lambda z_np, v_np, device: compute_tpi_tile_torch(
            z_np, v_np, window_radius=r, device=device
        ),
    )


def run_roughness_tiled(
    source: str | Path,
    output_path: str | Path,
    *,
    band: int = 1,
    tile_px: int = DEFAULT_TILE_PX,
    halo_px: int = DEFAULT_HILLSHADE_HALO_PX,
    device: str = "auto",
    compression: str = "DEFLATE",
    as_cog: bool = True,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
    workdir: Path | None = None,
    inputs: Mapping[str, Path] | None = None,
    strict_local: bool | None = None,
    progress_cb: Any = None,
    cancellation: Any = None,
) -> MorphologyRunStats:
    """Execute tiled 3x3 surface roughness (``surface.roughness``)."""
    return _run_morphology_tiled(
        operation="surface.roughness",
        source=source,
        output_path=output_path,
        band=band,
        window_radius=1,
        tile_px=tile_px,
        halo_px=halo_px,
        device=device,
        compression=compression,
        as_cog=as_cog,
        allowed_hosts=allowed_hosts,
        workdir=workdir,
        inputs=inputs,
        strict_local=strict_local,
        progress_cb=progress_cb,
        cancellation=cancellation,
        tags={"algorithm": "max_minus_min_3x3"},
        tile_fn=lambda z_np, v_np, device: compute_roughness_tile_torch(z_np, v_np, device=device),
    )


__all__ = [
    "MORPHOLOGY_FLOAT32_NODATA",
    "MorphologyRunStats",
    "compute_roughness_tile_torch",
    "compute_tpi_tile_torch",
    "compute_tri_tile_torch",
    "run_roughness_tiled",
    "run_tpi_tiled",
    "run_tri_tiled",
]
