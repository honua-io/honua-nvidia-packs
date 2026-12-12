"""GPU-accelerated Horn 3x3 terrain surface kernels (`surface.hillshade`, `surface.slope`, `surface.aspect`).

Implements Horn's (1981) 3x3 weighted finite-difference gradient and analytical
terrain derivatives matching GDAL's ``gdaldem`` algorithms via
``torch.nn.functional.conv2d``:
  - ``surface.hillshade``: analytical illumination (uint8 DN or float32)
  - ``surface.slope``: terrain slope in ``"degrees"`` or ``"percent"`` (float32)
  - ``surface.aspect``: compass azimuth in ``[0, 360)`` with flat ``-1.0`` (float32)

Streams arbitrary rasters in bounded ``tile_px x tile_px`` windows with
``halo_px = 2`` so interior tile seams are bit-for-bit identical to full-raster
execution, ``scale=None`` automatically converts EPSG:4326 and non-meter CRS
pixel spacing to meters via ``resolve_pixel_spacing_m``, and NoData propagates
strictly.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import math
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
    resolve_pixel_spacing_m,
    resolve_torch_device,
    sync_device,
    validate_band,
    validate_north_up_transform,
    validate_raster_source,
)

HILLSHADE_UINT8_NODATA = 0
HILLSHADE_FLOAT32_NODATA = -9999.0
SURFACE_FLOAT32_NODATA = -9999.0
ASPECT_FLAT_VALUE = -1.0


@dataclass(frozen=True)
class HillshadeRunStats:
    """Summary metrics and GPU telemetry from a tiled hillshade run."""

    output_path: Path
    width: int
    height: int
    output_dtype: str
    tiles_processed: int
    tile_px: int
    halo_px: int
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
    dx_used: float
    dy_used: float
    scale_used: float
    codec_backend: str = "gdal-mt-cpu"


@dataclass(frozen=True)
class TerrainSurfaceRunStats:
    """Summary metrics and GPU telemetry from a tiled terrain derivative run."""

    operation: str
    output_path: Path
    width: int
    height: int
    output_dtype: str
    tiles_processed: int
    tile_px: int
    halo_px: int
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
    dx_used: float
    dy_used: float
    scale_used: float
    codec_backend: str = "gdal-mt-cpu"


def compute_horn_gradients_tile_torch(
    z_tile: np.ndarray | torch.Tensor,
    valid_tile: np.ndarray | torch.Tensor,
    *,
    dx: float,
    dy: float,
    z_factor: float = 1.0,
    scale: float = 1.0,
    north_up: bool = True,
    compute_edges: bool = False,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Horn's 3x3 weighted finite-difference gradients ``(dz/dx, dz/dy, valid_out)``.

    Matches GDAL's ``gdaldem`` gradient convention:
      - ``dz/dx = z_eff * ((c + 2f + i) - (a + 2d + g)) / (8 * dx)`` (Eastward)
      - ``dz/dy = y_sign * z_eff * ((a + 2b + c) - (g + 2h + i)) / (8 * dy)`` (Northward)
      - Any pixel whose 3x3 neighborhood contains a NoData pixel is marked invalid.
    """
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError(f"Pixel spacing must be positive; got dx={dx}, dy={dy}.")
    if z_factor <= 0.0:
        raise ValueError(f"z_factor must be > 0; got {z_factor}.")
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0; got {scale}.")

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

    h, w = z_t.shape
    if h == 0 or w == 0:
        empty_f = torch.empty((h, w), dtype=torch.float32, device=dev)
        empty_b = torch.empty((h, w), dtype=torch.bool, device=dev)
        return empty_f, empty_f.clone(), empty_b

    # Zero out invalid values before conv2d so NaNs never contaminate neighbors
    z_clean = torch.where(v_t, z_t, torch.zeros((), dtype=torch.float32, device=dev))
    z_4d = z_clean.unsqueeze(0).unsqueeze(0)
    v_4d = v_t.to(dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    if compute_edges:
        z_pad = F.pad(z_4d, (1, 1, 1, 1), mode="replicate")
        v_pad = F.pad(v_4d, (1, 1, 1, 1), mode="replicate")
    else:
        z_pad = F.pad(z_4d, (1, 1, 1, 1), mode="constant", value=0.0)
        v_pad = F.pad(v_4d, (1, 1, 1, 1), mode="constant", value=0.0)

    y_sign = 1.0 if north_up else -1.0
    z_eff = float(z_factor) / float(scale)
    inv_8dx = z_eff / (8.0 * float(dx))
    inv_8dy = (y_sign * z_eff) / (8.0 * float(dy))

    # Pairwise neighbor differences before weighted summation avoid float32
    # catastrophic cancellation on high-elevation DEMs (Sterbenz's lemma) and
    # preserve bit-for-bit parity across multi-tile seams.
    zp = z_pad[0, 0]  # (H + 2, W + 2)
    a = zp[0:h, 0:w]
    b = zp[0:h, 1 : w + 1]
    c = zp[0:h, 2 : w + 2]
    d = zp[1 : h + 1, 0:w]
    f = zp[1 : h + 1, 2 : w + 2]
    g = zp[2 : h + 2, 0:w]
    h_ = zp[2 : h + 2, 1 : w + 1]
    i = zp[2 : h + 2, 2 : w + 2]

    dz_dx = ((c - a) + 2.0 * (f - d) + (i - g)) * inv_8dx
    dz_dy = ((a - g) + 2.0 * (b - h_) + (c - i)) * inv_8dy

    k_ones = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=dev)
    valid_count = F.conv2d(v_pad, k_ones, padding=0)[0, 0]
    valid_out = valid_count > 8.5
    return dz_dx, dz_dy, valid_out


def compute_hillshade_tile_torch(
    z_tile: np.ndarray | torch.Tensor,
    valid_tile: np.ndarray | torch.Tensor,
    *,
    dx: float,
    dy: float,
    azimuth: float = 315.0,
    altitude: float = 45.0,
    z_factor: float = 1.0,
    scale: float = 1.0,
    north_up: bool = True,
    compute_edges: bool = False,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Horn's 3x3 hillshade illumination on a single tile using PyTorch ``conv2d``.

    Matches GDAL's ``gdaldem hillshade`` formula.
    Returns ``(illumination_f32, valid_out_bool)`` tensors of shape ``(H, W)`` on ``device``.
    """
    dz_dx, dz_dy, valid_out = compute_horn_gradients_tile_torch(
        z_tile,
        valid_tile,
        dx=dx,
        dy=dy,
        z_factor=z_factor,
        scale=scale,
        north_up=north_up,
        compute_edges=compute_edges,
        device=device,
    )
    if dz_dx.numel() == 0:
        return dz_dx, valid_out

    az_rad = math.radians(float(azimuth))
    alt_rad = math.radians(float(altitude))
    sin_alt = math.sin(alt_rad)
    cos_alt_sin_az = math.cos(alt_rad) * math.sin(az_rad)
    cos_alt_cos_az = math.cos(alt_rad) * math.cos(az_rad)

    denom = torch.sqrt(1.0 + dz_dx * dz_dx + dz_dy * dz_dy)
    cang = (sin_alt - dz_dx * cos_alt_sin_az - dz_dy * cos_alt_cos_az) / denom
    illum = torch.clamp(cang, min=0.0, max=1.0)
    illum = torch.where(valid_out, illum, torch.zeros((), dtype=torch.float32, device=dz_dx.device))
    return illum, valid_out


def compute_slope_tile_torch(
    z_tile: np.ndarray | torch.Tensor,
    valid_tile: np.ndarray | torch.Tensor,
    *,
    dx: float,
    dy: float,
    units: str = "degrees",
    z_factor: float = 1.0,
    scale: float = 1.0,
    north_up: bool = True,
    compute_edges: bool = False,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Horn's 3x3 terrain slope in ``'degrees'`` or ``'percent'``."""
    norm_units = units.strip().lower()
    if norm_units in {"degrees", "degree"}:
        use_percent = False
    elif norm_units == "percent":
        use_percent = True
    else:
        raise ValueError(f"Unsupported slope units {units!r}; expected 'degrees' or 'percent'.")

    dz_dx, dz_dy, valid_out = compute_horn_gradients_tile_torch(
        z_tile,
        valid_tile,
        dx=dx,
        dy=dy,
        z_factor=z_factor,
        scale=scale,
        north_up=north_up,
        compute_edges=compute_edges,
        device=device,
    )
    if dz_dx.numel() == 0:
        return dz_dx, valid_out

    grad_mag = torch.hypot(dz_dx, dz_dy)
    slope = (100.0 * grad_mag) if use_percent else torch.rad2deg(torch.atan(grad_mag))
    slope = torch.where(valid_out, slope, torch.zeros((), dtype=torch.float32, device=dz_dx.device))
    return slope, valid_out


def compute_aspect_tile_torch(
    z_tile: np.ndarray | torch.Tensor,
    valid_tile: np.ndarray | torch.Tensor,
    *,
    dx: float,
    dy: float,
    z_factor: float = 1.0,
    scale: float = 1.0,
    north_up: bool = True,
    compute_edges: bool = False,
    flat_tol: float = 1e-12,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Horn's 3x3 compass azimuth in ``[0, 360)`` clockwise from North (flat -> ``-1.0``)."""
    dz_dx, dz_dy, valid_out = compute_horn_gradients_tile_torch(
        z_tile,
        valid_tile,
        dx=dx,
        dy=dy,
        z_factor=z_factor,
        scale=scale,
        north_up=north_up,
        compute_edges=compute_edges,
        device=device,
    )
    if dz_dx.numel() == 0:
        return dz_dx, valid_out

    # Downslope vector is (-dz/dx, -dz/dy) in (East, North) coordinates.
    # Compass azimuth clockwise from North: atan2(East, North) in [0, 360).
    grad_mag = torch.hypot(dz_dx, dz_dy)
    is_flat = grad_mag <= float(flat_tol)
    az = torch.remainder(torch.rad2deg(torch.atan2(-dz_dx, -dz_dy)), 360.0)
    az = torch.where(az >= 360.0, torch.zeros_like(az), az)
    aspect = torch.where(
        is_flat,
        torch.full((), ASPECT_FLAT_VALUE, dtype=torch.float32, device=dz_dx.device),
        az,
    )
    aspect = torch.where(valid_out, aspect, torch.zeros((), dtype=torch.float32, device=dz_dx.device))
    return aspect, valid_out


def illumination_to_gdal_uint8(
    illumination: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Convert normalized ``[0, 1]`` illumination to GDAL ``gdaldem hillshade`` uint8 DN.

    Matches GDAL's exact quantization:
      - NoData -> ``0``
      - ``cang <= 0`` -> ``1``
      - ``0 < cang <= 1`` -> ``floor(1.5 + 254.0 * cang)`` clamped to ``[1, 255]``
    """
    dn = torch.clamp(torch.floor(1.5 + 254.0 * illumination), min=1.0, max=255.0).to(torch.uint8)
    return torch.where(valid_mask, dn, torch.zeros((), dtype=torch.uint8, device=illumination.device))


def run_hillshade_tiled(
    source: str | Path,
    output_path: str | Path,
    *,
    band: int = 1,
    azimuth: float = 315.0,
    altitude: float = 45.0,
    z_factor: float = 1.0,
    scale: float | None = None,
    output_dtype: str = "uint8",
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
) -> HillshadeRunStats:
    """Execute tiled Horn's 3x3 ``surface.hillshade`` and write a tiled COG."""
    if halo_px < 1:
        raise ValueError(f"Hillshade requires halo_px >= 1 for seam-free 3x3 stencil; got {halo_px}.")
    if not (0.0 <= float(azimuth) <= 360.0):
        raise ValueError(f"azimuth must be in [0, 360]; got {azimuth}.")
    if not (0.0 <= float(altitude) <= 90.0):
        raise ValueError(f"altitude must be in [0, 90]; got {altitude}.")
    if output_dtype not in {"uint8", "float32"}:
        raise ValueError(f"output_dtype must be 'uint8' or 'float32'; got {output_dtype!r}.")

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

    with gdal_vsicurl_env(), rasterio.open(resolved_src) as src:
        band = validate_band(src, band)
        height = int(src.height)
        width = int(src.width)
        transform = src.transform
        validate_north_up_transform(transform)
        north_up = float(transform.e) < 0.0

        dx_m, dy_m, _is_geo = resolve_pixel_spacing_m(src.crs, transform, height, width)
        if scale is None:
            # Automatically use metric spacing for geographic DEMs (EPSG:4326/4269/9705)
            # AND non-meter projected CRSs (e.g. State Plane feet -> meters).
            dx_use, dy_use, scale_use = dx_m, dy_m, 1.0
        else:
            dx_use = abs(float(transform.a))
            dy_use = abs(float(transform.e))
            scale_use = float(scale)

        out_nodata: int | float = (
            HILLSHADE_UINT8_NODATA if output_dtype == "uint8" else HILLSHADE_FLOAT32_NODATA
        )
        tiles = list(iter_raster_tiles(height, width, transform, tile_px=tile_px, halo_px=halo_px))
        total_tiles = len(tiles)

        codec_backend = "gdal-mt-cpu"
        with TiledCogWriter(
            out_path,
            height=height,
            width=width,
            dtype=output_dtype,
            crs=src.crs,
            transform=transform,
            nodata=out_nodata,
            compression=compression,
            as_cog=as_cog,
            resampling="AVERAGE",
            tags={
                "honua_operation": "surface.hillshade",
                "azimuth_deg": f"{azimuth}",
                "altitude_deg": f"{altitude}",
                "z_factor": f"{z_factor}",
                "scale": f"{scale_use}",
                "compute_device": dev_tel.device_str,
            },
        ) as writer:
            codec_backend = writer.codec_backend
            with torch.inference_mode():
                for idx, tile in enumerate(tiles):
                    if cancellation is not None:
                        cancellation.raise_if_cancelled()

                    t_io0 = time.perf_counter()
                    z_np, valid_np = read_tile_float32(src, tile.read_window, band=band)
                    io_ms += (time.perf_counter() - t_io0) * 1000.0

                    t_cmp0 = time.perf_counter()
                    illum_t, valid_out_t = compute_hillshade_tile_torch(
                        z_np,
                        valid_np,
                        dx=dx_use,
                        dy=dy_use,
                        azimuth=azimuth,
                        altitude=altitude,
                        z_factor=z_factor,
                        scale=scale_use,
                        north_up=north_up,
                        compute_edges=compute_edges,
                        device=torch_device,
                    )
                    r_slice, c_slice = tile.core_slice_in_read
                    core_illum = illum_t[r_slice, c_slice]
                    core_valid = valid_out_t[r_slice, c_slice]

                    if output_dtype == "uint8":
                        core_out_t = illumination_to_gdal_uint8(core_illum, core_valid)
                    else:
                        core_out_t = torch.where(
                            core_valid,
                            core_illum,
                            torch.full((), HILLSHADE_FLOAT32_NODATA, dtype=torch.float32, device=torch_device),
                        )

                    valid_pixels += int(core_valid.sum().item())
                    sync_device(torch_device)
                    compute_ms += (time.perf_counter() - t_cmp0) * 1000.0

                    t_io1 = time.perf_counter()
                    writer.write_window(core_out_t.detach().cpu().numpy(), tile.core_window)
                    io_ms += (time.perf_counter() - t_io1) * 1000.0

                    tiles_processed += 1
                    if progress_cb is not None:
                        pct = 10.0 + 80.0 * ((idx + 1) / max(1, total_tiles))
                        progress_cb(pct, f"surface.hillshade {tile.tile_id} ({idx + 1}/{total_tiles})")

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    pixels_total = height * width
    throughput = (pixels_total / 1e6) / max(compute_ms / 1000.0, 1e-9)
    peak_vram = read_gpu_peak_vram_mb(torch_device)

    return HillshadeRunStats(
        output_path=out_path,
        width=width,
        height=height,
        output_dtype=output_dtype,
        tiles_processed=tiles_processed,
        tile_px=tile_px,
        halo_px=halo_px,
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
        dx_used=round(dx_use, 6),
        dy_used=round(dy_use, 6),
        scale_used=round(scale_use, 6),
        codec_backend=codec_backend,
    )


def _run_horn_float32_tiled(
    *,
    operation: str,
    source: str | Path,
    output_path: str | Path,
    band: int,
    z_factor: float,
    scale: float | None,
    compute_edges: bool,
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
) -> TerrainSurfaceRunStats:
    """Shared tiled runner for Horn 3x3 float32 derivatives (`surface.slope`, `surface.aspect`)."""
    if halo_px < 1:
        raise ValueError(f"{operation} requires halo_px >= 1 for seam-free 3x3 stencil; got {halo_px}.")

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
        north_up = float(transform.e) < 0.0

        dx_m, dy_m, _is_geo = resolve_pixel_spacing_m(src.crs, transform, height, width)
        if scale is None:
            dx_use, dy_use, scale_use = dx_m, dy_m, 1.0
        else:
            dx_use = abs(float(transform.a))
            dy_use = abs(float(transform.e))
            scale_use = float(scale)

        tiles = list(iter_raster_tiles(height, width, transform, tile_px=tile_px, halo_px=halo_px))
        total_tiles = len(tiles)
        full_tags = {
            **tags,
            "honua_operation": operation,
            "z_factor": f"{z_factor}",
            "scale": f"{scale_use}",
            "compute_device": dev_tel.device_str,
        }

        with TiledCogWriter(
            out_path,
            height=height,
            width=width,
            dtype="float32",
            crs=src.crs,
            transform=transform,
            nodata=SURFACE_FLOAT32_NODATA,
            compression=compression,
            as_cog=as_cog,
            resampling="AVERAGE",
            tags=full_tags,
        ) as writer:
            codec_backend = writer.codec_backend
            with torch.inference_mode():
                nodata_scalar = torch.full(
                    (), SURFACE_FLOAT32_NODATA, dtype=torch.float32, device=torch_device
                )
                for idx, tile in enumerate(tiles):
                    if cancellation is not None:
                        cancellation.raise_if_cancelled()

                    t_io0 = time.perf_counter()
                    z_np, valid_np = read_tile_float32(src, tile.read_window, band=band)
                    io_ms += (time.perf_counter() - t_io0) * 1000.0

                    t_cmp0 = time.perf_counter()
                    val_t, valid_out_t = tile_fn(
                        z_np,
                        valid_np,
                        dx=dx_use,
                        dy=dy_use,
                        z_factor=z_factor,
                        scale=scale_use,
                        north_up=north_up,
                        compute_edges=compute_edges,
                        device=torch_device,
                    )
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

    return TerrainSurfaceRunStats(
        operation=operation,
        output_path=out_path,
        width=width,
        height=height,
        output_dtype="float32",
        tiles_processed=tiles_processed,
        tile_px=tile_px,
        halo_px=halo_px,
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
        dx_used=round(dx_use, 6),
        dy_used=round(dy_use, 6),
        scale_used=round(scale_use, 6),
        codec_backend=codec_backend,
    )


def run_slope_tiled(
    source: str | Path,
    output_path: str | Path,
    *,
    band: int = 1,
    units: str = "degrees",
    z_factor: float = 1.0,
    scale: float | None = None,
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
) -> TerrainSurfaceRunStats:
    """Execute tiled Horn's 3x3 ``surface.slope`` and write a float32 COG."""
    norm_units = units.strip().lower()
    if norm_units not in {"degrees", "degree", "percent"}:
        raise ValueError(f"Unsupported slope units {units!r}; expected 'degrees' or 'percent'.")
    canonical_units = "percent" if norm_units == "percent" else "degrees"

    return _run_horn_float32_tiled(
        operation="surface.slope",
        source=source,
        output_path=output_path,
        band=band,
        z_factor=z_factor,
        scale=scale,
        compute_edges=compute_edges,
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
        tags={"slope_units": canonical_units},
        tile_fn=lambda z_np, v_np, **kw: compute_slope_tile_torch(
            z_np, v_np, units=canonical_units, **kw
        ),
    )


def run_aspect_tiled(
    source: str | Path,
    output_path: str | Path,
    *,
    band: int = 1,
    z_factor: float = 1.0,
    scale: float | None = None,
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
) -> TerrainSurfaceRunStats:
    """Execute tiled Horn's 3x3 ``surface.aspect`` (compass azimuth [0, 360), flat -1.0)."""
    return _run_horn_float32_tiled(
        operation="surface.aspect",
        source=source,
        output_path=output_path,
        band=band,
        z_factor=z_factor,
        scale=scale,
        compute_edges=compute_edges,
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
        tags={"flat_value": f"{ASPECT_FLAT_VALUE}"},
        tile_fn=compute_aspect_tile_torch,
    )


__all__ = [
    "ASPECT_FLAT_VALUE",
    "HILLSHADE_FLOAT32_NODATA",
    "HILLSHADE_UINT8_NODATA",
    "SURFACE_FLOAT32_NODATA",
    "HillshadeRunStats",
    "TerrainSurfaceRunStats",
    "compute_aspect_tile_torch",
    "compute_hillshade_tile_torch",
    "compute_horn_gradients_tile_torch",
    "compute_slope_tile_torch",
    "illumination_to_gdal_uint8",
    "run_aspect_tiled",
    "run_hillshade_tiled",
    "run_slope_tiled",
]
