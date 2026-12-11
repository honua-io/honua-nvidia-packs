"""Windowed Cloud Optimized GeoTIFF (COG) tiling with halo overlap blending.

Streams bounded tiles (default 512x512 with 64px halo) so GPU VRAM and container
RAM stay strictly bounded regardless of scene extent.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from rasterio.windows import Window


@dataclass(frozen=True)
class TileWindow:
    """Describes one core tile plus its padded halo read window."""

    tile_id: str
    row_idx: int
    col_idx: int
    core_window: Window
    read_window: Window
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int

    @property
    def core_slice_in_read(self) -> tuple[slice, slice]:
        """Row/col slice extracting the non-overlapping core region from the padded read."""
        row_start = int(self.core_window.row_off - self.read_window.row_off)
        col_start = int(self.core_window.col_off - self.read_window.col_off)
        row_end = row_start + int(self.core_window.height)
        col_end = col_start + int(self.core_window.width)
        return (slice(row_start, row_end), slice(col_start, col_end))


def iter_cog_windows(
    height: int,
    width: int,
    *,
    tile_px: int = 512,
    halo_px: int = 64,
) -> Iterator[TileWindow]:
    """Yield bounded tile windows with symmetric halo padding clamped to raster bounds."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Raster dimensions must be positive; got ({height}, {width}).")
    if tile_px <= 0:
        raise ValueError(f"tile_px must be positive; got {tile_px}.")
    if halo_px < 0:
        raise ValueError(f"halo_px must be non-negative; got {halo_px}.")

    tile_num = 0
    for row_idx, row_off in enumerate(range(0, height, tile_px)):
        core_h = min(tile_px, height - row_off)
        for col_idx, col_off in enumerate(range(0, width, tile_px)):
            core_w = min(tile_px, width - col_off)
            tile_num += 1

            read_row_off = max(0, row_off - halo_px)
            read_col_off = max(0, col_off - halo_px)
            read_row_end = min(height, row_off + core_h + halo_px)
            read_col_end = min(width, col_off + core_w + halo_px)

            core_win = Window(col_off=col_off, row_off=row_off, width=core_w, height=core_h)
            read_win = Window(
                col_off=read_col_off,
                row_off=read_row_off,
                width=read_col_end - read_col_off,
                height=read_row_end - read_row_off,
            )

            yield TileWindow(
                tile_id=f"TILE #{tile_num:02d}",
                row_idx=row_idx,
                col_idx=col_idx,
                core_window=core_win,
                read_window=read_win,
                pad_top=row_off - read_row_off,
                pad_bottom=read_row_end - (row_off + core_h),
                pad_left=col_off - read_col_off,
                pad_right=read_col_end - (col_off + core_w),
            )


def stitch_tile_mosaic(
    height: int,
    width: int,
    tiles: list[tuple[TileWindow, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Stitch padded tile score arrays into a seamless mosaic and compute halo overlap variance.

    Returns:
        mosaic: (height, width) float32 weighted mean of tile predictions.
        variance: (height, width) float32 overlap variance across halo seams (uncertainty signal).
    """
    sum_arr = np.zeros((height, width), dtype=np.float64)
    sum_sq_arr = np.zeros((height, width), dtype=np.float64)
    weight_arr = np.zeros((height, width), dtype=np.float64)
    count_arr = np.zeros((height, width), dtype=np.int32)

    for tile, data in tiles:
        arr = np.asarray(data, dtype=np.float64)
        expected_shape = (int(tile.read_window.height), int(tile.read_window.width))
        if arr.shape != expected_shape:
            raise ValueError(
                f"Tile {tile.tile_id} shape {arr.shape} does not match read_window {expected_shape}."
            )

        # Raised-cosine / linear taper across halo margins gives seam-free blending while
        # preserving full weight (1.0) inside the core tile region.
        h, w = expected_shape
        wy = np.ones(h, dtype=np.float64)
        wx = np.ones(w, dtype=np.float64)
        if tile.pad_top > 0:
            wy[: tile.pad_top] = np.linspace(0.15, 1.0, tile.pad_top)
        if tile.pad_bottom > 0:
            wy[h - tile.pad_bottom :] = np.linspace(1.0, 0.15, tile.pad_bottom)
        if tile.pad_left > 0:
            wx[: tile.pad_left] = np.linspace(0.15, 1.0, tile.pad_left)
        if tile.pad_right > 0:
            wx[w - tile.pad_right :] = np.linspace(1.0, 0.15, tile.pad_right)
        weights = np.outer(wy, wx)

        r0 = int(tile.read_window.row_off)
        r1 = r0 + h
        c0 = int(tile.read_window.col_off)
        c1 = c0 + w

        sum_arr[r0:r1, c0:c1] += arr * weights
        sum_sq_arr[r0:r1, c0:c1] += (arr ** 2) * weights
        weight_arr[r0:r1, c0:c1] += weights
        count_arr[r0:r1, c0:c1] += 1

    safe_w = np.where(weight_arr > 0, weight_arr, 1.0)
    mean = sum_arr / safe_w
    var = np.maximum(0.0, (sum_sq_arr / safe_w) - (mean ** 2))
    # Pixels observed by a single tile have zero seam variance.
    var = np.where(count_arr > 1, var, 0.0)
    return mean.astype(np.float32), var.astype(np.float32)
