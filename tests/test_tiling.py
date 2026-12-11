"""Unit tests for bounded COG windowing & halo-blended mosaic stitching."""

from __future__ import annotations

import numpy as np
import pytest

from packs.common.tiling import iter_cog_windows, stitch_tile_mosaic


def test_iter_cog_windows_covers_full_raster_with_clamped_halos() -> None:
    windows = list(iter_cog_windows(height=700, width=650, tile_px=512, halo_px=64))
    assert len(windows) == 4  # 2x2 grid

    # Verify core windows partition the entire raster without gaps or overlaps
    covered = np.zeros((700, 650), dtype=np.int32)
    for tw in windows:
        r0 = int(tw.core_window.row_off)
        c0 = int(tw.core_window.col_off)
        r1 = r0 + int(tw.core_window.height)
        c1 = c0 + int(tw.core_window.width)
        covered[r0:r1, c0:c1] += 1

        # Read window always stays inside raster bounds
        assert tw.read_window.row_off >= 0
        assert tw.read_window.col_off >= 0
        assert tw.read_window.row_off + tw.read_window.height <= 700
        assert tw.read_window.col_off + tw.read_window.width <= 650

    assert np.all(covered == 1)


def test_stitch_tile_mosaic_preserves_constant_field_and_measures_seam_variance() -> None:
    h, w = 128, 128
    windows = list(iter_cog_windows(h, w, tile_px=64, halo_px=16))
    assert len(windows) == 4

    # Constant field -> exact reconstruction & ~0 variance
    const_tiles = [
        (tw, np.full((int(tw.read_window.height), int(tw.read_window.width)), 0.75, dtype=np.float32))
        for tw in windows
    ]
    mosaic, var = stitch_tile_mosaic(h, w, const_tiles)
    assert np.allclose(mosaic, 0.75, atol=1e-5)
    assert float(var.max()) < 1e-6

    # Divergent tile predictions on overlap seam -> non-zero uncertainty variance in halo strip
    divergent_tiles = [
        (tw, np.full((int(tw.read_window.height), int(tw.read_window.width)), 0.2 if i % 2 == 0 else 0.8, dtype=np.float32))
        for i, tw in enumerate(windows)
    ]
    _, div_var = stitch_tile_mosaic(h, w, divergent_tiles)
    assert float(div_var[64, 64]) > 0.05
    assert float(div_var[0, 0]) == 0.0  # corner observed by single tile only


def test_iter_cog_windows_rejects_invalid_args() -> None:
    with pytest.raises(ValueError):
        list(iter_cog_windows(0, 100))
    with pytest.raises(ValueError):
        list(iter_cog_windows(100, 100, tile_px=0))
    with pytest.raises(ValueError):
        list(iter_cog_windows(100, 100, halo_px=-1))
