"""Unit tests for ``packs.common.weather_stream`` (RS-17)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from packs.common.weather_stream import (
    CachedSpatialRegridder,
    ChunkMemoryBudgetExceededError,
    iter_time_chunks,
    stream_regrid_time_chunks,
)


def test_iter_time_chunks_partitions_48h_and_168h_horizons() -> None:
    t0 = datetime(2020, 8, 16, 0, tzinfo=timezone.utc)
    hours_48 = [t0 + timedelta(hours=h) for h in range(48)]
    chunks = list(iter_time_chunks(hours_48, chunk_hours=6.0))
    assert len(chunks) == 8
    assert all(c.count == 6 for c in chunks)
    assert chunks[0].start_index == 0 and chunks[0].end_index == 6
    assert chunks[-1].start_index == 42 and chunks[-1].end_index == 48

    # 168h (7-day) with ISO strings + max_steps_per_chunk cap
    hours_168 = [(t0 + timedelta(hours=h)).isoformat().replace("+00:00", "Z") for h in range(168)]
    capped = list(iter_time_chunks(hours_168, chunk_hours=12.0, max_steps_per_chunk=4))
    assert len(capped) == 42
    assert all(c.count == 4 for c in capped)


def test_cached_spatial_regridder_reuses_kdtree_for_nearest_and_idw() -> None:
    # 0.25-deg source grid covering NorCal
    src_lats = np.linspace(36.0, 39.0, 13)
    src_lons = np.linspace(-124.0, -120.0, 17)
    slat2d, slon2d = np.meshgrid(src_lats, src_lons, indexing="ij")

    # Fine target points inside NorCal
    dst_lats = np.array([37.0, 37.125, 37.5])
    dst_lons = np.array([-122.0, -122.125, -121.5])

    # Linear field f(lat, lon) = 2*lat - lon
    field = (2.0 * slat2d - slon2d).astype(np.float32)
    batch_field = np.stack([field, field + 10.0], axis=0)  # [T=2, H, W]

    regrid_idw = CachedSpatialRegridder(src_lats, src_lons, dst_lats, dst_lons, method="idw", k_neighbors=4)
    out_idw = regrid_idw.regrid(batch_field)
    assert out_idw.shape == (2, 3)
    expected = (2.0 * dst_lats - dst_lons).astype(np.float32)
    # Exact grid node (37.0, -122.0) and midpoint (37.125, -122.125) match closely!
    assert np.allclose(out_idw[0], expected, atol=1e-2)
    assert np.allclose(out_idw[1], expected + 10.0, atol=1e-2)

    regrid_nn = CachedSpatialRegridder(slat2d, slon2d, dst_lats, dst_lons, method="nearest")
    out_nn = regrid_nn.regrid(field)
    assert out_nn.shape == (3,)
    assert np.isclose(out_nn[0], expected[0], atol=1e-5)


def test_stream_regrid_time_chunks_bounds_memory_and_enforces_chunk_cap() -> None:
    t0 = datetime(2020, 8, 16, 0, tzinfo=timezone.utc)
    timestamps = [t0 + timedelta(hours=h) for h in range(24)]

    src_lats = np.linspace(36.0, 39.0, 13)
    src_lons = np.linspace(-124.0, -120.0, 17)
    dst_lat, dst_lon = np.meshgrid(np.linspace(36.5, 38.5, 5), np.linspace(-123.0, -121.0, 6), indexing="ij")
    regridder = CachedSpatialRegridder(src_lats, src_lons, dst_lat, dst_lon, method="idw")

    seen_chunk_sizes: list[int] = []

    def _fetch(chunk):
        seen_chunk_sizes.append(chunk.count)
        # [T_chunk, V=2, H=13, W=17]
        return np.full((chunk.count, 2, 13, 17), float(chunk.chunk_index + 1), dtype=np.float32)

    outputs = list(stream_regrid_time_chunks(timestamps, _fetch, regridder, chunk_hours=6.0))
    assert len(outputs) == 4
    assert seen_chunk_sizes == [6, 6, 6, 6]
    for idx, (chunk, arr) in enumerate(outputs):
        assert chunk.chunk_index == idx
        assert arr.shape == (6, 2, 5, 6)
        assert np.allclose(arr, float(idx + 1))

    # Exceeding max_chunk_bytes raises ChunkMemoryBudgetExceededError
    with pytest.raises(ChunkMemoryBudgetExceededError):
        list(
            stream_regrid_time_chunks(
                timestamps,
                _fetch,
                regridder,
                chunk_hours=6.0,
                max_chunk_bytes=128,
            )
        )
