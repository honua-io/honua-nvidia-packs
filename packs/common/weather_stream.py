"""Memory-bounded chunked time-window weather loader & cached KD-tree regridder (RS-17).

Prevents host-RAM OOMs (such as the ~15 GB host-RAM spike observed when fetching 48h
global 0.25-deg ERA5 conditioning tensors in one bulk call despite only 5.85 GB GPU VRAM)
by partitioning long 48h–168h time horizons into fixed-duration chunks (default 6h) and
reusing a single cached ``scipy.spatial.cKDTree`` across all chunks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class TimeChunk:
    """One bounded wall-clock slice of weather timestamps."""

    chunk_index: int
    start_index: int
    end_index: int
    timestamps: tuple[datetime, ...]

    @property
    def count(self) -> int:
        return len(self.timestamps)


def _parse_utc(ts: str | datetime) -> datetime:
    if isinstance(ts, str):
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    else:
        dt = ts
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def iter_time_chunks(
    timestamps: Sequence[str | datetime],
    *,
    chunk_hours: float = 6.0,
    max_steps_per_chunk: int | None = None,
) -> Iterator[TimeChunk]:
    """Yield consecutive ``TimeChunk`` windows spanning at most ``chunk_hours``.

    Timestamps are parsed to UTC in caller order; a new chunk starts whenever the
    elapsed span from the chunk's first timestamp reaches ``chunk_hours`` (or when
    ``max_steps_per_chunk`` is reached).
    """
    if chunk_hours <= 0:
        raise ValueError(f"chunk_hours must be positive; got {chunk_hours}.")
    if max_steps_per_chunk is not None and max_steps_per_chunk < 1:
        raise ValueError(f"max_steps_per_chunk must be >= 1; got {max_steps_per_chunk}.")
    if not timestamps:
        return

    parsed = [_parse_utc(ts) for ts in timestamps]
    window = timedelta(hours=float(chunk_hours))

    chunk_idx = 0
    start = 0
    n = len(parsed)
    while start < n:
        t0 = parsed[start]
        end = start + 1
        while end < n:
            if max_steps_per_chunk is not None and (end - start) >= max_steps_per_chunk:
                break
            if (parsed[end] - t0) >= window:
                break
            end += 1
        yield TimeChunk(
            chunk_index=chunk_idx,
            start_index=start,
            end_index=end,
            timestamps=tuple(parsed[start:end]),
        )
        chunk_idx += 1
        start = end


def _latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Project WGS84 lat/lon (degrees) onto unit 3D sphere for exact chord-distance KD-tree queries."""
    lat_r = np.deg2rad(np.asarray(lat_deg, dtype=np.float64).ravel())
    lon_r = np.deg2rad(np.asarray(lon_deg, dtype=np.float64).ravel())
    cos_lat = np.cos(lat_r)
    return np.column_stack((cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)))


def _query_neighbors(
    src_xyz: np.ndarray,
    dst_xyz: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Query ``k`` nearest 3D chord-distance neighbors via ``scipy.spatial.cKDTree`` or chunked NumPy."""
    try:
        from scipy.spatial import cKDTree  # type: ignore[import-not-found]

        tree = cKDTree(src_xyz)
        dists, indices = tree.query(dst_xyz, k=k)
        if k == 1:
            return (
                np.asarray(dists, dtype=np.float64).reshape(-1, 1),
                np.asarray(indices, dtype=np.int64).reshape(-1, 1),
                "scipy.cKDTree",
            )
        return (
            np.asarray(dists, dtype=np.float64),
            np.asarray(indices, dtype=np.int64),
            "scipy.cKDTree",
        )
    except ImportError:
        pass

    # Pure-NumPy chunked exact chord-distance fallback (keeps peak memory bounded for large grids).
    n_dst = dst_xyz.shape[0]
    out_dists = np.empty((n_dst, k), dtype=np.float64)
    out_indices = np.empty((n_dst, k), dtype=np.int64)
    block = 512
    for start in range(0, n_dst, block):
        end = min(n_dst, start + block)
        diff = dst_xyz[start:end, None, :] - src_xyz[None, :, :]
        dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
        if k == 1:
            idx = np.argmin(dist_sq, axis=1)
            out_indices[start:end, 0] = idx
            out_dists[start:end, 0] = np.sqrt(np.maximum(dist_sq[np.arange(end - start), idx], 0.0))
        else:
            part = np.argpartition(dist_sq, kth=k - 1, axis=1)[:, :k]
            rows = np.arange(end - start)[:, None]
            part_d2 = dist_sq[rows, part]
            order = np.argsort(part_d2, axis=1)
            sorted_idx = part[rows, order]
            sorted_d2 = part_d2[rows, order]
            out_indices[start:end] = sorted_idx
            out_dists[start:end] = np.sqrt(np.maximum(sorted_d2, 0.0))
    return out_dists, out_indices, "numpy.chord"


class CachedSpatialRegridder:
    """Caches a ``scipy.spatial.cKDTree`` (or NumPy fallback) neighbor index across streamed time chunks."""

    def __init__(
        self,
        src_lat: np.ndarray,
        src_lon: np.ndarray,
        dst_lat: np.ndarray,
        dst_lon: np.ndarray,
        *,
        method: Literal["nearest", "idw"] = "idw",
        k_neighbors: int = 4,
        idw_power: float = 2.0,
    ) -> None:
        if method not in {"nearest", "idw"}:
            raise ValueError(f"Unsupported regrid method {method!r}; expected 'nearest' or 'idw'.")
        if k_neighbors < 1:
            raise ValueError(f"k_neighbors must be >= 1; got {k_neighbors}.")

        src_lat_arr = np.asarray(src_lat, dtype=np.float64)
        src_lon_arr = np.asarray(src_lon, dtype=np.float64)
        if src_lat_arr.ndim == 1 and src_lon_arr.ndim == 1 and src_lat_arr.shape != src_lon_arr.shape:
            # Convenience: allow 1D regular grid axes (ny,), (nx,) -> meshgrid
            src_lat_grid, src_lon_grid = np.meshgrid(src_lat_arr, src_lon_arr, indexing="ij")
        else:
            if src_lat_arr.shape != src_lon_arr.shape:
                raise ValueError(
                    f"Source lat/lon shapes must match; got {src_lat_arr.shape} vs {src_lon_arr.shape}."
                )
            src_lat_grid, src_lon_grid = src_lat_arr, src_lon_arr

        dst_lat_arr = np.asarray(dst_lat, dtype=np.float64)
        dst_lon_arr = np.asarray(dst_lon, dtype=np.float64)
        if dst_lat_arr.shape != dst_lon_arr.shape:
            raise ValueError(
                f"Target lat/lon shapes must match; got {dst_lat_arr.shape} vs {dst_lon_arr.shape}."
            )

        self.src_spatial_shape = src_lat_grid.shape
        self.dst_spatial_shape = dst_lat_arr.shape
        self.src_size = int(src_lat_grid.size)
        self.dst_size = int(dst_lat_arr.size)
        self.method = method
        self.k_neighbors = 1 if method == "nearest" else min(int(k_neighbors), self.src_size)

        src_xyz = _latlon_to_unit_xyz(src_lat_grid, src_lon_grid)
        dst_xyz = _latlon_to_unit_xyz(dst_lat_arr, dst_lon_arr)

        dists_arr, indices, self.index_backend = _query_neighbors(src_xyz, dst_xyz, self.k_neighbors)
        self._indices = indices
        if self.k_neighbors == 1:
            self._weights = np.ones((self.dst_size, 1), dtype=np.float32)
        else:
            # Exact-point safe inverse-distance weights
            exact = dists_arr <= 1e-12
            has_exact = np.any(exact, axis=1)
            with np.errstate(divide="ignore"):
                inv = np.where(dists_arr > 1e-12, 1.0 / np.power(np.maximum(dists_arr, 1e-12), idw_power), 0.0)
            weights = np.where(has_exact[:, None], exact.astype(np.float64), inv)
            weights_sum = np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
            self._weights = (weights / weights_sum).astype(np.float32)

    def regrid(self, values: np.ndarray) -> np.ndarray:
        """Regrid array whose trailing axes match ``src_spatial_shape`` onto ``dst_spatial_shape``."""
        arr = np.asarray(values, dtype=np.float32)
        src_ndim = len(self.src_spatial_shape)
        if arr.ndim < src_ndim or arr.shape[-src_ndim:] != self.src_spatial_shape:
            raise ValueError(
                f"Expected trailing spatial shape {self.src_spatial_shape}; got {arr.shape}."
            )
        leading_shape = arr.shape[:-src_ndim]
        flat_lead = int(math.prod(leading_shape)) if leading_shape else 1
        flat_src = arr.reshape(flat_lead, self.src_size)

        if self.k_neighbors == 1:
            out_flat = flat_src[:, self._indices[:, 0]]
        else:
            # Gathered: [flat_lead, dst_size, k] -> weighted sum over k
            gathered = flat_src[:, self._indices]
            finite = np.isfinite(gathered)
            safe_vals = np.where(finite, gathered, 0.0)
            eff_w = np.where(finite, self._weights[None, :, :], 0.0)
            w_sum = eff_w.sum(axis=-1)
            out_flat = np.where(
                w_sum > 0.0,
                (safe_vals * eff_w).sum(axis=-1) / np.where(w_sum > 0.0, w_sum, 1.0),
                np.nan,
            )

        return out_flat.reshape(*leading_shape, *self.dst_spatial_shape).astype(np.float32, copy=False)


class ChunkMemoryBudgetExceededError(MemoryError):
    """Raised when a single fetched weather chunk exceeds ``max_chunk_bytes``."""


def stream_regrid_time_chunks(
    timestamps: Sequence[str | datetime],
    fetch_chunk_fn: Callable[[TimeChunk], np.ndarray],
    regridder: CachedSpatialRegridder,
    *,
    chunk_hours: float = 6.0,
    max_steps_per_chunk: int | None = None,
    max_chunk_bytes: int | None = 1024 * 1024 * 1024,  # 1 GiB safety rail per chunk
) -> Iterator[tuple[TimeChunk, np.ndarray]]:
    """Fetch and regrid weather tensors in bounded time chunks to keep host RAM low."""
    if max_chunk_bytes is not None and max_chunk_bytes <= 0:
        raise ValueError(f"max_chunk_bytes must be positive; got {max_chunk_bytes}.")

    for chunk in iter_time_chunks(
        timestamps,
        chunk_hours=chunk_hours,
        max_steps_per_chunk=max_steps_per_chunk,
    ):
        raw = np.asarray(fetch_chunk_fn(chunk), dtype=np.float32)
        if max_chunk_bytes is not None and raw.nbytes > max_chunk_bytes:
            raise ChunkMemoryBudgetExceededError(
                f"Weather chunk {chunk.chunk_index} ({raw.nbytes} bytes) exceeds "
                f"max_chunk_bytes ({max_chunk_bytes} bytes); reduce chunk_hours."
            )
        regridded = regridder.regrid(raw)
        del raw
        yield chunk, regridded
