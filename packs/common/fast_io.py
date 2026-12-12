"""Fast artifact serialization helpers eliminating idle GPU minutes (RS-18).

Eliminates two empirically measured CPU bottlenecks inside GPU containers:
  1. ``np.savez_compressed`` single-threaded zlib compression (which caused live
     Earth-2 job ``62f01d36`` to miss its 1800 s timeout by 4 s): ``save_npz_fast``
     defaults to uncompressed ``np.savez`` (<1 s) with optional fast ``zstd``
     compression and atomic ``os.replace`` writes.
  2. Double-DEFLATE staging in COG writing (where CPU COG I/O consumed 95.6% of
     E2E hillshade runtime): ``write_cog_fast`` stages an uncompressed tiled
     GeoTIFF, builds overviews with ``GDAL_NUM_THREADS=ALL_CPUS``, and performs
     a single compressed COG translate into the final path.
"""

from __future__ import annotations

import io
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np


def _zstd_compress(data: bytes, level: int) -> bytes:
    try:
        from compression import zstd as std_zstd  # type: ignore[import-not-found]

        return std_zstd.compress(data, level=level)
    except ImportError:
        pass
    try:
        import zstandard  # type: ignore[import-not-found]

        return zstandard.ZstdCompressor(level=level).compress(data)
    except ImportError as exc:
        raise RuntimeError(
            "zstd compression requested but neither Python 3.14 compression.zstd nor zstandard is installed."
        ) from exc


def _zstd_decompress(data: bytes) -> bytes:
    try:
        from compression import zstd as std_zstd  # type: ignore[import-not-found]

        return std_zstd.decompress(data)
    except ImportError:
        pass
    try:
        import zstandard  # type: ignore[import-not-found]

        return zstandard.ZstdDecompressor().decompress(data)
    except ImportError as exc:
        raise RuntimeError(
            "zstd decompression requested but neither Python 3.14 compression.zstd nor zstandard is installed."
        ) from exc


def save_npz_fast(
    path: str | Path,
    arrays: Mapping[str, Any],
    *,
    compression: Literal["none", "zstd"] = "none",
    zstd_level: int = 3,
) -> Path:
    """Persist named NumPy arrays rapidly without single-threaded zlib bottleneck.

    - ``compression="none"`` (default): atomic uncompressed ``np.savez`` (<1 s for
      typical 100–300 MB feature/ensemble archives).
    - ``compression="zstd"``: atomic Zstandard-compressed ``.npz`` stream (fast
      multi-100 MB/s compression ratio without zlib stall).
    """
    if compression not in {"none", "zstd"}:
        raise ValueError(f"Unsupported compression {compression!r}; expected 'none' or 'zstd'.")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.part"
    try:
        if compression == "none":
            with tmp_path.open("wb") as fh:
                np.savez(fh, **dict(arrays))
        else:
            buf = io.BytesIO()
            np.savez(buf, **dict(arrays))
            compressed = _zstd_compress(buf.getvalue(), level=zstd_level)
            tmp_path.write_bytes(compressed)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_npz_fast(
    path: str | Path,
    *,
    compression: Literal["auto", "none", "zstd"] = "auto",
) -> dict[str, np.ndarray]:
    """Load an archive written by ``save_npz_fast`` (supports uncompressed or zstd)."""
    target = Path(path)
    raw = target.read_bytes()
    use_zstd = compression == "zstd" or (
        compression == "auto" and (target.suffix.lower() == ".zst" or raw[:4] == b"\x28\xb5\x2f\xfd")
    )
    payload = _zstd_decompress(raw) if use_zstd else raw
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def write_cog_fast(
    array: np.ndarray,
    profile: Mapping[str, Any],
    out_path: str | Path,
    *,
    compress: str = "DEFLATE",
    predictor: int | None = None,
    blocksize: int = 512,
    overview_factors: Sequence[int] = (2, 4, 8),
    resampling: str = "average",
    num_threads: str = "ALL_CPUS",
    stage_uncompressed: bool = True,
) -> Path:
    """Write a valid Cloud-Optimized GeoTIFF using uncompressed staging + parallel GDAL I/O.

    Eliminates double-DEFLATE CPU compression by writing an uncompressed tiled staging
    GeoTIFF, computing overviews across ``GDAL_NUM_THREADS=ALL_CPUS``, and performing
    one final COG copy into ``out_path`` via atomic ``os.replace``.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.shutil import copy as rio_copy

    arr = np.asarray(array)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D (H,W) or 3D (B,H,W) array; got shape {arr.shape}.")

    bands, height, width = arr.shape
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage_path = target.parent / f".{target.name}.{os.getpid()}.stage.tif"
    tmp_cog = target.parent / f".{target.name}.{os.getpid()}.cog.part"

    resamp_enum = getattr(Resampling, resampling, Resampling.average)

    base_profile: dict[str, Any] = dict(profile)
    base_profile.update(
        {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": bands,
            "dtype": str(arr.dtype),
            "tiled": True,
            "blockxsize": min(blocksize, max(16, (width // 16) * 16)) if width >= 16 else 16,
            "blockysize": min(blocksize, max(16, (height // 16) * 16)) if height >= 16 else 16,
            "BIGTIFF": "IF_SAFER",
        }
    )
    if stage_uncompressed:
        base_profile.pop("compress", None)
        base_profile.pop("predictor", None)

    eff_predictor = predictor
    if eff_predictor is None and compress.upper() in {"DEFLATE", "LZW", "ZSTD"}:
        eff_predictor = 3 if np.issubdtype(arr.dtype, np.floating) else 2

    cog_opts: dict[str, Any] = {
        "driver": "GTiff",
        "tiled": True,
        "blockxsize": blocksize,
        "blockysize": blocksize,
        "compress": compress,
        "COPY_SRC_OVERVIEWS": "YES",
        "BIGTIFF": "IF_SAFER",
        "NUM_THREADS": num_threads,
    }
    if eff_predictor is not None:
        cog_opts["predictor"] = eff_predictor

    valid_factors = [int(f) for f in overview_factors if f > 1 and min(height, width) // int(f) >= 2]

    try:
        with rasterio.Env(GDAL_NUM_THREADS=num_threads, GDAL_TIFF_OVR_BLOCKSIZE=str(blocksize)):
            with rasterio.open(stage_path, "w", **base_profile) as dst:
                dst.write(arr)
                if valid_factors:
                    dst.build_overviews(valid_factors, resamp_enum)
                    dst.update_tags(ns="rio_overview", resampling=resampling)

            rio_copy(stage_path, tmp_cog, **cog_opts)
        os.replace(tmp_cog, target)
    except BaseException:
        tmp_cog.unlink(missing_ok=True)
        raise
    finally:
        stage_path.unlink(missing_ok=True)

    return target
