"""Unit tests for ``packs.common.fast_io`` (RS-18)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from packs.common.fast_io import load_npz_fast, save_npz_fast, write_cog_fast


def test_save_and_load_npz_fast_uncompressed_and_zstd(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    arrays = {
        "embeddings": rng.standard_normal((128, 64)).astype(np.float32),
        "labels": rng.integers(0, 5, size=(128,), dtype=np.int32),
    }

    p_raw = save_npz_fast(tmp_path / "features.npz", arrays, compression="none")
    assert p_raw.is_file()
    loaded_raw = load_npz_fast(p_raw)
    assert np.array_equal(loaded_raw["embeddings"], arrays["embeddings"])
    assert np.array_equal(loaded_raw["labels"], arrays["labels"])

    # Zstd round-trip (Python 3.14 stdlib compression.zstd or zstandard)
    p_zst = save_npz_fast(tmp_path / "features.npz.zst", arrays, compression="zstd", zstd_level=3)
    assert p_zst.is_file()
    assert p_zst.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"
    loaded_zst = load_npz_fast(p_zst)
    assert np.array_equal(loaded_zst["embeddings"], arrays["embeddings"])
    assert np.array_equal(loaded_zst["labels"], arrays["labels"])

    # Zero lingering .part files
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".part")]

    with pytest.raises(ValueError, match="Unsupported compression"):
        save_npz_fast(tmp_path / "bad.npz", arrays, compression="gzip")  # type: ignore[arg-type]


def test_write_cog_fast_creates_tiled_overviews_and_cleans_stage_file(tmp_path: Path) -> None:
    arr = np.linspace(0.0, 100.0, 256 * 256, dtype=np.float32).reshape(256, 256)
    profile = {
        "crs": "EPSG:32610",
        "transform": from_origin(560000.0, 4120000.0, 10.0, 10.0),
        "nodata": -9999.0,
    }
    out_tif = tmp_path / "fast_burn_severity.tif"
    written = write_cog_fast(arr, profile, out_tif, blocksize=128, overview_factors=(2, 4))
    assert written == out_tif
    assert out_tif.is_file()

    # No lingering staging or .part files
    assert [p.name for p in tmp_path.iterdir()] == ["fast_burn_severity.tif"]

    with rasterio.open(out_tif) as ds:
        assert ds.count == 1
        assert ds.width == 256 and ds.height == 256
        assert ds.profile["tiled"] is True
        assert ds.overviews(1) == [2, 4]
        assert ds.compression.name.upper() == "DEFLATE"
        data = ds.read(1)
        assert np.allclose(data, arr, atol=1e-5)
