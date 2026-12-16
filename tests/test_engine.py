"""PACK offline tests for honua_nvidia.engine (no torch or earth2studio)."""

import hashlib
import io
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

from honua_nvidia import engine
from honua_nvidia.engine import Earth2Engine, load_engine


def _make_tar(path: Path, entries: list[tuple[str, bytes, int | None, str | None]]) -> None:
    with tarfile.open(path, "w") as archive:
        for name, data, kind, linkname in entries:
            info = tarfile.TarInfo(name=name)
            if kind is not None:
                info.type = kind
                info.linkname = linkname or ""
                archive.addfile(info)
            else:
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))


def test_importing_engine_does_not_load_torch_or_earth2studio() -> None:
    """PACK: importing engine keeps torch and earth2studio out of module-level imports."""
    assert "torch" not in sys.modules
    assert "earth2studio" not in sys.modules
    assert hasattr(engine, "Earth2Engine")
    assert hasattr(engine, "load_engine")


def test_wrapped_source_digest_matches_contiguous_bytes_in_call_order() -> None:
    """PACK: _DigestSource hashes numpy.ascontiguousarray(values).tobytes() in call order."""
    raw_a = np.arange(6, dtype=np.float32).reshape(2, 3).T
    assert not raw_a.flags["C_CONTIGUOUS"]
    da_a = xr.DataArray(raw_a, dims=("x", "y"))
    raw_b = np.array([[10.5, 20.5]], dtype=np.float64)
    da_b = xr.DataArray(raw_b, dims=("x", "y"))
    responses: list[xr.DataArray] = [da_a, da_b]

    def fake_source(time: Any, variable: Any) -> xr.DataArray:
        return responses.pop(0)

    wrapped = engine._DigestSource(fake_source)
    out_a = wrapped(["2026-07-01"], ["t2m"])
    out_b = wrapped(["2026-07-01"], ["u10m"])

    assert out_a is da_a
    assert out_b is da_b
    expected = hashlib.sha256()
    expected.update(np.ascontiguousarray(raw_a).tobytes())
    expected.update(np.ascontiguousarray(raw_b).tobytes())
    assert wrapped.digest == expected.hexdigest()


def test_wrapped_source_digest_depends_on_call_order() -> None:
    """PACK: _DigestSource produces a different digest when arrays arrive in reverse order."""
    arr_a = np.array([1.0, 2.0], dtype=np.float64)
    arr_b = np.array([3.0, 4.0], dtype=np.float64)

    w1 = engine._DigestSource(lambda idx: arr_a if idx == 0 else arr_b)
    w1(0)
    w1(1)

    w2 = engine._DigestSource(lambda idx: arr_a if idx == 0 else arr_b)
    w2(1)
    w2(0)

    assert w1.digest != w2.digest


def test_normalize_dataset_drops_singleton_extra_dim_by_selection() -> None:
    """PACK: _normalize_dataset drops an extra size-one dimension by selection without averaging."""
    vals = np.array([[[[[280.25, 281.75], [282.5, 283.0]]]]], dtype=np.float64)
    ds = xr.Dataset(
        {"t2m": (("ensemble", "time", "lead_time", "lat", "lon"), vals)},
        coords={
            "ensemble": [0],
            "time": np.array(["2026-07-01T00:00:00"], dtype="datetime64[ns]"),
            "lead_time": np.array([np.timedelta64(6, "h")], dtype="timedelta64[ns]"),
            "lat": [37.0, 37.25],
            "lon": [237.5, 237.75],
        },
    )
    normalized = engine._normalize_dataset(ds)
    assert set(normalized.sizes) == {"time", "lead_time", "lat", "lon"}
    assert "ensemble" not in normalized.coords
    np.testing.assert_array_equal(normalized["t2m"].to_numpy(), vals[0])


def test_normalize_dataset_refuses_non_singleton_extra_dim_or_missing_dim() -> None:
    """PACK: _normalize_dataset raises ValueError on extra dims of size > 1 or missing dims."""
    ds_ens = xr.Dataset(
        {"t2m": (("ensemble", "time", "lead_time", "lat", "lon"), np.zeros((2, 1, 1, 2, 2)))},
        coords={"ensemble": [0, 1], "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    with pytest.raises(ValueError, match="ensemble"):
        engine._normalize_dataset(ds_ens)

    ds_missing = xr.Dataset({"t2m": (("time", "lat", "lon"), np.zeros((1, 2, 2)))})
    with pytest.raises(ValueError, match="lead_time"):
        engine._normalize_dataset(ds_missing)


def test_earth2_engine_refuses_cpu_or_blank_device() -> None:
    """PACK: Earth2Engine refuses CPU fallback or blank device strings at construction."""
    with pytest.raises(ValueError):
        Earth2Engine(object(), object(), "cpu")
    with pytest.raises(ValueError):
        Earth2Engine(object(), object(), "   ")
    eng = Earth2Engine(object(), object(), "cuda")
    assert isinstance(eng, Earth2Engine)


def test_load_engine_refuses_existing_model_folder(tmp_path: Path) -> None:
    """PACK: load_engine refuses when workdir/model already exists before unpacking."""
    weights = tmp_path / "weights.tar"
    _make_tar(weights, [("model.bin", b"ok", None, None)])
    (tmp_path / "model").mkdir()

    with pytest.raises(FileExistsError):
        load_engine(weights, tmp_path)


def test_load_engine_refuses_tar_path_traversal(tmp_path: Path) -> None:
    """PACK: load_engine refuses a tar archive with a member path escaping workdir/model."""
    weights = tmp_path / "escape.tar"
    _make_tar(weights, [("../escape.txt", b"bad", None, None)])

    with pytest.raises(tarfile.FilterError):
        load_engine(weights, tmp_path)
    assert not (tmp_path / "escape.txt").exists()


def test_load_engine_refuses_tar_symlink_outside_folder(tmp_path: Path) -> None:
    """PACK: load_engine refuses a tar archive containing a symlink leaving workdir/model."""
    weights = tmp_path / "symlink.tar"
    _make_tar(weights, [("evil_link", b"", tarfile.SYMTYPE, "/etc/passwd")])

    with pytest.raises(tarfile.FilterError):
        load_engine(weights, tmp_path)
