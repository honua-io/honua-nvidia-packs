"""PACK offline tests for honua_nvidia.engine (no torch or earth2studio)."""

import hashlib
import io
import json
import sys
import tarfile
import types
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, NoReturn

import numpy as np
import pytest
import xarray as xr

from honua_nvidia import engine
from honua_nvidia.contract import local_context
from honua_nvidia.engine import (
    AifsEngine,
    Earth2Engine,
    GfsEngine,
    archive_digest,
    checkpoint_sha256,
    load_engine,
)
from honua_nvidia.fire_weather import REQUEST_SCHEMA, run


def _make_tar(
    path: Path,
    entries: list[tuple[str, bytes, bytes | None, str | None]],
    *,
    mode: Literal["w", "w:gz"] = "w",
    mtime: int = 0,
    uid: int = 0,
) -> None:
    with tarfile.open(path, mode) as archive:
        for name, data, kind, linkname in entries:
            info = tarfile.TarInfo(name=name)
            info.mtime = mtime
            info.uid = uid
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
    assert hasattr(engine, "AifsEngine")
    assert hasattr(engine, "GfsEngine")
    assert hasattr(engine, "load_engine")
    assert hasattr(engine, "archive_digest")
    assert hasattr(engine, "checkpoint_sha256")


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


@pytest.mark.parametrize("model", ["fourcastnet3", "aifs_single_1_1"])
def test_load_engine_refuses_existing_model_folder(tmp_path: Path, model: str) -> None:
    """PACK: load_engine refuses when workdir/model already exists before unpacking."""
    weights = tmp_path / f"{model}.tar"
    _make_tar(weights, [("model.bin", b"ok", None, None)])
    work_dir = tmp_path / f"work_{model}"
    work_dir.mkdir()
    (work_dir / "model").mkdir()

    with pytest.raises(FileExistsError):
        load_engine(model, weights, work_dir)
    assert "torch" not in sys.modules
    assert "earth2studio" not in sys.modules

    work_sym = tmp_path / f"sym_{model}"
    work_sym.mkdir()
    (work_sym / "model").symlink_to(tmp_path / "nowhere")
    with pytest.raises(FileExistsError):
        load_engine(model, weights, work_sym)


@pytest.mark.parametrize("model", ["fourcastnet3", "aifs_single_1_1"])
def test_load_engine_refuses_tar_path_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """PACK: load_engine refuses a tar archive with a member path escaping workdir/model."""
    _install_stub_earth2_modules(monkeypatch, [True])
    weights = tmp_path / f"escape_{model}.tar"
    _make_tar(weights, [("../escape.txt", b"bad", None, None)])
    workdir = tmp_path / f"work_{model}"
    workdir.mkdir()

    with pytest.raises(tarfile.FilterError):
        load_engine(model, weights, workdir)
    assert not (tmp_path / "escape.txt").exists()


def test_load_engine_refuses_tar_symlink_outside_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PACK: load_engine refuses a tar archive containing a symlink leaving workdir/model."""
    _install_stub_earth2_modules(monkeypatch, [True])
    weights = tmp_path / "symlink.tar"
    _make_tar(weights, [("evil_link", b"", tarfile.SYMTYPE, "/etc/passwd")])

    with pytest.raises(tarfile.FilterError):
        load_engine("fourcastnet3", weights, tmp_path)


def test_archive_digest_matches_hand_derived_sha256sum_manifest(tmp_path: Path) -> None:
    """PACK: archive_digest matches the SHA-256 of sorted sha256sum lines over regular files."""
    big = b"W" * 70_000 + b"end"
    small = b"config-bytes\n"
    tar_path = tmp_path / "weights.tar"
    _make_tar(
        tar_path,
        [
            (".", b"", tarfile.DIRTYPE, None),
            ("./sub/", b"", tarfile.DIRTYPE, None),
            ("./sub/weights.bin", big, None, None),
            ("a.json", small, None, None),
        ],
    )
    h_small = hashlib.sha256(small).hexdigest()
    h_big = hashlib.sha256(big).hexdigest()
    manifest = f"{h_small}  a.json\n{h_big}  sub/weights.bin\n"
    expected = hashlib.sha256(manifest.encode("utf-8")).hexdigest()

    assert archive_digest(tar_path) == expected


def test_archive_digest_same_across_repacking_and_changes_on_one_byte(tmp_path: Path) -> None:
    """PACK: archive_digest ignores order, mtime, ./ prefix, and compression, and catches 1 byte."""
    data_a = b"alpha-weights-data"
    data_b = b"beta-weights-data"
    tar_one = tmp_path / "one.tar"
    tar_two = tmp_path / "two.tar.gz"
    tar_mod = tmp_path / "mod.tar"

    _make_tar(
        tar_one,
        [("sub/b.bin", data_b, None, None), ("a.bin", data_a, None, None)],
        mode="w",
        mtime=100,
        uid=1000,
    )
    _make_tar(
        tar_two,
        [
            ("./", b"", tarfile.DIRTYPE, None),
            ("./a.bin", data_a, None, None),
            ("././sub/b.bin", data_b, None, None),
        ],
        mode="w:gz",
        mtime=1_700_000_000,
        uid=0,
    )
    _make_tar(
        tar_mod,
        [("sub/b.bin", b"beta-weights-datb", None, None), ("a.bin", data_a, None, None)],
        mode="w",
        mtime=100,
        uid=1000,
    )

    assert tar_one.read_bytes() != tar_two.read_bytes()
    assert archive_digest(tar_one) == archive_digest(tar_two)
    assert archive_digest(tar_one) != archive_digest(tar_mod)


@pytest.mark.parametrize(
    ("name", "kind", "linkname"),
    [
        ("sym.bin", tarfile.SYMTYPE, "a.bin"),
        ("hard.bin", tarfile.LNKTYPE, "a.bin"),
        ("chrdev", tarfile.CHRTYPE, ""),
        ("blkdev", tarfile.BLKTYPE, ""),
        ("pipe", tarfile.FIFOTYPE, ""),
    ],
)
def test_archive_digest_refuses_links_and_devices(
    tmp_path: Path, name: str, kind: bytes, linkname: str
) -> None:
    """PACK: archive_digest refuses symlinks, hardlinks, and device/FIFO members."""
    tar_path = tmp_path / "bad_member.tar"
    _make_tar(tar_path, [("a.bin", b"ok", None, None), (name, b"", kind, linkname)])

    with pytest.raises(ValueError):
        archive_digest(tar_path)


@pytest.mark.parametrize(
    ("entries",),
    [
        ([("", b"x", None, None)],),
        ([(".", b"x", None, None)],),
        ([("./", b"x", None, None)],),
        ([("/abs.bin", b"x", None, None)],),
        ([(".//abs.bin", b"x", None, None)],),
        ([("../up.bin", b"x", None, None)],),
        ([("./../up.bin", b"x", None, None)],),
        ([("a/../b.bin", b"x", None, None)],),
        ([("bad\nname.bin", b"x", None, None)],),
        ([("../baddir/", b"", tarfile.DIRTYPE, None), ("a.bin", b"x", None, None)],),
        ([("/absdir/", b"", tarfile.DIRTYPE, None), ("a.bin", b"x", None, None)],),
        ([("a.bin", b"1", None, None), ("a.bin", b"2", None, None)],),
        ([("a.bin", b"1", None, None), ("./a.bin", b"1", None, None)],),
    ],
)
def test_archive_digest_refuses_bad_and_duplicate_names(
    tmp_path: Path, entries: list[tuple[str, bytes, bytes | None, str | None]]
) -> None:
    """PACK: archive_digest refuses empty, absolute, traversal, and duplicate member names."""
    tar_path = tmp_path / "bad_name.tar"
    _make_tar(tar_path, entries)

    with pytest.raises(ValueError):
        archive_digest(tar_path)


def test_archive_digest_refuses_empty_folder_only_and_non_tar(tmp_path: Path) -> None:
    """PACK: archive_digest refuses empty archives, folder-only archives, and non-tar files."""
    empty_tar = tmp_path / "empty.tar"
    _make_tar(empty_tar, [])
    with pytest.raises(ValueError):
        archive_digest(empty_tar)

    dirs_only = tmp_path / "dirs.tar"
    _make_tar(dirs_only, [(".", b"", tarfile.DIRTYPE, None), ("sub/", b"", tarfile.DIRTYPE, None)])
    with pytest.raises(ValueError):
        archive_digest(dirs_only)

    not_tar = tmp_path / "plain.bin"
    not_tar.write_bytes(b"not a tar archive at all")
    with pytest.raises(ValueError):
        archive_digest(not_tar)

    zero_bytes = tmp_path / "zero.tar"
    zero_bytes.write_bytes(b"")
    with pytest.raises(ValueError):
        archive_digest(zero_bytes)

    with pytest.raises(ValueError):
        archive_digest(tmp_path / "missing.tar")
    with pytest.raises(ValueError):
        archive_digest(tmp_path)
    not_a_path: Any = str(empty_tar)
    with pytest.raises(ValueError):
        archive_digest(not_a_path)


def test_load_engine_docstring_warns_about_aifs_pickle_weights() -> None:
    """PACK: load_engine docstring states that AIFS weights are a pickle from the publisher."""
    doc = load_engine.__doc__ or ""
    assert "pickle" in doc.lower()
    assert "publisher" in doc.lower()


def test_load_engine_refuses_unknown_model_and_weights_mismatches_before_imports(
    tmp_path: Path,
) -> None:
    """PACK: load_engine refuses unknown model, gfs with weights, and card model without weights."""
    tar_path = tmp_path / "weights.tar"
    _make_tar(tar_path, [("a.bin", b"ok", None, None)])

    with pytest.raises(ValueError):
        load_engine("unknown_model", tar_path, tmp_path)
    bad_model: Any = 123
    with pytest.raises(ValueError):
        load_engine(bad_model, tar_path, tmp_path)
    with pytest.raises(ValueError):
        load_engine("gfs", tar_path, tmp_path)
    with pytest.raises(ValueError):
        load_engine("fourcastnet3", None, tmp_path)
    with pytest.raises(ValueError):
        load_engine("aifs_single_1_1", None, tmp_path)

    assert "torch" not in sys.modules
    assert "earth2studio" not in sys.modules


def test_load_engine_refuses_non_dir_workdir_and_non_file_weights(tmp_path: Path) -> None:
    """PACK: load_engine refuses a non-folder workdir or non-file weights before heavy imports."""
    tar_path = tmp_path / "weights.tar"
    _make_tar(tar_path, [("a.bin", b"ok", None, None)])
    regular_file = tmp_path / "not_a_dir.txt"
    regular_file.write_text("hi", encoding="utf-8")
    missing_dir = tmp_path / "missing_dir"
    bad_dir_str: Any = str(tmp_path)

    for model, w in (("fourcastnet3", tar_path), ("aifs_single_1_1", tar_path), ("gfs", None)):
        for bad_workdir in (regular_file, missing_dir, bad_dir_str):
            with pytest.raises(ValueError):
                load_engine(model, w, bad_workdir)

    weights_dir = tmp_path / "weights_dir"
    weights_dir.mkdir()
    missing_weights = tmp_path / "missing.tar"
    bad_weights_str: Any = str(tar_path)
    for model in ("fourcastnet3", "aifs_single_1_1"):
        for bad_weights in (weights_dir, missing_weights, bad_weights_str):
            with pytest.raises(ValueError):
                load_engine(model, bad_weights, tmp_path)

    assert "torch" not in sys.modules
    assert "earth2studio" not in sys.modules


def test_gfs_engine_returns_dataset_digest_and_integrates_with_run(tmp_path: Path) -> None:
    """PACK: GfsEngine reads source DataArray, computes known digest, and runs through pack."""
    out_vars = ["d2m", "t2m", "tp06", "u10m", "v10m"]
    lats = np.array([37.0, 37.25, 37.5], dtype=np.float64)
    lons = np.array([237.5, 237.75, 238.0], dtype=np.float64)
    recorded: list[tuple[Any, Any, Any]] = []
    values = np.arange(1 * 2 * 5 * 3 * 3, dtype=np.float64).reshape(1, 2, 5, 3, 3)

    def fake_source(time: Any, lead_time: Any, variable: Any) -> xr.DataArray:
        recorded.append((time, lead_time, variable))
        return xr.DataArray(
            values,
            dims=("time", "lead_time", "variable", "lat", "lon"),
            coords={
                "time": time,
                "lead_time": lead_time.astype("timedelta64[ns]"),
                "variable": variable,
                "lat": lats,
                "lon": lons,
            },
        )

    eng = GfsEngine(fake_source)
    init_at = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    fc = eng.forecast(init_at, 2, seed=99)

    assert len(recorded) == 1
    req_t, req_lt, req_vars = recorded[0]
    assert req_t.dtype == np.dtype("datetime64[ns]")
    assert req_lt.dtype == np.dtype("timedelta64[h]")
    assert req_lt.tolist() == [timedelta(hours=6), timedelta(hours=12)]
    assert list(req_vars) == out_vars
    assert fc.device == "cpu"
    assert fc.data_from == init_at
    assert fc.data_to == init_at
    assert fc.input_digest == hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
    assert set(fc.data.data_vars) == set(out_vars)
    assert set(fc.data.sizes) == {"time", "lead_time", "lat", "lon"}
    np.testing.assert_array_equal(fc.data["tp06"].to_numpy(), values[:, :, 2, :, :])

    req_doc = {
        "schema": REQUEST_SCHEMA,
        "model": "gfs",
        "run_id": "gfs-e2e",
        "arm": "gfs",
        "namespace": "wx",
        "variable": "tp06",
        "init_at": "2026-07-01T00:00:00Z",
        "lead_hours": [6, 12],
        "stations": [{"id": "stn_a", "lat": 37.25, "lon": -122.25}],
        "clusters": {"2026-07-01": "day:2026-07-01"},
        "delay_hours": 6,
        "seed": 0,
    }
    ctx = local_context({"request": json.dumps(req_doc)}, {}, tmp_path, max_total_bytes=10_000_000)
    res = run(ctx, eng, weights_sha256=None, clock=lambda: datetime(2026, 7, 1, 12, 0, tzinfo=UTC))
    assert res.ok
    assert "torch" not in sys.modules
    assert "earth2studio" not in sys.modules


def test_gfs_engine_refusals_and_singleton_dim_normalization() -> None:
    """PACK: GfsEngine drops singleton dims and refuses bad nsteps, bad source, or extra dims."""
    init_at = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    eng_bad_ret = GfsEngine(lambda t, lt, v: "not-a-dataarray")
    with pytest.raises(ValueError):
        eng_bad_ret.forecast(init_at, 1, 0)
    for bad_nsteps in (0, -2, True):
        with pytest.raises(ValueError):
            eng_bad_ret.forecast(init_at, bad_nsteps, 0)
    plus_two = datetime(2026, 7, 1, 0, 0, tzinfo=timezone(timedelta(hours=2)))
    with pytest.raises(ValueError):
        eng_bad_ret.forecast(plus_two, 1, 0)

    def missing_var_source(t: Any, lt: Any, v: Any) -> xr.DataArray:
        return xr.DataArray(
            np.zeros((1, 1, 1, 2, 2)),
            dims=("time", "lead_time", "variable", "lat", "lon"),
            coords={"time": t, "lead_time": lt, "variable": ["t2m"], "lat": [0, 1], "lon": [0, 1]},
        )

    with pytest.raises(ValueError, match="missing variables"):
        GfsEngine(missing_var_source).forecast(init_at, 1, 0)

    def singleton_source(t: Any, lt: Any, v: Any) -> xr.DataArray:
        return xr.DataArray(
            np.ones((1, 1, 1, len(v), 2, 2)),
            dims=("ensemble", "time", "lead_time", "variable", "lat", "lon"),
            coords={
                "ensemble": [0],
                "time": t,
                "lead_time": lt,
                "variable": v,
                "lat": [0.0, 1.0],
                "lon": [0.0, 1.0],
            },
        )

    fc = GfsEngine(singleton_source).forecast(init_at, 1, 0)
    assert set(fc.data.sizes) == {"time", "lead_time", "lat", "lon"}


def test_aifs_engine_construction_and_offline_refusals() -> None:
    """PACK: AifsEngine validates device, static_digest, nsteps, and init_at without torch."""
    good_hex = "a" * 64
    with pytest.raises(ValueError):
        AifsEngine(object(), object(), "cpu", good_hex)
    with pytest.raises(ValueError):
        AifsEngine(object(), object(), "   ", good_hex)
    with pytest.raises(ValueError):
        AifsEngine(object(), object(), "cuda", "not-hex")

    eng = AifsEngine(object(), object(), "cuda", good_hex)
    init_at = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    for bad_nsteps in (0, -1, True):
        with pytest.raises(ValueError):
            eng.forecast(init_at, bad_nsteps, 0)
    plus_one = datetime(2026, 7, 1, 0, 0, tzinfo=timezone(timedelta(hours=1)))
    with pytest.raises(ValueError):
        eng.forecast(plus_one, 1, 0)
    assert "torch" not in sys.modules
    assert "earth2studio" not in sys.modules


def test_aifs_static_digest_and_prefixed_source_digest() -> None:
    """PACK: _aifs_static_digest and prefixed _DigestSource match hand-derived SHA-256."""

    class _FakeTensor:
        def __init__(self, arr: np.ndarray[Any, Any]) -> None:
            self._arr = arr

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray[Any, Any]:
            return self._arr

    class _FakeSparse:
        def __init__(self, arr: np.ndarray[Any, Any]) -> None:
            self._t = _FakeTensor(arr)

        def values(self) -> _FakeTensor:
            return self._t

    inv = np.array([1.0, 2.0], dtype=np.float32)
    m_fwd = np.array([3.0, 4.0], dtype=np.float32)
    m_inv = np.array([5.0, 6.0], dtype=np.float32)

    class _FakeAifsModel:
        invariants = _FakeTensor(inv)
        interpolation_matrix = _FakeSparse(m_fwd)
        inverse_interpolation_matrix = _FakeSparse(m_inv)

    static_dig = engine._aifs_static_digest(_FakeAifsModel())
    expected_static = hashlib.sha256(inv.tobytes() + m_fwd.tobytes() + m_inv.tobytes()).hexdigest()
    assert static_dig == expected_static

    src_arr = np.array([7.0, 8.0], dtype=np.float64)
    wrapped = engine._DigestSource(lambda: src_arr, static_dig.encode("ascii"))
    wrapped()
    expected_input = hashlib.sha256(
        static_dig.encode("ascii") + np.ascontiguousarray(src_arr).tobytes()
    ).hexdigest()
    assert wrapped.digest == expected_input


def test_collect_aifs_dataset_reads_lead_time_and_refuses_bad_sequences() -> None:
    """PACK: _collect_aifs_dataset reads lead_time, skips lead<=0 without tp06, and checks steps."""
    out_vars = ["d2m", "t2m", "tp06", "u10m", "v10m"]
    t_arr = np.array(["2026-07-01T00:00:00"], dtype="datetime64[ns]")
    lats, lons = np.array([37.0, 37.25]), np.array([237.5, 237.75])

    def _step(lead_hours: list[int], vars_present: list[str], fill: float) -> xr.DataArray:
        shape = (1, len(lead_hours), len(vars_present), 2, 2)
        return xr.DataArray(
            np.full(shape, fill, dtype=np.float64),
            dims=("time", "lead_time", "variable", "lat", "lon"),
            coords={
                "time": t_arr,
                "lead_time": np.array(lead_hours, dtype="timedelta64[h]"),
                "variable": vars_present,
                "lat": lats,
                "lon": lons,
            },
        )

    def _infinite_valid_iter() -> Any:
        # Initial step has no tp06 (as in real AIFS) and must be skipped by reading lead_time.
        yield _step([-6, 0], ["d2m", "t2m", "u10m", "v10m"], 0.0)
        h = 6
        while True:
            yield _step([h - 6, h], out_vars, float(h))
            h += 6

    ds = engine._collect_aifs_dataset(_infinite_valid_iter(), 2, t_arr)
    assert dict(ds.sizes) == {"time": 1, "lead_time": 2, "lat": 2, "lon": 2}
    assert set(ds.data_vars) == set(out_vars)
    assert ds["tp06"].values[0, 0, 0, 0] == 6.0
    assert ds["tp06"].values[0, 1, 0, 0] == 12.0

    bad_sequences = [
        [_step([6], out_vars, 1.0), _step([18], out_vars, 2.0)],
        [_step([12], out_vars, 2.0), _step([6], out_vars, 1.0)],
        [_step([6], out_vars, 1.0), _step([6], out_vars, 1.0), _step([12], out_vars, 2.0)],
        [_step([6], out_vars, 1.0)],
        [_step([0], ["t2m"], 0.0)],
    ]
    for seq in bad_sequences:
        with pytest.raises(ValueError):
            engine._collect_aifs_dataset(iter(seq), 2, t_arr)


class _FakeCuPyArray:
    """Minimal CuPy-like duck array: refuses np.asarray with TypeError, transfers via .get()."""

    def __init__(self, arr: np.ndarray[Any, Any], calls: list[int]) -> None:
        self._arr = np.asarray(arr)
        self._calls = calls
        self.shape = self._arr.shape
        self.ndim = self._arr.ndim
        self.dtype = self._arr.dtype
        self.size = self._arr.size
        self.data = object()

    def __array__(self, dtype: Any = None, copy: Any = None) -> NoReturn:
        raise TypeError("Implicit conversion to a NumPy array is not allowed. Please use .get()")

    def __array_function__(self, func: Any, types_: Any, args: Any, kwargs: Any) -> Any:
        return NotImplemented

    def __array_ufunc__(self, ufunc: Any, method: Any, *inputs: Any, **kwargs: Any) -> Any:
        return NotImplemented

    def __getitem__(self, key: Any) -> "_FakeCuPyArray":
        return _FakeCuPyArray(self._arr[key], self._calls)

    def get(self) -> np.ndarray[Any, Any]:
        self._calls.append(1)
        return self._arr.copy()


class _StrictTorchTensor:
    """Minimal torch-like tensor requiring .detach().cpu().numpy() in order."""

    def __init__(
        self, arr: np.ndarray[Any, Any], *, detached: bool = False, on_cpu: bool = False
    ) -> None:
        self._arr = np.asarray(arr)
        self._detached = detached
        self._on_cpu = on_cpu
        self.shape = self._arr.shape
        self.ndim = self._arr.ndim
        self.dtype = self._arr.dtype
        self.data = object()

    def __array__(self, dtype: Any = None, copy: Any = None) -> NoReturn:
        raise TypeError("cannot convert CUDA tensor to numpy without detach().cpu().numpy()")

    def __array_namespace__(self, api_version: Any = None) -> Any:
        return np

    def detach(self) -> "_StrictTorchTensor":
        return _StrictTorchTensor(self._arr, detached=True, on_cpu=self._on_cpu)

    def cpu(self) -> "_StrictTorchTensor":
        if not self._detached:
            raise RuntimeError("must detach before cpu")
        return _StrictTorchTensor(self._arr, detached=True, on_cpu=True)

    def numpy(self) -> np.ndarray[Any, Any]:
        if not (self._detached and self._on_cpu):
            raise RuntimeError("must detach and move to cpu before numpy")
        return self._arr.copy()


def test_collect_aifs_dataset_transfers_cupy_like_arrays_via_get() -> None:
    """PACK: _collect_aifs_dataset transfers CuPy-like arrays via .get() across the whole loop."""
    all_vars = ["z500", "d2m", "t2m", "tp06", "u10m", "v10m"]
    out_vars = ["d2m", "t2m", "tp06", "u10m", "v10m"]
    t_arr = np.array(["2026-07-01T00:00:00"], dtype="datetime64[ns]")
    lats, lons = np.array([37.0, 37.25]), np.array([237.5, 237.75])
    get_calls: list[int] = []

    sample_cupy = _FakeCuPyArray(np.ones((2, 2), dtype=np.float64), [])
    with pytest.raises(TypeError):
        np.asarray(sample_cupy)

    def _cupy_step(lead_hours: list[int], vars_present: list[str], offset: float) -> xr.DataArray:
        raw = np.arange(1 * len(lead_hours) * len(vars_present) * 2 * 2, dtype=np.float64).reshape(
            1, len(lead_hours), len(vars_present), 2, 2
        )
        raw = raw + offset
        return xr.DataArray(
            _FakeCuPyArray(raw, get_calls),
            dims=("time", "lead_time", "variable", "lat", "lon"),
            coords={
                "time": t_arr,
                "lead_time": np.array(lead_hours, dtype="timedelta64[h]"),
                "variable": vars_present,
                "lat": lats,
                "lon": lons,
            },
        )

    yielded: list[int] = []

    def _iterator() -> Any:
        yielded.append(0)
        yield _cupy_step([-6, 0], ["z500", "d2m", "t2m", "u10m", "v10m"], 0.0)
        yielded.append(6)
        yield _cupy_step([0, 6], all_vars, 100.0)
        yielded.append(12)
        yield _cupy_step([6, 12], all_vars, 200.0)
        yielded.append(18)
        yield _cupy_step([12, 18], all_vars, 300.0)

    ds = engine._collect_aifs_dataset(_iterator(), 2, t_arr)
    assert yielded == [0, 6, 12]
    assert len(get_calls) == 2
    assert dict(ds.sizes) == {"time": 1, "lead_time": 2, "lat": 2, "lon": 2}
    assert set(ds.data_vars) == set(out_vars)
    assert isinstance(ds["t2m"].data, np.ndarray)
    expected_6 = np.arange(2 * 6 * 4, dtype=np.float64).reshape(1, 2, 6, 2, 2)[0, -1] + 100.0
    expected_12 = np.arange(2 * 6 * 4, dtype=np.float64).reshape(1, 2, 6, 2, 2)[0, -1] + 200.0
    for idx, name in enumerate(out_vars, start=1):
        np.testing.assert_array_equal(ds[name].values[0, 0], expected_6[idx])
        np.testing.assert_array_equal(ds[name].values[0, 1], expected_12[idx])
    assert "cupy" not in sys.modules


def test_to_host_numpy_handles_numpy_torch_cupy_and_refuses_other_types() -> None:
    """PACK: _to_host_numpy takes numpy as-is, torch via detach().cpu().numpy(), CuPy via .get()."""
    arr = np.array([[1.25, 2.5], [3.75, 5.0]], dtype=np.float32)
    assert engine._to_host_numpy(arr) is arr
    da_np = xr.DataArray(arr, dims=("lat", "lon"))
    np.testing.assert_array_equal(engine._to_host_numpy(da_np), arr)

    torch_like = _StrictTorchTensor(arr)
    np.testing.assert_array_equal(engine._to_host_numpy(torch_like), arr)
    da_torch = xr.DataArray(torch_like, dims=("lat", "lon"))
    np.testing.assert_array_equal(engine._to_host_numpy(da_torch), arr)

    cupy_calls: list[int] = []
    cupy_like = _FakeCuPyArray(arr, cupy_calls)
    np.testing.assert_array_equal(engine._to_host_numpy(cupy_like), arr)
    da_cupy = xr.DataArray(_FakeCuPyArray(arr, cupy_calls), dims=("lat", "lon"))
    np.testing.assert_array_equal(engine._to_host_numpy(da_cupy), arr)
    assert len(cupy_calls) == 2

    class _BadGet:
        def get(self) -> list[float]:
            return [1.0, 2.0]

    class _BadTorch:
        def detach(self) -> "_BadTorch":
            return self

        def cpu(self) -> "_BadTorch":
            return self

        def numpy(self) -> list[float]:
            return [1.0]

    class _OnlyDetach:
        def detach(self) -> object:
            return object()

    for bad in (
        [1.0, 2.0],
        (1.0,),
        42,
        "text",
        {"a": 1.0},
        object(),
        _BadGet(),
        _BadTorch(),
        _OnlyDetach(),
    ):
        with pytest.raises(TypeError):
            engine._to_host_numpy(bad)


def test_dataarray_to_dataset_and_gfs_refuse_non_dataarray_or_missing_variable_dim() -> None:
    """PACK: _dataarray_to_dataset and GfsEngine refuse non-DataArray or missing variable dim."""
    with pytest.raises(ValueError):
        engine._dataarray_to_dataset("not-a-dataarray", ("t2m",))
    with pytest.raises(ValueError):
        engine._dataarray_to_dataset(xr.Dataset({"t2m": (("x",), [1.0])}), ("t2m",))

    no_var_da = xr.DataArray(
        np.zeros((1, 1, 2, 2), dtype=np.float64),
        dims=("time", "lead_time", "lat", "lon"),
        coords={
            "time": np.array(["2026-07-01T00:00:00"], dtype="datetime64[ns]"),
            "lead_time": np.array([6], dtype="timedelta64[h]"),
            "lat": [0.0, 1.0],
            "lon": [0.0, 1.0],
            "variable": ("time", ["t2m"]),
        },
    )
    with pytest.raises(ValueError, match="'variable' dim"):
        engine._dataarray_to_dataset(no_var_da, ("t2m",))
    with pytest.raises(ValueError, match="'variable' dim"):
        GfsEngine(lambda t, lt, v: no_var_da).forecast(datetime(2026, 7, 1, 0, 0, tzinfo=UTC), 1, 0)
    with pytest.raises(ValueError):
        engine._normalize_dataset("not-a-dataset")


def test_collect_aifs_dataset_refuses_empty_nat_or_missing_lead_time() -> None:
    """PACK: _collect_aifs_dataset refuses empty, NaT, or missing lead_time coordinates."""
    out_vars = ["d2m", "t2m", "tp06", "u10m", "v10m"]
    t_arr = np.array(["2026-07-01T00:00:00"], dtype="datetime64[ns]")
    lats, lons = np.array([37.0, 37.25]), np.array([237.5, 237.75])

    empty_lt = xr.DataArray(
        np.zeros((1, 0, len(out_vars), 2, 2), dtype=np.float64),
        dims=("time", "lead_time", "variable", "lat", "lon"),
        coords={
            "time": t_arr,
            "lead_time": np.array([], dtype="timedelta64[h]"),
            "variable": out_vars,
            "lat": lats,
            "lon": lons,
        },
    )
    nat_lt = xr.DataArray(
        np.zeros((1, 1, len(out_vars), 2, 2), dtype=np.float64),
        dims=("time", "lead_time", "variable", "lat", "lon"),
        coords={
            "time": t_arr,
            "lead_time": np.array([np.timedelta64("NaT", "h")]),
            "variable": out_vars,
            "lat": lats,
            "lon": lons,
        },
    )
    missing_lt = xr.DataArray(
        np.zeros((1, len(out_vars), 2, 2), dtype=np.float64),
        dims=("time", "variable", "lat", "lon"),
        coords={"time": t_arr, "variable": out_vars, "lat": lats, "lon": lons},
    )

    for bad_item in (empty_lt, nat_lt, missing_lt):
        with pytest.raises(ValueError, match="empty or missing lead_time"):
            engine._collect_aifs_dataset(iter([bad_item]), 1, t_arr)


def _install_stub_earth2_modules(
    monkeypatch: pytest.MonkeyPatch, cuda_available: list[bool]
) -> dict[str, Any]:
    recorded: dict[str, Any] = {"fcn3": [], "aifs": [], "arco": [], "gfs": [], "cuda": 0}
    inv = np.array([1.0, 2.0], dtype=np.float32)
    m_fwd = np.array([3.0, 4.0], dtype=np.float32)
    m_inv = np.array([5.0, 6.0], dtype=np.float32)

    class _Sparse:
        def __init__(self, arr: np.ndarray[Any, Any]) -> None:
            self._t = _StrictTorchTensor(arr)

        def values(self) -> _StrictTorchTensor:
            return self._t

    fcn3_sentinel = object()

    class _AifsSentinel:
        invariants = _StrictTorchTensor(inv)
        interpolation_matrix = _Sparse(m_fwd)
        inverse_interpolation_matrix = _Sparse(m_inv)

    aifs_sentinel = _AifsSentinel()

    class _Package:
        def __init__(self, root: str) -> None:
            self.root = root

    class _FCN3:
        @staticmethod
        def load_model(pkg: _Package) -> object:
            recorded["fcn3"].append(pkg.root)
            return fcn3_sentinel

    class _AIFS:
        @staticmethod
        def load_model(pkg: _Package) -> _AifsSentinel:
            recorded["aifs"].append(pkg.root)
            return aifs_sentinel

    def _arco(*args: Any, **kwargs: Any) -> tuple[str, Any, Any]:
        recorded["arco"].append((args, kwargs))
        return ("arco", args, kwargs)

    def _gfs_fx(*args: Any, **kwargs: Any) -> tuple[str, Any, Any]:
        recorded["gfs"].append((args, kwargs))
        return ("gfs_fx", args, kwargs)

    def _is_available() -> bool:
        recorded["cuda"] += 1
        return cuda_available[0]

    def _stub_mod(name: str, **attrs: Any) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        return mod

    cuda_mod = _stub_mod("torch.cuda", is_available=_is_available)
    modules = {
        "torch": _stub_mod("torch", cuda=cuda_mod),
        "torch.cuda": cuda_mod,
        "earth2studio": _stub_mod("earth2studio"),
        "earth2studio.data": _stub_mod("earth2studio.data", ARCO=_arco, GFS_FX=_gfs_fx),
        "earth2studio.models": _stub_mod("earth2studio.models"),
        "earth2studio.models.auto": _stub_mod("earth2studio.models.auto", Package=_Package),
        "earth2studio.models.px": _stub_mod("earth2studio.models.px", FCN3=_FCN3, AIFS=_AIFS),
    }
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    recorded["fcn3_model"] = fcn3_sentinel
    recorded["aifs_model"] = aifs_sentinel
    recorded["expected_static"] = hashlib.sha256(
        inv.tobytes() + m_fwd.tobytes() + m_inv.tobytes()
    ).hexdigest()
    return recorded


def test_load_engine_selects_model_class_with_stub_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PACK: load_engine loads FCN3, AIFS, or GFS_FX per model using stubbed sys.modules."""
    cuda_available = [True]
    rec = _install_stub_earth2_modules(monkeypatch, cuda_available)
    weights = tmp_path / "weights.tar"
    _make_tar(weights, [("ckpt.bin", b"model-bytes", None, None)])

    work_fcn = tmp_path / "fcn"
    work_fcn.mkdir()
    fcn_eng = load_engine("fourcastnet3", weights, work_fcn)
    assert isinstance(fcn_eng, Earth2Engine)
    assert rec["fcn3"] == [str(work_fcn / "model")]
    assert rec["aifs"] == []
    assert rec["gfs"] == []
    assert rec["arco"] == [((), {"cache": False, "verbose": False})]
    assert (work_fcn / "model" / "ckpt.bin").read_bytes() == b"model-bytes"
    assert fcn_eng._model is rec["fcn3_model"]
    assert fcn_eng._device == "cuda"

    work_aifs = tmp_path / "aifs"
    work_aifs.mkdir()
    aifs_eng = load_engine("aifs_single_1_1", weights, work_aifs)
    assert isinstance(aifs_eng, AifsEngine)
    assert rec["aifs"] == [str(work_aifs / "model")]
    assert len(rec["fcn3"]) == 1
    assert rec["arco"] == [
        ((), {"cache": False, "verbose": False}),
        ((), {"cache": False, "verbose": False}),
    ]
    assert aifs_eng._model is rec["aifs_model"]
    assert aifs_eng._device == "cuda"
    assert aifs_eng._static_digest == rec["expected_static"]

    cuda_available[0] = False
    cuda_before = rec["cuda"]
    work_gfs = tmp_path / "gfs"
    work_gfs.mkdir()
    gfs_eng = load_engine("gfs", None, work_gfs)
    assert isinstance(gfs_eng, GfsEngine)
    assert rec["gfs"] == [((), {"cache": False, "verbose": False})]
    assert rec["cuda"] == cuda_before

    for gpu_model in ("fourcastnet3", "aifs_single_1_1"):
        work_nocuda = tmp_path / f"nocuda_{gpu_model}"
        work_nocuda.mkdir()
        with pytest.raises(RuntimeError, match="CUDA"):
            load_engine(gpu_model, weights, work_nocuda)
        assert not (work_nocuda / "model").exists()


def test_checkpoint_sha256_matches_member_and_refuses_mismatch_or_bad_input(tmp_path: Path) -> None:
    """PACK: checkpoint_sha256 accepts matching named member and refuses mismatch or bad tar."""
    ckpt = b"checkpoint-weights-content"
    expected = hashlib.sha256(ckpt).hexdigest()
    tar_path = tmp_path / "model.tar"
    _make_tar(
        tar_path,
        [("./", b"", tarfile.DIRTYPE, None), ("./sub/aifs.ckpt", ckpt, None, None)],
    )
    assert checkpoint_sha256(tar_path, "sub/aifs.ckpt", expected) == expected

    with pytest.raises(
        ValueError,
        match="the weights archive's sub/aifs.ckpt does not have the SHA-256 the model card gives",
    ):
        checkpoint_sha256(tar_path, "sub/aifs.ckpt", "0" * 64)

    with pytest.raises(
        ValueError,
        match="the weights archive's missing.ckpt does not have the SHA-256 the model card gives",
    ):
        checkpoint_sha256(tar_path, "missing.ckpt", expected)

    for bad_name in ("", 123):
        with pytest.raises(ValueError, match="non-empty string"):
            checkpoint_sha256(tar_path, bad_name, expected)  # type: ignore[arg-type]

    for bad_hex in ("A" * 64, "short", 123):
        with pytest.raises(ValueError, match="64 lower-case hex"):
            checkpoint_sha256(tar_path, "sub/aifs.ckpt", bad_hex)  # type: ignore[arg-type]

    sym_tar = tmp_path / "sym.tar"
    _make_tar(sym_tar, [("aifs.ckpt", ckpt, None, None), ("link", b"", tarfile.SYMTYPE, "x")])
    with pytest.raises(ValueError):
        checkpoint_sha256(sym_tar, "aifs.ckpt", expected)


def test_checkpoint_sha256_ties_hash_to_name_and_refuses_extra_loadable(tmp_path: Path) -> None:
    """PACK: v16 refuses swapped names, extra loadable files, and accepts publisher layout."""
    name = "aifs-single-mse-1.1.ckpt"
    good = b"good-checkpoint-bytes"
    good_sha = hashlib.sha256(good).hexdigest()

    swapped = tmp_path / "swapped.tar"
    _make_tar(swapped, [(name, b"evil-bytes", None, None), ("other.ckpt", good, None, None)])
    with pytest.raises(
        ValueError,
        match=f"the weights archive's {name} does not have the SHA-256 the model card gives",
    ):
        checkpoint_sha256(swapped, name, good_sha)

    suffixes = (
        ".ckpt",
        ".pt",
        ".pth",
        ".pkl",
        ".pickle",
        ".bin",
        ".joblib",
        ".dill",
        ".zip",
        ".tar",
        ".PT",
    )
    for idx, suffix in enumerate(suffixes):
        extra_name = f"extra{suffix}"
        tar_extra = tmp_path / f"extra_{idx}.tar"
        _make_tar(tar_extra, [(name, good, None, None), (extra_name, b"extra", None, None)])
        with pytest.raises(
            ValueError,
            match=f"the weights archive holds another loadable file: {extra_name}",
        ):
            checkpoint_sha256(tar_extra, name, good_sha)

    for prefix, tag in (("", "plain"), ("./", "dotslash")):
        pub_tar = tmp_path / f"publisher_{tag}.tar"
        _make_tar(
            pub_tar,
            [
                (f"{prefix}{name}", good, None, None),
                (f"{prefix}README.md", b"# AIFS\n", None, None),
                (f"{prefix}config.yaml", b"a: 1\n", None, None),
                (f"{prefix}model.yaml", b"b: 2\n", None, None),
                (f"{prefix}notebook.ipynb", b"{}\n", None, None),
                (f"{prefix}assets/", b"", tarfile.DIRTYPE, None),
                (f"{prefix}assets/diagram.png", b"png", None, None),
            ],
        )
        assert checkpoint_sha256(pub_tar, name, good_sha) == good_sha


def test_earth2_and_aifs_engines_report_input_data_times(monkeypatch: pytest.MonkeyPatch) -> None:
    """PACK: Earth2Engine and AifsEngine return data_from and data_to for fetched inputs."""
    init_at = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    t_arr = np.array(["2026-07-01T00:00:00"], dtype="datetime64[ns]")
    lats, lons = np.array([37.0, 37.25]), np.array([237.5, 237.75])

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

    def _stub(name: str, **attrs: Any) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        return mod

    class _Backend:
        def __init__(self) -> None:
            self.root = xr.Dataset(
                {"t2m": (("time", "lead_time", "lat", "lon"), np.ones((1, 1, 2, 2)))},
                coords={
                    "time": t_arr,
                    "lead_time": np.array([6], dtype="timedelta64[h]"),
                    "lat": lats,
                    "lon": lons,
                },
            )

    def _deterministic(*_args: Any, **_kwargs: Any) -> None:
        return None

    class _FakeCoords:
        coords = {
            "variable": xr.DataArray(["t2m"]),
            "lead_time": xr.DataArray(np.array([-6, 0], dtype="timedelta64[h]")),
        }

    class _FakeAifsModel:
        def to(self, _dev: Any) -> "_FakeAifsModel":
            return self

        def input_coords(self) -> _FakeCoords:
            return _FakeCoords()

        def create_iterator(self, _x: Any) -> Any:
            out_vars = ["d2m", "t2m", "tp06", "u10m", "v10m"]
            for leads in ([-6, 0], [0, 6]):
                vars_now = ["d2m", "t2m", "u10m", "v10m"] if leads[-1] == 0 else out_vars
                yield xr.DataArray(
                    np.ones((1, 2, len(vars_now), 2, 2)),
                    dims=("time", "lead_time", "variable", "lat", "lon"),
                    coords={
                        "time": t_arr,
                        "lead_time": np.array(leads, dtype="timedelta64[h]"),
                        "variable": vars_now,
                        "lat": lats,
                        "lon": lons,
                    },
                )

    class _FakeFcn3Model:
        def set_rng(self, _seed: int) -> None:
            return None

    modules = {
        "torch": _stub("torch", cuda=_FakeCuda(), device=lambda d: d),
        "earth2studio": _stub("earth2studio"),
        "earth2studio.io": _stub("earth2studio.io", XarrayBackend=_Backend),
        "earth2studio.run": _stub("earth2studio.run", deterministic=_deterministic),
        "earth2studio.run._fields": _stub("earth2studio.run._fields", map_field=lambda x, _c: x),
        "earth2studio.data": _stub(
            "earth2studio.data", fetch_data=lambda **_kw: np.zeros((1, 2), dtype=np.float32)
        ),
    }
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    fcn_fc = Earth2Engine(_FakeFcn3Model(), lambda *_a: None, "cuda").forecast(init_at, 1, 0)
    assert fcn_fc.data_from == init_at
    assert fcn_fc.data_to == init_at

    aifs_fc = AifsEngine(_FakeAifsModel(), lambda *_a: None, "cuda", "a" * 64).forecast(
        init_at, 1, 0
    )
    assert aifs_fc.data_from == init_at - timedelta(hours=6)
    assert aifs_fc.data_to == init_at

    class _EmptyLeadCoords:
        coords = {
            "variable": xr.DataArray(["t2m"]),
            "lead_time": xr.DataArray(np.array([], dtype="timedelta64[h]")),
        }

    class _EmptyLeadModel(_FakeAifsModel):
        def input_coords(self) -> Any:
            return _EmptyLeadCoords()

    with pytest.raises(ValueError, match="lead_time"):
        AifsEngine(_EmptyLeadModel(), lambda *_a: None, "cuda", "a" * 64).forecast(init_at, 1, 0)


def test_earth2_engine_validates_nsteps_and_init_at_before_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PACK: Earth2Engine.forecast validates nsteps and init_at with ValueError before CUDA."""
    cuda_calls = 0

    def _is_available() -> bool:
        nonlocal cuda_calls
        cuda_calls += 1
        return False

    cuda_mod = types.ModuleType("torch.cuda")
    cuda_mod.__dict__["is_available"] = _is_available
    torch_mod = types.ModuleType("torch")
    torch_mod.__dict__["cuda"] = cuda_mod
    for name, mod in (
        ("torch", torch_mod),
        ("torch.cuda", cuda_mod),
        ("earth2studio", types.ModuleType("earth2studio")),
        ("earth2studio.io", types.SimpleNamespace(XarrayBackend=object)),
        ("earth2studio.run", types.SimpleNamespace(deterministic=lambda *_a, **_k: None)),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    eng = Earth2Engine(object(), object(), "cuda")
    init_at = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    for bad_nsteps in (0, -1, True):
        with pytest.raises(ValueError, match="nsteps"):
            eng.forecast(init_at, bad_nsteps, 0)
    plus_one = datetime(2026, 7, 1, 0, 0, tzinfo=timezone(timedelta(hours=1)))
    with pytest.raises(ValueError, match="UTC"):
        eng.forecast(plus_one, 1, 0)
    assert cuda_calls == 0


def test_load_engine_cleans_model_dir_on_extraction_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PACK: load_engine removes workdir/model when extraction or model load fails."""
    _install_stub_earth2_modules(monkeypatch, [True])
    weights = tmp_path / "escape.tar"
    _make_tar(weights, [("../escape.txt", b"bad", None, None)])
    workdir = tmp_path / "work"
    workdir.mkdir()

    with pytest.raises(tarfile.FilterError):
        load_engine("fourcastnet3", weights, workdir)
    assert not (workdir / "model").exists()
    assert not (tmp_path / "escape.txt").exists()


@pytest.mark.parametrize(
    "entries",
    [
        [("sub\\evil.yaml", b"1", None, None)],
        [("sub/a.yaml", b"1", None, None), ("sub/./a.yaml", b"2", None, None)],
        [("sub/b.yaml", b"1", None, None), ("sub//b.yaml", b"2", None, None)],
    ],
)
def test_archive_digest_refuses_backslash_nul_and_normalized_duplicates(
    tmp_path: Path, entries: list[tuple[str, bytes, bytes | None, str | None]]
) -> None:
    """PACK: archive_digest refuses backslashes, NUL bytes, and normalized duplicate tar paths."""
    tar_path = tmp_path / "bad_norm.tar"
    _make_tar(tar_path, entries)
    with pytest.raises(ValueError):
        archive_digest(tar_path)

    # Verify _add_member rejects embedded NUL bytes (e.g., crafted PAX headers).
    nul_info = tarfile.TarInfo("bad\x00name.yaml")
    with tarfile.open(tar_path, "r") as archive, pytest.raises(ValueError):
        engine._add_member(archive, nul_info, {})


def test_collect_aifs_dataset_fails_fast_on_duplicate_lead() -> None:
    """PACK: _collect_aifs_dataset stops immediately when an iterator repeats a lead time."""
    out_vars = ["d2m", "t2m", "tp06", "u10m", "v10m"]
    t_arr = np.array(["2026-07-01T00:00:00"], dtype="datetime64[ns]")
    lats, lons = np.array([37.0, 37.25]), np.array([237.5, 237.75])
    yielded = 0

    def _dup_forever() -> Any:
        nonlocal yielded
        while True:
            yielded += 1
            yield xr.DataArray(
                np.ones((1, 1, len(out_vars), 2, 2)),
                dims=("time", "lead_time", "variable", "lat", "lon"),
                coords={
                    "time": t_arr,
                    "lead_time": np.array([6], dtype="timedelta64[h]"),
                    "variable": out_vars,
                    "lat": lats,
                    "lon": lons,
                },
            )

    with pytest.raises(ValueError, match="unexpected lead_time"):
        engine._collect_aifs_dataset(_dup_forever(), 2, t_arr)
    assert yielded == 2


def test_aifs_engine_refuses_non_timedelta_input_lead_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PACK: AifsEngine.forecast refuses non-timedelta64 input_coords lead_time arrays."""
    init_at = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

    class _IntLeadCoords:
        coords = {
            "variable": xr.DataArray(["t2m"]),
            "lead_time": xr.DataArray(np.array([-6, 0], dtype=np.int64)),
        }

    class _IntLeadModel:
        def to(self, _dev: Any) -> "_IntLeadModel":
            return self

        def input_coords(self) -> _IntLeadCoords:
            return _IntLeadCoords()

    def _stub(name: str, **attrs: Any) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        return mod

    for name, mod in (
        ("torch", _stub("torch", cuda=_FakeCuda(), device=lambda d: d)),
        ("earth2studio", _stub("earth2studio")),
        ("earth2studio.run._fields", _stub("earth2studio.run._fields", map_field=lambda x, _c: x)),
        ("earth2studio.data", _stub("earth2studio.data", fetch_data=lambda **_kw: None)),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    with pytest.raises(ValueError, match="lead_time"):
        AifsEngine(_IntLeadModel(), lambda *_a: None, "cuda", "a" * 64).forecast(init_at, 1, 0)


def test_load_engine_does_not_delete_model_dir_when_mkdir_races(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PACK: load_engine preserves workdir/model if mkdir raises FileExistsError in a race."""
    _install_stub_earth2_modules(monkeypatch, [True])
    weights = tmp_path / "ok.tar"
    _make_tar(weights, [("a.bin", b"ok", None, None)])
    workdir = tmp_path / "work"
    workdir.mkdir()
    folder = workdir / "model"
    sentinel = folder / "keep.txt"
    orig_mkdir = Path.mkdir

    def _racing_mkdir(self: Path, *args: Any, **kwargs: Any) -> None:
        if self == folder:
            orig_mkdir(self)
            sentinel.write_text("do not delete", encoding="utf-8")
            raise FileExistsError(f"race: {self}")
        orig_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", _racing_mkdir)
    with pytest.raises(FileExistsError, match="race"):
        load_engine("fourcastnet3", weights, workdir)
    assert sentinel.read_text(encoding="utf-8") == "do not delete"
