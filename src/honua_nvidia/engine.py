"""Forecast engines backed by earth2studio (FourCastNet 3, AIFS Single, and archived GFS)."""

import hashlib
import re
import tarfile
from collections import OrderedDict
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from honua_nvidia.fire_weather import MODELS, STEP_HOURS, Engine, Forecast

__all__ = [
    "Earth2Engine",
    "AifsEngine",
    "GfsEngine",
    "load_engine",
    "archive_digest",
    "checkpoint_sha256",
]
_REQUIRED_DIMS = frozenset({"time", "lead_time", "lat", "lon"})
_HEX64_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)


def _output_vars(model: str) -> tuple[str, ...]:
    return tuple(sorted({v for names in MODELS[model].variables.values() for v in names}))


def _utc_naive(init_at: datetime, nsteps: int | None = None) -> datetime:
    bad_n = isinstance(nsteps, bool) or not isinstance(nsteps, int) or nsteps < 1
    if nsteps is not None and bad_n:
        raise ValueError("nsteps must be a positive int.")
    bad_tz = isinstance(init_at, datetime) and init_at.tzinfo is not None
    if not isinstance(init_at, datetime) or (bad_tz and init_at.utcoffset() != timedelta(0)):
        raise ValueError("init_at must be a datetime with UTC offset zero.")
    return init_at.astimezone(UTC).replace(tzinfo=None) if init_at.tzinfo else init_at


def _check_gpu_device(device: str) -> str:
    if not isinstance(device, str) or not device.strip() or device.strip().lower() == "cpu":
        raise ValueError("device must be a non-empty non-CPU device string.")
    return device


def _to_host_numpy(obj: Any) -> np.ndarray[Any, Any]:
    raw = obj.data if isinstance(obj, xr.DataArray) else obj
    if isinstance(raw, np.ndarray):
        return raw
    if hasattr(raw, "detach") and hasattr(raw, "cpu") and hasattr(raw, "numpy"):
        out = raw.detach().cpu().numpy()
    elif callable(getattr(raw, "get", None)) and not isinstance(raw, Mapping):
        out = raw.get()
    else:
        raise TypeError(f"unsupported forecast array type: {type(raw).__name__}.")
    if not isinstance(out, np.ndarray):
        raise TypeError(f"host transfer returned {type(out).__name__}, expected numpy.ndarray.")
    return out


class _DigestSource:
    def __init__(self, source: Any, prefix: bytes = b"") -> None:
        self._source, self._hasher = source, hashlib.sha256(prefix)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        result = self._source(*args, **kwargs)
        values = result.to_numpy() if isinstance(result, xr.DataArray) else np.asarray(result)
        self._hasher.update(np.ascontiguousarray(values).tobytes())
        return result

    @property
    def digest(self) -> str:
        return self._hasher.hexdigest()


def _normalize_dataset(data: object) -> xr.Dataset:
    if not isinstance(data, xr.Dataset):
        raise ValueError("backend did not produce an xarray.Dataset.")
    for dim, size in list(data.sizes.items()):
        if dim not in _REQUIRED_DIMS:
            if size != 1:
                raise ValueError(f"unexpected dimension {dim!r} of size {size}.")
            data = data.isel({dim: 0}, drop=True)
    if missing := sorted(_REQUIRED_DIMS - set(data.sizes)):
        raise ValueError(f"forecast dataset is missing dimensions: {missing}.")
    return data


def _dataarray_to_dataset(da: object, out_vars: tuple[str, ...]) -> xr.Dataset:
    if not isinstance(da, xr.DataArray) or "variable" not in da.dims:
        raise ValueError("forecast DataArray must be an xarray.DataArray with 'variable' dim.")
    present = set(da.coords["variable"].to_numpy().tolist()) if "variable" in da.coords else set()
    if missing := [name for name in out_vars if name not in present]:
        raise ValueError(f"forecast DataArray is missing variables: {missing}.")
    return xr.Dataset({name: da.sel(variable=name, drop=True) for name in out_vars})


def _collect_aifs_dataset(iterator: Any, nsteps: int, t_arr: np.ndarray[Any, Any]) -> xr.Dataset:
    out_vars = _output_vars("aifs_single_1_1")
    zero, max_lead = np.timedelta64(0, "h"), np.timedelta64(nsteps * STEP_HOURS, "h")
    leads: list[np.timedelta64] = []
    slices: list[xr.DataArray] = []
    for y in iterator:
        raw = y.coords["lead_time"].values if "lead_time" in y.coords else np.array([])
        if raw.size == 0 or np.isnat(lead := np.timedelta64(np.atleast_1d(raw)[-1])):
            raise ValueError("AIFS iterator yielded an empty or missing lead_time.")
        if lead <= zero:
            continue
        if lead > max_lead:
            raise ValueError(f"AIFS iterator yielded unexpected lead_time {lead!r}.")
        sub = y.sel(variable=list(out_vars))
        coords = {d: np.asarray(sub.coords[d].values) for d in sub.dims if d in sub.coords}
        da = xr.DataArray(_to_host_numpy(sub.data), dims=sub.dims, coords=coords)
        leads.append(lead)
        slices.append(da.isel(lead_time=-1, drop=True) if "lead_time" in da.dims else da)
        if lead == max_lead:
            break
    if leads != [np.timedelta64(s * STEP_HOURS, "h") for s in range(1, nsteps + 1)]:
        raise ValueError("AIFS iterator lead_times did not match expected 6-hour steps.")
    stacked = xr.concat(slices, dim=xr.Variable("lead_time", np.array(leads, "timedelta64[ns]")))
    stacked = stacked.expand_dims(time=t_arr) if "time" not in stacked.dims else stacked
    if stacked.sizes["time"] != 1:
        raise ValueError(f"expected time dimension of size 1, got {stacked.sizes['time']}.")
    ds = _normalize_dataset(_dataarray_to_dataset(stacked.assign_coords(time=t_arr), out_vars))
    return ds.transpose("time", "lead_time", "lat", "lon")


def _require_cuda() -> Any:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required; CPU fallback is not supported.")
    return torch


class Earth2Engine:
    def __init__(self, model: Any, source: Any, device: str) -> None:
        self._model, self._source, self._device = model, source, _check_gpu_device(device)

    def forecast(self, init_at: datetime, nsteps: int, seed: int) -> Forecast:
        from earth2studio.io import XarrayBackend
        from earth2studio.run import deterministic

        dev = _require_cuda().device(self._device)
        start, wrapped, backend = _utc_naive(init_at), _DigestSource(self._source), XarrayBackend()
        start_utc = start.replace(tzinfo=UTC)
        self._model.set_rng(seed)
        c = OrderedDict({"variable": np.array(_output_vars("fourcastnet3"))})
        deterministic([start], nsteps, self._model, wrapped, backend, output_coords=c, device=dev)
        ds = _normalize_dataset(backend.root)
        return Forecast(ds, wrapped.digest, self._device, start_utc, start_utc)


class AifsEngine:
    def __init__(self, model: Any, source: Any, device: str, static_digest: str) -> None:
        self._device = _check_gpu_device(device)
        if not isinstance(static_digest, str) or _HEX64_RE.fullmatch(static_digest) is None:
            raise ValueError("static_digest must be 64 lower-case hex characters.")
        self._model, self._source, self._static_digest = model, source, static_digest

    def forecast(self, init_at: datetime, nsteps: int, seed: int) -> Forecast:
        start = _utc_naive(init_at, nsteps)
        from earth2studio.data import fetch_data
        from earth2studio.run._fields import map_field

        model = self._model.to(dev := _require_cuda().device(self._device))
        ic, t_arr = model.input_coords(), np.array([start], dtype="datetime64[ns]")
        wrapped = _DigestSource(self._source, self._static_digest.encode("ascii"))
        v_arr, l_arr = ic.coords["variable"].values, ic.coords["lead_time"].values
        leads_us = [np.timedelta64(lt, "us") for lt in np.atleast_1d(l_arr)]
        if not leads_us or any(np.isnat(d) for d in leads_us):
            raise ValueError("AIFS input_coords lead_time is empty or invalid.")
        start_utc = start.replace(tzinfo=UTC)
        data_from = start_utc + timedelta(microseconds=int(min(leads_us).astype("int64")))
        data_to = start_utc + timedelta(microseconds=int(max(leads_us).astype("int64")))
        x = fetch_data(source=wrapped, time=t_arr, variable=v_arr, lead_time=l_arr, device=dev)
        ds = _collect_aifs_dataset(model.create_iterator(map_field(x, ic)), nsteps, t_arr)
        return Forecast(ds, wrapped.digest, self._device, data_from, data_to)


class GfsEngine:
    def __init__(self, source: Any) -> None:
        self._source = source

    def forecast(self, init_at: datetime, nsteps: int, seed: int) -> Forecast:
        start, out_vars = _utc_naive(init_at, nsteps), _output_vars("gfs")
        leads = np.array([s * STEP_HOURS for s in range(1, nsteps + 1)], dtype="timedelta64[h]")
        da = self._source(np.array([start], dtype="datetime64[ns]"), leads, list(out_vars))
        if not isinstance(da, xr.DataArray):
            raise ValueError("GFS source must return an xarray.DataArray.")
        digest = hashlib.sha256(np.ascontiguousarray(da.to_numpy()).tobytes()).hexdigest()
        start_utc = start.replace(tzinfo=UTC)
        ds = _normalize_dataset(_dataarray_to_dataset(da, out_vars))
        return Forecast(ds, digest, "cpu", start_utc, start_utc)


def _aifs_static_digest(model: Any) -> str:
    h = hashlib.sha256()
    parts = (model.invariants, model.interpolation_matrix.values())
    for tensor in (*parts, model.inverse_interpolation_matrix.values()):
        h.update(np.ascontiguousarray(tensor.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def load_engine(model: str, weights: Path | None, workdir: Path) -> Engine:
    """AIFS weights are a Python pickle that can run code; take them only from the publisher."""
    if not isinstance(model, str) or model not in MODELS:
        raise ValueError(f"unknown model: {model!r}.")
    if not isinstance(workdir, Path) or not workdir.is_dir():
        raise ValueError("workdir must be a Path to an existing directory.")
    if MODELS[model].card is None:
        if weights is not None:
            raise ValueError(f"model {model!r} takes no weights.")
        from earth2studio.data import GFS_FX

        return GfsEngine(GFS_FX(cache=False, verbose=False))
    if not isinstance(weights, Path) or not weights.is_file():
        raise ValueError("weights must be a Path to an existing tar file.")
    folder = workdir / "model"
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(f"model folder already exists: {folder}")
    _require_cuda()
    with tarfile.open(weights, "r:*") as archive:
        folder.mkdir(exist_ok=False)
        archive.extractall(folder, filter="data")
    from earth2studio.data import ARCO
    from earth2studio.models.auto import Package

    src = ARCO(cache=False, verbose=False)
    if model == "fourcastnet3":
        from earth2studio.models.px import FCN3

        return Earth2Engine(FCN3.load_model(Package(str(folder))), src, "cuda")
    from earth2studio.models.px import AIFS

    loaded = AIFS.load_model(Package(str(folder)))
    return AifsEngine(loaded, src, "cuda", _aifs_static_digest(loaded))


def _add_member(archive: tarfile.TarFile, member: tarfile.TarInfo, out: dict[str, str]) -> None:
    name = raw = member.name
    if raw.startswith("/") or "\n" in raw or "\r" in raw or ".." in raw.split("/"):
        raise ValueError(f"invalid tar member name: {raw!r}.")
    if member.isdir():
        return
    if not member.isreg():
        raise ValueError(f"unsupported tar member: {raw!r}.")
    while name.startswith("./"):
        name = name[2:]
    if not name or name == "." or name.startswith("/"):
        raise ValueError(f"invalid tar member name: {raw!r}.")
    if name in out or (stream := archive.extractfile(member)) is None:
        raise ValueError(f"duplicate or unreadable tar member: {name!r}.")
    h = hashlib.sha256()
    with stream:
        while chunk := stream.read(65536):
            h.update(chunk)
    out[name] = h.hexdigest()


def _scan_archive(weights: Path) -> dict[str, str]:
    if not isinstance(weights, Path) or not weights.is_file():
        raise ValueError("weights must be a Path to an existing tar file.")
    digests: dict[str, str] = {}
    try:
        with tarfile.open(weights, "r:*") as archive:
            for member in archive:
                _add_member(archive, member, digests)
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise ValueError(f"not a valid tar archive: {exc}") from exc
    if not digests:
        raise ValueError("tar archive contains no regular files.")
    return digests


def archive_digest(weights: Path) -> str:
    digests = _scan_archive(weights)
    text = "".join(f"{digests[n]}  {n}\n" for n in sorted(digests))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def checkpoint_sha256(archive: Path, expected: str) -> str:
    if not isinstance(expected, str) or _HEX64_RE.fullmatch(expected) is None:
        raise ValueError("expected must be 64 lower-case hex characters.")
    if expected not in _scan_archive(archive).values():
        raise ValueError("no file in the weights archive has the SHA-256 the model card gives")
    return expected
