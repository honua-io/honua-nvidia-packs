"""FourCastNet 3 inference engine backed by earth2studio on a CUDA GPU."""

import hashlib
import tarfile
from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from honua_nvidia.fire_weather import MODEL_VARIABLES, Forecast

__all__ = ["Earth2Engine", "load_engine", "archive_digest"]

_REQUIRED_DIMS = frozenset({"time", "lead_time", "lat", "lon"})
_OUTPUT_VARIABLES = tuple(sorted({v for names in MODEL_VARIABLES.values() for v in names}))


class _DigestSource:
    def __init__(self, source: Any) -> None:
        self._source, self._hasher = source, hashlib.sha256()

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


class Earth2Engine:
    def __init__(self, model: Any, source: Any, device: str) -> None:
        if not isinstance(device, str) or not device.strip() or device.strip().lower() == "cpu":
            raise ValueError("device must be a non-empty non-CPU device string.")
        self._model, self._source, self._device = model, source, device

    def forecast(self, init_at: datetime, nsteps: int, seed: int) -> Forecast:
        """Run a deterministic FourCastNet 3 forecast on GPU."""
        import torch
        from earth2studio.io import XarrayBackend
        from earth2studio.run import deterministic

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required; CPU fallback is not supported.")
        if init_at.tzinfo is not None and init_at.utcoffset() != timedelta(0):
            raise ValueError("init_at must have UTC offset zero.")
        start = init_at.astimezone(UTC).replace(tzinfo=None) if init_at.tzinfo else init_at
        self._model.set_rng(seed)
        wrapped, backend = _DigestSource(self._source), XarrayBackend()
        c, dev = OrderedDict({"variable": np.array(_OUTPUT_VARIABLES)}), torch.device(self._device)
        deterministic([start], nsteps, self._model, wrapped, backend, output_coords=c, device=dev)
        return Forecast(_normalize_dataset(backend.root), wrapped.digest, self._device)


def load_engine(weights: Path, workdir: Path) -> Earth2Engine:
    """Unpack weights tar into workdir/model and build a CUDA Earth2Engine."""
    if not isinstance(weights, Path) or not weights.is_file():
        raise ValueError("weights must be a Path to an existing tar file.")
    if not isinstance(workdir, Path) or not workdir.is_dir():
        raise ValueError("workdir must be a Path to an existing directory.")
    folder = workdir / "model"
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(f"model folder already exists: {folder}")
    with tarfile.open(weights, "r:*") as archive:
        folder.mkdir(exist_ok=False)
        archive.extractall(folder, filter="data")
    import torch
    from earth2studio.data import ARCO
    from earth2studio.models.auto import Package
    from earth2studio.models.px import FCN3

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required; CPU fallback is not supported.")
    return Earth2Engine(FCN3.load_model(Package(str(folder))), ARCO(), "cuda")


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


def archive_digest(weights: Path) -> str:
    """Compute a packing-independent SHA-256 digest over regular files in a tar archive."""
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
    text = "".join(f"{digests[n]}  {n}\n" for n in sorted(digests))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
