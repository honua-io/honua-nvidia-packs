"""Zero-extra-dependency NetCDF-3/4 reader and pure-Python NetCDF-3 (CDF-1/2) writer.

Reads any NetCDF-3 classic/64-bit-offset or NetCDF-4/HDF5 file using:
  1. ``netCDF4`` if installed,
  2. Pure-Python NetCDF-3 classic/64-bit-offset parser for ``CDF\\x01``/``CDF\\x02`` files,
  3. Bundled GDAL ``netCDF`` driver via ``rasterio`` for NetCDF-4/HDF5 files.

Also provides ``write_netcdf3`` which writes standards-compliant Unidata NetCDF-3
(CDF-2 64-bit offset) files readable by ``netCDF4``, ``xarray``, ``scipy``, ``ncdump``,
and ``rasterio``/GDAL with zero optional runtime dependencies.
"""

from __future__ import annotations

import struct
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# Unidata NetCDF-3 binary constants
_NC_BYTE = 1
_NC_CHAR = 2
_NC_SHORT = 3
_NC_INT = 4
_NC_FLOAT = 5
_NC_DOUBLE = 6

_NC_DIMENSION = 10
_NC_VARIABLE = 11
_NC_ATTRIBUTE = 12

_NC_TYPE_SIZES: dict[int, int] = {
    _NC_BYTE: 1,
    _NC_CHAR: 1,
    _NC_SHORT: 2,
    _NC_INT: 4,
    _NC_FLOAT: 4,
    _NC_DOUBLE: 8,
}

_NC_TO_NUMPY: dict[int, np.dtype[Any]] = {
    _NC_BYTE: np.dtype(">i1"),
    _NC_CHAR: np.dtype("S1"),
    _NC_SHORT: np.dtype(">i2"),
    _NC_INT: np.dtype(">i4"),
    _NC_FLOAT: np.dtype(">f4"),
    _NC_DOUBLE: np.dtype(">f8"),
}


@dataclass
class NetCDFVariable:
    name: str
    dimensions: tuple[str, ...]
    data: np.ndarray
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class NetCDFData:
    dimensions: dict[str, int]
    variables: dict[str, NetCDFVariable]
    attributes: dict[str, Any]
    backend: str
    format_tag: str


def _pad4(n: int) -> int:
    rem = n % 4
    return 0 if rem == 0 else 4 - rem


def _pack_nc_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack(">I", len(raw)) + raw + (b"\x00" * _pad4(len(raw)))


def _infer_nc_type(arr: np.ndarray) -> tuple[int, np.dtype[Any]]:
    if arr.dtype.kind in ("S", "U"):
        return _NC_CHAR, np.dtype("S1")
    if arr.dtype == np.int8:
        return _NC_BYTE, np.dtype(">i1")
    if arr.dtype == np.int16:
        return _NC_SHORT, np.dtype(">i2")
    if arr.dtype in (np.int32, np.int64):
        return _NC_INT, np.dtype(">i4")
    if arr.dtype == np.float64:
        return _NC_DOUBLE, np.dtype(">f8")
    return _NC_FLOAT, np.dtype(">f4")


def _pack_attr(name: str, value: Any) -> bytes:
    out = bytearray()
    out.extend(_pack_nc_string(name))
    if isinstance(value, str):
        raw = value.encode("utf-8")
        out.extend(struct.pack(">II", _NC_CHAR, len(raw)))
        out.extend(raw)
        out.extend(b"\x00" * _pad4(len(raw)))
    elif isinstance(value, (bool, int, np.integer)):
        out.extend(struct.pack(">IIi", _NC_INT, 1, int(value)))
    elif isinstance(value, (float, np.floating)):
        out.extend(struct.pack(">IIf", _NC_FLOAT, 1, float(value)))
    elif isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value)
        nc_type, dt = _infer_nc_type(arr)
        raw = arr.astype(dt).tobytes()
        out.extend(struct.pack(">II", nc_type, int(arr.size)))
        out.extend(raw)
        out.extend(b"\x00" * _pad4(len(raw)))
    else:
        raw = str(value).encode("utf-8")
        out.extend(struct.pack(">II", _NC_CHAR, len(raw)))
        out.extend(raw)
        out.extend(b"\x00" * _pad4(len(raw)))
    return bytes(out)


def _pack_attr_list(attrs: Mapping[str, Any]) -> bytes:
    if not attrs:
        return struct.pack(">II", 0, 0)
    out = bytearray(struct.pack(">II", _NC_ATTRIBUTE, len(attrs)))
    for k, v in attrs.items():
        out.extend(_pack_attr(str(k), v))
    return bytes(out)


def write_netcdf3(
    path: Path,
    *,
    dimensions: Mapping[str, int],
    variables: Mapping[str, tuple[Sequence[str], np.ndarray, Mapping[str, Any]]],
    global_attributes: Mapping[str, Any] | None = None,
    unlimited_dim: str | None = "Time",
) -> Path:
    """Write a standards-compliant NetCDF-3 64-bit-offset (``CDF\\x02``) file.

    Parameters
    ----------
    path:
        Output ``.nc`` path.
    dimensions:
        Mapping of dimension name to positive integer length.
    variables:
        Mapping of ``var_name -> (dims_tuple, numpy_array, attrs_dict)``.
        For character string arrays (e.g. WRF ``Times``), pass ``dtype='S1'`` with
        shape ``(Time, DateStrLen)``.
    global_attributes:
        Optional NetCDF global attributes.
    unlimited_dim:
        Optional name of the unlimited record dimension (e.g. ``"Time"``).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    dim_names = list(dimensions.keys())
    dim_index = {name: i for i, name in enumerate(dim_names)}
    numrecs = int(dimensions[unlimited_dim]) if (unlimited_dim and unlimited_dim in dimensions) else 0

    # Prepare normalized variable metadata and raw big-endian buffers
    var_specs: list[dict[str, Any]] = []
    nonrec_vars: list[dict[str, Any]] = []
    rec_vars: list[dict[str, Any]] = []

    for vname, (vdims, arr_in, vattrs) in variables.items():
        dims_t = tuple(str(d) for d in vdims)
        arr = np.asarray(arr_in)
        expected_shape = tuple(int(dimensions[d]) for d in dims_t)
        if arr.shape != expected_shape:
            raise ValueError(
                f"Variable {vname!r} shape {arr.shape} does not match dims {dims_t}={expected_shape}."
            )
        nc_type, dt = _infer_nc_type(arr)
        is_rec = bool(unlimited_dim and dims_t and dims_t[0] == unlimited_dim)
        elem_size = _NC_TYPE_SIZES[nc_type]
        if is_rec:
            rec_count = int(np.prod(expected_shape[1:])) if len(expected_shape) > 1 else 1
            raw_vsize = rec_count * elem_size
        else:
            raw_vsize = int(arr.size) * elem_size
        vsize = raw_vsize + _pad4(raw_vsize)
        spec = {
            "name": str(vname),
            "dims": dims_t,
            "dimids": [dim_index[d] for d in dims_t],
            "attrs": dict(vattrs or {}),
            "nc_type": nc_type,
            "dtype": dt,
            "array": arr.astype(dt, copy=False),
            "is_rec": is_rec,
            "raw_vsize": raw_vsize,
            "vsize": vsize,
            "begin": 0,
        }
        var_specs.append(spec)
        if is_rec:
            rec_vars.append(spec)
        else:
            nonrec_vars.append(spec)

    def _build_header(specs: Sequence[dict[str, Any]]) -> bytes:
        buf = bytearray()
        buf.extend(b"CDF\x02")  # NetCDF-3 64-bit offset format
        buf.extend(struct.pack(">I", numrecs))

        # dim_list
        if dim_names:
            buf.extend(struct.pack(">II", _NC_DIMENSION, len(dim_names)))
            for dname in dim_names:
                dlen = 0 if (unlimited_dim and dname == unlimited_dim) else int(dimensions[dname])
                buf.extend(_pack_nc_string(dname))
                buf.extend(struct.pack(">I", dlen))
        else:
            buf.extend(struct.pack(">II", 0, 0))

        # gatt_list
        buf.extend(_pack_attr_list(global_attributes or {}))

        # var_list
        if specs:
            buf.extend(struct.pack(">II", _NC_VARIABLE, len(specs)))
            for sp in specs:
                buf.extend(_pack_nc_string(sp["name"]))
                buf.extend(struct.pack(">I", len(sp["dimids"])))
                for did in sp["dimids"]:
                    buf.extend(struct.pack(">I", did))
                buf.extend(_pack_attr_list(sp["attrs"]))
                buf.extend(struct.pack(">IIQ", sp["nc_type"], sp["vsize"], sp["begin"]))
        else:
            buf.extend(struct.pack(">II", 0, 0))
        return bytes(buf)

    # First pass to determine exact header length
    header_len = len(_build_header(var_specs))
    offset = header_len
    for sp in nonrec_vars:
        sp["begin"] = offset
        offset += sp["vsize"]

    # Record variables start right after non-record variables; per-record stride = sum(vsize)
    # Note: NetCDF-3 spec special case: if there is only a single record variable of byte/char/short
    # with raw_vsize < 4, padding is omitted, otherwise each record slice is 4-byte padded.
    for sp in rec_vars:
        sp["begin"] = offset
        offset += sp["vsize"]

    header = _build_header(var_specs)
    assert len(header) == header_len

    with path.open("wb") as fh:
        fh.write(header)
        # Write non-record variables
        for sp in nonrec_vars:
            raw = sp["array"].tobytes(order="C")
            fh.write(raw)
            pad = sp["vsize"] - len(raw)
            if pad > 0:
                fh.write(b"\x00" * pad)

        # Write record variables interleaved by record index
        # Use slice [rec_idx:rec_idx+1] so 1D record vars stay big-endian ndarrays (not native scalars)
        for rec_idx in range(numrecs):
            for sp in rec_vars:
                raw = sp["array"][rec_idx : rec_idx + 1].tobytes(order="C")
                fh.write(raw)
                pad = sp["vsize"] - len(raw)
                if pad > 0:
                    fh.write(b"\x00" * pad)

    return path


def _read_u32(buf: bytes, pos: int) -> tuple[int, int]:
    return struct.unpack_from(">I", buf, pos)[0], pos + 4


def _read_u64(buf: bytes, pos: int) -> tuple[int, int]:
    return struct.unpack_from(">Q", buf, pos)[0], pos + 8


def _read_nc_string(buf: bytes, pos: int) -> tuple[str, int]:
    n, pos = _read_u32(buf, pos)
    raw = buf[pos : pos + n]
    pos += n + _pad4(n)
    return raw.decode("utf-8", errors="replace"), pos


def _read_attr_list(buf: bytes, pos: int) -> tuple[dict[str, Any], int]:
    tag, pos = _read_u32(buf, pos)
    nelems, pos = _read_u32(buf, pos)
    if tag == 0 and nelems == 0:
        return {}, pos
    if tag != _NC_ATTRIBUTE:
        raise ValueError(f"Expected NC_ATTRIBUTE tag ({_NC_ATTRIBUTE}), got {tag}")
    attrs: dict[str, Any] = {}
    for _ in range(nelems):
        name, pos = _read_nc_string(buf, pos)
        nc_type, pos = _read_u32(buf, pos)
        count, pos = _read_u32(buf, pos)
        nbytes = count * _NC_TYPE_SIZES[nc_type]
        raw = buf[pos : pos + nbytes]
        pos += nbytes + _pad4(nbytes)
        if nc_type == _NC_CHAR:
            attrs[name] = raw.rstrip(b"\x00").decode("utf-8", errors="replace")
        else:
            dt = _NC_TO_NUMPY[nc_type]
            vals = np.frombuffer(raw, dtype=dt)
            if vals.size == 1:
                attrs[name] = vals.item()
            else:
                attrs[name] = vals.tolist()
    return attrs, pos


def read_netcdf3_pure(path: Path) -> NetCDFData:
    """Parse a NetCDF-3 classic (``CDF\\x01``) or 64-bit-offset (``CDF\\x02``) file in pure Python."""
    buf = path.read_bytes()
    if len(buf) < 8 or buf[:3] != b"CDF" or buf[3] not in (1, 2):
        raise ValueError(f"{path} is not a NetCDF-3 classic/64-bit-offset file.")
    version = buf[3]
    pos = 4
    numrecs, pos = _read_u32(buf, pos)

    # dim_list
    tag, pos = _read_u32(buf, pos)
    ndims, pos = _read_u32(buf, pos)
    dim_names: list[str] = []
    dim_lens: dict[str, int] = {}
    unlimited_dim: str | None = None
    if tag == _NC_DIMENSION:
        for _ in range(ndims):
            dname, pos = _read_nc_string(buf, pos)
            dlen, pos = _read_u32(buf, pos)
            dim_names.append(dname)
            if dlen == 0:
                unlimited_dim = dname
                dim_lens[dname] = numrecs
            else:
                dim_lens[dname] = dlen

    # global attributes
    global_attrs, pos = _read_attr_list(buf, pos)

    # var_list
    tag, pos = _read_u32(buf, pos)
    nvars, pos = _read_u32(buf, pos)
    var_headers: list[dict[str, Any]] = []
    if tag == _NC_VARIABLE:
        for _ in range(nvars):
            vname, pos = _read_nc_string(buf, pos)
            rank, pos = _read_u32(buf, pos)
            dimids: list[int] = []
            for _ in range(rank):
                did, pos = _read_u32(buf, pos)
                dimids.append(did)
            vattrs, pos = _read_attr_list(buf, pos)
            nc_type, pos = _read_u32(buf, pos)
            vsize, pos = _read_u32(buf, pos)
            if version == 2:
                begin, pos = _read_u64(buf, pos)
            else:
                begin, pos = _read_u32(buf, pos)
            vdims = tuple(dim_names[i] for i in dimids)
            is_rec = bool(unlimited_dim and vdims and vdims[0] == unlimited_dim)
            var_headers.append(
                {
                    "name": vname,
                    "dims": vdims,
                    "attrs": vattrs,
                    "nc_type": nc_type,
                    "vsize": vsize,
                    "begin": begin,
                    "is_rec": is_rec,
                }
            )

    rec_vars = [vh for vh in var_headers if vh["is_rec"]]
    rec_stride = sum(int(vh["vsize"]) for vh in rec_vars)

    variables: dict[str, NetCDFVariable] = {}
    for vh in var_headers:
        dt = _NC_TO_NUMPY[vh["nc_type"]]
        shape = tuple(dim_lens[d] for d in vh["dims"])
        elem_size = _NC_TYPE_SIZES[vh["nc_type"]]
        if vh["is_rec"]:
            slice_shape = shape[1:]
            slice_elems = int(np.prod(slice_shape)) if slice_shape else 1
            slice_bytes = slice_elems * elem_size
            frames: list[np.ndarray] = []
            for r in range(numrecs):
                off = int(vh["begin"]) + r * rec_stride
                chunk = buf[off : off + slice_bytes]
                frames.append(np.frombuffer(chunk, dtype=dt).reshape(slice_shape))
            arr = np.stack(frames, axis=0) if frames else np.empty(shape, dtype=dt)
        else:
            nbytes = (int(np.prod(shape)) if shape else 1) * elem_size
            off = int(vh["begin"])
            arr = np.frombuffer(buf[off : off + nbytes], dtype=dt).reshape(shape)

        # Convert big-endian numeric types to native float/int for clean downstream ops
        if vh["nc_type"] != _NC_CHAR:
            arr = np.asarray(arr, dtype=arr.dtype.newbyteorder("=")).copy()
        else:
            arr = arr.copy()
        variables[vh["name"]] = NetCDFVariable(
            name=vh["name"],
            dimensions=vh["dims"],
            data=arr,
            attributes=vh["attrs"],
        )

    return NetCDFData(
        dimensions=dim_lens,
        variables=variables,
        attributes=global_attrs,
        backend="pure_python_netcdf3",
        format_tag=f"CDF-{version}",
    )


def _read_via_netcdf4(path: Path, var_names: Sequence[str] | None = None) -> NetCDFData:
    import netCDF4  # type: ignore[import-not-found]

    with netCDF4.Dataset(str(path), mode="r") as ds:
        dims = {k: len(v) for k, v in ds.dimensions.items()}
        gattrs = {k: ds.getncattr(k) for k in ds.ncattrs()}
        wanted = set(var_names) if var_names is not None else None
        variables: dict[str, NetCDFVariable] = {}
        for vname, var in ds.variables.items():
            if wanted is not None and vname not in wanted:
                continue
            raw = var[:]
            arr = np.ma.filled(raw, np.nan) if np.ma.isMaskedArray(raw) else np.asarray(raw)
            vattrs = {k: var.getncattr(k) for k in var.ncattrs()}
            variables[vname] = NetCDFVariable(
                name=vname,
                dimensions=tuple(str(d) for d in var.dimensions),
                data=arr,
                attributes=vattrs,
            )
    return NetCDFData(
        dimensions=dims,
        variables=variables,
        attributes=gattrs,
        backend="netCDF4",
        format_tag="netCDF",
    )


def _read_via_rasterio_netcdf(path: Path, var_names: Sequence[str] | None = None) -> NetCDFData:
    """Fallback NetCDF-4/HDF5 reader using GDAL's bundled ``netCDF`` driver via ``rasterio``."""
    import rasterio

    wanted = set(var_names) if var_names is not None else None
    variables: dict[str, NetCDFVariable] = {}
    global_attrs: dict[str, Any] = {}
    dimensions: dict[str, int] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.Env(GDAL_NETCDF_BOTTOMUP="NO"):
            with rasterio.open(str(path)) as root:
                for k, v in root.tags().items():
                    if k.startswith("NC_GLOBAL#"):
                        global_attrs[k[len("NC_GLOBAL#") :]] = v
                    else:
                        global_attrs[k] = v
                subdatasets = list(root.subdatasets)

            if not subdatasets:
                # Single-variable NetCDF file
                with rasterio.open(str(path)) as ds:
                    arr = ds.read()
                    if arr.shape[0] == 1:
                        arr = arr[0]
                    variables["data"] = NetCDFVariable(
                        name="data",
                        dimensions=tuple(f"dim_{i}" for i in range(arr.ndim)),
                        data=arr,
                        attributes=dict(ds.tags()),
                    )
            else:
                for sds in subdatasets:
                    # Format: netcdf:"/path/to/file.nc":VARNAME
                    vname = sds.rsplit(":", 1)[-1]
                    if wanted is not None and vname not in wanted:
                        continue
                    with rasterio.open(sds) as sub:
                        arr = sub.read()
                        tags = dict(sub.tags())
                        # Infer dimensions from GDAL NETCDF_DIM_EXTRA or shape
                        extra_dims = [
                            d.strip()
                            for d in tags.get("NETCDF_DIM_EXTRA", "").strip("{}").split(",")
                            if d.strip()
                        ]
                        if arr.shape[0] == 1 and not extra_dims:
                            arr = arr[0]
                        if arr.ndim == 2:
                            vdims = (f"{vname}_y", f"{vname}_x")
                        elif arr.ndim == 3:
                            tname = extra_dims[0] if extra_dims else "Time"
                            vdims = (tname, f"{vname}_y", f"{vname}_x")
                        else:
                            vdims = tuple(f"{vname}_d{i}" for i in range(arr.ndim))
                        for d, s in zip(vdims, arr.shape):
                            dimensions.setdefault(d, int(s))
                        vattrs: dict[str, Any] = {}
                        prefix = f"{vname}#"
                        for k, v in tags.items():
                            if k.startswith(prefix):
                                vattrs[k[len(prefix) :]] = v
                            elif k.startswith("NC_GLOBAL#"):
                                global_attrs.setdefault(k[len("NC_GLOBAL#") :], v)
                            else:
                                vattrs[k] = v
                        variables[vname] = NetCDFVariable(
                            name=vname,
                            dimensions=vdims,
                            data=arr,
                            attributes=vattrs,
                        )

    return NetCDFData(
        dimensions=dimensions,
        variables=variables,
        attributes=global_attrs,
        backend="rasterio_gdal_netcdf",
        format_tag="NetCDF4/HDF5",
    )


def read_netcdf(path: str | Path, var_names: Sequence[str] | None = None) -> NetCDFData:
    """Read NetCDF-3 or NetCDF-4/HDF5 using the best available backend."""
    nc_path = Path(path)
    if not nc_path.is_file():
        raise FileNotFoundError(f"NetCDF file not found: {nc_path}")

    magic = nc_path.read_bytes()[:4]

    # Prefer netCDF4 if installed (handles both NetCDF-3 and NetCDF-4 natively)
    try:
        return _read_via_netcdf4(nc_path, var_names=var_names)
    except ImportError:
        pass

    # Pure-Python NetCDF-3 parser preserves exact dimensions, Times char arrays, and all attributes
    if magic[:3] == b"CDF" and magic[3] in (1, 2):
        data = read_netcdf3_pure(nc_path)
        if var_names is not None:
            wanted = set(var_names)
            data.variables = {k: v for k, v in data.variables.items() if k in wanted}
        return data

    # NetCDF-4 / HDF5 via bundled GDAL netCDF driver in rasterio
    return _read_via_rasterio_netcdf(nc_path, var_names=var_names)
