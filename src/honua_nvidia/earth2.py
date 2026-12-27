"""Nearest-grid-point sampling of Earth-2 model outputs at stations."""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import xarray as xr
from honua_fire.predictions import PredictionSet, make_predictions
from numpy.typing import NDArray

__all__ = ["Station", "Sample", "unit_id", "wind_speed", "sample", "to_predictions"]

_STATION_ID_RE = re.compile(r"[a-z0-9][a-z0-9_]{0,63}", re.ASCII)
_NAMESPACE_RE = re.compile(r"[a-z][a-z0-9_]*", re.ASCII)
_REQUIRED_DIMS = frozenset({"time", "lead_time", "lat", "lon"})
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _check_bound(value: object, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite int or float.")
    result = float(value)
    if not math.isfinite(result) or result < lo or result > hi:
        raise ValueError(f"{name} must be finite and within range.")
    return result


def _is_real_numeric(dtype: np.dtype[Any]) -> bool:
    return bool(np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.integer))


def _check_utc_datetime(value: object, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime.")
    return value.astimezone(UTC)


@dataclass(frozen=True)
class Station:
    """Weather station location on the latitude-longitude grid."""

    id: str
    lat: float
    lon: float

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or _STATION_ID_RE.fullmatch(self.id) is None:
            raise ValueError("station id must match ^[a-z0-9][a-z0-9_]{0,63}$.")
        object.__setattr__(self, "lat", _check_bound(self.lat, "lat", -90.0, 90.0))
        object.__setattr__(self, "lon", _check_bound(self.lon, "lon", -180.0, 360.0))


@dataclass(frozen=True)
class Sample:
    """One forecast value taken from a grid at a station."""

    station: str
    init_at: datetime
    valid_at: datetime
    lead_hours: int
    value: float


def unit_id(namespace: str, station: str, valid_at: datetime, lead_hours: int) -> str:
    """Format a honua-fire unit identifier for one station, valid time, and lead time."""
    if not isinstance(namespace, str) or _NAMESPACE_RE.fullmatch(namespace) is None:
        raise ValueError("namespace must match ^[a-z][a-z0-9_]*$.")
    if not isinstance(station, str) or _STATION_ID_RE.fullmatch(station) is None:
        raise ValueError("station must match ^[a-z0-9][a-z0-9_]{0,63}$.")
    utc = _check_utc_datetime(valid_at, "valid_at")
    if utc.second != 0 or utc.microsecond != 0:
        raise ValueError("valid_at must be on a whole minute.")
    if isinstance(lead_hours, bool) or not isinstance(lead_hours, int) or lead_hours < 0:
        raise ValueError("lead_hours must be a non-negative int.")
    stamp = f"{utc.year:04d}{utc.month:02d}{utc.day:02d}T{utc.hour:02d}{utc.minute:02d}Z"
    return f"{namespace}:{station}@{stamp}/f{lead_hours:03d}"


def wind_speed(
    data: xr.Dataset, *, u: str = "u10m", v: str = "v10m", name: str = "ws10m"
) -> xr.Dataset:
    """Return a new Dataset with wind speed computed via numpy.hypot of u and v."""
    if not isinstance(data, xr.Dataset):
        raise ValueError("data must be an xarray.Dataset.")
    if not isinstance(u, str) or u not in data.data_vars:
        raise ValueError(f"component {u!r} is absent from data.")
    if not isinstance(v, str) or v not in data.data_vars:
        raise ValueError(f"component {v!r} is absent from data.")
    if not isinstance(name, str) or not name or name in data.variables or name in data.dims:
        raise ValueError(f"variable name {name!r} already exists or is invalid.")
    u_arr, v_arr = data.data_vars[u], data.data_vars[v]
    if set(u_arr.dims) != set(v_arr.dims):
        raise ValueError("wind components must have the same dimensions.")
    if not (_is_real_numeric(u_arr.dtype) and _is_real_numeric(v_arr.dtype)):
        raise ValueError("wind components must have numeric dtypes.")
    speed: xr.DataArray = xr.apply_ufunc(np.hypot, u_arr, v_arr)
    return data.assign({name: speed})


def _validate_stations(stations: Sequence[Station]) -> list[Station]:
    if isinstance(stations, str | bytes) or not isinstance(stations, Sequence) or not stations:
        raise ValueError("stations must be a non-empty sequence of Station.")
    seen: set[str] = set()
    for item in stations:
        if not isinstance(item, Station):
            raise ValueError("every element of stations must be a Station.")
        if item.id in seen:
            raise ValueError(f"duplicate station id: {item.id!r}.")
        seen.add(item.id)
    return sorted(stations, key=lambda st: st.id)


def _extract_coord(arr: xr.DataArray, name: str) -> NDArray[Any]:
    if name not in arr.coords or arr.coords[name].dims != (name,):
        raise ValueError(f"missing 1D {name!r} coordinate.")
    return np.asarray(arr.coords[name].to_numpy())


def _extract_times(arr: xr.DataArray) -> list[datetime]:
    raw = _extract_coord(arr, "time")
    if raw.size == 0 or not np.issubdtype(raw.dtype, np.datetime64):
        raise ValueError("time axis must be a non-empty datetime64 axis.")
    if np.any(np.isnat(raw)):
        raise ValueError("time axis contains missing values.")
    as_sec = raw.astype("datetime64[s]")
    if not np.array_equal(as_sec.astype(raw.dtype), raw):
        raise ValueError("time axis must contain whole seconds.")
    secs = as_sec.astype(np.int64)
    if np.unique(secs).size != secs.size:
        raise ValueError("time axis contains repeated values.")
    try:
        return [_EPOCH + timedelta(seconds=int(sec)) for sec in secs]
    except (OverflowError, ValueError) as exc:
        raise ValueError("time axis value is out of datetime range.") from exc


def _extract_lead_hours(arr: xr.DataArray) -> list[int]:
    raw = _extract_coord(arr, "lead_time")
    if raw.size == 0 or not np.issubdtype(raw.dtype, np.timedelta64):
        raise ValueError("lead_time axis must be a non-empty timedelta64 axis.")
    if np.any(np.isnat(raw)):
        raise ValueError("lead_time axis contains missing values.")
    as_hours = raw.astype("timedelta64[h]")
    if not np.array_equal(as_hours.astype(raw.dtype), raw):
        raise ValueError("lead_time axis must contain whole hours.")
    hours = as_hours.astype(np.int64)
    if np.any(hours < 0):
        raise ValueError("lead_time axis must not contain negative values.")
    if np.unique(hours).size != hours.size:
        raise ValueError("lead_time axis contains repeated values.")
    return [int(val) for val in hours]


def _extract_spatial_axis(
    arr: xr.DataArray, name: str, lo: float, hi: float
) -> tuple[NDArray[np.float64], float]:
    raw = _extract_coord(arr, name)
    if raw.size < 2 or not _is_real_numeric(raw.dtype):
        raise ValueError(f"{name} axis must be numeric with at least two values.")
    vals: NDArray[np.float64] = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"{name} axis must be finite.")
    diffs = np.diff(vals)
    if not (bool(np.all(diffs > 0.0)) or bool(np.all(diffs < 0.0))):
        raise ValueError(f"{name} axis must be strictly rising or strictly falling.")
    if bool(np.any(vals < lo)) or bool(np.any(vals > hi)):
        raise ValueError(f"{name} axis values out of bounds.")
    steps = np.abs(diffs)
    step = float(steps[0])
    if bool(np.any(np.abs(steps - step) > 1e-6 * step)):
        raise ValueError(f"{name} axis must have equal steps.")
    return vals, step


def _nearest_index(distances: NDArray[np.float64], step: float, label: str, station_id: str) -> int:
    idx = int(np.argmin(distances))
    if float(distances[idx]) > 0.5 * step * (1 + 1e-5):
        raise ValueError(f"station {station_id!r} is outside the grid on {label}.")
    return idx


def _lon_distances(lon: NDArray[np.float64], target: float) -> NDArray[np.float64]:
    raw = np.abs((lon % 360.0) - (target % 360.0))
    result: NDArray[np.float64] = np.minimum(raw, 360.0 - raw)
    return result


def sample(data: xr.Dataset, stations: Sequence[Station], variable: str) -> tuple[Sample, ...]:
    """Take nearest-grid-point values of variable at each station, time, and lead time."""
    if not isinstance(data, xr.Dataset):
        raise ValueError("data must be an xarray.Dataset.")
    if not isinstance(variable, str) or variable not in data.data_vars:
        raise ValueError(f"variable {variable!r} is absent from data.")
    sorted_stations = _validate_stations(stations)
    arr = data.data_vars[variable]
    if frozenset(arr.dims) != _REQUIRED_DIMS:
        raise ValueError("variable dimensions must be exactly time, lead_time, lat, lon.")
    if not _is_real_numeric(arr.dtype):
        raise ValueError(f"variable {variable!r} must have a numeric dtype.")

    init_times = _extract_times(arr)
    lead_hours = _extract_lead_hours(arr)
    lat, lat_step = _extract_spatial_axis(arr, "lat", -90.0, 90.0)
    lon, lon_step = _extract_spatial_axis(arr, "lon", -180.0, 360.0)
    if float(abs(lon[-1] - lon[0])) >= 360.0:
        raise ValueError("lon axis must span less than 360 degrees.")

    station_idx = [
        (
            st,
            _nearest_index(np.abs(lat - st.lat), lat_step, "lat", st.id),
            _nearest_index(_lon_distances(lon, st.lon), lon_step, "lon", st.id),
        )
        for st in sorted_stations
    ]
    time_order = sorted(range(len(init_times)), key=lambda i: init_times[i])
    lead_order = sorted(range(len(lead_hours)), key=lambda i: lead_hours[i])
    grid = arr.transpose("time", "lead_time", "lat", "lon").to_numpy()

    out: list[Sample] = []
    for st, lat_i, lon_i in station_idx:
        for t_i in time_order:
            init_at = init_times[t_i]
            for l_i in lead_order:
                lead_h = lead_hours[l_i]
                val = float(grid[t_i, l_i, lat_i, lon_i])
                if not math.isfinite(val):
                    raise ValueError(f"non-finite value sampled for station {st.id!r}.")
                try:
                    valid_at = init_at + timedelta(hours=lead_h)
                except OverflowError as exc:
                    raise ValueError("valid_at is out of datetime range.") from exc
                out.append(Sample(st.id, init_at, valid_at, lead_h, val))
    return tuple(out)


def _check_delay(delay_hours: object) -> timedelta:
    if isinstance(delay_hours, bool) or not isinstance(delay_hours, int) or delay_hours < 0:
        raise ValueError("delay_hours must be a non-negative int.")
    try:
        return timedelta(hours=delay_hours)
    except OverflowError as exc:
        raise ValueError("delay_hours is out of range.") from exc


def _issued_at(init_at: object, delay: timedelta) -> object:
    if not isinstance(init_at, datetime) or init_at.tzinfo is None or init_at.utcoffset() is None:
        return init_at
    try:
        return init_at.astimezone(UTC) + delay
    except OverflowError as exc:
        raise ValueError("issued_at is out of datetime range.") from exc


def to_predictions(
    samples: Sequence[Sample],
    *,
    arm: str,
    units: str,
    run_id: str,
    namespace: str,
    delay_hours: int,
    clusters: Mapping[str, str],
    synthetic: bool,
) -> PredictionSet:
    """Convert sampled station forecasts into a honua-fire PredictionSet."""
    if isinstance(samples, str | bytes) or not isinstance(samples, Sequence) or not samples:
        raise ValueError("samples must be a non-empty sequence of Sample.")
    if not isinstance(namespace, str) or _NAMESPACE_RE.fullmatch(namespace) is None:
        raise ValueError("namespace must match ^[a-z][a-z0-9_]*$.")
    delay = _check_delay(delay_hours)
    if not isinstance(clusters, Mapping):
        raise ValueError("clusters must be a mapping.")

    cols = ("unit_id", "cluster_id", "arm", "valid_at", "prediction", "issued_at")
    columns: dict[str, list[object]] = {name: [] for name in cols}
    for item in samples:
        if not isinstance(item, Sample):
            raise ValueError("every element of samples must be a Sample.")
        uid = unit_id(namespace, item.station, item.valid_at, item.lead_hours)
        valid_utc = item.valid_at.astimezone(UTC)
        day_key = f"{valid_utc.year:04d}-{valid_utc.month:02d}-{valid_utc.day:02d}"
        if day_key not in clusters:
            raise ValueError(f"clusters does not hold valid date {day_key!r}.")
        columns["unit_id"].append(uid)
        columns["cluster_id"].append(clusters[day_key])
        columns["arm"].append(arm)
        columns["valid_at"].append(item.valid_at)
        columns["prediction"].append(item.value)
        columns["issued_at"].append(_issued_at(item.init_at, delay))
    return make_predictions(columns, units=units, synthetic=synthetic, run_id=run_id)
