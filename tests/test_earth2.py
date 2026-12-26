"""Tests for Earth-2 nearest-grid-point station sampling in honua_nvidia.earth2."""

import inspect
import math
from dataclasses import FrozenInstanceError
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo
from typing import Any

import numpy as np
import pytest
import xarray as xr
from honua_fire.predictions import FormatError, PredictionSet

from honua_nvidia.earth2 import Sample, Station, sample, to_predictions, unit_id, wind_speed


class _NullOffsetTz(tzinfo):
    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return None

    def dst(self, dt: datetime | None) -> timedelta | None:
        return None

    def tzname(self, dt: datetime | None) -> str | None:
        return "NULL"


def _make_grid(
    *,
    times: Any = None,
    leads: Any = None,
    lats: Any = None,
    lons: Any = None,
    values: Any = None,
    dims: tuple[str, ...] = ("time", "lead_time", "lat", "lon"),
    var_name: str = "t2m",
) -> xr.Dataset:
    if times is None:
        times = np.array(["2024-08-01T00:00:00"], dtype="datetime64[s]")
    if leads is None:
        leads = np.array([0, 6], dtype="timedelta64[h]")
    if lats is None:
        lats = np.array([37.0, 38.0], dtype=np.float64)
    if lons is None:
        lons = np.array([237.0, 237.5, 238.0], dtype=np.float64)
    if values is None:
        shape = (len(times), len(leads), len(lats), len(lons))
        values = np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape)
    da = xr.DataArray(
        values,
        dims=("time", "lead_time", "lat", "lon"),
        coords={"time": times, "lead_time": leads, "lat": lats, "lon": lons},
    )
    if dims != ("time", "lead_time", "lat", "lon"):
        da = da.transpose(*dims)
    return xr.Dataset({var_name: da})


def test_station_accepts_boundaries_stores_floats_and_is_frozen() -> None:
    """E2: Station accepts boundary ids and coordinates, stores floats, and is frozen."""
    long_id = "a" + "0_z" * 21
    assert len(long_id) == 64
    st_min = Station("0", -90, -180)
    st_max = Station(long_id, 90, 360)
    assert type(st_min.lat) is float and st_min.lat == -90.0
    assert type(st_min.lon) is float and st_min.lon == -180.0
    assert type(st_max.lat) is float and st_max.lat == 90.0
    assert type(st_max.lon) is float and st_max.lon == 360.0
    with pytest.raises(FrozenInstanceError):
        st_min.lat = 0.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad_id",
    ["", "_lead", "Upper", "a-b", "a.b", "a b", "a\n", "a" * 65, "café", 123, None],
)
def test_station_refuses_invalid_id(bad_id: Any) -> None:
    """E2: Station refuses any id outside the lowercase alphanumeric-underscore pattern."""
    with pytest.raises(ValueError):
        Station(bad_id, 37.0, -122.0)


@pytest.mark.parametrize(
    "bad_lat",
    [True, False, float("nan"), float("inf"), float("-inf"), -90.0001, 90.0001, "37", None],
)
def test_station_refuses_invalid_lat(bad_lat: Any) -> None:
    """E2: Station refuses bool, non-finite, non-numeric, or out-of-range latitude values."""
    with pytest.raises(ValueError):
        Station("stn_1", bad_lat, -122.0)


@pytest.mark.parametrize(
    "bad_lon",
    [True, False, float("nan"), float("inf"), float("-inf"), -180.0001, 360.0001, "-122", None],
)
def test_station_refuses_invalid_lon(bad_lon: Any) -> None:
    """E2: Station refuses bool, non-finite, non-numeric, or out-of-range longitude values."""
    with pytest.raises(ValueError):
        Station("stn_1", 37.0, bad_lon)


def test_sample_dataclass_is_frozen() -> None:
    """E2: Sample stores its five fields with init_at and is immutable as a frozen dataclass."""
    t0 = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)
    t6 = t0 + timedelta(hours=6)
    item = Sample(station="stn_1", init_at=t0, valid_at=t6, lead_hours=6, value=12.5)
    assert item.station == "stn_1"
    assert item.init_at == t0
    assert item.valid_at == t6
    assert item.lead_hours == 6
    assert item.value == 12.5
    assert not hasattr(item, "issued_at")
    with pytest.raises(FrozenInstanceError):
        item.value = 0.0  # type: ignore[misc]


def test_unit_id_formats_utc_other_timezones_and_lead_hours() -> None:
    """E2: unit_id converts non-UTC valid_at to UTC and formats three-digit lead hours."""
    hst = timezone(timedelta(hours=-10))
    ist = timezone(timedelta(hours=5, minutes=30))
    dt_hst = datetime(2024, 8, 1, 22, 15, tzinfo=hst)
    dt_ist = datetime(2024, 1, 1, 2, 10, tzinfo=ist)
    assert unit_id("e2", "stn_1", dt_hst, 0) == "e2:stn_1@20240802T0815Z/f000"
    assert unit_id("e2_fcst", "stn_1", dt_hst, 6) == "e2_fcst:stn_1@20240802T0815Z/f006"
    assert unit_id("e2", "stn_1", dt_ist, 24) == "e2:stn_1@20231231T2040Z/f024"
    assert unit_id("e2", "stn_1", dt_ist, 120) == "e2:stn_1@20231231T2040Z/f120"
    assert unit_id("e2", "stn_1", dt_ist, 1000) == "e2:stn_1@20231231T2040Z/f1000"
    assert unit_id("e2", "stn_1", dt_hst, 6) != unit_id("e2", "stn_1", dt_hst, 12)


@pytest.mark.parametrize(
    ("ns", "stn", "dt", "lead"),
    [
        ("", "stn_1", datetime(2024, 8, 1, tzinfo=UTC), 6),
        ("1e2", "stn_1", datetime(2024, 8, 1, tzinfo=UTC), 6),
        ("E2", "stn_1", datetime(2024, 8, 1, tzinfo=UTC), 6),
        ("e-2", "stn_1", datetime(2024, 8, 1, tzinfo=UTC), 6),
        ("e2", "", datetime(2024, 8, 1, tzinfo=UTC), 6),
        ("e2", "BAD", datetime(2024, 8, 1, tzinfo=UTC), 6),
        ("e2", "stn_1", datetime(2024, 8, 1), 6),
        ("e2", "stn_1", datetime(2024, 8, 1, tzinfo=_NullOffsetTz()), 6),
        ("e2", "stn_1", date(2024, 8, 1), 6),
        ("e2", "stn_1", "2024-08-01T00:00Z", 6),
        ("e2", "stn_1", datetime(2024, 8, 1, 0, 0, 1, tzinfo=UTC), 6),
        ("e2", "stn_1", datetime(2024, 8, 1, 0, 0, 30, tzinfo=timezone(timedelta(hours=-10))), 6),
        ("e2", "stn_1", datetime(2024, 8, 1, 0, 0, 0, 1, tzinfo=UTC), 6),
        ("e2", "stn_1", datetime(2024, 8, 1, tzinfo=UTC), -1),
        ("e2", "stn_1", datetime(2024, 8, 1, tzinfo=UTC), True),
        ("e2", "stn_1", datetime(2024, 8, 1, tzinfo=UTC), 6.0),
    ],
)
def test_unit_id_refuses_invalid_arguments(ns: Any, stn: Any, dt: Any, lead: Any) -> None:
    """E2: unit_id refuses invalid namespace, station, non-minute datetime, or bad lead_hours."""
    with pytest.raises(ValueError):
        unit_id(ns, stn, dt, lead)


def test_sample_hand_worked_nearest_negative_lon_ties_dims_and_lat_directions() -> None:
    """E2: sample matches hand values for nearest point, negative lon, ties, dims, and lat order."""
    # Grid: 1 time, 1 lead_time, 3 lats [37.0, 38.0, 39.0], 3 lons [237.0, 237.5, 238.0]
    # Value at (lat_i, lon_j) = 100 * (lat_i + 1) + 10 * (lon_j + 1)
    plane = np.array(
        [
            [110.0, 120.0, 130.0],  # lat 37.0
            [210.0, 220.0, 230.0],  # lat 38.0
            [310.0, 320.0, 330.0],  # lat 39.0
        ],
        dtype=np.float32,
    )
    times = np.array(["2024-08-01T12:00:00"], dtype="datetime64[s]")
    leads = np.array([6], dtype="timedelta64[h]")
    lats = np.array([37.0, 38.0, 39.0], dtype=np.float64)
    lons = np.array([237.0, 237.5, 238.0], dtype=np.float64)
    ds = _make_grid(times=times, leads=leads, lats=lats, lons=lons, values=plane[None, None, :, :])

    st_neg_lon = Station("s_neg", 37.9, -122.38)  # nearest lat 38.0 (i=1), lon 237.5 (j=1, d=0.12)
    st_tie_lat = Station("s_tlat", 37.5, 238.0)  # tie 37.0/38.0 -> lower index 0 (lat 37.0), j=2
    st_tie_lon = Station("s_tlon", 39.0, -122.75)  # 237.25 ties 237.0/237.5 -> lower index 0
    stations = [st_tie_lon, st_neg_lon, st_tie_lat]

    t_iss = datetime(2024, 8, 1, 12, 0, tzinfo=UTC)
    t_val = datetime(2024, 8, 1, 18, 0, tzinfo=UTC)
    expected = (
        Sample("s_neg", t_iss, t_val, 6, 220.0),
        Sample("s_tlat", t_iss, t_val, 6, 130.0),
        Sample("s_tlon", t_iss, t_val, 6, 310.0),
    )

    got = sample(ds, stations, "t2m")
    assert isinstance(got, tuple)
    assert got == expected
    assert all(type(item.value) is float for item in got)

    # Dimensions in another order produce the exact same samples.
    ds_reordered = _make_grid(
        times=times,
        leads=leads,
        lats=lats,
        lons=lons,
        values=plane[None, None, :, :],
        dims=("lon", "lat", "lead_time", "time"),
    )
    assert sample(ds_reordered, stations, "t2m") == expected

    # Falling latitude axis [39.0, 38.0, 37.0] with flipped rows: tie at 37.5 picks lower index 1
    # (38.0) instead of index 2 (37.0).
    ds_falling_lat = _make_grid(
        times=times,
        leads=leads,
        lats=lats[::-1],
        lons=lons,
        values=plane[::-1, :][None, None, :, :],
    )
    got_falling = sample(ds_falling_lat, [st_neg_lon, st_tie_lat], "t2m")
    assert got_falling == (
        Sample("s_neg", t_iss, t_val, 6, 220.0),
        Sample("s_tlat", t_iss, t_val, 6, 230.0),
    )


def test_sample_longitude_wrap_falling_lon_and_edge_step_acceptance() -> None:
    """E2: sample handles circular wrap, falling lon ties, and half-step edge acceptance."""
    times = np.array(["2024-08-01T00:00:00"], dtype="datetime64[s]")
    leads = np.array([0], dtype="timedelta64[h]")
    # Uniform lat [30.0, 31.0, 32.0] -> step 1.0; falling lon [359.5, 358.5] -> step 1.0
    lats = np.array([30.0, 31.0, 32.0], dtype=np.float64)
    lons = np.array([359.5, 358.5], dtype=np.float64)
    plane = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
    ds = _make_grid(times=times, leads=leads, lats=lats, lons=lons, values=plane[None, None, :, :])

    t0 = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)
    # Station at lat=29.5 is 0.5 (half step) from 30.0; lon=0.0 is 0.5 from 359.5 across 0/360.
    st_edge = Station("edge", 29.5, 0.0)
    # Station at lon=-1.0 (=359.0) ties 359.5 (idx 0) and 358.5 (idx 1) -> lower index 0.
    st_tie = Station("tie", 32.0, -1.0)
    assert sample(ds, [st_tie, st_edge], "t2m") == (
        Sample("edge", t0, t0, 0, 1.0),
        Sample("tie", t0, t0, 0, 5.0),
    )

    # Station at +180 on [-180, -179] grid has circular distance 0 to -180.
    ds_180 = _make_grid(
        times=times,
        leads=leads,
        lats=np.array([10.0, 11.0]),
        lons=np.array([-180.0, -179.0]),
        values=np.array([[[[7.0, 8.0], [9.0, 10.0]]]]),
    )
    assert sample(ds_180, [Station("dateline", 10.0, 180.0)], "t2m") == (
        Sample("dateline", t0, t0, 0, 7.0),
    )


def test_sample_two_start_times_two_lead_times_and_output_order() -> None:
    """E2: sample computes init_at, valid_at, lead_hours and orders by station, time, lead."""
    # Give times and lead_times unsorted and stations unsorted to verify sorting.
    times = np.array(["2024-08-02T00:00:00", "2024-08-01T12:00:00"], dtype="datetime64[ns]")
    leads = np.array([12 * 3600, 0], dtype="timedelta64[s]")
    lats = np.array([37.0, 38.0], dtype=np.float64)
    lons = np.array([-123.0, -122.0], dtype=np.float64)
    # Shape: (2 times, 2 leads, 2 lats, 2 lons)
    vals = np.zeros((2, 2, 2, 2), dtype=np.float64)
    for ti in range(2):
        for li in range(2):
            for yi in range(2):
                for xi in range(2):
                    vals[ti, li, yi, xi] = float(ti * 1000 + li * 100 + yi * 10 + xi)
    ds = _make_grid(times=times, leads=leads, lats=lats, lons=lons, values=vals)

    st_a = Station("alpha", 37.1, -122.9)  # (yi=0, xi=0)
    st_b = Station("beta", 37.9, -122.1)  # (yi=1, xi=1)
    got = sample(ds, [st_b, st_a], "t2m")

    t1 = datetime(2024, 8, 1, 12, 0, tzinfo=UTC)  # index ti=1
    t2 = datetime(2024, 8, 2, 0, 0, tzinfo=UTC)  # index ti=0
    expected = (
        Sample("alpha", t1, t1, 0, 1100.0),
        Sample("alpha", t1, t1 + timedelta(hours=12), 12, 1000.0),
        Sample("alpha", t2, t2, 0, 100.0),
        Sample("alpha", t2, t2 + timedelta(hours=12), 12, 0.0),
        Sample("beta", t1, t1, 0, 1111.0),
        Sample("beta", t1, t1 + timedelta(hours=12), 12, 1011.0),
        Sample("beta", t2, t2, 0, 111.0),
        Sample("beta", t2, t2 + timedelta(hours=12), 12, 11.0),
    )
    assert got == expected


def test_sample_accepts_coarse_time_units_integer_axes_and_global_lon_span() -> None:
    """E2: sample accepts coarse time/lead units, integer lat/lon, and global 0..359.75 grid."""
    times = np.array(["2024-08-01"], dtype="datetime64[D]")
    leads = np.array([1], dtype="timedelta64[D]")
    lats = np.array([37, 38], dtype=np.int64)
    lons = np.arange(0.0, 360.0, 0.25, dtype=np.float64)
    vals = np.zeros((1, 1, 2, lons.size), dtype=np.int32)
    vals[0, 0, 1, 0] = 42
    vals[0, 0, 0, -1] = 99
    ds = _make_grid(times=times, leads=leads, lats=lats, lons=lons, values=vals)

    t_iss = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)
    t_val = datetime(2024, 8, 2, 0, 0, tzinfo=UTC)
    got = sample(
        ds,
        [Station("prime", 38.0, -0.05), Station("wrap", 37.0, -0.2)],
        "t2m",
    )
    assert got == (
        Sample("prime", t_iss, t_val, 24, 42.0),
        Sample("wrap", t_iss, t_val, 24, 99.0),
    )
    assert all(type(item.value) is float for item in got)


def test_sample_allows_unsampled_nan_and_refuses_sampled_non_finite() -> None:
    """E2: sample refuses non-finite values at sampled points while allowing unsampled NaNs."""
    vals = np.array([[[[10.0, np.nan], [20.0, np.inf]]]], dtype=np.float64)
    ds = _make_grid(
        leads=np.array([0], dtype="timedelta64[h]"),
        lats=np.array([37.0, 38.0]),
        lons=np.array([237.0, 238.0]),
        values=vals,
    )
    t0 = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)
    assert sample(ds, [Station("ok", 37.0, 237.0)], "t2m") == (Sample("ok", t0, t0, 0, 10.0),)

    for bad_station in (Station("hit_nan", 37.0, 238.0), Station("hit_inf", 38.0, 238.0)):
        with pytest.raises(ValueError):
            sample(ds, [Station("ok", 37.0, 237.0), bad_station], "t2m")

    vals_neginf = np.array([[[[-np.inf, 1.0], [2.0, 3.0]]]], dtype=np.float64)
    ds_neginf = _make_grid(
        leads=np.array([0], dtype="timedelta64[h]"),
        lats=np.array([37.0, 38.0]),
        lons=np.array([237.0, 238.0]),
        values=vals_neginf,
    )
    with pytest.raises(ValueError):
        sample(ds_neginf, [Station("hit_ninf", 37.0, 237.0)], "t2m")


def test_sample_refuses_bad_dataset_variable_dims_and_stations() -> None:
    """E2: sample refuses non-Dataset, missing variable, wrong dims, or invalid station lists."""
    ds = _make_grid()
    st = Station("s1", 37.2, 237.4)

    with pytest.raises(ValueError):
        sample("not-a-dataset", [st], "t2m")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sample(ds["t2m"], [st], "t2m")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sample(ds, [st], "missing")
    with pytest.raises(ValueError):
        sample(ds, [st], "lat")
    with pytest.raises(ValueError):
        sample(ds, [], "t2m")
    with pytest.raises(ValueError):
        sample(ds, "s1", "t2m")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sample(ds, ["not-a-station"], "t2m")  # type: ignore[list-item]
    with pytest.raises(ValueError):
        sample(ds, [st, Station("s1", 37.8, 237.6)], "t2m")

    # Extra ensemble dimension and missing lead_time dimension.
    ds_extra = xr.Dataset(
        {
            "t2m": xr.DataArray(
                np.zeros((2, 1, 2, 2, 3)),
                dims=("member", "time", "lead_time", "lat", "lon"),
                coords={
                    "member": [0, 1],
                    "time": ds.coords["time"],
                    "lead_time": ds.coords["lead_time"],
                    "lat": ds.coords["lat"],
                    "lon": ds.coords["lon"],
                },
            )
        }
    )
    with pytest.raises(ValueError):
        sample(ds_extra, [st], "t2m")

    ds_missing_dim = ds.isel(lead_time=0)
    with pytest.raises(ValueError):
        sample(ds_missing_dim, [st], "t2m")

    # Non-numeric variable dtype.
    ds_bool = _make_grid(values=np.ones((1, 2, 2, 3), dtype=bool))
    with pytest.raises(ValueError):
        sample(ds_bool, [st], "t2m")

    # Missing explicit coordinate.
    ds_no_coord = xr.Dataset(
        {"t2m": (("time", "lead_time", "lat", "lon"), np.zeros((1, 2, 2, 3)))},
        coords={
            "time": ds.coords["time"],
            "lead_time": ds.coords["lead_time"],
            "lon": ds.coords["lon"],
        },
    )
    with pytest.raises(ValueError):
        sample(ds_no_coord, [st], "t2m")


@pytest.mark.parametrize(
    "bad_times",
    [
        np.array([], dtype="datetime64[s]"),
        np.array([0, 1], dtype=np.int64),
        np.array(["2024-08-01T00:00:00", "NaT"], dtype="datetime64[s]"),
        np.array(["2024-08-01T00:00:00.500"], dtype="datetime64[ms]"),
        np.array(["2024-08-01T00:00:00.000000001"], dtype="datetime64[ns]"),
        np.array(["1969-12-31T23:59:59.500"], dtype="datetime64[ms]"),
        np.array(["10000-01-01T00:00:00"], dtype="datetime64[s]"),
        np.array(["2024-08-01T00:00:00", "2024-08-01T00:00:00"], dtype="datetime64[s]"),
    ],
)
def test_sample_refuses_invalid_time_axis(bad_times: Any) -> None:
    """E2: sample refuses empty, non-datetime64, NaT, sub-second, or repeated time axes."""
    ds = _make_grid(times=bad_times)
    with pytest.raises(ValueError):
        sample(ds, [Station("s1", 37.0, 237.0)], "t2m")


@pytest.mark.parametrize(
    "bad_leads",
    [
        np.array([], dtype="timedelta64[h]"),
        np.array([0, 6], dtype=np.int64),
        np.array([np.timedelta64(0, "h"), np.timedelta64("NaT", "h")]),
        np.array([np.timedelta64(30, "m")]),
        np.array([np.timedelta64(3601, "s")]),
        np.array([np.timedelta64(-1, "h")]),
        np.array([np.timedelta64(6, "h"), np.timedelta64(6, "h")]),
        np.array([np.timedelta64(-1, "ns")]),
        np.array([np.timedelta64(1, "ms")]),
    ],
)
def test_sample_refuses_invalid_lead_time_axis(bad_leads: Any) -> None:
    """E2: sample refuses empty, non-timedelta64, NaT, sub-hour, negative, or repeated leads."""
    ds = _make_grid(leads=bad_leads)
    with pytest.raises(ValueError):
        sample(ds, [Station("s1", 37.0, 237.0)], "t2m")


@pytest.mark.parametrize(
    "bad_lats",
    [
        np.array([37.0]),
        np.array([False, True]),
        np.array(["37", "38"]),
        np.array([37.0, np.nan]),
        np.array([37.0, np.inf]),
        np.array([37.0, 37.0]),
        np.array([37.0, 39.0, 38.0]),
        np.array([-90.1, 0.0]),
        np.array([0.0, 90.1]),
    ],
)
def test_sample_refuses_invalid_lat_axis(bad_lats: Any) -> None:
    """E2: sample refuses lat axes that are short, non-numeric, non-finite, non-monotonic, OOB."""
    ds = _make_grid(lats=bad_lats)
    with pytest.raises(ValueError):
        sample(ds, [Station("s1", 37.0, 237.0)], "t2m")


@pytest.mark.parametrize(
    "bad_lons",
    [
        np.array([237.0]),
        np.array([False, True]),
        np.array(["237", "238"]),
        np.array([237.0, np.nan]),
        np.array([237.0, np.inf]),
        np.array([237.0, 237.0]),
        np.array([237.0, 239.0, 238.0]),
        np.array([-180.1, 0.0]),
        np.array([0.0, 360.1]),
        np.array([-180.0, 0.0, 180.0]),
        np.array([0.0, 180.0, 360.0]),
        np.array([359.0, 180.0, -1.0]),
    ],
)
def test_sample_refuses_invalid_lon_axis(bad_lons: Any) -> None:
    """E2: sample refuses invalid lon axes including spans of 360 degrees or more."""
    ds = _make_grid(lons=bad_lons)
    with pytest.raises(ValueError):
        sample(ds, [Station("s1", 37.0, 237.0)], "t2m")


def test_sample_refuses_stations_outside_grid_lat_or_lon() -> None:
    """E2: sample refuses a station farther than half a step beyond outermost lat or lon."""
    ds = _make_grid(lats=np.array([37.0, 38.0]), lons=np.array([237.0, 237.5, 238.0]))
    assert len(sample(ds, [Station("north_ok", 38.5, 237.5)], "t2m")) == 2
    assert len(sample(ds, [Station("south_ok", 36.5, 237.5)], "t2m")) == 2
    assert len(sample(ds, [Station("east_ok", 37.5, 238.25)], "t2m")) == 2
    assert len(sample(ds, [Station("west_ok", 37.5, 236.75)], "t2m")) == 2

    with pytest.raises(ValueError):
        sample(ds, [Station("north", 38.5001, 237.5)], "t2m")
    with pytest.raises(ValueError):
        sample(ds, [Station("south", 36.4999, 237.5)], "t2m")
    with pytest.raises(ValueError):
        sample(ds, [Station("east", 37.5, 238.2501)], "t2m")
    with pytest.raises(ValueError):
        sample(ds, [Station("west", 37.5, 236.7499)], "t2m")


def test_wind_speed_matches_hand_values_preserves_input_and_aligns_dims() -> None:
    """E2: wind_speed computes exact hypot values without mutating the input Dataset."""
    times = np.array(["2024-08-01T00:00:00"], dtype="datetime64[s]")
    leads = np.array([0], dtype="timedelta64[h]")
    lats = np.array([37.0, 38.0])
    lons = np.array([237.0, 238.0])
    u_vals = np.array([[[[3.0, -5.0], [0.0, 8.0]]]], dtype=np.float64)
    v_vals = np.array([[[[4.0, -12.0], [0.0, -15.0]]]], dtype=np.float64)
    expected = np.array([[[[5.0, 13.0], [0.0, 17.0]]]], dtype=np.float64)
    coords = {"time": times, "lead_time": leads, "lat": lats, "lon": lons}
    ds = xr.Dataset(
        {
            "u10m": xr.DataArray(u_vals, dims=("time", "lead_time", "lat", "lon"), coords=coords),
            "v10m": xr.DataArray(v_vals, dims=("time", "lead_time", "lat", "lon"), coords=coords),
        }
    )

    out = wind_speed(ds)
    assert "ws10m" not in ds.data_vars
    assert list(ds.data_vars) == ["u10m", "v10m"]
    assert "ws10m" in out.data_vars
    np.testing.assert_allclose(out["ws10m"].to_numpy(), expected, rtol=0.0, atol=0.0)

    # Custom names and transposed v component.
    ds_t = xr.Dataset(
        {
            "u_c": xr.DataArray(u_vals, dims=("time", "lead_time", "lat", "lon"), coords=coords),
            "v_c": xr.DataArray(
                np.transpose(v_vals, (3, 2, 1, 0)),
                dims=("lon", "lat", "lead_time", "time"),
                coords=coords,
            ),
        }
    )
    out_t = wind_speed(ds_t, u="u_c", v="v_c", name="spd")
    assert "spd" not in ds_t.data_vars
    np.testing.assert_allclose(
        out_t["spd"].transpose("time", "lead_time", "lat", "lon").to_numpy(),
        expected,
        rtol=0.0,
        atol=0.0,
    )


def test_wind_speed_refuses_absent_mismatched_existing_and_non_numeric() -> None:
    """E2: wind_speed refuses absent components, mismatched dims, existing name, or bad inputs."""
    ds = _make_grid(var_name="u10m")
    ds = ds.assign({"v10m": ds["u10m"] * 2.0})

    with pytest.raises(ValueError):
        wind_speed("not-a-dataset")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        wind_speed(ds, u="missing")
    with pytest.raises(ValueError):
        wind_speed(ds, v="missing")
    with pytest.raises(ValueError):
        wind_speed(ds, u="lat")
    with pytest.raises(ValueError):
        wind_speed(ds, name="u10m")
    with pytest.raises(ValueError):
        wind_speed(ds, name="lat")
    with pytest.raises(ValueError):
        wind_speed(ds, name="")

    ds_with_ws = wind_speed(ds)
    with pytest.raises(ValueError):
        wind_speed(ds_with_ws)

    ds_mismatch = ds.assign({"v_short": ds["v10m"].isel(lead_time=0)})
    with pytest.raises(ValueError):
        wind_speed(ds_mismatch, v="v_short")

    ds_bool = ds.assign({"u_b": ds["u10m"].astype(bool), "v_b": ds["v10m"].astype(bool)})
    with pytest.raises(ValueError):
        wind_speed(ds_bool, u="u_b")
    with pytest.raises(ValueError):
        wind_speed(ds_bool, v="v_b")

    ds_bare_dim = xr.Dataset({"u10m": (("x",), np.array([3.0])), "v10m": (("x",), np.array([4.0]))})
    with pytest.raises(ValueError):
        wind_speed(ds_bare_dim, name="x")


def test_to_predictions_builds_exact_columns_rows_and_metadata() -> None:
    """E2: to_predictions matches expected PredictionSet columns, rows, UTC cluster lookup, meta."""
    hst = timezone(timedelta(hours=-10))
    iss_1 = datetime(2024, 8, 1, 12, 0, tzinfo=UTC)
    val_1 = datetime(2024, 8, 1, 18, 0, tzinfo=UTC)
    # 2024-08-01 20:00 HST == 2024-08-02 06:00 UTC -> cluster key "2024-08-02"
    iss_2 = datetime(2024, 8, 1, 14, 0, tzinfo=hst)
    val_2 = datetime(2024, 8, 1, 20, 0, tzinfo=hst)
    samples = [
        Sample("stn_b", iss_2, val_2, 6, 9.5),
        Sample("stn_a", iss_1, val_1, 6, 4.25),
    ]
    clusters = {"2024-08-01": "day:2024-08-01", "2024-08-02": "day:2024-08-02"}

    pset = to_predictions(
        samples,
        arm="earth2_fcn",
        units="m/s",
        run_id="run-001",
        namespace="e2",
        delay_hours=2,
        clusters=clusters,
        synthetic=True,
    )
    assert isinstance(pset, PredictionSet)
    assert pset.units == "m/s"
    assert pset.synthetic is True
    assert pset.run_id == "run-001"
    assert pset.arms == ("earth2_fcn",)
    assert pset.table.column_names == [
        "unit_id",
        "cluster_id",
        "arm",
        "valid_at",
        "prediction",
        "issued_at",
    ]
    rows = pset.table.to_pydict()
    assert rows["unit_id"] == [
        "e2:stn_a@20240801T1800Z/f006",
        "e2:stn_b@20240802T0600Z/f006",
    ]
    assert rows["cluster_id"] == ["day:2024-08-01", "day:2024-08-02"]
    assert rows["arm"] == ["earth2_fcn", "earth2_fcn"]
    assert rows["valid_at"] == [
        datetime(2024, 8, 1, 18, 0, tzinfo=UTC),
        datetime(2024, 8, 2, 6, 0, tzinfo=UTC),
    ]
    assert rows["prediction"] == [4.25, 9.5]
    assert rows["issued_at"] == [
        datetime(2024, 8, 1, 14, 0, tzinfo=UTC),
        datetime(2024, 8, 2, 2, 0, tzinfo=UTC),
    ]


def test_to_predictions_has_no_argument_defaults() -> None:
    """E2: to_predictions defines no default value for any parameter including delay_hours."""
    sig = inspect.signature(to_predictions)
    assert all(param.default is inspect.Parameter.empty for param in sig.parameters.values())
    t0 = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)
    with pytest.raises(TypeError):
        to_predictions(  # type: ignore[call-arg]
            [Sample("s1", t0, t0, 0, 1.0)],
            arm="a",
            units="m/s",
            run_id="r1",
            namespace="e2",
            delay_hours=0,
            clusters={"2024-08-01": "day:2024-08-01"},
        )
    with pytest.raises(TypeError):
        to_predictions(  # type: ignore[call-arg]
            [Sample("s1", t0, t0, 0, 1.0)],
            arm="a",
            units="m/s",
            run_id="r1",
            namespace="e2",
            clusters={"2024-08-01": "day:2024-08-01"},
            synthetic=False,
        )


def test_to_predictions_refuses_direct_and_honua_fire_errors() -> None:
    """E2: to_predictions refuses empty samples, missing dates, bad namespace, and FormatErrors."""
    t0 = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)
    t6 = datetime(2024, 8, 1, 6, 0, tzinfo=UTC)
    good = [Sample("s1", t0, t6, 6, 3.0)]
    base: dict[str, Any] = {
        "arm": "earth2",
        "units": "m/s",
        "run_id": "run-1",
        "namespace": "e2",
        "delay_hours": 0,
        "clusters": {"2024-08-01": "day:2024-08-01"},
        "synthetic": False,
    }

    with pytest.raises(ValueError):
        to_predictions([], **base)
    with pytest.raises(ValueError):
        to_predictions("not-seq", **base)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        to_predictions(["not-sample"], **base)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        to_predictions(good, **{**base, "clusters": {}})
    with pytest.raises(ValueError):
        to_predictions(good, **{**base, "clusters": "not-a-map"})
    for bad_ns in ("", "1e2", "E2", "e-2", "e2 ", None):
        with pytest.raises(ValueError):
            to_predictions(good, **{**base, "namespace": bad_ns})

    # Refusals passed through from make_predictions (FormatError is a ValueError).
    for bad_override in (
        {"arm": ""},
        {"units": "  "},
        {"run_id": ""},
        {"synthetic": 1},
        {"clusters": {"2024-08-01": "missing_colon"}},
    ):
        with pytest.raises(FormatError):
            to_predictions(good, **{**base, **bad_override})

    with pytest.raises(FormatError):
        to_predictions([good[0], good[0]], **base)
    with pytest.raises(FormatError):
        to_predictions([Sample("s1", t6, t0, 0, 3.0)], **base)
    with pytest.raises(FormatError):
        to_predictions([Sample("s1", datetime(2024, 8, 1, 0, 0), t6, 6, 3.0)], **base)
    with pytest.raises(FormatError):
        to_predictions([Sample("s1", None, t6, 6, 3.0)], **base)  # type: ignore[arg-type]
    with pytest.raises(FormatError):
        to_predictions([Sample("s1", t0, t6, 6, float("nan"))], **base)


def test_sample_refuses_nat_time_axis_as_missing() -> None:
    """E2: sample refuses a time axis holding NaT specifically as missing values."""
    st = Station("s1", 37.0, 237.0)
    for bad_times in (
        np.array(["2024-08-01T00:00:00", "NaT"], dtype="datetime64[s]"),
        np.array(["NaT"], dtype="datetime64[s]"),
    ):
        ds = _make_grid(times=bad_times)
        with pytest.raises(ValueError, match="missing"):
            sample(ds, [st], "t2m")


def test_sample_refuses_infinite_lat_and_lon_axes_as_non_finite() -> None:
    """E2: sample refuses lat or lon axes holding infinite values specifically as non-finite."""
    st = Station("s1", 37.0, 237.0)
    for bad_lats in (np.array([37.0, np.inf]), np.array([-np.inf, 37.0])):
        with pytest.raises(ValueError, match="finite"):
            sample(_make_grid(lats=bad_lats), [st], "t2m")
    for bad_lons in (np.array([237.0, np.inf]), np.array([-np.inf, 237.0])):
        with pytest.raises(ValueError, match="finite"):
            sample(_make_grid(lons=bad_lons), [st], "t2m")


def test_sample_accepts_exact_lat_90_and_lon_360_axis_bounds() -> None:
    """E2: sample accepts a lat axis reaching 90 and -90 and a lon axis reaching 360."""
    times = np.array(["2024-08-01T00:00:00"], dtype="datetime64[s]")
    leads = np.array([0], dtype="timedelta64[h]")
    lats = np.array([-90.0, 90.0], dtype=np.float64)
    lons = np.array([359.0, 360.0], dtype=np.float64)
    vals = np.array([[[[11.0, 22.0], [33.0, 44.0]]]], dtype=np.float64)
    ds = _make_grid(times=times, leads=leads, lats=lats, lons=lons, values=vals)
    t0 = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)
    got = sample(ds, [Station("north_360", 90.0, 360.0), Station("south_359", -90.0, 359.0)], "t2m")
    assert got == (
        Sample("north_360", t0, t0, 0, 44.0),
        Sample("south_359", t0, t0, 0, 11.0),
    )


def test_to_predictions_refuses_non_mapping_clusters_containing_date_key() -> None:
    """E2: to_predictions refuses non-mapping clusters even when it holds the valid date key."""
    t0 = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)
    good = [Sample("s1", t0, t0, 0, 3.0)]
    for bad_clusters in (
        ["2024-08-01"],
        ("2024-08-01",),
        {"2024-08-01"},
        "2024-08-01",
        123,
    ):
        with pytest.raises(ValueError, match="mapping"):
            to_predictions(
                good,
                arm="earth2",
                units="m/s",
                run_id="run-1",
                namespace="e2",
                delay_hours=0,
                clusters=bad_clusters,  # type: ignore[arg-type]
                synthetic=False,
            )


def test_sample_refuses_unequal_steps_including_far_side_longitude() -> None:
    """E2: sample refuses longitudes 0, 1, 359 with station at 180 and any unequal-step axis."""
    ds_far = _make_grid(lats=np.array([37.0, 38.0]), lons=np.array([0.0, 1.0, 359.0]))
    with pytest.raises(ValueError, match="equal steps"):
        sample(ds_far, [Station("far_side", 37.0, 180.0)], "t2m")
    with pytest.raises(ValueError, match="equal steps"):
        sample(ds_far, [Station("near_zero", 37.0, 0.0)], "t2m")

    for bad_lons in (
        np.array([359.0, 1.0, 0.0]),
        np.array([0.0, 1.0, 3.0]),
        np.array([10.0, 11.0, 12.0 + 2e-6]),
        np.array([10.0, 11.0, 12.0 - 2e-6]),
        np.array([0.0, 0.25, 0.5 + 5e-7]),
        np.array([12.0 + 2e-6, 11.0, 10.0]),
    ):
        with pytest.raises(ValueError, match="equal steps"):
            sample(_make_grid(lons=bad_lons), [Station("s1", 37.0, float(bad_lons[0]))], "t2m")

    for bad_lats in (
        np.array([30.0, 30.5, 32.0]),
        np.array([32.0, 30.5, 30.0]),
        np.array([37.0, 38.0, 39.0 + 2e-6]),
        np.array([37.0, 38.0, 39.0 - 2e-6]),
        np.array([39.0, 38.0, 37.0 - 2e-6]),
    ):
        with pytest.raises(ValueError, match="equal steps"):
            sample(_make_grid(lats=bad_lats), [Station("s1", float(bad_lats[0]), 237.0)], "t2m")

    # Step variation within 1e-6 times the first step is accepted (scaled to step size).
    ds_drift_ok = _make_grid(
        lats=np.array([37.0, 38.0, 39.0 + 5e-7]),
        lons=np.array([0.0, 10.0, 20.0 + 5e-6]),
    )
    assert len(sample(ds_drift_ok, [Station("s1", 38.0, 10.0)], "t2m")) == 2
    ds_tenth = _make_grid(lons=np.arange(0.0, 1.0, 0.1, dtype=np.float64))
    assert len(sample(ds_tenth, [Station("s1", 37.0, 0.5)], "t2m")) == 2


def test_sample_half_step_edges_on_both_axes_and_world_grid_seam() -> None:
    """E2: sample accepts exact half-step edges and refuses farther on both axes and 0/360 seam."""
    # Rising and falling lat/lon grids: exact half-step accepted, slightly farther refused.
    for lats in (np.array([37.0, 38.0, 39.0]), np.array([39.0, 38.0, 37.0])):
        for lons in (np.array([237.0, 237.5, 238.0]), np.array([238.0, 237.5, 237.0])):
            ds = _make_grid(
                leads=np.array([0], dtype="timedelta64[h]"),
                lats=lats,
                lons=lons,
            )
            # Exact half-step on lat (step 1.0 -> 0.5) and lon (step 0.5 -> 0.25)
            for lat_ok in (36.5, 39.5, 39.0 + 0.5 * (1 + 5e-6)):
                assert len(sample(ds, [Station("ok", lat_ok, 237.5)], "t2m")) == 1
            for lon_ok in (236.75, 238.25, 238.0 + 0.25 * (1 + 5e-6)):
                assert len(sample(ds, [Station("ok", 38.0, lon_ok)], "t2m")) == 1

            for lat_bad in (
                36.5 - 1e-4,
                39.5 + 1e-4,
                39.0 + 0.5 * (1 + 2e-5),
                37.0 - 0.5 * (1 + 2e-5),
            ):
                with pytest.raises(ValueError, match="outside the grid on lat"):
                    sample(ds, [Station("bad", lat_bad, 237.5)], "t2m")
            for lon_bad in (
                236.75 - 1e-4,
                238.25 + 1e-4,
                238.0 + 0.25 * (1 + 2e-5),
                237.0 - 0.25 * (1 + 2e-5),
            ):
                with pytest.raises(ValueError, match="outside the grid on lon"):
                    sample(ds, [Station("bad", 38.0, lon_bad)], "t2m")

    # Full world grid across the 0/360 seam (lons 0.0, 0.5, ..., 359.5; step 0.5, half-step 0.25).
    world_lons = np.arange(0.0, 360.0, 0.5, dtype=np.float64)
    world_vals = np.arange(world_lons.size, dtype=np.float64)[None, None, None, :].repeat(2, axis=2)
    ds_world = _make_grid(
        leads=np.array([0], dtype="timedelta64[h]"),
        lats=np.array([-89.0, 89.0], dtype=np.float64),
        lons=world_lons,
        values=world_vals,
    )
    # 359.75 (-0.25) is exactly half a step from 0.0 (idx 0) and 359.5 (idx 719) -> lower index 0.
    got_seam = sample(ds_world, [Station("seam_tie", 0.0, -0.25)], "t2m")
    assert got_seam[0].value == 0.0
    got_west = sample(ds_world, [Station("seam_w", 0.0, 359.74)], "t2m")
    assert got_west[0].value == float(world_lons.size - 1)
    got_east = sample(ds_world, [Station("seam_e", 0.0, 359.76)], "t2m")
    assert got_east[0].value == 0.0

    # World grid with a seam gap (lons 0.5, 1.5, ..., 358.5; step 1.0, half-step 0.5).
    gap_lons = np.arange(0.5, 359.0, 1.0, dtype=np.float64)
    gap_vals = np.arange(gap_lons.size, dtype=np.float64)[None, None, None, :].repeat(2, axis=2)
    ds_gap = _make_grid(
        leads=np.array([0], dtype="timedelta64[h]"),
        lats=np.array([37.0, 38.0], dtype=np.float64),
        lons=gap_lons,
        values=gap_vals,
    )
    # Exactly half a step beyond outermost points across 0/360 seam: 0.0 (and 360.0) -> 0.5;
    # 359.0 (and -1.0) -> 358.5.
    assert sample(ds_gap, [Station("zero", 37.0, 0.0)], "t2m")[0].value == 0.0
    assert sample(ds_gap, [Station("full", 37.0, 360.0)], "t2m")[0].value == 0.0
    assert sample(ds_gap, [Station("high", 37.0, 359.0)], "t2m")[0].value == float(
        gap_lons.size - 1
    )
    assert sample(ds_gap, [Station("neg", 37.0, -1.0)], "t2m")[0].value == float(gap_lons.size - 1)
    # Slightly farther across the 0/360 seam is refused.
    for bad_seam_lon in (359.9999, -0.0001, 359.0001, -0.9999, 359.5, -0.5):
        with pytest.raises(ValueError, match="outside the grid on lon"):
            sample(ds_gap, [Station("gap", 37.0, bad_seam_lon)], "t2m")


def test_to_predictions_issued_at_for_several_delays() -> None:
    """E2: to_predictions sets issued_at to init_at plus delay_hours across several delays."""
    t0 = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)
    ist = timezone(timedelta(hours=5, minutes=30))
    t0_ist = t0.astimezone(ist)
    samples = [
        Sample("s1", t0, t0 + timedelta(hours=12), 12, 5.0),
        Sample("s2", t0_ist, t0 + timedelta(hours=18), 18, 7.5),
    ]
    clusters = {"2024-08-01": "day:2024-08-01"}

    for delay in (0, 3, 6, 12):
        pset = to_predictions(
            samples,
            arm="earth2",
            units="m/s",
            run_id=f"run-d{delay}",
            namespace="e2",
            delay_hours=delay,
            clusters=clusters,
            synthetic=True,
        )
        expected_issued = t0 + timedelta(hours=delay)
        assert pset.table.to_pydict()["issued_at"] == [expected_issued, expected_issued]


def test_to_predictions_refuses_delay_longer_than_lead_whole() -> None:
    """E2: to_predictions refuses the whole call when any sample has lead shorter than delay."""
    t0 = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)
    clusters = {"2024-08-01": "day:2024-08-01"}
    mixed_samples = [
        Sample("s_ok", t0, t0 + timedelta(hours=12), 12, 4.0),
        Sample("s_short", t0, t0 + timedelta(hours=3), 3, 6.0),
    ]
    with pytest.raises(FormatError):
        to_predictions(
            mixed_samples,
            arm="earth2",
            units="m/s",
            run_id="run-1",
            namespace="e2",
            delay_hours=4,
            clusters=clusters,
            synthetic=False,
        )
    with pytest.raises(FormatError):
        to_predictions(
            [Sample("s0", t0, t0, 0, 1.0)],
            arm="earth2",
            units="m/s",
            run_id="run-1",
            namespace="e2",
            delay_hours=1,
            clusters=clusters,
            synthetic=False,
        )


@pytest.mark.parametrize(
    "bad_delay",
    [-1, -24, True, False, 0.0, 3.5, "3", None, 10**12],
)
def test_to_predictions_refuses_bad_delay_hours(bad_delay: Any) -> None:
    """E2: to_predictions refuses negative, bool, non-int, or out-of-range delay_hours values."""
    t0 = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)
    good = [Sample("s1", t0, t0 + timedelta(hours=6), 6, 3.0)]
    with pytest.raises(ValueError):
        to_predictions(
            good,
            arm="earth2",
            units="m/s",
            run_id="run-1",
            namespace="e2",
            delay_hours=bad_delay,
            clusters={"2024-08-01": "day:2024-08-01"},
            synthetic=False,
        )


def test_valid_at_with_seconds_refused_by_unit_id_and_to_predictions() -> None:
    """E2: unit_id and to_predictions refuse any valid_at timestamp not on a whole minute."""
    t_sec = datetime(2024, 8, 1, 6, 0, 30, tzinfo=UTC)
    t_us = datetime(2024, 8, 1, 6, 0, 0, 500, tzinfo=UTC)
    for bad_dt in (t_sec, t_us):
        with pytest.raises(ValueError, match="whole minute"):
            unit_id("e2", "s1", bad_dt, 6)

    # Even when produced by sample() from a whole-second time axis, to_predictions refuses it.
    ds = _make_grid(
        times=np.array(["2024-08-01T00:00:30"], dtype="datetime64[s]"),
        leads=np.array([6], dtype="timedelta64[h]"),
    )
    sampled = sample(ds, [Station("s1", 37.0, 237.0)], "t2m")
    assert sampled[0].valid_at == t_sec
    with pytest.raises(ValueError, match="whole minute"):
        to_predictions(
            sampled,
            arm="earth2",
            units="m/s",
            run_id="run-1",
            namespace="e2",
            delay_hours=0,
            clusters={"2024-08-01": "day:2024-08-01"},
            synthetic=False,
        )


def test_sample_takes_station_at_exact_half_step_tolerance_bound() -> None:
    """E2: sample accepts a station at exact 0.5 * step * (1 + 1e-5) and refuses 1 ULP farther."""
    step = 1.0
    bound = 0.5 * step * (1 + 1e-5)
    ds = _make_grid(
        leads=np.array([0], dtype="timedelta64[h]"),
        lats=np.array([0.0, 1.0], dtype=np.float64),
        lons=np.array([-1.0, 0.0], dtype=np.float64),
    )
    assert len(sample(ds, [Station("lat_exact", -bound, 0.0)], "t2m")) == 1
    assert len(sample(ds, [Station("lon_exact", 0.0, bound)], "t2m")) == 1

    over = math.nextafter(bound, math.inf)
    with pytest.raises(ValueError, match="outside the grid on lat"):
        sample(ds, [Station("lat_over", -over, 0.0)], "t2m")
    with pytest.raises(ValueError, match="outside the grid on lon"):
        sample(ds, [Station("lon_over", 0.0, over)], "t2m")


def test_to_predictions_refuses_bad_namespace_before_delay_and_sample_checks() -> None:
    """E2: to_predictions checks namespace up front before validating delay_hours or samples."""
    for bad_ns in ("BAD", "1e2", "", None, 123):
        with pytest.raises(ValueError, match="namespace"):
            to_predictions(
                ["not-a-sample"],  # type: ignore[list-item]
                arm="earth2",
                units="m/s",
                run_id="run-1",
                namespace=bad_ns,  # type: ignore[arg-type]
                delay_hours=-1,
                clusters="not-a-map",  # type: ignore[arg-type]
                synthetic=False,
            )


def test_sample_converts_valid_at_overflow_to_value_error() -> None:
    """E2: sample raises ValueError instead of OverflowError when valid_at exceeds datetime.max."""
    ds = _make_grid(
        times=np.array(["9999-12-31T00:00:00"], dtype="datetime64[s]"),
        leads=np.array([24], dtype="timedelta64[h]"),
    )
    with pytest.raises(ValueError, match="out of datetime range"):
        sample(ds, [Station("s1", 37.0, 237.0)], "t2m")
