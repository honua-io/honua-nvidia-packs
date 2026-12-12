"""NetCDF grid alignment and LCC wind-vector rotation helpers (RS-21).

Prevents two silent geospatial corruption modes discovered in multi-fire
Earth-2 / NOAA HRRR / SJSU WIRC verification runs:
1. GDAL NetCDF N-S mirroring when ``GDAL_NETCDF_BOTTOMUP`` is not pinned to
   ``"NO"`` or when latitude/longitude monotonicity is unverified.
2. Unrotated Lambert Conformal Conic (LCC) grid-relative ``(u10m, v10m)``
   winds from HRRR/CorrDiff compared against earth-relative North/East RAWS
   observations.

Apache-2.0. Pure NumPy + rasterio.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from numpy.typing import ArrayLike, NDArray

from .cog_cache import HARDENED_GDAL_ENV_DEFAULTS

HRRR_LCC_PROJ4 = (
    "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 +R=6371229 +units=m +no_defs"
)
DEFAULT_HRRR_LON_0 = -97.5
DEFAULT_HRRR_LAT_1 = 38.5
DEFAULT_HRRR_LAT_2 = 38.5


class NetCDFGridAlignmentError(ValueError):
    """Raised when a NetCDF coordinate grid is non-monotonic or N-S/E-W mirrored."""


def _check_axis_monotonicity(
    arr: NDArray[np.float64],
    *,
    axis: int,
    name: str,
    expected_direction: str | None,
) -> str:
    if arr.size == 0:
        raise NetCDFGridAlignmentError(f"{name} coordinate array is empty")
    if not np.all(np.isfinite(arr)):
        raise NetCDFGridAlignmentError(f"{name} coordinate array contains non-finite values")
    if arr.shape[axis] < 2:
        order = expected_direction or "ascending"
        return order

    diffs = np.diff(arr, axis=axis)
    is_asc = bool(np.all(diffs > 0.0))
    is_desc = bool(np.all(diffs < 0.0))
    if not (is_asc or is_desc):
        raise NetCDFGridAlignmentError(
            f"{name} is not strictly monotonic along axis {axis} "
            f"(min_diff={float(np.min(diffs)):.6g}, max_diff={float(np.max(diffs)):.6g})"
        )
    actual = "ascending" if is_asc else "descending"
    if expected_direction is not None:
        exp = expected_direction.strip().lower()
        if exp not in {"ascending", "descending"}:
            raise ValueError(f"Expected direction must be 'ascending' or 'descending', got {expected_direction!r}")
        if actual != exp:
            raise NetCDFGridAlignmentError(
                f"{name} orientation mismatch: expected {exp}, got {actual} (possible N-S or E-W mirroring)"
            )
    return actual


def validate_lat_lon_monotonicity(
    lat: ArrayLike,
    lon: ArrayLike,
    *,
    require_lat_direction: str | None = None,
    require_lon_direction: str | None = None,
) -> dict[str, str]:
    """Validate strict monotonicity of 1-D or 2-D latitude and longitude grids.

    For 2-D curvilinear grids ``(ny, nx)``, latitude monotonicity is checked along
    axis 0 (rows) and longitude monotonicity along axis 1 (columns). For 1-D
    coordinate vectors, each vector is checked along axis 0.
    """
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    if lat_arr.ndim not in (1, 2):
        raise NetCDFGridAlignmentError(f"Expected 1-D or 2-D lat array, got ndim={lat_arr.ndim}")
    if lon_arr.ndim not in (1, 2):
        raise NetCDFGridAlignmentError(f"Expected 1-D or 2-D lon array, got ndim={lon_arr.ndim}")
    if lat_arr.ndim == 2 and lon_arr.ndim == 2 and lat_arr.shape != lon_arr.shape:
        raise NetCDFGridAlignmentError(
            f"2-D lat/lon shapes do not match: {lat_arr.shape} vs {lon_arr.shape}"
        )

    lat_axis = 0
    lon_axis = 1 if lon_arr.ndim == 2 else 0
    lat_order = _check_axis_monotonicity(
        lat_arr, axis=lat_axis, name="latitude", expected_direction=require_lat_direction
    )
    lon_order = _check_axis_monotonicity(
        lon_arr, axis=lon_axis, name="longitude", expected_direction=require_lon_direction
    )
    return {"lat_order": lat_order, "lon_order": lon_order}


@contextmanager
def open_netcdf_aligned(
    path: str | Path,
    *,
    subdataset: str | None = None,
    lat: ArrayLike | None = None,
    lon: ArrayLike | None = None,
    require_lat_direction: str | None = None,
    require_lon_direction: str | None = None,
    **gdal_overrides: Any,
) -> Iterator[rasterio.DatasetReader]:
    """Open a NetCDF dataset with ``GDAL_NETCDF_BOTTOMUP="NO"`` and optional monotonicity check.

    Prevents GDAL from silently flipping NetCDF rows N-S relative to companion
    coordinate files (such as SJSU WIRC ``fmrp_coordinates.nc`` or WRF-SFIRE grids).
    """
    if str(gdal_overrides.get("GDAL_NETCDF_BOTTOMUP", "NO")).strip().upper() != "NO":
        raise NetCDFGridAlignmentError(
            "open_netcdf_aligned requires GDAL_NETCDF_BOTTOMUP='NO' to prevent silent N-S mirroring"
        )

    if lat is not None and lon is not None:
        validate_lat_lon_monotonicity(
            lat,
            lon,
            require_lat_direction=require_lat_direction,
            require_lon_direction=require_lon_direction,
        )

    env_opts: dict[str, Any] = dict(HARDENED_GDAL_ENV_DEFAULTS)
    env_opts.update(gdal_overrides)
    env_opts["GDAL_NETCDF_BOTTOMUP"] = "NO"

    target = str(path)
    if subdataset:
        target = f'NETCDF:"{target}":{subdataset}'

    with rasterio.Env(**env_opts), rasterio.open(target) as ds:
        yield ds


def lcc_cone_constant(lat_1_deg: float = DEFAULT_HRRR_LAT_1, lat_2_deg: float = DEFAULT_HRRR_LAT_2) -> float:
    """Compute the Lambert Conformal Conic cone constant ``n``."""
    phi1 = math.radians(lat_1_deg)
    phi2 = math.radians(lat_2_deg)
    if abs(lat_1_deg - lat_2_deg) < 1e-9:
        return math.sin(phi1)
    num = math.log(math.cos(phi1) / math.cos(phi2))
    den = math.log(math.tan(math.pi / 4.0 + phi2 / 2.0) / math.tan(math.pi / 4.0 + phi1 / 2.0))
    return num / den


def rotate_grid_winds_to_earth(
    u_grid: ArrayLike,
    v_grid: ArrayLike,
    lon: ArrayLike,
    *,
    lon_0: float = DEFAULT_HRRR_LON_0,
    lat_1: float = DEFAULT_HRRR_LAT_1,
    lat_2: float = DEFAULT_HRRR_LAT_2,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Rotate LCC grid-relative ``(u_grid, v_grid)`` winds to earth-relative East/North ``(u_earth, v_earth)``.

    Implements the exact WMO/NCEP Lambert Conformal Conic grid-to-earth rotation:
      - ``rotcon = lcc_cone_constant(lat_1, lat_2)`` (``sin(38.5 deg)`` for NOAA HRRR)
      - ``dlon = ((lon - lon_0 + 180) % 360) - 180``
      - ``angle = rotcon * radians(dlon)``
      - ``u_earth =  u_grid * cos(angle) + v_grid * sin(angle)``
      - ``v_earth = -u_grid * sin(angle) + v_grid * cos(angle)``

    This transformation is strictly orthogonal and preserves scalar wind speed
    ``hypot(u_earth, v_earth) == hypot(u_grid, v_grid)`` to machine precision.
    """
    ug = np.asarray(u_grid, dtype=np.float64)
    vg = np.asarray(v_grid, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)

    rotcon = lcc_cone_constant(lat_1, lat_2)
    dlon_deg = ((lon_arr - float(lon_0) + 180.0) % 360.0) - 180.0
    angle = rotcon * np.radians(dlon_deg)

    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    u_earth = ug * cos_a + vg * sin_a
    v_earth = -ug * sin_a + vg * cos_a
    return u_earth, v_earth
