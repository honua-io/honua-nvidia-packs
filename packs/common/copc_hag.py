"""Streaming 3DEP COPC -> ASPRS Class-2 Delaunay TIN HAG gridding with GPS-time cutoff guard (RS-22).

Prevents post-fire LiDAR temporal leakage where a USGS 3DEP project name says
``2018`` (e.g., delivery/contract year) while actual airborne flights occurred
in ``2019`` after ignition. Enforces a mandatory raw COPC GPS-time check before
gridding Height Above Ground (HAG) via ASPRS Class-2 ground Delaunay TIN.

Apache-2.0. Pure NumPy + SciPy.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

# GPS epoch: 1980-01-06 00:00:00 UTC.
GPS_EPOCH_UTC = datetime(1980, 1, 6, 0, 0, 0, tzinfo=timezone.utc)
# ASPRS LAS 1.2+ Adjusted Standard GPS Time = Standard GPS Time - 1e9 seconds.
ADJUSTED_STANDARD_GPS_OFFSET_S = 1_000_000_000.0
# Post-2017 GPS-to-UTC leap-second offset (18 s since 2017-01-01).
DEFAULT_GPS_UTC_LEAP_SECONDS = 18.0
# ASPRS classes retained for canopy/structure HAG (unclassified, ground, veg, buildings).
VALID_HAG_ASPRS_CLASSES: tuple[int, ...] = (1, 2, 3, 4, 5, 6)


class CopcTemporalLeakageError(ValueError):
    """Raised when raw COPC GPS-time timestamps fall at or after the event cutoff."""


def _parse_utc(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def gps_time_to_utc(
    gps_time_s: float,
    *,
    adjusted_standard: bool = True,
    leap_seconds: float = DEFAULT_GPS_UTC_LEAP_SECONDS,
) -> datetime:
    """Convert a scalar LAS/COPC GPS-time value (seconds) to a UTC ``datetime``."""
    offset = ADJUSTED_STANDARD_GPS_OFFSET_S if adjusted_standard else 0.0
    total_s = float(gps_time_s) + offset - float(leap_seconds)
    return GPS_EPOCH_UTC + timedelta(seconds=total_s)


def utc_to_gps_time(
    dt: datetime | str,
    *,
    adjusted_standard: bool = True,
    leap_seconds: float = DEFAULT_GPS_UTC_LEAP_SECONDS,
) -> float:
    """Convert a UTC ``datetime`` (or ISO-8601 string) to LAS/COPC GPS-time seconds."""
    utc_dt = _parse_utc(dt)
    elapsed_s = (utc_dt - GPS_EPOCH_UTC).total_seconds() + float(leap_seconds)
    return elapsed_s - (ADJUSTED_STANDARD_GPS_OFFSET_S if adjusted_standard else 0.0)


def assert_copc_gps_time_before_cutoff(
    gps_times: ArrayLike,
    cutoff_utc: datetime | str,
    *,
    project_id: str = "",
    adjusted_standard: bool = True,
    leap_seconds: float = DEFAULT_GPS_UTC_LEAP_SECONDS,
    max_allowed_fraction_after: float = 0.0,
) -> dict[str, Any]:
    """Fail-closed audit verifying raw COPC point GPS-times precede ``cutoff_utc``.

    Catches USGS 3DEP projects whose project names encode a pre-fire contract
    year (e.g., ``2018``) while raw point GPS-times show post-fire flights
    (e.g., ``2019``).
    """
    arr = np.asarray(gps_times, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise CopcTemporalLeakageError(
            f"COPC tile {project_id or '<unnamed>'} has no finite GPS-time values; cannot verify temporal cutoff"
        )

    cutoff_dt = _parse_utc(cutoff_utc)
    cutoff_gps = utc_to_gps_time(cutoff_dt, adjusted_standard=adjusted_standard, leap_seconds=leap_seconds)

    n_total = int(finite.size)
    n_after = int(np.sum(finite >= cutoff_gps))
    frac_after = n_after / float(n_total)
    min_dt = gps_time_to_utc(float(np.min(finite)), adjusted_standard=adjusted_standard, leap_seconds=leap_seconds)
    max_dt = gps_time_to_utc(float(np.max(finite)), adjusted_standard=adjusted_standard, leap_seconds=leap_seconds)

    report = {
        "project_id": project_id,
        "n_points": n_total,
        "n_after_cutoff": n_after,
        "fraction_after_cutoff": round(frac_after, 6),
        "min_utc": min_dt.isoformat(),
        "max_utc": max_dt.isoformat(),
        "cutoff_utc": cutoff_dt.isoformat(),
    }
    if frac_after > max_allowed_fraction_after:
        raise CopcTemporalLeakageError(
            f"COPC temporal leakage detected in {project_id or '<unnamed>'}: "
            f"{n_after}/{n_total} points ({frac_after:.2%}) acquired at/after cutoff "
            f"{cutoff_dt.isoformat()} (max flight timestamp {max_dt.isoformat()})"
        )
    return report


def _interpolate_ground_tin(
    gx_c: NDArray[np.float64],
    gy_c: NDArray[np.float64],
    gz_c: NDArray[np.float64],
    xa: NDArray[np.float64],
    ya: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Interpolate Class-2 ground elevation via Delaunay TIN with nearest-neighbor hull fallback.

    Uses ``scipy.interpolate.LinearNDInterpolator`` + ``cKDTree`` when SciPy is
    installed, falling back cleanly to ``shapely.delaunay_triangles`` barycentric
    interpolation + NumPy nearest-neighbor lookup in minimal environments.
    """
    try:
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import cKDTree

        try:
            lin = LinearNDInterpolator(np.column_stack([gx_c, gy_c]), gz_c)
            zg = np.asarray(lin(xa, ya), dtype=np.float64)
        except Exception:  # noqa: BLE001
            zg = np.full(len(xa), np.nan, dtype=np.float64)
        nm = ~np.isfinite(zg)
        if nm.any():
            _, nn = cKDTree(np.column_stack([gx_c, gy_c])).query(np.column_stack([xa[nm], ya[nm]]), k=1)
            zg[nm] = gz_c[nn]
        return zg
    except ImportError:
        pass

    from shapely import STRtree, delaunay_triangles
    from shapely.geometry import MultiPoint, Point

    zg = np.full(len(xa), np.nan, dtype=np.float64)
    # Build 2.5D Delaunay triangulation over Class-2 ground bins
    mp = MultiPoint([(float(x), float(y), float(z)) for x, y, z in zip(gx_c, gy_c, gz_c)])
    tris_geom = delaunay_triangles(mp)
    tris = list(tris_geom.geoms) if hasattr(tris_geom, "geoms") else []

    if tris:
        tree = STRtree(tris)
        pts = [Point(float(x), float(y)) for x, y in zip(xa, ya)]
        pt_idx, tri_idx = tree.query(pts, predicate="intersects")
        # Barycentric interpolation inside each hit triangle
        for pi, ti in zip(pt_idx.tolist(), tri_idx.tolist()):
            if np.isfinite(zg[pi]):
                continue
            coords = list(tris[ti].exterior.coords)[:3]
            if len(coords) < 3:
                continue
            (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = coords[0], coords[1], coords[2]
            det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
            if abs(det) < 1e-12:
                continue
            px, py = float(xa[pi]), float(ya[pi])
            l1 = ((y2 - y3) * (px - x3) + (x3 - x2) * (py - y3)) / det
            l2 = ((y3 - y1) * (px - x3) + (x1 - x3) * (py - y3)) / det
            l3 = 1.0 - l1 - l2
            if l1 >= -1e-6 and l2 >= -1e-6 and l3 >= -1e-6:
                zg[pi] = l1 * z1 + l2 * z2 + l3 * z3

    nm = ~np.isfinite(zg)
    if nm.any():
        # Chunked nearest-neighbor fallback outside convex hull
        qx = xa[nm]
        qy = ya[nm]
        out_nn = np.empty(len(qx), dtype=np.float64)
        chunk = 1024
        for start in range(0, len(qx), chunk):
            dx = qx[start : start + chunk, None] - gx_c[None, :]
            dy = qy[start : start + chunk, None] - gy_c[None, :]
            idx = np.argmin(dx * dx + dy * dy, axis=1)
            out_nn[start : start + chunk] = gz_c[idx]
        zg[nm] = out_nn
    return zg


def grid_copc_points_to_hag(
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
    classification: ArrayLike,
    *,
    x0: float,
    y0: float,
    nx: int,
    ny: int,
    res_m: float = 10.0,
    sub_res_m: float = 5.0,
    gps_times: ArrayLike | None = None,
    cutoff_utc: datetime | str | None = None,
    project_id: str = "",
    adjusted_standard: bool = True,
    enforce_temporal_cutoff: bool = True,
) -> NDArray[np.float32]:
    """Grid 3DEP COPC points onto a ``(ny, nx)`` HAG raster via ASPRS Class-2 Delaunay ground TIN.

    When ``enforce_temporal_cutoff=True`` (the default), both ``gps_times`` and
    ``cutoff_utc`` are mandatory and audited via
    :func:`assert_copc_gps_time_before_cutoff` before any point is gridded.

    Excludes ASPRS noise/water/bridge classes (keeps classes ``{1, 2, 3, 4, 5, 6}``),
    builds a ``sub_res_m`` binned Delaunay ground surface from Class 2 ground
    returns (with nearest-neighbor fallback outside the convex hull), takes
    per-subcell max HAG, and averages subcells onto the ``res_m`` output grid.
    Returns ``float32 (ny, nx)`` with ``NaN`` where no valid points fall.
    """
    if res_m <= 0.0 or sub_res_m <= 0.0:
        raise ValueError("res_m and sub_res_m must be strictly positive")
    if nx <= 0 or ny <= 0:
        raise ValueError("nx and ny must be strictly positive")

    if enforce_temporal_cutoff:
        if cutoff_utc is None or gps_times is None:
            raise CopcTemporalLeakageError(
                "Mandatory COPC GPS-time cutoff check requires both gps_times and cutoff_utc "
                "(pass enforce_temporal_cutoff=False only for synthetic non-temporal fixtures)"
            )
        assert_copc_gps_time_before_cutoff(
            gps_times,
            cutoff_utc,
            project_id=project_id,
            adjusted_standard=adjusted_standard,
        )
    elif cutoff_utc is not None and gps_times is not None:
        assert_copc_gps_time_before_cutoff(
            gps_times,
            cutoff_utc,
            project_id=project_id,
            adjusted_standard=adjusted_standard,
        )

    out = np.full((ny, nx), np.nan, dtype=np.float32)
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    za = np.asarray(z, dtype=np.float64)
    ca = np.asarray(classification, dtype=np.int32)

    valid = (
        np.isin(ca, VALID_HAG_ASPRS_CLASSES)
        & np.isfinite(xa)
        & np.isfinite(ya)
        & np.isfinite(za)
        & (xa >= x0)
        & (xa < x0 + nx * res_m)
        & (ya <= y0)
        & (ya > y0 - ny * res_m)
    )
    if int(valid.sum()) < 10:
        return out
    xa, ya, za, ca = xa[valid], ya[valid], za[valid], ca[valid]

    gm = ca == 2
    if int(gm.sum()) < 4:
        return out

    k = max(1, int(round(res_m / sub_res_m)))
    sub = res_m / k
    nxs, nys = nx * k, ny * k

    gci = np.clip(np.floor((xa[gm] - x0) / sub).astype(np.int64), 0, nxs - 1)
    gri = np.clip(np.floor((y0 - ya[gm]) / sub).astype(np.int64), 0, nys - 1)
    gflat = gri * nxs + gci
    gsum = np.bincount(gflat, weights=za[gm], minlength=nys * nxs)
    gcnt = np.bincount(gflat, minlength=nys * nxs)
    ghas = gcnt > 0
    if int(ghas.sum()) < 4:
        return out

    gr, gc = np.divmod(np.flatnonzero(ghas), nxs)
    gx_c = x0 + (gc + 0.5) * sub
    gy_c = y0 - (gr + 0.5) * sub
    gz_c = gsum[ghas] / gcnt[ghas]

    zg = _interpolate_ground_tin(gx_c, gy_c, gz_c, xa, ya)

    hag_pts = np.clip(za - zg, 0.0, 120.0)
    ci = np.clip(np.floor((xa - x0) / sub).astype(np.int64), 0, nxs - 1)
    ri = np.clip(np.floor((y0 - ya) / sub).astype(np.int64), 0, nys - 1)
    flat = ri * nxs + ci
    hmax = np.full(nys * nxs, -1.0, dtype=np.float64)
    np.maximum.at(hmax, flat, hag_pts)
    hmax = np.where(hmax >= 0.0, hmax, np.nan).reshape(nys, nxs)

    if k == 1:
        return hmax.astype(np.float32)

    reshaped = hmax.reshape(ny, k, nx, k)
    cnt = np.sum(np.isfinite(reshaped), axis=(1, 3))
    s = np.nansum(reshaped, axis=(1, 3))
    ok = cnt > 0
    out[ok] = (s[ok] / cnt[ok]).astype(np.float32)
    return out


def stream_copc_hag_tiles(
    tiles: Iterable[Mapping[str, Any]],
    *,
    x0: float,
    y0: float,
    nx: int,
    ny: int,
    cutoff_utc: datetime | str,
    res_m: float = 10.0,
    sub_res_m: float = 5.0,
    adjusted_standard: bool = True,
    nodata: float = -9999.0,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Stream multiple COPC point tiles into a shared HAG raster with mandatory GPS-time auditing.

    Each element of ``tiles`` must be a mapping containing ``x``, ``y``, ``z``,
    ``classification``, ``gps_time`` (or ``gps_times``), and optional ``project_id``.
    """
    chm_sum = np.zeros((ny, nx), dtype=np.float64)
    chm_cnt = np.zeros((ny, nx), dtype=np.int32)
    audits: list[dict[str, Any]] = []

    for idx, tile in enumerate(tiles):
        pid = str(tile.get("project_id", f"tile_{idx}"))
        gps = tile.get("gps_times") if "gps_times" in tile else tile.get("gps_time")
        audit = assert_copc_gps_time_before_cutoff(
            gps,
            cutoff_utc,
            project_id=pid,
            adjusted_standard=adjusted_standard,
        )
        audits.append(audit)
        tile_hag = grid_copc_points_to_hag(
            tile["x"],
            tile["y"],
            tile["z"],
            tile["classification"],
            x0=x0,
            y0=y0,
            nx=nx,
            ny=ny,
            res_m=res_m,
            sub_res_m=sub_res_m,
            gps_times=gps,
            cutoff_utc=cutoff_utc,
            project_id=pid,
            adjusted_standard=adjusted_standard,
            enforce_temporal_cutoff=True,
        )
        ok = np.isfinite(tile_hag)
        if ok.any():
            chm_sum[ok] += tile_hag[ok]
            chm_cnt[ok] += 1

    out = np.full((ny, nx), nodata, dtype=np.float32)
    has_data = chm_cnt > 0
    out[has_data] = (chm_sum[has_data] / chm_cnt[has_data]).astype(np.float32)
    summary = {
        "tiles_processed": len(audits),
        "valid_pixel_fraction": round(float(np.mean(has_data)), 6),
        "tile_audits": audits,
    }
    return out, summary
