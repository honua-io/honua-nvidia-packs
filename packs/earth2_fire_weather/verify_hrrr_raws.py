"""Deterministic verification of Earth-2 fire-weather outputs against real observations.

Verifies two-stage Earth-2 outputs (both ERA5->CorrDiff and FourCastNet3->CorrDiff) against:
  1. NOAA HRRR 3 km surface analysis (grid-to-grid RMSE, MAE, Bias, Pearson r,
     Ensemble CRPS, Spread-Skill Ratio, and p90 Extreme Wind Hit Rate / Coverage).
  2. Santa Cruz / Bay Area surface weather stations (ASOS/RAWS point-to-station
     wind speed, 2 m temperature, and RH RMSE/bias + coastal/canyon bias summary).
  3. SJSU WIRC August 2020 2 km RAWS-assimilated 10-hr DFMC (`fmrp_2020_08.nc`).

Pure NumPy/Pandas core (lazy xarray/netCDF4 imports for NetCDF I/O) with deterministic
reproducibility (`seed=42`). Zero synthetic/faked metrics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .fire_weather_indices import (
    KELVIN_OFFSET,
    circular_angle_diff_deg,
    fosberg_fire_weather_index,
    relative_humidity_from_dewpoint,
    summarize_ensemble,
    vapor_pressure_deficit_kpa,
    wind_direction_from_deg,
    wind_speed_ms,
)


def _round_opt(val: float | None, ndigits: int = 4) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), ndigits)


def normalize_iso_utc(ts: str | datetime | np.datetime64 | pd.Timestamp) -> str:
    """Normalize a timestamp into canonical ``YYYY-MM-DDTHH:MM:SSZ`` UTC string."""
    if isinstance(ts, str):
        s = ts.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
    elif isinstance(ts, pd.Timestamp):
        dt = ts.to_pydatetime()
    elif isinstance(ts, np.datetime64):
        dt = pd.Timestamp(ts).to_pydatetime()
    elif isinstance(ts, datetime):
        dt = ts
    else:
        raise TypeError(f"Unsupported timestamp type: {type(ts)!r}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def deterministic_metrics(pred: ArrayLike, obs: ArrayLike) -> dict[str, Any]:
    """Compute deterministic RMSE, MAE, Bias (pred - obs), and Pearson r over finite pairs."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    o = np.asarray(obs, dtype=np.float64).ravel()
    if p.shape != o.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs obs {o.shape}")
    mask = np.isfinite(p) & np.isfinite(o)
    n = int(np.sum(mask))
    if n == 0:
        return {
            "n_valid": 0,
            "rmse": None,
            "mae": None,
            "bias": None,
            "pearson_r": None,
            "pred_mean": None,
            "obs_mean": None,
        }
    pv = p[mask]
    ov = o[mask]
    err = pv - ov
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    if n >= 2 and float(np.std(pv)) > 1e-12 and float(np.std(ov)) > 1e-12:
        r = float(np.corrcoef(pv, ov)[0, 1])
    else:
        r = None
    return {
        "n_valid": n,
        "rmse": _round_opt(rmse),
        "mae": _round_opt(mae),
        "bias": _round_opt(bias),
        "pearson_r": _round_opt(r),
        "pred_mean": _round_opt(float(np.mean(pv))),
        "obs_mean": _round_opt(float(np.mean(ov))),
    }


def ensemble_crps(members: ArrayLike, obs: ArrayLike) -> float | None:
    """Compute exact empirical Continuous Ranked Probability Score (CRPS) for an ensemble.

    Uses the exact O(M log M) sorted identity:
        CRPS = (1/M) * sum_m |x_m - y| - (1/(2 M^2)) * sum_{m,k} |x_m - x_k|
    where sum_{m,k} |x_m - x_k| = 2 * sum_{i=0}^{M-1} (2*i - M + 1) * x_(i).

    Parameters
    ----------
    members : ArrayLike
        Ensemble predictions with member axis 0, shape ``(M, ...)``.
    obs : ArrayLike
        Observations of shape ``(...)``.
    """
    ens = np.asarray(members, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    if ens.ndim < 1 or ens.shape[1:] != y.shape:
        raise ValueError(f"Ensemble shape {ens.shape} does not match obs shape {y.shape}")
    m = ens.shape[0]
    if m < 1:
        return None
    ens_flat = ens.reshape(m, -1)
    y_flat = y.ravel()
    valid = np.isfinite(y_flat) & np.all(np.isfinite(ens_flat), axis=0)
    if not np.any(valid):
        return None
    e_v = ens_flat[:, valid]
    y_v = y_flat[valid]

    term1 = np.mean(np.abs(e_v - y_v[None, :]), axis=0)
    if m == 1:
        return float(np.mean(term1))

    e_sorted = np.sort(e_v, axis=0)
    weights = (2.0 * np.arange(m, dtype=np.float64) - (m - 1.0))[:, None]
    # Exact pairwise mean |x_m - x_k| / 2 = (1 / M^2) * sum_i (2*i - M + 1) * x_(i)
    term2 = np.sum(weights * e_sorted, axis=0) / float(m * m)
    crps_vals = np.maximum(term1 - term2, 0.0)
    return float(np.mean(crps_vals))


def spread_skill_ratio(members: ArrayLike, obs: ArrayLike) -> dict[str, Any]:
    """Compute finite-ensemble spread, ensemble-mean RMSE, and Spread-Skill Ratio (SSR)."""
    ens = np.asarray(members, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    if ens.ndim < 1 or ens.shape[1:] != y.shape:
        raise ValueError(f"Ensemble shape {ens.shape} does not match obs shape {y.shape}")
    m = ens.shape[0]
    ens_flat = ens.reshape(m, -1)
    y_flat = y.ravel()
    valid = np.isfinite(y_flat) & np.all(np.isfinite(ens_flat), axis=0)
    if not np.any(valid):
        return {"ensemble_spread": None, "mean_rmse": None, "spread_skill_ratio": None}
    e_v = ens_flat[:, valid]
    y_v = y_flat[valid]
    ens_mean = np.mean(e_v, axis=0)
    rmse = float(np.sqrt(np.mean((ens_mean - y_v) ** 2)))
    if m <= 1:
        return {"ensemble_spread": 0.0, "mean_rmse": _round_opt(rmse), "spread_skill_ratio": 0.0}
    # Fortin et al. (2014) unbiased spread-skill finite-ensemble factor sqrt((M+1)/M)
    ens_var = np.var(e_v, axis=0, ddof=1)
    spread = float(np.sqrt(((m + 1.0) / float(m)) * np.mean(ens_var)))
    ssr = (spread / rmse) if rmse > 1e-12 else None
    return {
        "ensemble_spread": _round_opt(spread),
        "mean_rmse": _round_opt(rmse),
        "spread_skill_ratio": _round_opt(ssr),
    }


def extreme_wind_metrics(
    members: ArrayLike,
    obs: ArrayLike,
    *,
    threshold_ms: float | None = None,
    obs_quantile: float = 0.90,
) -> dict[str, Any]:
    """Evaluate p90 extreme-wind hit rate, false alarm ratio, CSI, and p90 coverage."""
    ens = np.asarray(members, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    if ens.ndim < 1 or ens.shape[1:] != y.shape:
        raise ValueError(f"Ensemble shape {ens.shape} does not match obs shape {y.shape}")
    if bool(np.isfinite(ens).all()):
        p90 = np.percentile(ens, 90.0, axis=0).ravel()
    else:
        p90 = np.nanpercentile(ens, 90.0, axis=0).ravel()
    yv = y.ravel()
    valid = np.isfinite(p90) & np.isfinite(yv)
    if not np.any(valid):
        return {
            "threshold_ms": threshold_ms,
            "n_extreme_obs": 0,
            "p90_hit_rate": None,
            "p90_false_alarm_ratio": None,
            "p90_csi": None,
            "p90_coverage": None,
        }
    p90 = p90[valid]
    yv = yv[valid]
    thresh = float(threshold_ms) if threshold_ms is not None else float(np.quantile(yv, obs_quantile))

    obs_ext = yv >= thresh
    pred_ext = p90 >= thresh
    hits = int(np.sum(obs_ext & pred_ext))
    misses = int(np.sum(obs_ext & ~pred_ext))
    false_alarms = int(np.sum(~obs_ext & pred_ext))
    n_ext = hits + misses

    hit_rate = float(hits / n_ext) if n_ext > 0 else None
    far = float(false_alarms / (hits + false_alarms)) if (hits + false_alarms) > 0 else None
    csi = float(hits / (hits + misses + false_alarms)) if (hits + misses + false_alarms) > 0 else None
    coverage = float(np.mean(yv <= p90))

    return {
        "threshold_ms": _round_opt(thresh, 3),
        "n_extreme_obs": n_ext,
        "p90_hit_rate": _round_opt(hit_rate),
        "p90_false_alarm_ratio": _round_opt(far),
        "p90_csi": _round_opt(csi),
        "p90_coverage": _round_opt(coverage),
    }


def _normalize_lon_180(lon: NDArray[np.float64]) -> NDArray[np.float64]:
    return ((lon + 180.0) % 360.0) - 180.0


def sample_grid_at_points(
    grid_lat: ArrayLike,
    grid_lon: ArrayLike,
    field: ArrayLike,
    pt_lats: ArrayLike,
    pt_lons: ArrayLike,
    *,
    k_neighbors: int = 4,
    max_dist_km: float = 15.0,
) -> NDArray[np.float64]:
    """Sample a 2-D `(H, W)` or 3-D `(M, H, W)` curvilinear grid at target lat/lon points via IDW.

    Pure NumPy cosine-latitude Euclidean distance on small regional grids (~150x150),
    returning NaN for points farther than ``max_dist_km`` from any valid grid cell.
    """
    glat = np.asarray(grid_lat, dtype=np.float64)
    glon = _normalize_lon_180(np.asarray(grid_lon, dtype=np.float64))
    arr = np.asarray(field, dtype=np.float64)
    plats = np.asarray(pt_lats, dtype=np.float64).ravel()
    plons = _normalize_lon_180(np.asarray(pt_lons, dtype=np.float64).ravel())

    is_2d = arr.ndim == 2
    if is_2d:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1:] != glat.shape or glat.shape != glon.shape:
        raise ValueError(f"Grid shape mismatch: field {arr.shape}, lat {glat.shape}, lon {glon.shape}")

    n_m = arr.shape[0]
    n_pts = plats.size
    glat_f = glat.ravel()
    glon_f = glon.ravel()
    arr_f = arr.reshape(n_m, -1)

    out = np.full((n_m, n_pts), np.nan, dtype=np.float64)
    k = max(1, min(int(k_neighbors), glat_f.size))
    km_per_deg = 111.32

    for i in range(n_pts):
        lat_i = plats[i]
        lon_i = plons[i]
        if not (np.isfinite(lat_i) and np.isfinite(lon_i)):
            continue
        cos_lat = max(np.cos(np.radians(lat_i)), 0.1)
        d_km = km_per_deg * np.hypot(glat_f - lat_i, (glon_f - lon_i) * cos_lat)
        if k == 1:
            idx = np.array([int(np.argmin(d_km))])
        else:
            idx = np.argpartition(d_km, k - 1)[:k]
        d_k = d_km[idx]
        if float(np.min(d_k)) > max_dist_km:
            continue
        if float(np.min(d_k)) < 1e-6:
            best = idx[int(np.argmin(d_k))]
            out[:, i] = arr_f[:, best]
        else:
            w = 1.0 / np.maximum(d_k, 1e-4) ** 2
            vals = arr_f[:, idx]  # (M, k)
            finite = np.isfinite(vals)
            w_eff = np.where(finite, w[None, :], 0.0)
            w_sum = np.sum(w_eff, axis=1)
            ok = w_sum > 0.0
            out[ok, i] = np.sum(np.where(finite[ok], vals[ok] * w_eff[ok], 0.0), axis=1) / w_sum[ok]

    return out[0] if is_2d else out


def regrid_nearest_2d(
    src_lat: ArrayLike,
    src_lon: ArrayLike,
    src_field: ArrayLike,
    dst_lat: ArrayLike,
    dst_lon: ArrayLike,
    *,
    max_dist_km: float = 10.0,
) -> NDArray[np.float64]:
    """Regrid a 2-D `(Hs, Ws)` field onto destination `(Hd, Wd)` lat/lon grid using fast nearest-cell lookup."""
    slat = np.asarray(src_lat, dtype=np.float64).ravel()
    slon = _normalize_lon_180(np.asarray(src_lon, dtype=np.float64).ravel())
    sval = np.asarray(src_field, dtype=np.float64).ravel()
    dlat = np.asarray(dst_lat, dtype=np.float64)
    dlon = _normalize_lon_180(np.asarray(dst_lon, dtype=np.float64))

    if dlat.shape == np.asarray(src_lat).shape and np.allclose(dlat, src_lat, atol=1e-3) and np.allclose(
        dlon, _normalize_lon_180(np.asarray(src_lon, dtype=np.float64)), atol=1e-3
    ):
        return np.asarray(src_field, dtype=np.float64).copy()

    # Use scipy cKDTree when available (~1000x faster than brute-force NumPy on 140x145 grids)
    dlat_f = dlat.ravel()
    dlon_f = dlon.ravel()
    km_per_deg = 111.32
    cos_ref = max(float(np.cos(np.radians(np.nanmean(dlat_f)))), 0.1)

    sx = slon * cos_ref * km_per_deg
    sy = slat * km_per_deg
    dx = dlon_f * cos_ref * km_per_deg
    dy = dlat_f * km_per_deg

    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(np.column_stack((sx, sy)))
        dists, idx = tree.query(np.column_stack((dx, dy)), k=1, workers=1)
        out = np.where(dists <= max_dist_km, sval[idx], np.nan)
        return out.reshape(dlat.shape)
    except ImportError:
        pass

    out = np.full(dlat_f.size, np.nan, dtype=np.float64)
    chunk = 512
    for i0 in range(0, dlat_f.size, chunk):
        i1 = min(i0 + chunk, dlat_f.size)
        dist2 = (dx[i0:i1, None] - sx[None, :]) ** 2 + (dy[i0:i1, None] - sy[None, :]) ** 2
        best = np.argmin(dist2, axis=1)
        best_dist = np.sqrt(dist2[np.arange(i1 - i0), best])
        vals = sval[best]
        vals = np.where(best_dist <= max_dist_km, vals, np.nan)
        out[i0:i1] = vals

    return out.reshape(dlat.shape)


def vector_wind_metrics(
    pred_u: ArrayLike,
    pred_v: ArrayLike,
    obs_u: ArrayLike,
    obs_v: ArrayLike,
    *,
    min_obs_speed_for_dir_ms: float = 2.0,
) -> dict[str, Any]:
    """Compute vector wind RMSE (m/s), component u/v RMSE, and circular wind-direction MAE (deg)."""
    pu = np.asarray(pred_u, dtype=np.float64).ravel()
    pv = np.asarray(pred_v, dtype=np.float64).ravel()
    ou = np.asarray(obs_u, dtype=np.float64).ravel()
    ov = np.asarray(obs_v, dtype=np.float64).ravel()
    mask = np.isfinite(pu) & np.isfinite(pv) & np.isfinite(ou) & np.isfinite(ov)
    n = int(np.sum(mask))
    if n == 0:
        return {
            "n_valid": 0,
            "vector_rmse_ms": None,
            "u10_rmse_ms": None,
            "v10_rmse_ms": None,
            "dir_mae_deg": None,
            "dir_bias_deg": None,
            "n_dir_valid": 0,
        }
    du = pu[mask] - ou[mask]
    dv = pv[mask] - ov[mask]
    vec_rmse = float(np.sqrt(np.mean(du * du + dv * dv)))
    u_rmse = float(np.sqrt(np.mean(du * du)))
    v_rmse = float(np.sqrt(np.mean(dv * dv)))

    obs_spd = np.hypot(ou[mask], ov[mask])
    dir_mask = obs_spd >= float(min_obs_speed_for_dir_ms)
    n_dir = int(np.sum(dir_mask))
    if n_dir > 0:
        pdir = wind_direction_from_deg(pu[mask][dir_mask], pv[mask][dir_mask])
        odir = wind_direction_from_deg(ou[mask][dir_mask], ov[mask][dir_mask])
        ang_diff = circular_angle_diff_deg(pdir, odir)
        dir_mae = float(np.mean(np.abs(ang_diff)))
        dir_bias = float(np.mean(ang_diff))
    else:
        dir_mae = None
        dir_bias = None

    return {
        "n_valid": n,
        "vector_rmse_ms": _round_opt(vec_rmse),
        "u10_rmse_ms": _round_opt(u_rmse),
        "v10_rmse_ms": _round_opt(v_rmse),
        "dir_mae_deg": _round_opt(dir_mae, 2),
        "dir_bias_deg": _round_opt(dir_bias, 2),
        "n_dir_valid": n_dir,
        "min_obs_speed_for_dir_ms": float(min_obs_speed_for_dir_ms),
    }


def _verify_hrrr_masked(
    ens_by_time: Mapping[str, Mapping[str, NDArray[np.float64]]],
    hrrr_aligned_by_time: Mapping[str, Mapping[str, NDArray[np.float64]]],
    spatial_mask: NDArray[np.bool_] | None = None,
    *,
    extreme_wind_threshold_ms: float | None = None,
) -> dict[str, Any]:
    """Compute HRRR 3 km verification metrics over an optional boolean 2-D spatial mask."""
    common_times = sorted(set(ens_by_time.keys()) & set(hrrr_aligned_by_time.keys()))
    if not common_times:
        return {"status": "no_overlapping_timestamps", "timestamps": [], "overall": {}, "per_timestamp": {}}

    variables = ("wind_ms", "t2m_c", "rh_pct", "rh_hl1_pct", "vpd_kpa", "ffwi")
    per_ts: dict[str, dict[str, Any]] = {}
    pooled_ens: dict[str, list[NDArray[np.float64]]] = {v: [] for v in variables}
    pooled_obs: dict[str, list[NDArray[np.float64]]] = {v: [] for v in variables}
    pooled_pu: list[NDArray[np.float64]] = []
    pooled_pv: list[NDArray[np.float64]] = []
    pooled_ou: list[NDArray[np.float64]] = []
    pooled_ov: list[NDArray[np.float64]] = []

    for ts in common_times:
        ts_metrics: dict[str, Any] = {}
        ens_vars = ens_by_time[ts]
        hrrr_vars = hrrr_aligned_by_time[ts]
        for var in variables:
            obs_key = "rh_pct" if var == "rh_hl1_pct" else var
            if var not in ens_vars or obs_key not in hrrr_vars:
                continue
            ens_arr = np.asarray(ens_vars[var], dtype=np.float64)
            obs_arr = np.asarray(hrrr_vars[obs_key], dtype=np.float64)
            if spatial_mask is not None:
                m_flat = spatial_mask.ravel()
                e_sel = ens_arr.reshape(ens_arr.shape[0], -1)[:, m_flat]
                o_sel = obs_arr.ravel()[m_flat]
            else:
                e_sel = ens_arr.reshape(ens_arr.shape[0], -1)
                o_sel = obs_arr.ravel()
            if o_sel.size == 0:
                continue

            summary = summarize_ensemble(e_sel, axis=0)
            det = deterministic_metrics(summary["mean"], o_sel)
            crps = ensemble_crps(e_sel, o_sel)
            ssr = spread_skill_ratio(e_sel, o_sel)
            entry: dict[str, Any] = {**det, "crps": _round_opt(crps), **ssr}
            if var == "wind_ms":
                entry["extreme_wind"] = extreme_wind_metrics(
                    e_sel, o_sel, threshold_ms=extreme_wind_threshold_ms
                )
            ts_metrics[var] = entry
            pooled_ens[var].append(e_sel)
            pooled_obs[var].append(o_sel)

        # Vector wind u10/v10 + circular direction MAE
        if all(k in ens_vars for k in ("u10m", "v10m")) and all(k in hrrr_vars for k in ("u10m", "v10m")):
            pu = np.nanmean(ens_vars["u10m"], axis=0)
            pv = np.nanmean(ens_vars["v10m"], axis=0)
            ou = hrrr_vars["u10m"]
            ov = hrrr_vars["v10m"]
            if spatial_mask is not None:
                pu_s, pv_s = pu[spatial_mask], pv[spatial_mask]
                ou_s, ov_s = ou[spatial_mask], ov[spatial_mask]
            else:
                pu_s, pv_s, ou_s, ov_s = pu.ravel(), pv.ravel(), ou.ravel(), ov.ravel()
            ts_metrics["vector_wind"] = vector_wind_metrics(pu_s, pv_s, ou_s, ov_s)
            pooled_pu.append(pu_s)
            pooled_pv.append(pv_s)
            pooled_ou.append(ou_s)
            pooled_ov.append(ov_s)

        per_ts[ts] = ts_metrics

    overall: dict[str, Any] = {}
    for var in variables:
        if not pooled_ens[var]:
            continue
        ens_all = np.concatenate(pooled_ens[var], axis=1)
        obs_all = np.concatenate(pooled_obs[var], axis=0)
        summary = summarize_ensemble(ens_all, axis=0)
        det = deterministic_metrics(summary["mean"], obs_all)
        crps = ensemble_crps(ens_all, obs_all)
        ssr = spread_skill_ratio(ens_all, obs_all)
        entry = {**det, "crps": _round_opt(crps), **ssr}
        if var == "wind_ms":
            entry["extreme_wind"] = extreme_wind_metrics(
                ens_all, obs_all, threshold_ms=extreme_wind_threshold_ms
            )
        overall[var] = entry

    if pooled_pu:
        overall["vector_wind"] = vector_wind_metrics(
            np.concatenate(pooled_pu),
            np.concatenate(pooled_pv),
            np.concatenate(pooled_ou),
            np.concatenate(pooled_ov),
        )

    return {
        "status": "verified",
        "timestamps": common_times,
        "overall": overall,
        "per_timestamp": per_ts,
    }


SANTA_CRUZ_SUBBOX = (-122.4, 36.9, -121.9, 37.4)
RAWS_STATION_IDS = frozenset({"BNDC1", "CTOC1", "LSGC1"})


def verify_ensemble_against_hrrr(
    ens_by_time: Mapping[str, Mapping[str, NDArray[np.float64]]],
    hrrr_by_time: Mapping[str, Mapping[str, NDArray[np.float64]]],
    lat_2d: NDArray[np.float64],
    lon_2d: NDArray[np.float64],
    *,
    hrrr_lat_2d: NDArray[np.float64] | None = None,
    hrrr_lon_2d: NDArray[np.float64] | None = None,
    land_mask_2d: NDArray[np.bool_] | None = None,
    extreme_wind_threshold_ms: float | None = None,
) -> dict[str, Any]:
    """Verify Earth-2 3 km ensemble fields against NOAA HRRR 3 km analysis across timestamps.

    Stratifies results into:
      - ``overall`` (Full NorCal bbox, preserving backward-compatible top-level keys)
      - ``strata.full_norcal`` (Full bbox)
      - ``strata.land_only`` (Land cells only, eliminating ~45% Pacific Ocean dilution)
      - ``strata.santa_cruz_mountains`` (CZU sub-box ``[-122.4, 36.9, -121.9, 37.4]``, land-only)
    """
    common_times = sorted(set(ens_by_time.keys()) & set(hrrr_by_time.keys()))
    if not common_times:
        return {"status": "no_overlapping_timestamps", "timestamps": [], "overall": {}, "per_timestamp": {}}

    need_regrid = hrrr_lat_2d is not None and hrrr_lon_2d is not None
    hrrr_aligned: dict[str, dict[str, NDArray[np.float64]]] = {}
    for ts in common_times:
        hrrr_aligned[ts] = {}
        for var, arr in hrrr_by_time[ts].items():
            if need_regrid:
                hrrr_aligned[ts][var] = regrid_nearest_2d(hrrr_lat_2d, hrrr_lon_2d, arr, lat_2d, lon_2d)
            else:
                hrrr_aligned[ts][var] = np.asarray(arr, dtype=np.float64)

    full_res = _verify_hrrr_masked(
        ens_by_time, hrrr_aligned, spatial_mask=None, extreme_wind_threshold_ms=extreme_wind_threshold_ms
    )

    lon_norm = _normalize_lon_180(np.asarray(lon_2d, dtype=np.float64))
    lat_arr = np.asarray(lat_2d, dtype=np.float64)
    w_sc, s_sc, e_sc, n_sc = SANTA_CRUZ_SUBBOX
    sc_box_mask = (lat_arr >= s_sc) & (lat_arr <= n_sc) & (lon_norm >= w_sc) & (lon_norm <= e_sc)

    strata: dict[str, Any] = {
        "full_norcal": {
            "n_cells": int(lat_arr.size),
            "overall": full_res["overall"],
        }
    }
    if land_mask_2d is not None:
        lm = np.asarray(land_mask_2d, dtype=bool)
        if lm.shape == lat_arr.shape and np.any(lm):
            land_res = _verify_hrrr_masked(
                ens_by_time, hrrr_aligned, spatial_mask=lm, extreme_wind_threshold_ms=extreme_wind_threshold_ms
            )
            strata["land_only"] = {
                "n_cells": int(np.sum(lm)),
                "land_fraction": round(float(np.mean(lm)), 4),
                "overall": land_res["overall"],
            }
            sc_land = sc_box_mask & lm
            if np.any(sc_land):
                sc_res = _verify_hrrr_masked(
                    ens_by_time,
                    hrrr_aligned,
                    spatial_mask=sc_land,
                    extreme_wind_threshold_ms=extreme_wind_threshold_ms,
                )
                strata["santa_cruz_mountains"] = {
                    "bbox": list(SANTA_CRUZ_SUBBOX),
                    "n_cells": int(np.sum(sc_land)),
                    "overall": sc_res["overall"],
                }
    elif np.any(sc_box_mask):
        sc_res = _verify_hrrr_masked(
            ens_by_time,
            hrrr_aligned,
            spatial_mask=sc_box_mask,
            extreme_wind_threshold_ms=extreme_wind_threshold_ms,
        )
        strata["santa_cruz_mountains"] = {
            "bbox": list(SANTA_CRUZ_SUBBOX),
            "n_cells": int(np.sum(sc_box_mask)),
            "overall": sc_res["overall"],
        }

    full_res["strata"] = strata
    return full_res


def verify_ensemble_against_stations(
    ens_by_time: Mapping[str, Mapping[str, NDArray[np.float64]]],
    lat_2d: NDArray[np.float64],
    lon_2d: NDArray[np.float64],
    stations_df: pd.DataFrame,
    *,
    dfmc_by_time: Mapping[str, NDArray[np.float64]] | None = None,
    time_tolerance_minutes: int = 90,
) -> dict[str, Any]:
    """Verify Earth-2 3 km outputs against Santa Cruz / Bay Area surface weather stations (RAWS + ASOS).

    Expects normalized columns ``station_id``, ``lat``, ``lon``, ``time_utc`` and any subset
    of ``wind_ms``, ``t2m_c``, ``rh_pct``, and ``dfmc_10h_pct`` (RAWS 10-hr fuel stick ``MMIRGZ``).
    Explicitly surfaces per-station bias to identify coastal marine-layer vs. steep Santa Cruz
    canyon topography residuals.
    """
    if stations_df.empty or not ens_by_time:
        return {"status": "no_station_observations", "n_matched": 0, "overall": {}, "per_station": {}}

    df = stations_df.copy()
    df["_ts"] = pd.to_datetime(df["time_utc"], utc=True)

    matched_rows: list[dict[str, Any]] = []
    tol = pd.Timedelta(minutes=time_tolerance_minutes)
    station_meta = df.groupby("station_id", as_index=False).first()[["station_id", "lat", "lon"]]
    st_ids = station_meta["station_id"].tolist()
    st_lats = station_meta["lat"].to_numpy(dtype=np.float64)
    st_lons = station_meta["lon"].to_numpy(dtype=np.float64)

    for ts_iso, ens_vars in sorted(ens_by_time.items()):
        ts_dt = pd.Timestamp(ts_iso)
        sub = df[(df["_ts"] >= ts_dt - tol) & (df["_ts"] <= ts_dt + tol)].copy()
        if sub.empty:
            continue
        sub["_abs_dt"] = (sub["_ts"] - ts_dt).abs()
        sub = sub.sort_values("_abs_dt").groupby("station_id", as_index=False).first()

        sampled_mean: dict[str, dict[str, float]] = {}
        sampled_p90: dict[str, dict[str, float]] = {}
        for var in ("wind_ms", "t2m_c", "rh_pct", "rh_hl1_pct", "u10m", "v10m"):
            if var not in ens_vars:
                continue
            pts_ens = sample_grid_at_points(lat_2d, lon_2d, ens_vars[var], st_lats, st_lons, k_neighbors=4)
            pts_mean = np.nanmean(pts_ens, axis=0)
            pts_p90 = np.nanpercentile(pts_ens, 90.0, axis=0)
            sampled_mean[var] = {sid: float(pts_mean[idx]) for idx, sid in enumerate(st_ids)}
            sampled_p90[var] = {sid: float(pts_p90[idx]) for idx, sid in enumerate(st_ids)}

        if dfmc_by_time is not None and ts_iso in dfmc_by_time:
            pts_dfmc = sample_grid_at_points(lat_2d, lon_2d, dfmc_by_time[ts_iso], st_lats, st_lons, k_neighbors=4)
            sampled_mean["dfmc_10h_pct"] = {sid: float(pts_dfmc[idx]) for idx, sid in enumerate(st_ids)}
            sampled_p90["dfmc_10h_pct"] = sampled_mean["dfmc_10h_pct"]

        for _, row in sub.iterrows():
            sid = str(row["station_id"])
            rec: dict[str, Any] = {
                "station_id": sid,
                "network_group": "mountain_raws" if sid in RAWS_STATION_IDS else "airport_asos",
                "time_utc": ts_iso,
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
            }
            for var in ("wind_ms", "t2m_c", "rh_pct", "dfmc_10h_pct", "u10m", "v10m"):
                if var in row and pd.notna(row[var]) and var in sampled_mean:
                    rec[f"obs_{var}"] = float(row[var])
                    rec[f"pred_{var}"] = sampled_mean[var].get(sid, np.nan)
                    rec[f"p90_{var}"] = sampled_p90[var].get(sid, np.nan)
            if "rh_pct" in row and pd.notna(row["rh_pct"]) and "rh_hl1_pct" in sampled_mean:
                rec["obs_rh_hl1_pct"] = float(row["rh_pct"])
                rec["pred_rh_hl1_pct"] = sampled_mean["rh_hl1_pct"].get(sid, np.nan)
            matched_rows.append(rec)

    if not matched_rows:
        return {"status": "no_matched_station_pairs", "n_matched": 0, "overall": {}, "per_station": {}}

    mdf = pd.DataFrame(matched_rows)

    def _summarize_group(sub_df: pd.DataFrame) -> dict[str, Any]:
        g_out: dict[str, Any] = {"n_matched": int(len(sub_df))}
        for var in ("wind_ms", "t2m_c", "rh_pct", "rh_hl1_pct", "dfmc_10h_pct"):
            if f"obs_{var}" in sub_df.columns and f"pred_{var}" in sub_df.columns:
                m = deterministic_metrics(sub_df[f"pred_{var}"], sub_df[f"obs_{var}"])
                if m["n_valid"] > 0:
                    g_out[var] = m
        if all(c in sub_df.columns for c in ("pred_u10m", "pred_v10m", "obs_u10m", "obs_v10m")):
            g_out["vector_wind"] = vector_wind_metrics(
                sub_df["pred_u10m"], sub_df["pred_v10m"], sub_df["obs_u10m"], sub_df["obs_v10m"]
            )
        return g_out

    overall: dict[str, Any] = {}
    for var in ("wind_ms", "t2m_c", "rh_pct", "rh_hl1_pct", "dfmc_10h_pct"):
        if f"obs_{var}" in mdf.columns and f"pred_{var}" in mdf.columns:
            m = deterministic_metrics(mdf[f"pred_{var}"], mdf[f"obs_{var}"])
            if m["n_valid"] > 0:
                overall[var] = m
    if all(c in mdf.columns for c in ("pred_u10m", "pred_v10m", "obs_u10m", "obs_v10m")):
        overall["vector_wind"] = vector_wind_metrics(
            mdf["pred_u10m"], mdf["pred_v10m"], mdf["obs_u10m"], mdf["obs_v10m"]
        )

    strata: dict[str, Any] = {}
    for grp_name in ("mountain_raws", "airport_asos"):
        sub_g = mdf[mdf["network_group"] == grp_name]
        if not sub_g.empty:
            strata[grp_name] = _summarize_group(sub_g)

    per_station: dict[str, Any] = {}
    for sid, grp in mdf.groupby("station_id"):
        st_entry: dict[str, Any] = {
            "network_group": str(grp["network_group"].iloc[0]),
            "lat": round(float(grp["lat"].iloc[0]), 4),
            "lon": round(float(grp["lon"].iloc[0]), 4),
            "n_timestamps": int(len(grp)),
        }
        for var in ("wind_ms", "t2m_c", "rh_pct", "rh_hl1_pct", "dfmc_10h_pct"):
            if f"obs_{var}" in grp.columns and f"pred_{var}" in grp.columns:
                m = deterministic_metrics(grp[f"pred_{var}"], grp[f"obs_{var}"])
                if m["n_valid"] > 0:
                    st_entry[var] = m
        if all(c in grp.columns for c in ("pred_u10m", "pred_v10m", "obs_u10m", "obs_v10m")):
            st_entry["vector_wind"] = vector_wind_metrics(
                grp["pred_u10m"], grp["pred_v10m"], grp["obs_u10m"], grp["obs_v10m"]
            )
        per_station[str(sid)] = st_entry

    return {
        "status": "verified",
        "n_matched": int(len(mdf)),
        "n_stations": int(len(per_station)),
        "overall": overall,
        "strata": strata,
        "per_station": per_station,
    }


def verify_fuel_drying_against_wirc(
    earth2_dfmc_by_time: Mapping[str, NDArray[np.float64]],
    lat_2d: NDArray[np.float64],
    lon_2d: NDArray[np.float64],
    wirc_dfmc_by_time: Mapping[str, NDArray[np.float64]],
    wirc_lat_2d: NDArray[np.float64],
    wirc_lon_2d: NDArray[np.float64],
    *,
    max_dist_km: float = 5.0,
) -> dict[str, Any]:
    """Compare Earth-2-driven 10-hr DFMC (%) against SJSU WIRC 2 km RAWS-assimilated 10-hr DFMC."""
    common_times = sorted(set(earth2_dfmc_by_time.keys()) & set(wirc_dfmc_by_time.keys()))
    if not common_times:
        return {"status": "no_overlapping_timestamps", "timestamps": [], "overall": {}, "per_timestamp": {}}

    per_ts: dict[str, Any] = {}
    pooled_pred: list[NDArray[np.float64]] = []
    pooled_obs: list[NDArray[np.float64]] = []

    for ts in common_times:
        e2_field = np.asarray(earth2_dfmc_by_time[ts], dtype=np.float64)
        wirc_field = np.asarray(wirc_dfmc_by_time[ts], dtype=np.float64)
        # Regrid Earth-2 3 km onto WIRC 2 km cells inside overlapping Santa Cruz / NorCal footprint
        e2_on_wirc = regrid_nearest_2d(
            lat_2d, lon_2d, e2_field, wirc_lat_2d, wirc_lon_2d, max_dist_km=max_dist_km
        )
        m = deterministic_metrics(e2_on_wirc, wirc_field)
        per_ts[ts] = m
        valid = np.isfinite(e2_on_wirc) & np.isfinite(wirc_field)
        if np.any(valid):
            pooled_pred.append(e2_on_wirc[valid])
            pooled_obs.append(wirc_field[valid])

    if not pooled_pred:
        return {"status": "no_spatial_overlap", "timestamps": common_times, "overall": {}, "per_timestamp": per_ts}

    overall = deterministic_metrics(np.concatenate(pooled_pred), np.concatenate(pooled_obs))
    return {
        "status": "verified",
        "timestamps": common_times,
        "overall": overall,
        "per_timestamp": per_ts,
    }


def load_station_observations_parquet(path: Path) -> pd.DataFrame:
    """Load and normalize surface station observations Parquet from ASOS/IEM or RAWS schema."""
    raw = pd.read_parquet(path)
    cols = {c.lower(): c for c in raw.columns}

    def _pick(*candidates: str) -> str | None:
        for cand in candidates:
            if cand in cols:
                return cols[cand]
        return None

    sid_col = _pick("station_id", "station", "stid", "id")
    lat_col = _pick("lat", "latitude")
    lon_col = _pick("lon", "longitude", "lng")
    ts_col = _pick("time_utc", "valid_utc", "valid", "timestamp", "datetime", "time")
    if not all([sid_col, lat_col, lon_col, ts_col]):
        raise ValueError(f"Station Parquet missing required columns; found {list(raw.columns)}")

    out = pd.DataFrame(
        {
            "station_id": raw[sid_col].astype(str),
            "lat": pd.to_numeric(raw[lat_col], errors="coerce"),
            "lon": pd.to_numeric(raw[lon_col], errors="coerce"),
            "time_utc": pd.to_datetime(raw[ts_col], utc=True, errors="coerce"),
        }
    )

    wind_ms_col = _pick("wind_ms", "wspd_ms", "wind_speed_ms")
    sknt_col = _pick("sknt", "wind_kt")
    mph_col = _pick("wind_mph", "sped", "usirgz")
    if wind_ms_col:
        out["wind_ms"] = pd.to_numeric(raw[wind_ms_col], errors="coerce")
    elif sknt_col:
        out["wind_ms"] = pd.to_numeric(raw[sknt_col], errors="coerce") * 0.514444
    elif mph_col:
        out["wind_ms"] = pd.to_numeric(raw[mph_col], errors="coerce") * 0.44704

    t2m_c_col = _pick("t2m_c", "temp_c", "temperature_c")
    t2m_k_col = _pick("t2m_k", "t2m", "temp_k")
    tmpf_col = _pick("tmpf", "temp_f", "tairgz")
    if t2m_c_col:
        out["t2m_c"] = pd.to_numeric(raw[t2m_c_col], errors="coerce")
    elif t2m_k_col:
        out["t2m_c"] = pd.to_numeric(raw[t2m_k_col], errors="coerce") - KELVIN_OFFSET
    elif tmpf_col:
        out["t2m_c"] = (pd.to_numeric(raw[tmpf_col], errors="coerce") - 32.0) * 5.0 / 9.0

    rh_col = _pick("rh_pct", "relh", "rh", "r2", "xrirgz")
    if rh_col:
        out["rh_pct"] = pd.to_numeric(raw[rh_col], errors="coerce")
    else:
        dwpf_col = _pick("dwpf", "dewpoint_f")
        dwp_c_col = _pick("td_c", "dewpoint_c", "d2m_c")
        if dwpf_col and "t2m_c" in out.columns:
            td_k = (pd.to_numeric(raw[dwpf_col], errors="coerce") - 32.0) * 5.0 / 9.0 + KELVIN_OFFSET
            out["rh_pct"] = relative_humidity_from_dewpoint(out["t2m_c"] + KELVIN_OFFSET, td_k)
        elif dwp_c_col and "t2m_c" in out.columns:
            td_k = pd.to_numeric(raw[dwp_c_col], errors="coerce") + KELVIN_OFFSET
            out["rh_pct"] = relative_humidity_from_dewpoint(out["t2m_c"] + KELVIN_OFFSET, td_k)

    dfmc_col = _pick("fuel_moisture_10h_pct", "dfmc_10h_pct", "fuel_moisture_10h", "mmirgz", "fm10", "dfmc_10h")
    if dfmc_col:
        out["dfmc_10h_pct"] = pd.to_numeric(raw[dfmc_col], errors="coerce")

    u10_col = _pick("u10_ms", "u10m", "u10")
    v10_col = _pick("v10_ms", "v10m", "v10")
    if u10_col and v10_col:
        out["u10m"] = pd.to_numeric(raw[u10_col], errors="coerce")
        out["v10m"] = pd.to_numeric(raw[v10_col], errors="coerce")

    return out.dropna(subset=["station_id", "lat", "lon", "time_utc"]).reset_index(drop=True)


def load_hrrr_verification_nc(
    path: Path,
) -> tuple[dict[str, dict[str, NDArray[np.float64]]], NDArray[np.float64], NDArray[np.float64]]:
    """Load cached NOAA HRRR 3 km NetCDF into ``(hrrr_by_time, lat_2d, lon_2d)``."""
    import xarray as xr

    ds = xr.open_dataset(path)
    try:
        lat_name = next((k for k in ("lat", "latitude", "XLAT") if k in ds or k in ds.coords), None)
        lon_name = next((k for k in ("lon", "longitude", "XLONG") if k in ds or k in ds.coords), None)
        if lat_name is None or lon_name is None:
            raise ValueError(f"HRRR NetCDF missing lat/lon coordinates; found {list(ds.coords)}")
        lat_arr = np.asarray(ds[lat_name].values, dtype=np.float64)
        lon_arr = _normalize_lon_180(np.asarray(ds[lon_name].values, dtype=np.float64))
        if lat_arr.ndim == 1 and lon_arr.ndim == 1:
            lon_2d, lat_2d = np.meshgrid(lon_arr, lat_arr)
        else:
            lat_2d, lon_2d = lat_arr, lon_arr

        time_dim = next((k for k in ("time", "valid_time", "Times") if k in ds.dims or k in ds.coords), None)
        if time_dim is None:
            raise ValueError(f"HRRR NetCDF missing time coordinate; dims={dict(ds.dims)}")
        times = ds[time_dim].values

        def _get_var(names: Sequence[str], t_idx: int) -> NDArray[np.float64] | None:
            for nm in names:
                if nm in ds.data_vars:
                    return np.asarray(ds[nm].isel({time_dim: t_idx}).values, dtype=np.float64)
            return None

        hrrr_by_time: dict[str, dict[str, NDArray[np.float64]]] = {}
        for idx, t_val in enumerate(times):
            ts_iso = normalize_iso_utc(t_val)
            u10 = _get_var(("u10", "u10m", "U10", "10u"), idx)
            v10 = _get_var(("v10", "v10m", "V10", "10v"), idx)
            wspd = _get_var(("wind_speed_10m", "wind_ms", "wspd10", "ws10"), idx)
            if wspd is None and u10 is not None and v10 is not None:
                wspd = wind_speed_ms(u10, v10)
            t2m = _get_var(("t2m", "T2", "2t", "t2m_k"), idx)
            if t2m is not None and float(np.nanmedian(t2m)) < 150.0:
                t2m_k = t2m + KELVIN_OFFSET
            else:
                t2m_k = t2m
            rh = _get_var(("r2", "rh", "rh_pct", "RH2"), idx)
            if rh is None and t2m_k is not None:
                d2m = _get_var(("d2m", "2d", "d2m_k"), idx)
                if d2m is not None:
                    d2m_k = d2m + KELVIN_OFFSET if float(np.nanmedian(d2m)) < 150.0 else d2m
                    rh = relative_humidity_from_dewpoint(t2m_k, d2m_k)

            entry: dict[str, NDArray[np.float64]] = {}
            if u10 is not None:
                entry["u10m"] = u10
            if v10 is not None:
                entry["v10m"] = v10
            if wspd is not None:
                entry["wind_ms"] = wspd
            if t2m_k is not None:
                entry["t2m_c"] = t2m_k - KELVIN_OFFSET
            if rh is not None:
                entry["rh_pct"] = np.clip(rh, 0.5, 100.0)
            if t2m_k is not None and rh is not None:
                entry["vpd_kpa"] = vapor_pressure_deficit_kpa(t2m_k, entry["rh_pct"])
            if wspd is not None and t2m_k is not None and rh is not None:
                entry["ffwi"] = fosberg_fire_weather_index(wspd, t2m_k, entry["rh_pct"])
            hrrr_by_time[ts_iso] = entry

        return hrrr_by_time, lat_2d, lon_2d
    finally:
        ds.close()


def load_wirc_dfmc_nc(
    path: Path,
    *,
    coords_path: Path | None = None,
    target_timestamps: Sequence[str] | None = None,
) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64], NDArray[np.float64]]:
    """Load SJSU WIRC 10-hr DFMC NetCDF (clipped `czu_wirc_dfmc_2020_08.nc` or raw `fmrp_2020_08.nc`).

    Returns ``(wirc_10h_by_time, lat_2d, lon_2d)`` with 10-hr DFMC expressed in percent (%).
    """
    import xarray as xr

    ds = xr.open_dataset(path)
    coords_ds = xr.open_dataset(coords_path) if (coords_path is not None and coords_path.is_file()) else None
    try:
        lat_arr = None
        lon_arr = None
        for src in (ds, coords_ds):
            if src is None:
                continue
            for lk in ("XLAT", "lat", "latitude"):
                if lk in src or lk in src.coords:
                    lat_arr = np.asarray(src[lk].values, dtype=np.float64)
                    break
            for lk in ("XLONG", "lon", "longitude"):
                if lk in src or lk in src.coords:
                    lon_arr = _normalize_lon_180(np.asarray(src[lk].values, dtype=np.float64))
                    break
            if lat_arr is not None and lon_arr is not None:
                break
        if lat_arr is None or lon_arr is None:
            raise ValueError(f"WIRC DFMC NetCDF missing XLAT/XLONG or lat/lon coordinates in {path}")
        if lat_arr.ndim == 3:
            lat_arr = lat_arr[0]
        if lon_arr.ndim == 3:
            lon_arr = lon_arr[0]
        if lat_arr.ndim == 1 and lon_arr.ndim == 1:
            lon_2d, lat_2d = np.meshgrid(lon_arr, lat_arr)
        else:
            lat_2d, lon_2d = lat_arr, lon_arr

        # Locate 10-hr DFMC variable (SJSU WIRC uses `10h_FM`; also handle generic schemas)
        var_10h = None
        for cand in ("10h_FM", "dfmc_10h", "fmc_10h", "fm10", "FM10", "FMC_10H", "mc10", "f10", "ten_hr"):
            if cand in ds.data_vars:
                var_10h = ds[cand]
                break
        if var_10h is None:
            for cand in ("FMC_G", "fmc_g", "dfmc", "DFMC", "fmc"):
                if cand in ds.data_vars:
                    da = ds[cand]
                    if da.ndim == 4:
                        # Standard WRF-SFIRE fuel_moisture_classes_stag: 0=1h, 1=10h, 2=100h, 3=1000h
                        class_dim = [d for d in da.dims if d not in ("time", "Time", "south_north", "west_east", "y", "x", "lat", "lon")]
                        if class_dim:
                            var_10h = da.isel({class_dim[0]: 1})
                        else:
                            var_10h = da[:, 1, :, :]
                    else:
                        var_10h = da
                    break
        if var_10h is None:
            raise ValueError(f"Could not identify 10-hr DFMC variable in {path}; vars={list(ds.data_vars)}")

        time_dim = var_10h.dims[0]
        if time_dim in ds.coords:
            raw_times = ds[time_dim].values
        elif "Times" in ds:
            t_vals = ds["Times"].values
            if np.issubdtype(t_vals.dtype, np.integer) or np.issubdtype(t_vals.dtype, np.floating):
                # SJSU WIRC `fmrp_2020_08.nc` stores `Times` as hours since 2000-01-01 00:00 UTC
                origin = pd.Timestamp("2000-01-01T00:00:00Z")
                raw_times = [origin + pd.Timedelta(hours=float(h)) for h in t_vals]
            elif np.issubdtype(t_vals.dtype, np.datetime64):
                raw_times = t_vals
            else:
                raw_times = [
                    (b.decode("utf-8") if isinstance(b, bytes) else str(b)).replace("_", "T") + "Z"
                    for b in t_vals
                ]
        else:
            # Hourly index starting 2020-08-01T00:00:00Z
            raw_times = pd.date_range("2020-08-01T00:00:00Z", periods=var_10h.shape[0], freq="1h")

        target_set = {normalize_iso_utc(t) for t in target_timestamps} if target_timestamps else None
        out: dict[str, NDArray[np.float64]] = {}
        for idx, t_val in enumerate(raw_times):
            ts_iso = normalize_iso_utc(t_val)
            if target_set is not None and ts_iso not in target_set:
                continue
            vals = np.asarray(var_10h.isel({time_dim: idx}).values, dtype=np.float64)
            # WIRC WRF-SFIRE stores DFMC as fraction (0.04..0.30) or percent (4..30); normalize to %
            med = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else np.nan
            if np.isfinite(med) and med <= 1.0:
                vals = vals * 100.0
            vals = np.where((vals > 0.0) & (vals < 100.0), vals, np.nan)
            out[ts_iso] = vals

        return out, lat_2d, lon_2d
    finally:
        ds.close()
        if coords_ds is not None:
            coords_ds.close()
