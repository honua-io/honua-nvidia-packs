"""H5 Pure Pre-Fire Predictive Hindcast (ZERO post-fire pixels or features!).

Evaluates strictly pre-fire vulnerability & extreme burn-severity prediction on the
2020 CZU Lightning Complex under the exact same 1 km UTM spatial-block 5-fold CV
(`seed=42`, 1,000-iteration paired block-bootstrap 95% CIs, exact DeLong p-values):

  - **H5a (Pre-Fire Structure Vulnerability, CAL FIRE DINS N≈4,622):**
    Predicts `Destroyed` vs. `No Damage` using ONLY pre-Aug-16-2020 inputs:
      1. `h5a_baseline_landfire_topo_weather`: LANDFIRE LF2016 + 3DEP Terrain + WIRC Aug-16 DFMC + HRRR Fire Weather
      2. `h5a_plus_pre_s2_s1`: + Pre-Fire June-2020 Sentinel-2 + Pre-Fire Aug-13 Sentinel-1 SAR
      3. `h5a_plus_lidar_naip_clay`: + Apr-2020 2m LiDAR HAG + May-2020 0.6m NAIP Clay v1.5 Dual-Ring Defensible-Space Embeddings
      4. `h5a_full_prefire_clay_dofa` (when DOFA pre-fire embeddings present): + May-2020 0.6m DOFA-Large

  - **H5b (Pre-Fire Extreme Burn Severity Risk, USGS MTBS Class 4 across 85,839-acre burn scar):**
    Predicts `MTBS High Severity (Class 4)` vs. `Classes 1-3` across the burn footprint
    using ONLY pre-fire inputs (strict 1 km spatial-block 5-fold CV):
      1. `h5b_baseline_landfire_topo_weather`: LANDFIRE LF2016 + 3DEP + WIRC Aug-16 DFMC + HRRR Fire Weather
      2. `h5b_prefire_multimodal_lidar_s2_s1`: + Apr-2020 2m LiDAR HAG + Pre-Fire S2 + Pre-Fire S1 SAR

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer

from .fusion_model import (
    FoldPCA,
    FoldStandardScaler,
    _nested_calibrated_stack_fold,
    _has_sklearn,
    assign_stratified_spatial_folds,
    assert_spatial_folds_disjoint,
    compute_binary_metrics,
    compute_spatial_block_ids,
    fast_delong_auc_test,
    paired_block_bootstrap,
)


def compute_fosberg_fwi(temp_c: np.ndarray, rh_pct: np.ndarray, wind_ms: np.ndarray) -> np.ndarray:
    """Compute Fosberg Fire Weather Index (FFWI, 0-100+) from T(C), RH(%), and 10 m wind(m/s)."""
    t_f = np.asarray(temp_c, dtype=np.float64) * 9.0 / 5.0 + 32.0
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 1.0, 100.0)
    u_mph = np.maximum(np.asarray(wind_ms, dtype=np.float64), 0.0) * 2.236936

    # Equilibrium moisture content (Simard / Fosberg 1978 piecewise formula)
    m = np.where(
        rh < 10.0,
        0.03229 + 0.281073 * rh - 0.000578 * rh * t_f,
        np.where(
            rh <= 50.0,
            2.22749 + 0.160107 * rh - 0.01478 * t_f,
            21.0606 + 0.005565 * (rh**2) - 0.00035 * rh * t_f - 0.483199 * rh,
        ),
    )
    m = np.clip(m, 0.5, 40.0)
    mr = m / 30.0
    eta = 1.0 - 2.0 * mr + 1.5 * (mr**2) - 0.5 * (mr**3)
    ffwi = (eta * np.sqrt(1.0 + u_mph * u_mph)) / 0.3002
    return np.clip(ffwi, 0.0, 150.0).astype(np.float32)


def sample_wirc_dfmc_points(
    lons: np.ndarray,
    lats: np.ndarray,
    wirc_nc_path: Path | None,
    *,
    band_index_1based: int = 361,  # 2020-08-16T00:00Z (pre-ignition!)
) -> dict[str, np.ndarray]:
    """Sample SJSU WIRC `czu_wirc_dfmc_2020_08.nc` 1h/10h/100h/1000h DFMC via GDAL NetCDF."""
    n = len(lons)
    zeros = {k: np.zeros(n, dtype=np.float32) for k in ("wirc_1h_fm", "wirc_10h_fm", "wirc_100h_fm", "wirc_1000h_fm")}
    if wirc_nc_path is None or not Path(wirc_nc_path).is_file():
        return zeros

    p_str = str(wirc_nc_path)
    try:
        with rasterio.open(f'NETCDF:"{p_str}":XLAT') as s_lat, rasterio.open(
            f'NETCDF:"{p_str}":XLONG'
        ) as s_lon:
            glat = s_lat.read(1).astype(np.float64)
            glon = s_lon.read(1).astype(np.float64)
    except Exception:
        return zeros

    # Fast vectorized nearest-neighbor lookup in 2 km WIRC curvilinear grid
    flat_lat = glat.ravel()
    flat_lon = glon.ravel()
    cos_lat = float(np.cos(np.radians(37.15)))
    try:
        from scipy.spatial import cKDTree  # type: ignore[import-not-found]

        tree = cKDTree(np.column_stack([flat_lat, flat_lon * cos_lat]))
        _, nn_idx = tree.query(np.column_stack([lats, lons * cos_lat]), k=1)
        nn_idx = np.asarray(nn_idx, dtype=np.int64)
    except ImportError:
        nn_idx = np.empty(n, dtype=np.int64)
        for i in range(n):
            d2 = (flat_lat - lats[i]) ** 2 + ((flat_lon - lons[i]) * cos_lat) ** 2
            nn_idx[i] = int(np.argmin(d2))

    out = dict(zeros)
    for var_name, key in (
        ("1h_FM", "wirc_1h_fm"),
        ("10h_FM", "wirc_10h_fm"),
        ("100h_FM", "wirc_100h_fm"),
        ("1000h_FM", "wirc_1000h_fm"),
    ):
        try:
            with rasterio.open(f'NETCDF:"{p_str}":{var_name}') as ds:
                b_idx = min(max(1, band_index_1based), ds.count)
                arr = ds.read(b_idx).astype(np.float32).ravel()
                vals = arr[nn_idx]
                vals = np.where((vals < -10.0) | (~np.isfinite(vals)), np.nan, vals)
                med = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else 0.05
                out[key] = np.nan_to_num(vals, nan=med).astype(np.float32)
        except Exception:
            continue
    return out


def sample_hrrr_weather_points(
    lons: np.ndarray,
    lats: np.ndarray,
    hrrr_nc_path: Path | None,
) -> dict[str, np.ndarray]:
    """Sample NOAA HRRR Aug 18-19 peak fire-weather (`wind_speed_10m`, `gust`, `t2m`, `r2`, `ffwi`)."""
    n = len(lons)
    zeros = {
        k: np.zeros(n, dtype=np.float32)
        for k in ("hrrr_wind_ms", "hrrr_gust_ms", "hrrr_t2m_c", "hrrr_rh_pct", "hrrr_ffwi")
    }
    if hrrr_nc_path is None or not Path(hrrr_nc_path).is_file():
        return zeros

    p_str = str(hrrr_nc_path)
    try:
        with rasterio.open(f'NETCDF:"{p_str}":lat') as s_lat, rasterio.open(
            f'NETCDF:"{p_str}":lon'
        ) as s_lon:
            glat = s_lat.read(1).astype(np.float64)
            glon = s_lon.read(1).astype(np.float64)
            # Normalize 0..360 longitudes to -180..180 if needed
            glon = np.where(glon > 180.0, glon - 360.0, glon)
    except Exception:
        return zeros

    flat_lat = glat.ravel()
    flat_lon = glon.ravel()
    cos_lat = float(np.cos(np.radians(37.15)))
    try:
        from scipy.spatial import cKDTree  # type: ignore[import-not-found]

        tree = cKDTree(np.column_stack([flat_lat, flat_lon * cos_lat]))
        _, nn_idx = tree.query(np.column_stack([lats, lons * cos_lat]), k=1)
        nn_idx = np.asarray(nn_idx, dtype=np.int64)
    except ImportError:
        nn_idx = np.empty(n, dtype=np.int64)
        for i in range(n):
            d2 = (flat_lat - lats[i]) ** 2 + ((flat_lon - lons[i]) * cos_lat) ** 2
            nn_idx[i] = int(np.argmin(d2))

    # Peak blow-up timestamps in `czu_hrrr_norcal_202008.nc`: bands 3,4,5 (Aug 18 00Z, Aug 19 00Z/12Z)
    def _read_agg(var_name: str, agg: str = "mean") -> np.ndarray:
        with rasterio.open(f'NETCDF:"{p_str}":{var_name}') as ds:
            bands = [b for b in (3, 4, 5) if b <= ds.count] or [1]
            stack = np.stack([ds.read(b).astype(np.float32) for b in bands], axis=0)
            if agg == "max":
                reduced = np.nanmax(stack, axis=0)
            elif agg == "min":
                reduced = np.nanmin(stack, axis=0)
            else:
                reduced = np.nanmean(stack, axis=0)
            return reduced.ravel()[nn_idx].astype(np.float32)

    try:
        wind = _read_agg("wind_speed_10m", "max")
        gust = _read_agg("gust", "max")
        t2m_k = _read_agg("t2m", "max")
        t2m_c = np.where(t2m_k > 150.0, t2m_k - 273.15, t2m_k).astype(np.float32)
        rh = np.clip(_read_agg("r2", "min"), 1.0, 100.0).astype(np.float32)
        ffwi = compute_fosberg_fwi(t2m_c, rh, wind)
        return {
            "hrrr_wind_ms": wind,
            "hrrr_gust_ms": gust,
            "hrrr_t2m_c": t2m_c,
            "hrrr_rh_pct": rh,
            "hrrr_ffwi": ffwi,
        }
    except Exception:
        return zeros


@dataclass
class H5PrefireStructureBundle:
    """Strictly pre-fire structure features (ZERO post-fire pixels or deltas!)."""

    lons: np.ndarray
    lats: np.ndarray
    block_ids: np.ndarray
    spatial_folds: np.ndarray
    label_destroyed: np.ndarray
    # Conventional: LANDFIRE + 3DEP + WIRC DFMC + HRRR Fire Weather
    elevation_m: np.ndarray
    slope_deg: np.ndarray
    aspect_sin: np.ndarray
    aspect_cos: np.ndarray
    tpi_90m: np.ndarray
    lf_fbfm40: np.ndarray
    lf_cc: np.ndarray
    lf_cbd: np.ndarray
    lf_ch: np.ndarray
    wirc_1h_fm: np.ndarray
    wirc_10h_fm: np.ndarray
    wirc_100h_fm: np.ndarray
    wirc_1000h_fm: np.ndarray
    hrrr_wind_ms: np.ndarray
    hrrr_gust_ms: np.ndarray
    hrrr_t2m_c: np.ndarray
    hrrr_rh_pct: np.ndarray
    hrrr_ffwi: np.ndarray
    # Pre-fire Satellite (June 2020 S2 + Aug 13 2020 S1)
    pre_ndvi: np.ndarray
    pre_vh_db: np.ndarray
    # Frontier Pre-Fire 3D Canopy & 0.6 m NAIP Defensible-Space Embeddings (Apr/May 2020 ONLY!)
    lidar_hag_m: np.ndarray
    lidar_hag_ring_m: np.ndarray
    emb_naip_roof_pre: np.ndarray  # (N, 1024) May 27, 2020 ONLY
    emb_naip_ring_pre: np.ndarray  # (N, 1024) May 27, 2020 ONLY
    emb_naip_nbhd_pre: np.ndarray | None = None  # (N, 1024) May 27, 2020 ONLY
    dofa_emb_roof_pre: np.ndarray | None = None  # (N, 1024) May 27, 2020 ONLY


def _compute_top_decile_capture(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Fraction of actually destroyed structures captured in top 20% and top 30% pre-fire risk tiers."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n_pos = max(1, int(np.sum(y == 1)))
    order = np.argsort(-p, kind="mergesort")
    y_ord = y[order]
    n = len(y)
    k20 = max(1, int(round(0.20 * n)))
    k30 = max(1, int(round(0.30 * n)))
    c20 = float(np.sum(y_ord[:k20] == 1)) / n_pos
    c30 = float(np.sum(y_ord[:k30] == 1)) / n_pos
    return {
        "top_20pct_destroyed_capture": round(c20, 4),
        "top_20pct_lift": round(c20 / 0.20, 3),
        "top_30pct_destroyed_capture": round(c30, 4),
        "top_30pct_lift": round(c30 / 0.30, 3),
    }


def run_h5a_prefire_structure_hindcast(
    bundle: H5PrefireStructureBundle,
    *,
    subset_mask: np.ndarray | None = None,
    block_size_override_m: float | None = None,
    xs_utm: np.ndarray | None = None,
    ys_utm: np.ndarray | None = None,
    include_event_weather: bool = False,
    seed: int = 42,
    n_bootstrap: int = 1000,
    use_sklearn: bool = True,
) -> dict[str, Any]:
    """Run H5a structure vulnerability hindcast (spatial-block 5-fold CV).

    When `include_event_weather=False` (default), uses STRICTLY pre-ignition inputs
    (`<= 2020-08-16T00:00Z`, ZERO Aug 18-19 HRRR event weather and ZERO post-fire pixels!).
    When `include_event_weather=True`, adds Aug 18-19 HRRR blow-up weather and explicitly
    tags the run as `event_weather_conditioned_not_pre_ignition`.
    """
    if block_size_override_m is not None and xs_utm is not None and ys_utm is not None:
        eff_blocks = compute_spatial_block_ids(xs_utm, ys_utm, block_size_m=block_size_override_m)
        eff_folds = assign_stratified_spatial_folds(
            eff_blocks, bundle.label_destroyed, n_splits=5, seed=seed
        )
    else:
        eff_blocks = bundle.block_ids
        eff_folds = bundle.spatial_folds

    assert_spatial_folds_disjoint(eff_blocks, eff_folds)
    valid_mask = np.isin(bundle.label_destroyed, (0, 1))
    if subset_mask is not None:
        valid_mask &= np.asarray(subset_mask, dtype=bool)
    labeled_idx = np.flatnonzero(valid_mask)
    y_lab = bundle.label_destroyed[labeled_idx].astype(np.int64)
    blocks_lab = eff_blocks[labeled_idx]
    folds_lab = eff_folds[labeled_idx].astype(np.int64)
    if len(labeled_idx) < 40 or int(np.sum(y_lab == 1)) < 10 or int(np.sum(y_lab == 0)) < 10:
        return {"available": False, "n_labeled_structures": int(len(labeled_idx))}
    # Re-stratify folds strictly on the subset if any fold lost a class
    if any(
        (int(np.sum(y_lab[folds_lab == f] == 1)) == 0 or int(np.sum(y_lab[folds_lab == f] == 0)) == 0)
        for f in set(folds_lab.tolist())
    ):
        sub_blocks = blocks_lab
        if len(set(str(b) for b in sub_blocks)) >= 5:
            folds_lab = assign_stratified_spatial_folds(sub_blocks, y_lab, n_splits=5, seed=seed)
    unique_folds = sorted(int(f) for f in set(folds_lab.tolist()))
    sklearn_active = bool(use_sklearn and _has_sklearn())

    base_cols = [
        bundle.elevation_m,
        bundle.slope_deg,
        bundle.aspect_sin,
        bundle.aspect_cos,
        bundle.tpi_90m,
        bundle.lf_fbfm40,
        bundle.lf_cc,
        bundle.lf_cbd,
        bundle.lf_ch,
        bundle.wirc_1h_fm,
        bundle.wirc_10h_fm,
        bundle.wirc_100h_fm,
        bundle.wirc_1000h_fm,
    ]
    if include_event_weather:
        base_cols.extend(
            [
                bundle.hrrr_wind_ms,
                bundle.hrrr_gust_ms,
                bundle.hrrr_t2m_c,
                bundle.hrrr_rh_pct,
                bundle.hrrr_ffwi,
            ]
        )
    base_mat = np.column_stack(base_cols).astype(np.float32)

    s2_s1_mat = np.column_stack([bundle.pre_ndvi, bundle.pre_vh_db]).astype(np.float32)
    lidar_mat = np.column_stack(
        [
            bundle.lidar_hag_m,
            bundle.lidar_hag_ring_m,
            bundle.lidar_hag_ring_m - bundle.lidar_hag_m,
        ]
    ).astype(np.float32)

    has_dofa = bundle.dofa_emb_roof_pre is not None
    arms = [
        "h5a_baseline_landfire_topo_weather",
        "h5a_plus_pre_s2_s1",
        "h5a_plus_lidar_naip_clay",
    ]
    if has_dofa:
        arms.append("h5a_full_prefire_clay_dofa")

    arm_labels = {
        "h5a_baseline_landfire_topo_weather": "H5a Arm 1: Pre-Fire Baseline (LANDFIRE LF2016 + 3DEP + WIRC Aug-16 DFMC + HRRR Weather)",
        "h5a_plus_pre_s2_s1": "H5a Arm 2: + Pre-Fire June-2020 Sentinel-2 + Aug-13 Sentinel-1 SAR",
        "h5a_plus_lidar_naip_clay": "H5a Arm 3: + Apr-2020 2m LiDAR HAG + May-2020 0.6m NAIP Clay v1.5 Dual-Ring Defensible Space",
        "h5a_full_prefire_clay_dofa": "H5a Arm 4: Full Pre-Fire Multi-FM (Clay v1.5 + DOFA-Large + LiDAR HAG + LANDFIRE + WIRC + HRRR)",
    }

    oof_probs: dict[str, np.ndarray] = {k: np.zeros(len(labeled_idx), dtype=np.float64) for k in arms}
    fold_thrs: dict[str, list[float]] = {k: [] for k in arms}

    for fold_id in unique_folds:
        val_loc = np.flatnonzero(folds_lab == fold_id)
        tr_loc = np.flatnonzero(folds_lab != fold_id)
        tr_glob = labeled_idx[tr_loc]
        val_glob = labeled_idx[val_loc]
        y_tr = bundle.label_destroyed[tr_glob].astype(np.int64)
        b_tr = bundle.block_ids[tr_glob]

        # Fit strictly training-fold PCA on May-2020 PRE-FIRE ONLY NAIP Clay & DOFA embeddings!
        roof_pca = FoldPCA(n_components=24).fit(bundle.emb_naip_roof_pre[tr_glob])
        ring_pca = FoldPCA(n_components=16).fit(bundle.emb_naip_ring_pre[tr_glob])
        rp_tr, rp_val = roof_pca.transform(bundle.emb_naip_roof_pre[tr_glob]), roof_pca.transform(
            bundle.emb_naip_roof_pre[val_glob]
        )
        rg_tr, rg_val = ring_pca.transform(bundle.emb_naip_ring_pre[tr_glob]), ring_pca.transform(
            bundle.emb_naip_ring_pre[val_glob]
        )
        if bundle.emb_naip_nbhd_pre is not None:
            nb_pca = FoldPCA(n_components=8).fit(bundle.emb_naip_nbhd_pre[tr_glob])
            nb_tr = nb_pca.transform(bundle.emb_naip_nbhd_pre[tr_glob])
            nb_val = nb_pca.transform(bundle.emb_naip_nbhd_pre[val_glob])
        else:
            nb_tr = np.zeros((len(tr_glob), 0), dtype=np.float32)
            nb_val = np.zeros((len(val_glob), 0), dtype=np.float32)

        def _eval_arm(arm_key: str, x_tr_raw: np.ndarray, x_val_raw: np.ndarray, s_off: int) -> None:
            sc = FoldStandardScaler().fit(x_tr_raw)
            x_tr = sc.transform(x_tr_raw)
            x_val = sc.transform(x_val_raw)
            p_val, _, _, _, _, opt_thr, _, _, _ = _nested_calibrated_stack_fold(
                x_tr, y_tr, b_tr, x_val, seed=seed + fold_id * 19 + s_off, use_sklearn=sklearn_active
            )
            oof_probs[arm_key][val_loc] = p_val
            fold_thrs[arm_key].append(opt_thr)

        _eval_arm("h5a_baseline_landfire_topo_weather", base_mat[tr_glob], base_mat[val_glob], 1)
        _eval_arm(
            "h5a_plus_pre_s2_s1",
            np.hstack([base_mat[tr_glob], s2_s1_mat[tr_glob]]),
            np.hstack([base_mat[val_glob], s2_s1_mat[val_glob]]),
            2,
        )
        clay_tr = np.hstack([base_mat[tr_glob], s2_s1_mat[tr_glob], lidar_mat[tr_glob], rp_tr, rg_tr, nb_tr])
        clay_val = np.hstack(
            [base_mat[val_glob], s2_s1_mat[val_glob], lidar_mat[val_glob], rp_val, rg_val, nb_val]
        )
        _eval_arm("h5a_plus_lidar_naip_clay", clay_tr, clay_val, 3)

        if has_dofa and bundle.dofa_emb_roof_pre is not None:
            dp = FoldPCA(n_components=16).fit(bundle.dofa_emb_roof_pre[tr_glob])
            dp_tr = dp.transform(bundle.dofa_emb_roof_pre[tr_glob])
            dp_val = dp.transform(bundle.dofa_emb_roof_pre[val_glob])
            _eval_arm(
                "h5a_full_prefire_clay_dofa",
                np.hstack([clay_tr, dp_tr]),
                np.hstack([clay_val, dp_val]),
                4,
            )

    thrs = {k: float(np.median(fold_thrs[k])) for k in arms}
    base_key = "h5a_baseline_landfire_topo_weather"
    arms_out: dict[str, Any] = {}
    for k in arms:
        m = compute_binary_metrics(y_lab, oof_probs[k], threshold=thrs[k])
        boot = paired_block_bootstrap(
            y_lab,
            oof_probs[k],
            oof_probs[base_key],
            blocks_lab,
            thr_arm=thrs[k],
            thr_base=thrs[base_key],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        # Rename comparison keys cleanly for pre-fire baseline
        m["label"] = arm_labels[k]
        m["bootstrap_vs_prefire_baseline"] = {
            "n_bootstrap": boot["n_bootstrap"],
            "n_spatial_blocks": boot["n_spatial_blocks"],
            "roc_auc_ci95": boot["roc_auc_ci95"],
            "pr_auc_ci95": boot["pr_auc_ci95"],
            "f1_ci95": boot["f1_ci95"],
            "brier_ci95": boot["brier_ci95"],
            "delta_roc_auc_vs_baseline": boot["delta_roc_auc_vs_dnbr"],
            "delta_roc_auc_ci95": boot["delta_roc_auc_ci95"],
            "p_value_roc_auc_vs_baseline": boot["p_value_roc_auc_vs_dnbr"],
            "delta_pr_auc_vs_baseline": boot["delta_pr_auc_vs_dnbr"],
            "p_value_pr_auc_vs_baseline": boot["p_value_pr_auc_vs_dnbr"],
        }
        m["delong_vs_prefire_baseline"] = fast_delong_auc_test(y_lab, oof_probs[k], oof_probs[base_key])
        m["risk_triage_capture"] = _compute_top_decile_capture(y_lab, oof_probs[k])
        arms_out[k] = m

    return {
        "available": True,
        "hypothesis": (
            "H5a — Event-Weather-Conditioned Structure Vulnerability Hindcast (+ Aug 18-19 HRRR, non-pre-ignition)"
            if include_event_weather
            else "H5a — Pure Pre-Ignition Structure Vulnerability Hindcast (<= Aug 16 00Z, ZERO event-weather / post-fire features)"
        ),
        "strict_pre_ignition_only": not include_event_weather,
        "includes_aug18_19_event_hrrr": bool(include_event_weather),
        "block_size_m": float(block_size_override_m or 1000.0),
        "n_labeled_structures": int(len(y_lab)),
        "n_destroyed": int(np.sum(y_lab == 1)),
        "n_spatial_blocks": len(set(str(b) for b in blocks_lab)),
        "arms": arms_out,
    }


def run_h5b_prefire_mtbs_high_severity_hindcast(
    *,
    mtbs_severity_path: Path,
    dem_path: Path | None,
    canopy_height_path: Path | None,
    landfire_path: Path | None,
    wirc_nc_path: Path | None,
    hrrr_nc_path: Path | None,
    grid_pre_ndvi: np.ndarray | None = None,
    grid_pre_vh_db: np.ndarray | None = None,
    grid_transform: Any = None,
    grid_crs: str = "EPSG:32610",
    stride_px: int = 4,  # 4 * 30 m = 120 m sample spacing -> ~24,000 burn-scar points across ~350 1km blocks
    include_event_weather: bool = False,
    seed: int = 42,
    n_bootstrap: int = 1000,
    use_sklearn: bool = True,
) -> dict[str, Any]:
    """Run H5b strictly pre-fire hindcast predicting USGS MTBS High Severity (Class 4) across CZU."""
    if not mtbs_severity_path.is_file():
        return {"available": False, "reason": "czu_mtbs_severity.tif not found"}

    with rasterio.open(mtbs_severity_path) as msrc:
        mtbs = msrc.read(1)
        mtbs_tf = msrc.transform
        mtbs_crs = str(msrc.crs)

    # Sample regular grid strictly inside official MTBS burn classes 1..4 (target: Class 4 = High Severity)
    rows_s, cols_s = np.mgrid[0 : mtbs.shape[0] : stride_px, 0 : mtbs.shape[1] : stride_px]
    rr = rows_s.ravel()
    cc = cols_s.ravel()
    cls_vals = mtbs[rr, cc]
    in_burn = np.isin(cls_vals, (1, 2, 3, 4))
    rr = rr[in_burn]
    cc = cc[in_burn]
    y_high = (cls_vals[in_burn] == 4).astype(np.int64)
    if len(y_high) < 100 or int(np.sum(y_high == 1)) < 20:
        return {"available": False, "reason": "Insufficient MTBS Class 4 pixels"}

    xs, ys = rasterio.transform.xy(mtbs_tf, rr, cc)
    xs_utm = np.asarray(xs, dtype=np.float64)
    ys_utm = np.asarray(ys, dtype=np.float64)
    if mtbs_crs != "EPSG:32610":
        to_utm = Transformer.from_crs(mtbs_crs, "EPSG:32610", always_xy=True)
        xs_utm, ys_utm = to_utm.transform(xs_utm, ys_utm)

    to_wgs = Transformer.from_crs("EPSG:32610", "EPSG:4326", always_xy=True)
    lons, lats = to_wgs.transform(xs_utm, ys_utm)

    block_ids = compute_spatial_block_ids(xs_utm, ys_utm, block_size_m=1000.0)
    folds = assign_stratified_spatial_folds(block_ids, y_high, n_splits=5, seed=seed)
    assert_spatial_folds_disjoint(block_ids, folds)
    n = len(y_high)

    def _sample_tif(path: Path | None, band: int = 1) -> np.ndarray:
        if path is None or not Path(path).is_file():
            return np.zeros(n, dtype=np.float32)
        with rasterio.open(path) as src:
            tf = Transformer.from_crs("EPSG:32610", src.crs, always_xy=True)
            sx, sy = tf.transform(xs_utm, ys_utm)
            vals = np.array([v[band - 1] for v in src.sample(zip(sx, sy))], dtype=np.float32)
            nd = src.nodata
            if nd is not None:
                vals = np.where(np.isclose(vals, float(nd)), 0.0, vals)
            return np.where(vals < -1000.0, 0.0, np.nan_to_num(vals, nan=0.0)).astype(np.float32)

    # 3DEP DEM elevation + local Horn slope/aspect/TPI via 30m finite differences
    elev = _sample_tif(dem_path, 1)
    if dem_path is not None and Path(dem_path).is_file():
        from .features_s2_sar_dem import compute_terrain_derivatives

        with rasterio.open(dem_path) as dsrc:
            dem_arr = dsrc.read(1).astype(np.float32)
            res_d = abs(float(dsrc.transform.a))
            slp_g, asin_g, acos_g, tpi_g = compute_terrain_derivatives(dem_arr, res_m=res_d)
            dr, dc = rasterio.transform.rowcol(dsrc.transform, xs_utm, ys_utm, op=round)
            dr = np.clip(np.asarray(dr, dtype=np.int64), 0, dem_arr.shape[0] - 1)
            dc = np.clip(np.asarray(dc, dtype=np.int64), 0, dem_arr.shape[1] - 1)
            slope_deg = slp_g[dr, dc]
            aspect_sin = asin_g[dr, dc]
            aspect_cos = acos_g[dr, dc]
            tpi_90m = tpi_g[dr, dc]
    else:
        slope_deg = aspect_sin = aspect_cos = tpi_90m = np.zeros(n, dtype=np.float32)

    # LANDFIRE LF2016 6 bands (FBFM40, CBD, CBH, CC, CH, EVT)
    lf_cols = []
    if landfire_path is not None and Path(landfire_path).is_file():
        with rasterio.open(landfire_path) as lsrc:
            tf = Transformer.from_crs("EPSG:32610", lsrc.crs, always_xy=True)
            sx, sy = tf.transform(xs_utm, ys_utm)
            samps = np.array(list(lsrc.sample(zip(sx, sy))), dtype=np.float32)
            samps = np.where(samps < -100.0, 0.0, np.nan_to_num(samps, nan=0.0))
            lf_cols = [samps[:, j] for j in range(min(6, samps.shape[1]))]
    if not lf_cols:
        lf_cols = [np.zeros(n, dtype=np.float32) for _ in range(6)]

    # WIRC Aug 16 pre-ignition DFMC + HRRR Aug 18-19 peak fire weather
    wirc = sample_wirc_dfmc_points(lons, lats, wirc_nc_path, band_index_1based=361)
    hrrr = sample_hrrr_weather_points(lons, lats, hrrr_nc_path)

    # April-2020 2m LiDAR HAG Canopy Height + Pre-fire S2 NDVI + Pre-fire S1 VH
    lidar_hag = _sample_tif(canopy_height_path, 1)
    if grid_pre_ndvi is not None and grid_transform is not None:
        gr, gc = rasterio.transform.rowcol(grid_transform, xs_utm, ys_utm, op=round)
        gr = np.clip(np.asarray(gr, dtype=np.int64), 0, grid_pre_ndvi.shape[0] - 1)
        gc = np.clip(np.asarray(gc, dtype=np.int64), 0, grid_pre_ndvi.shape[1] - 1)
        pre_ndvi = grid_pre_ndvi[gr, gc].astype(np.float32)
        pre_vh = (
            grid_pre_vh_db[gr, gc].astype(np.float32)
            if grid_pre_vh_db is not None
            else np.full(n, -18.0, dtype=np.float32)
        )
    else:
        pre_ndvi = np.zeros(n, dtype=np.float32)
        pre_vh = np.full(n, -18.0, dtype=np.float32)

    x_base_cols = [
        elev,
        slope_deg,
        aspect_sin,
        aspect_cos,
        tpi_90m,
        *lf_cols,
        wirc["wirc_1h_fm"],
        wirc["wirc_10h_fm"],
        wirc["wirc_100h_fm"],
        wirc["wirc_1000h_fm"],
    ]
    if include_event_weather:
        x_base_cols.extend(
            [
                hrrr["hrrr_wind_ms"],
                hrrr["hrrr_gust_ms"],
                hrrr["hrrr_t2m_c"],
                hrrr["hrrr_rh_pct"],
                hrrr["hrrr_ffwi"],
            ]
        )
    x_base = np.column_stack(x_base_cols).astype(np.float32)

    x_multi = np.column_stack([x_base, lidar_hag, pre_ndvi, pre_vh]).astype(np.float32)

    sklearn_active = bool(use_sklearn and _has_sklearn())
    arms = ("h5b_baseline_landfire_topo_weather", "h5b_prefire_multimodal_lidar_s2_s1")
    arm_labels = {
        "h5b_baseline_landfire_topo_weather": "H5b Arm 1: Pre-Fire Baseline (LANDFIRE LF2016 + 3DEP + WIRC Aug-16 DFMC + HRRR Weather)",
        "h5b_prefire_multimodal_lidar_s2_s1": "H5b Arm 2: + Apr-2020 2m LiDAR HAG + Pre-Fire June-2020 S2 NDVI + Aug-13 S1 SAR",
    }
    oof = {k: np.zeros(n, dtype=np.float64) for k in arms}
    thrs: dict[str, list[float]] = {k: [] for k in arms}

    for fold_id in range(5):
        val_m = folds == fold_id
        tr_m = ~val_m
        y_tr = y_high[tr_m]
        b_tr = block_ids[tr_m]
        for arm_k, x_full, off in (
            ("h5b_baseline_landfire_topo_weather", x_base, 11),
            ("h5b_prefire_multimodal_lidar_s2_s1", x_multi, 22),
        ):
            sc = FoldStandardScaler().fit(x_full[tr_m])
            p_val, _, _, _, _, thr, _, _, _ = _nested_calibrated_stack_fold(
                sc.transform(x_full[tr_m]),
                y_tr,
                b_tr,
                sc.transform(x_full[val_m]),
                seed=seed + fold_id * 23 + off,
                use_sklearn=sklearn_active,
            )
            oof[arm_k][val_m] = p_val
            thrs[arm_k].append(thr)

    med_thrs = {k: float(np.median(thrs[k])) for k in arms}
    base_k = "h5b_baseline_landfire_topo_weather"
    arms_out: dict[str, Any] = {}
    for k in arms:
        m = compute_binary_metrics(y_high, oof[k], threshold=med_thrs[k])
        boot = paired_block_bootstrap(
            y_high,
            oof[k],
            oof[base_k],
            block_ids,
            thr_arm=med_thrs[k],
            thr_base=med_thrs[base_k],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        m["label"] = arm_labels[k]
        m["bootstrap_vs_prefire_baseline"] = {
            "n_bootstrap": boot["n_bootstrap"],
            "n_spatial_blocks": boot["n_spatial_blocks"],
            "roc_auc_ci95": boot["roc_auc_ci95"],
            "pr_auc_ci95": boot["pr_auc_ci95"],
            "f1_ci95": boot["f1_ci95"],
            "brier_ci95": boot["brier_ci95"],
            "delta_roc_auc_vs_baseline": boot["delta_roc_auc_vs_dnbr"],
            "delta_roc_auc_ci95": boot["delta_roc_auc_ci95"],
            "p_value_roc_auc_vs_baseline": boot["p_value_roc_auc_vs_dnbr"],
        }
        m["delong_vs_prefire_baseline"] = fast_delong_auc_test(y_high, oof[k], oof[base_k])
        arms_out[k] = m

    return {
        "available": True,
        "hypothesis": (
            "H5b — Event-Weather-Conditioned Extreme Burn Severity Risk (MTBS Class 4, + Aug 18-19 HRRR)"
            if include_event_weather
            else "H5b — Pure Pre-Ignition Extreme Burn Severity Risk (MTBS Class 4, <= Aug 16 00Z ONLY)"
        ),
        "strict_pre_ignition_only": not include_event_weather,
        "includes_aug18_19_event_hrrr": bool(include_event_weather),
        "n_burn_scar_samples": int(n),
        "sample_spacing_m": int(stride_px * 30),
        "n_high_severity_class4": int(np.sum(y_high == 1)),
        "high_severity_rate": round(float(np.mean(y_high == 1)), 4),
        "n_spatial_blocks": len(set(str(b) for b in block_ids)),
        "arms": arms_out,
    }
