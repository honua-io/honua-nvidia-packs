"""Zero-parameter terrain roughness wind corrector, Winstral Sx shelter index, and SafeFoldPCA (RS-25).

Extracted from multi-fire Earth-2 CorrDiff / RAWS mountain wind verification
and cross-fire structure-loss modeling:
1. Zero-parameter LANDFIRE canopy roughness ``z0`` + ``10 m -> 6.1 m`` (20 ft
   RAWS anemometer) log-law wind scaling factor.
2. Winstral (2002) directional upwind ridge-sheltering index ``Sx`` (deg) and
   multi-scale Topographic Position Index (TPI) from projected DEM patches.
3. ``SafeFoldPCA``: deterministic ``float64`` covariance eigen-PCA immune to
   LAPACK ``gesdd`` SVD non-convergence on high-dimensional embeddings.

Apache-2.0. Pure NumPy implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Standard USFS/BLM RAWS anemometer mounting height: 20 ft = 6.096 m AGL.
RAWS_ANEMOMETER_HEIGHT_M = 6.096
MODEL_WIND_HEIGHT_M = 10.0


def canopy_roughness_and_loglaw_factor(
    canopy_height_m: float,
    *,
    raws_height_m: float = RAWS_ANEMOMETER_HEIGHT_M,
    model_height_m: float = MODEL_WIND_HEIGHT_M,
) -> tuple[float, float]:
    """Derive aerodynamic roughness ``z0`` (m) and ``10 m -> 6.1 m`` log-law wind scaling factor.

    Uses Brutsaert (1982) scaling ``z0 = clip(0.10 * CH, 0.03, 1.5)`` and an
    effective RAWS clearing displacement height ``d_eff = min(0.25 * CH, 2.0)``
    so the log denominator stays strictly positive below 6.1 m AGL.
    """
    ch = float(canopy_height_m) if np.isfinite(canopy_height_m) and canopy_height_m > 0.0 else 0.3
    z0 = float(np.clip(0.10 * ch, 0.03, 1.5))
    d_eff = float(np.clip(0.25 * ch, 0.0, min(2.0, raws_height_m - z0 - 0.5)))
    num = math.log(max((raws_height_m - d_eff) / z0, 1.05))
    den = math.log(max((model_height_m - d_eff) / z0, 1.15))
    factor = float(np.clip(num / den, 0.55, 0.98))
    return z0, factor


def apply_loglaw_wind_correction(
    wind_10m_ms: ArrayLike,
    canopy_height_m: ArrayLike,
    *,
    target_height_m: float = RAWS_ANEMOMETER_HEIGHT_M,
    model_height_m: float = MODEL_WIND_HEIGHT_M,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Apply zero-parameter LANDFIRE ``z0`` + ``10 m -> 6.1 m`` log-law wind reduction.

    Supports scalar or N-D array ``wind_10m_ms`` and ``canopy_height_m`` (broadcasted).
    Returns ``(corrected_wind_ms, z0_m, loglaw_factor)``.
    """
    w10 = np.asarray(wind_10m_ms, dtype=np.float64)
    ch_raw = np.asarray(canopy_height_m, dtype=np.float64)
    ch = np.where(np.isfinite(ch_raw) & (ch_raw > 0.0), ch_raw, 0.3)
    z0 = np.clip(0.10 * ch, 0.03, 1.5)
    d_cap = np.minimum(2.0, target_height_m - z0 - 0.5)
    d_eff = np.clip(0.25 * ch, 0.0, np.maximum(d_cap, 0.0))
    num = np.log(np.maximum((target_height_m - d_eff) / z0, 1.05))
    den = np.log(np.maximum((model_height_m - d_eff) / z0, 1.15))
    factor = np.clip(num / den, 0.55, 0.98)
    return w10 * factor, z0, factor


def compute_winstral_sx(
    dem_patch: NDArray[np.floating[Any]],
    pixel_size_m: float,
    *,
    center_row: float | None = None,
    center_col: float | None = None,
    n_az_bins: int = 72,
    upwind_min_m: float = 500.0,
    upwind_max_m: float = 3000.0,
    upwind_step_m: float = 50.0,
    sector_half_width_deg: float = 15.0,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute 360-deg directional Winstral (2002) upwind sheltering ``Sx`` (deg) and ridge height (m)."""
    dem = np.asarray(dem_patch, dtype=np.float64)
    if dem.ndim != 2 or dem.size < 9:
        raise ValueError(f"Expected 2-D DEM patch, got shape {dem.shape}")
    if pixel_size_m <= 0.0:
        raise ValueError("pixel_size_m must be positive")

    h, w = dem.shape
    r0 = float(center_row) if center_row is not None else 0.5 * (h - 1)
    c0 = float(center_col) if center_col is not None else 0.5 * (w - 1)
    ri = int(np.clip(round(r0), 0, h - 1))
    ci = int(np.clip(round(c0), 0, w - 1))

    finite = np.isfinite(dem)
    if not np.any(finite):
        raise ValueError("DEM patch has no finite values")
    dem_clean = np.where(finite, dem, float(np.nanmedian(dem)))
    z0_elev = float(dem_clean[ri, ci])

    radii = np.arange(upwind_min_m, upwind_max_m + 0.5 * upwind_step_m, upwind_step_m, dtype=np.float64)
    ray_offsets = (
        -sector_half_width_deg,
        -sector_half_width_deg / 3.0,
        0.0,
        sector_half_width_deg / 3.0,
        sector_half_width_deg,
    )
    az_grid = np.linspace(0.0, 360.0, n_az_bins, endpoint=False)
    sx_bins: list[float] = []
    rh_bins: list[float] = []

    for az in az_grid:
        ray_sx: list[float] = []
        ray_rh: list[float] = []
        for d_az in ray_offsets:
            ang_rad = math.radians((float(az) + d_az) % 360.0)
            cols_f = c0 + (radii * math.sin(ang_rad)) / pixel_size_m
            rows_f = r0 - (radii * math.cos(ang_rad)) / pixel_size_m
            valid = (rows_f >= 0.0) & (rows_f <= h - 1.0) & (cols_f >= 0.0) & (cols_f <= w - 1.0)
            if not np.any(valid):
                continue
            rv = rows_f[valid]
            cv = cols_f[valid]
            dv = radii[valid]
            r_lo = np.floor(rv).astype(np.int64)
            c_lo = np.floor(cv).astype(np.int64)
            r_hi = np.minimum(r_lo + 1, h - 1)
            c_hi = np.minimum(c_lo + 1, w - 1)
            fr = rv - r_lo
            fc = cv - c_lo
            z_ray = (
                (1.0 - fr) * (1.0 - fc) * dem_clean[r_lo, c_lo]
                + (1.0 - fr) * fc * dem_clean[r_lo, c_hi]
                + fr * (1.0 - fc) * dem_clean[r_hi, c_lo]
                + fr * fc * dem_clean[r_hi, c_hi]
            )
            dz = z_ray - z0_elev
            angles_deg = np.degrees(np.arctan2(dz, dv))
            ray_sx.append(float(np.max(angles_deg)))
            ray_rh.append(float(max(0.0, float(np.max(dz)))))
        sx_bins.append(float(np.mean(ray_sx)) if ray_sx else 0.0)
        rh_bins.append(float(np.mean(ray_rh)) if ray_rh else 0.0)

    return tuple(sx_bins), tuple(rh_bins)


@dataclass(frozen=True)
class StationTerrainProfile:
    """Static pre-event topographic & canopy characterization around one station."""

    station_id: str
    lat: float
    lon: float
    station_elev_m: float
    model_elev_3km_m: float
    elev_offset_m: float
    slope_deg: float
    aspect_deg: float
    tpi_100m: float
    tpi_500m: float
    tpi_2000m: float
    canopy_height_m: float
    z0_m: float
    loglaw_factor: float
    sx_by_az_deg: tuple[float, ...]
    ridge_height_by_az_m: tuple[float, ...]

    def upwind_sheltering(self, wind_dir_from_deg: float) -> tuple[float, float]:
        """Interpolate directional Winstral ``Sx`` (deg) and upwind ridge height (m) for a wind azimuth."""
        if not np.isfinite(wind_dir_from_deg) or not self.sx_by_az_deg:
            return 0.0, 0.0
        n_bins = len(self.sx_by_az_deg)
        step = 360.0 / float(n_bins)
        az = float(wind_dir_from_deg) % 360.0
        idx_f = az / step
        i0 = int(math.floor(idx_f)) % n_bins
        i1 = (i0 + 1) % n_bins
        frac = idx_f - math.floor(idx_f)
        sx = (1.0 - frac) * self.sx_by_az_deg[i0] + frac * self.sx_by_az_deg[i1]
        rh = (1.0 - frac) * self.ridge_height_by_az_m[i0] + frac * self.ridge_height_by_az_m[i1]
        return float(sx), float(rh)

    def slope_wind_alignment(self, wind_dir_from_deg: float) -> float:
        """Cosine alignment between wind-from direction and local downslope flow (+1 = pure Foehn)."""
        if not (np.isfinite(wind_dir_from_deg) and np.isfinite(self.aspect_deg)):
            return 0.0
        upslope_az = (self.aspect_deg + 180.0) % 360.0
        return float(math.cos(math.radians(wind_dir_from_deg - upslope_az)))


def extract_station_terrain_profile(
    dem_patch: NDArray[np.floating[Any]],
    pixel_size_m: float,
    *,
    station_id: str,
    lat: float,
    lon: float,
    center_row: float | None = None,
    center_col: float | None = None,
    model_elev_3km_m: float | None = None,
    canopy_height_m: float = 2.0,
    n_az_bins: int = 72,
    upwind_min_m: float = 500.0,
    upwind_max_m: float = 3000.0,
    upwind_step_m: float = 50.0,
    sector_half_width_deg: float = 15.0,
) -> StationTerrainProfile:
    """Compute pre-event terrain, multi-scale TPI, Winstral ``Sx``, and log-law factor from a DEM patch."""
    dem = np.asarray(dem_patch, dtype=np.float64)
    if dem.ndim != 2 or dem.size < 9:
        raise ValueError(f"Expected 2-D DEM patch, got shape {dem.shape}")
    if pixel_size_m <= 0.0:
        raise ValueError("pixel_size_m must be positive")

    h, w = dem.shape
    r0 = float(center_row) if center_row is not None else 0.5 * (h - 1)
    c0 = float(center_col) if center_col is not None else 0.5 * (w - 1)
    ri = int(np.clip(round(r0), 0, h - 1))
    ci = int(np.clip(round(c0), 0, w - 1))

    finite = np.isfinite(dem)
    if not np.any(finite):
        raise ValueError(f"DEM patch for {station_id} has no finite values")
    dem_clean = np.where(finite, dem, float(np.nanmedian(dem)))
    z0_elev = float(dem_clean[ri, ci])

    span_px = max(1, int(round(30.0 / pixel_size_m)))
    r_n = max(ri - span_px, 0)
    r_s = min(ri + span_px, h - 1)
    c_w = max(ci - span_px, 0)
    c_e = min(ci + span_px, w - 1)
    dz_dx = (dem_clean[ri, c_e] - dem_clean[ri, c_w]) / max((c_e - c_w) * pixel_size_m, pixel_size_m)
    dz_dy = (dem_clean[r_n, ci] - dem_clean[r_s, ci]) / max((r_s - r_n) * pixel_size_m, pixel_size_m)
    grad = math.hypot(dz_dx, dz_dy)
    slope_deg = math.degrees(math.atan(grad))
    aspect_deg = math.degrees(math.atan2(-dz_dx, -dz_dy)) % 360.0 if grad > 1e-8 else 0.0

    yy, xx = np.ogrid[:h, :w]
    dist_m = np.hypot((yy - r0) * pixel_size_m, (xx - c0) * pixel_size_m)

    def _tpi(radius_m: float) -> float:
        mask = (dist_m <= radius_m) & finite
        if not np.any(mask):
            return 0.0
        return float(z0_elev - float(np.mean(dem_clean[mask])))

    if model_elev_3km_m is None or not np.isfinite(model_elev_3km_m):
        m3 = (dist_m <= 1500.0) & finite
        elev_3km = float(np.mean(dem_clean[m3])) if np.any(m3) else z0_elev
    else:
        elev_3km = float(model_elev_3km_m)

    sx_bins, rh_bins = compute_winstral_sx(
        dem_clean,
        pixel_size_m,
        center_row=r0,
        center_col=c0,
        n_az_bins=n_az_bins,
        upwind_min_m=upwind_min_m,
        upwind_max_m=upwind_max_m,
        upwind_step_m=upwind_step_m,
        sector_half_width_deg=sector_half_width_deg,
    )
    z0_m, loglaw_factor = canopy_roughness_and_loglaw_factor(canopy_height_m)

    return StationTerrainProfile(
        station_id=str(station_id),
        lat=float(lat),
        lon=float(lon),
        station_elev_m=z0_elev,
        model_elev_3km_m=elev_3km,
        elev_offset_m=z0_elev - elev_3km,
        slope_deg=slope_deg,
        aspect_deg=aspect_deg,
        tpi_100m=_tpi(100.0),
        tpi_500m=_tpi(500.0),
        tpi_2000m=_tpi(2000.0),
        canopy_height_m=float(canopy_height_m) if np.isfinite(canopy_height_m) else 0.3,
        z0_m=z0_m,
        loglaw_factor=loglaw_factor,
        sx_by_az_deg=sx_bins,
        ridge_height_by_az_m=rh_bins,
    )


class SafeFoldPCA:
    """Float64 covariance eigen-PCA (deterministic, immune to LAPACK ``gesdd`` SVD non-convergence)."""

    def __init__(self, n_components: int) -> None:
        if n_components <= 0:
            raise ValueError("n_components must be positive")
        self.n_components = int(n_components)
        self.mean_: NDArray[np.float64] | None = None
        self.components_: NDArray[np.float64] | None = None
        self.explained_variance_: NDArray[np.float64] | None = None

    def fit(self, x_train: ArrayLike) -> SafeFoldPCA:
        x = np.nan_to_num(np.asarray(x_train, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError(f"Expected non-empty 2-D array, got shape {x.shape}")
        self.mean_ = x.mean(axis=0)
        xc = x - self.mean_
        cov = (xc.T @ xc) / max(1, len(xc) - 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        k = min(self.n_components, evecs.shape[1])
        comps = evecs[:, order[:k]].T.copy()  # (k, d)
        for i in range(k):
            j = int(np.argmax(np.abs(comps[i])))
            if comps[i, j] < 0:
                comps[i] *= -1.0
        self.components_ = comps.astype(np.float64)
        self.explained_variance_ = np.maximum(evals[order[:k]], 0.0).astype(np.float64)
        return self

    def transform(self, x: ArrayLike) -> NDArray[np.float32]:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("SafeFoldPCA must be fit before transform()")
        xa = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return ((xa - self.mean_) @ self.components_.T).astype(np.float32)

    def fit_transform(self, x_train: ArrayLike) -> NDArray[np.float32]:
        return self.fit(x_train).transform(x_train)
