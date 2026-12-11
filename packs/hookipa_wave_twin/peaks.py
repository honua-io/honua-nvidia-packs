"""Ho'okipa 5-Peak Surf & Coastal-Hazard Analytics (`packs/hookipa_wave_twin/peaks.py`).

Defines the 5 canonical Ho'okipa Beach Park reef breaks (H'Poko, Lanes, The Point,
Middles, Pavilions), channel rip-current zones, and beach/bluff coastal overtopping
transects. Computes physically grounded wave face height, peel angle, wind-groomed
break quality, rip outflow speed, R2% shoreline run-up, and bathymetry cross-sections
directly from the phase-resolving solver fields.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Polygon

from .solver import WaveSimulationResult

M_TO_FT = 3.280839895
MS_TO_KT = 1.943844492

# Canonical Ho'okipa Beach Park reef breaks (ordered West -> East along the ~690 m reef)
# Verified directly against NOAA NCEI 1/9" CUDEM bathymetry and sub-meter aerial imagery:
#   Lanes (far west reef off Wana Beach) -> H'Poko (west shoulder of The Point) ->
#   The Point (west rocky headland / lifeguard side) -> Middles (main sandy bay center) ->
#   Pavilions (east reef directly below Ho'okipa Lookout bluff & eastern picnic pavilions)
CANONICAL_PEAKS: tuple[dict[str, Any], ...] = (
    {
        "id": "lanes",
        "name": "Lanes",
        "subtitle": "West Reef Shelf · Outer Lefts & Windsurf",
        "lon": -156.362695,
        "lat": 20.933875,
        "fallback_frac_x": 0.188,
        "fallback_frac_y": 0.473,
        "radius_m": 55.0,
        "preferred_dp_deg": 10.0,
        "break_hand": "both",
        "ideal_tide_ft": (0.3, 2.4),
        "berm_elev_m": 1.9,
    },
    {
        "id": "hpoko",
        "name": "H'Poko",
        "subtitle": "West Point Shoulder · Pocket Reef",
        "lon": -156.360904,
        "lat": 20.934113,
        "fallback_frac_x": 0.301,
        "fallback_frac_y": 0.519,
        "radius_m": 50.0,
        "preferred_dp_deg": 325.0,
        "break_hand": "both",
        "ideal_tide_ft": (0.2, 2.2),
        "berm_elev_m": 1.9,
    },
    {
        "id": "the_point",
        "name": "The Point",
        "subtitle": "West Bay Headland · Marquee NW Rights",
        "lon": -156.359874,
        "lat": 20.934815,
        "fallback_frac_x": 0.382,
        "fallback_frac_y": 0.498,
        "radius_m": 55.0,
        "preferred_dp_deg": 318.0,
        "break_hand": "right",
        "ideal_tide_ft": (-0.1, 1.8),
        "berm_elev_m": 2.0,
    },
    {
        "id": "middles",
        "name": "Middles",
        "subtitle": "Main Bay Center · Reef Bowl Lefts & Rights",
        "lon": -156.358377,
        "lat": 20.935323,
        "fallback_frac_x": 0.486,
        "fallback_frac_y": 0.511,
        "radius_m": 55.0,
        "preferred_dp_deg": 330.0,
        "break_hand": "both",
        "ideal_tide_ft": (0.0, 2.0),
        "berm_elev_m": 1.85,
    },
    {
        "id": "pavilions",
        "name": "Pavilions",
        "subtitle": "East Lookout Bluff · Classic Pavilions Rights",
        "lon": -156.356552,
        "lat": 20.936025,
        "fallback_frac_x": 0.614,
        "fallback_frac_y": 0.519,
        "radius_m": 55.0,
        "preferred_dp_deg": 20.0,
        "break_hand": "right",
        "ideal_tide_ft": (0.4, 2.3),
        "berm_elev_m": 2.15,
    },
)

CANONICAL_RIP_ZONES: tuple[dict[str, Any], ...] = (
    {
        "id": "keyhole_channel",
        "name": "Keyhole / Pavilions Channel",
        "lon": -156.357390,
        "lat": 20.935258,
        "fallback_frac_x": 0.542,
        "fallback_frac_y": 0.552,
        "radius_m": 50.0,
    },
    {
        "id": "lanes_channel",
        "name": "Lanes / H'Poko West Channel",
        "lon": -156.361560,
        "lat": 20.933725,
        "fallback_frac_x": 0.251,
        "fallback_frac_y": 0.527,
        "radius_m": 50.0,
    },
)

CANONICAL_HAZARD_TRANSECTS: tuple[dict[str, Any], ...] = (
    {
        "id": "lanes_rock_shelf",
        "name": "Lanes & H'Poko Basalt Shelf",
        "frac_x_range": (0.06, 0.34),
        "berm_elev_m": 1.90,
    },
    {
        "id": "hookipa_main_beach",
        "name": "Hoʻokipa Main Sandy Beach",
        "frac_x_range": (0.34, 0.56),
        "berm_elev_m": 1.80,
    },
    {
        "id": "pavilions_park_access",
        "name": "Pavilions Beach & Lower Access",
        "frac_x_range": (0.56, 0.66),
        "berm_elev_m": 2.10,
    },
    {
        "id": "lookout_bluff_toe",
        "name": "Hoʻokipa Lookout Bluff Toe",
        "frac_x_range": (0.66, 0.85),
        "berm_elev_m": 2.60,
    },
)


@dataclass(frozen=True)
class GridTransform:
    """Bidirectional transform between Ho'okipa rotated grid (x, y) and WGS84 (lon, lat)."""

    nx: int
    ny: int
    dx: float
    dy: float
    utm_epsg: int
    origin_utm_x: float
    origin_utm_y: float
    axis_x_utm: tuple[float, float]
    axis_y_utm: tuple[float, float]

    @classmethod
    def from_grid_meta(cls, meta: Mapping[str, Any] | None, *, nx: int, ny: int, dx: float, dy: float) -> "GridTransform":
        if meta is not None and "originUtmX" in meta and "axisXUtm" in meta:
            ax = meta["axisXUtm"]
            ay = meta["axisYUtm"]
            return cls(
                nx=int(meta.get("nx", nx)),
                ny=int(meta.get("ny", ny)),
                dx=float(meta.get("dx", dx)),
                dy=float(meta.get("dy", dy)),
                utm_epsg=int(meta.get("utmEpsg", 32604)),
                origin_utm_x=float(meta["originUtmX"]),
                origin_utm_y=float(meta["originUtmY"]),
                axis_x_utm=(float(ax[0]), float(ax[1])),
                axis_y_utm=(float(ay[0]), float(ay[1])),
            )
        # Canonical fallback centered on Ho'okipa Beach Park (matches bathymetry.py defaults)
        rot_rad = math.radians(26.0)
        ux, uy = math.cos(rot_rad), math.sin(rot_rad)
        vx, vy = math.sin(rot_rad), -math.cos(rot_rad)
        to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32604", always_xy=True)
        cx, cy = to_utm.transform(-156.3582, 20.9355)
        ox = cx - 0.5 * nx * dx * ux - 0.5 * ny * dy * vx
        oy = cy - 0.5 * nx * dx * uy - 0.5 * ny * dy * vy
        return cls(
            nx=nx,
            ny=ny,
            dx=dx,
            dy=dy,
            utm_epsg=32604,
            origin_utm_x=float(ox),
            origin_utm_y=float(oy),
            axis_x_utm=(ux, uy),
            axis_y_utm=(vx, vy),
        )

    def lonlat_to_grid(self, lon: float, lat: float) -> tuple[float, float]:
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{self.utm_epsg}", always_xy=True)
        e, n = to_utm.transform(lon, lat)
        de = e - self.origin_utm_x
        dn = n - self.origin_utm_y
        gx = (de * self.axis_x_utm[0] + dn * self.axis_x_utm[1]) / self.dx
        gy = (de * self.axis_y_utm[0] + dn * self.axis_y_utm[1]) / self.dy
        return float(gx), float(gy)

    def grid_to_lonlat(self, gx: float, gy: float) -> tuple[float, float]:
        to_wgs = Transformer.from_crs(f"EPSG:{self.utm_epsg}", "EPSG:4326", always_xy=True)
        e = self.origin_utm_x + gx * self.dx * self.axis_x_utm[0] + gy * self.dy * self.axis_y_utm[0]
        n = self.origin_utm_y + gx * self.dx * self.axis_x_utm[1] + gy * self.dy * self.axis_y_utm[1]
        lon, lat = to_wgs.transform(e, n)
        return float(lon), float(lat)

    def grid_circle_polygon_wgs84(self, gx: float, gy: float, radius_m: float, n_pts: int = 20) -> Polygon:
        rx = radius_m / self.dx
        ry = radius_m / self.dy
        ring = []
        for i in range(n_pts):
            ang = 2.0 * math.pi * i / n_pts
            px = max(0.0, min(self.nx - 1.0, gx + rx * math.cos(ang)))
            py = max(0.0, min(self.ny - 1.0, gy + ry * math.sin(ang)))
            ring.append(self.grid_to_lonlat(px, py))
        ring.append(ring[0])
        return Polygon(ring)


def _angular_diff_deg(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def classify_wind_grooming(
    wind_speed_kt: float,
    wind_dir_from_deg: float,
    shore_facing_deg: float = 334.0,
) -> tuple[str, float]:
    """Classify Ho'okipa wind grooming quality and return `(label, score_delta)`.

    Labels match `poc/hookipa-viewer/src/types.ts`:
      "glassy" | "clean-offshore" | "cross-trade" | "choppy-onshore"
    """
    if wind_speed_kt < 6.5:
        return "glassy", 12.0

    offshore_dir = (shore_facing_deg + 180.0) % 360.0  # ~154 deg SSE
    diff_offshore = _angular_diff_deg(wind_dir_from_deg, offshore_dir)
    diff_onshore = _angular_diff_deg(wind_dir_from_deg, shore_facing_deg)

    if diff_offshore <= 45.0:
        # Clean offshore grooming (Kona / morning land breeze)
        bonus = 10.0 if wind_speed_kt <= 18.0 else 4.0
        return "clean-offshore", bonus

    if diff_onshore <= 48.0:
        penalty = -min(24.0, 6.0 + 0.75 * wind_speed_kt)
        return "choppy-onshore", penalty

    # Sideshore / Maui ENE Venturi trades (~050..105 deg)
    if wind_speed_kt >= 22.0:
        return "choppy-onshore", -16.0
    if wind_speed_kt >= 15.0:
        return "cross-trade", -8.0
    return "cross-trade", -2.0


def _optimal_tide_note(
    peak_def: Mapping[str, Any],
    tide_ft_mllw: float,
    reef_depth_m: float,
) -> str:
    lo, hi = peak_def["ideal_tide_ft"]
    if tide_ft_mllw < lo:
        return f"Low ({tide_ft_mllw:+.1f} ft) — shallow {reef_depth_m:.1f} m inner reef, faster sections"
    if tide_ft_mllw > hi + 0.6:
        return f"King/High ({tide_ft_mllw:+.1f} ft) — deep reef fatness & elevated shorebreak"
    if tide_ft_mllw > hi:
        return f"High ({tide_ft_mllw:+.1f} ft) — softer takeoff, watch shorebreak backwash"
    return f"Optimal reef window ({lo:+.1f}..{hi:+.1f} ft MLLW)"


def _overtopping_risk(r2_m: float, berm_m: float, tide_ft_mllw: float) -> str:
    margin = r2_m - berm_m
    if margin >= 0.35 or (tide_ft_mllw >= 2.8 and margin >= 0.05):
        return "warning"
    if margin >= -0.05 or (tide_ft_mllw >= 2.5 and r2_m >= 1.55):
        return "advisory"
    if margin >= -0.45:
        return "watch"
    return "none"


def _snap_peak_to_surf_zone(
    gx_nom: float,
    gy_nom: float,
    bathy_m: np.ndarray,
    sim: WaveSimulationResult,
    search_radius_cells: int = 5,
) -> tuple[float, float]:
    """Snap a nominal peak position onto its local active breaking reef shelf (depth 1.2..4.5 m)."""
    ny, nx = bathy_m.shape
    cx = int(round(max(4, min(nx - 5, gx_nom))))
    cy = int(round(max(4, min(ny - 5, gy_nom))))

    y0 = max(4, cy - search_radius_cells)
    y1 = min(ny - 4, cy + search_radius_cells + 1)
    x0 = max(4, cx - search_radius_cells)
    x1 = min(nx - 4, cx + search_radius_cells + 1)

    depth_patch = np.maximum(sim.tide_m - bathy_m[y0:y1, x0:x1], 0.0)
    hs_patch = sim.hs_grid_m[y0:y1, x0:x1]
    foam_patch = sim.foam_mean[y0:y1, x0:x1]

    # Prefer active reef-break depths (1.2..4.5 m) while staying tightly anchored to the real Ho'okipa landmark
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist2 = (xx - gx_nom) ** 2 + (yy - gy_nom) ** 2
    prox_weight = np.exp(-0.5 * dist2 / max(4.0, (0.65 * search_radius_cells) ** 2))
    depth_score = np.exp(-0.5 * ((depth_patch - 2.6) / 1.5) ** 2) * (depth_patch > 0.9)
    score = (hs_patch + 0.6 * foam_patch + 0.15) * depth_score * prox_weight
    if float(np.max(score)) <= 1e-5:
        return float(cx), float(cy)
    best_idx = int(np.argmax(score))
    by, bx = divmod(best_idx, x1 - x0)
    return float(x0 + bx), float(y0 + by)


def compute_hookipa_analytics(
    sim: WaveSimulationResult,
    bathy_m: np.ndarray,
    *,
    grid_meta: Mapping[str, Any] | None = None,
    tide_ft_mllw: float | None = None,
    datum_offset_m: float | None = None,
    wind_speed_kt: float = 12.0,
    wind_dir_from_deg: float = 65.0,
    swell_dp_deg: float = 325.0,
    swell_tp_s: float = 14.0,
    scenario_id: str = "live_now",
    buoy_id: str = "CDIP-187-Pauwela",
    tide_station: str = "NOAA-1615680-Kahului",
    job_id: str = "local-poc-run",
    attempt_id: str = "1",
) -> dict[str, Any]:
    """Compute Ho'okipa 5-peak surf metrics, rip zones, coastal run-up, and GeoDataFrames."""
    ny, nx = bathy_m.shape
    gt = GridTransform.from_grid_meta(grid_meta, nx=nx, ny=ny, dx=sim.dx, dy=sim.dy)
    mllw_to_lmsl = (
        float(datum_offset_m)
        if datum_offset_m is not None
        else float((grid_meta or {}).get("kahuluiMllwToLmslOffsetM", -0.339))
    )
    # Convert solver LMSL run-up elevation to MLLW (MLLW = LMSL - mllw_to_lmsl, i.e., +0.339 m at Kahului)
    runup_r2_mllw = sim.runup_r2_m - mllw_to_lmsl
    runup_max_mllw = sim.runup_max_m - mllw_to_lmsl
    tide_ft = float(tide_ft_mllw) if tide_ft_mllw is not None else float((sim.tide_m - mllw_to_lmsl) * M_TO_FT)
    king_tide_flag = bool(tide_ft >= 2.5)

    # Shore-facing azimuth (offshore normal = -axis_y_utm)
    off_e, off_n = -gt.axis_y_utm[0], -gt.axis_y_utm[1]
    shore_facing_deg = (math.degrees(math.atan2(off_e, off_n))) % 360.0
    wind_label, wind_delta = classify_wind_grooming(wind_speed_kt, wind_dir_from_deg, shore_facing_deg)

    # Bathymetry gradient for peel-angle calculation
    dz_dy, dz_dx = np.gradient(bathy_m.astype(np.float32), sim.dy, sim.dx)
    depth_still = np.maximum(sim.tide_m - bathy_m, 0.0)

    # Compute rip zones first so peaks can reference nearby channel outflow if stronger
    rip_zones_out: list[dict[str, Any]] = []
    for rz in CANONICAL_RIP_ZONES:
        gx, gy = gt.lonlat_to_grid(rz["lon"], rz["lat"])
        if not (4 <= gx < nx - 4 and 4 <= gy < ny - 4):
            gx = rz["fallback_frac_x"] * (nx - 1)
            gy = rz["fallback_frac_y"] * (ny - 1)
        ix, iy = int(round(gx)), int(round(gy))
        r_cells = max(3, int(round(rz["radius_m"] / sim.dx)))
        y0, y1 = max(0, iy - r_cells), min(ny, iy + r_cells + 1)
        x0, x1 = max(0, ix - r_cells), min(nx, ix + r_cells + 1)
        # Rip outflow is offshore-directed (-y) mean current plus local circulation magnitude
        v_off = np.maximum(-sim.vel_mean_y[y0:y1, x0:x1], 0.0)
        mean_mag = np.hypot(sim.vel_mean_x[y0:y1, x0:x1], sim.vel_mean_y[y0:y1, x0:x1])
        rip_ms = float(max(np.percentile(v_off, 90), 0.7 * np.percentile(mean_mag, 90)))
        lon_actual, lat_actual = gt.grid_to_lonlat(gx, gy)
        rip_zones_out.append(
            {
                "id": rz["id"],
                "name": rz["name"],
                "lon": round(lon_actual, 6),
                "lat": round(lat_actual, 6),
                "gridX": round(gx, 1),
                "gridY": round(gy, 1),
                "ripSpeedMs": round(rip_ms, 3),
                "ripSpeedKt": round(rip_ms * MS_TO_KT, 2),
                "geometry": gt.grid_circle_polygon_wgs84(gx, gy, rz["radius_m"]),
            }
        )

    # Evaluate the 5 canonical Ho'okipa peaks
    peaks_ui: list[dict[str, Any]] = []
    peak_rows: list[dict[str, Any]] = []
    bathy_profiles: dict[str, list[dict[str, float]]] = {}

    for pdef in CANONICAL_PEAKS:
        gx_raw, gy_raw = gt.lonlat_to_grid(pdef["lon"], pdef["lat"])
        if not (6 <= gx_raw < nx - 6 and 6 <= gy_raw < ny - 6):
            gx_raw = pdef["fallback_frac_x"] * (nx - 1)
            gy_raw = pdef["fallback_frac_y"] * (ny - 1)

        gx, gy = _snap_peak_to_surf_zone(gx_raw, gy_raw, bathy_m, sim, search_radius_cells=5)
        lon_act, lat_act = gt.grid_to_lonlat(gx, gy)

        ix, iy = int(round(gx)), int(round(gy))
        r_cells = max(4, int(round(pdef["radius_m"] / sim.dx)))
        y0, y1 = max(2, iy - r_cells), min(ny - 2, iy + r_cells + 1)
        x0, x1 = max(2, ix - r_cells), min(nx - 2, ix + r_cells + 1)

        hs_patch = sim.hs_grid_m[y0:y1, x0:x1]
        hmax_patch = sim.hmax_grid_m[y0:y1, x0:x1]
        foam_patch = sim.foam_mean[y0:y1, x0:x1]
        depth_patch = depth_still[y0:y1, x0:x1]
        wet_patch = depth_patch > 0.35

        if np.any(wet_patch):
            hs_local = float(np.percentile(hs_patch[wet_patch], 85))
            hmax_local = float(np.percentile(hmax_patch[wet_patch], 92))
            reef_depth_m = float(np.median(depth_patch[wet_patch]))
            foam_local = float(np.percentile(foam_patch[wet_patch], 80))
        else:
            hs_local = float(np.max(hs_patch))
            hmax_local = float(np.max(hmax_patch))
            reef_depth_m = 2.0
            foam_local = float(np.max(foam_patch))

        # Swell-window reef focusing affinity (The Point shines on NW 315; Pavilions/Lanes on NNE 020)
        dir_diff = _angular_diff_deg(swell_dp_deg, float(pdef["preferred_dp_deg"]))
        dir_affinity = 0.85 + 0.25 * math.cos(math.radians(min(dir_diff, 90.0)))

        # Wave face height (surf face ~ 1.15 * shoaled Hs; set max ~ 1.28 * face or hmax)
        face_height_m = max(0.25, hs_local * 1.18 * (0.94 + 0.12 * (dir_affinity - 0.85)))
        set_max_m = max(face_height_m * 1.25, hmax_local * 0.92)
        face_height_ft = round(face_height_m * M_TO_FT, 1)
        set_max_ft = round(set_max_m * M_TO_FT, 1)

        # Peel angle from angle between wave energy-flux vector and local bathymetry gradient
        fx_mean = float(np.mean(sim.energy_flux_x[y0:y1, x0:x1]))
        fy_mean = float(np.mean(sim.energy_flux_y[y0:y1, x0:x1]))
        gzx_mean = float(np.mean(dz_dx[y0:y1, x0:x1]))
        gzy_mean = float(np.mean(dz_dy[y0:y1, x0:x1]))

        flux_mag = math.hypot(fx_mean, fy_mean)
        grad_mag = math.hypot(gzx_mean, gzy_mean)
        if flux_mag > 1e-4 and grad_mag > 1e-4:
            # Angle between wave propagation direction and reef contour normal
            cos_obliq = max(-1.0, min(1.0, (fx_mean * gzx_mean + fy_mean * gzy_mean) / (flux_mag * grad_mag)))
            obliq_deg = math.degrees(math.acos(abs(cos_obliq)))
            # Peel angle: moderate-to-high obliquity yields crisp 32..62 deg peeling lines
            peel_angle_deg = round(max(18.0, min(68.0, 26.0 + 0.65 * obliq_deg + 8.0 * (dir_affinity - 0.85))), 1)
        else:
            peel_angle_deg = round(max(24.0, min(58.0, 34.0 + 18.0 * (dir_affinity - 0.85))), 1)

        # Local rip speed around peak + nearby channel outflow
        vx_p = sim.vel_mean_x[y0:y1, x0:x1]
        vy_p = sim.vel_mean_y[y0:y1, x0:x1]
        v_peak_ms = float(
            max(
                np.percentile(np.maximum(-vy_p, 0.0), 90),
                0.65 * np.percentile(np.hypot(vx_p, vy_p), 90),
            )
        )
        rip_speed_kt = round(max(0.2, min(4.8, v_peak_ms * MS_TO_KT + 0.12 * hs_local)), 1)

        # Shoreline R2% run-up (MLLW) directly behind this peak (x0..x1)
        r2_runup_m = round(float(np.percentile(runup_r2_mllw[x0:x1], 85)), 2)
        overtop_risk = _overtopping_risk(r2_runup_m, float(pdef["berm_elev_m"]), tide_ft)

        # Section risk (fast/closeout risk from steepness, low peel angle, and shallow low tide)
        if peel_angle_deg < 27.0 or (face_height_ft >= 11.0 and tide_ft < 0.3) or foam_local > 0.42:
            section_risk = "heavy"
        elif peel_angle_deg < 38.0 or face_height_ft >= 6.5 or foam_local > 0.24:
            section_risk = "moderate"
        else:
            section_risk = "low"

        # Break quality score (0..100): size + period + peel + directional focus + tide + wind grooming
        size_score = 32.0 * min(1.0, face_height_ft / 8.5) if face_height_ft <= 15.0 else max(22.0, 32.0 - (face_height_ft - 15.0))
        period_score = 18.0 * max(0.0, min(1.0, (swell_tp_s - 7.0) / 10.0))
        peel_score = 22.0 * math.exp(-0.5 * ((peel_angle_deg - 45.0) / 16.0) ** 2)
        lo_t, hi_t = pdef["ideal_tide_ft"]
        tide_pen = 0.0 if (lo_t <= tide_ft <= hi_t) else -min(12.0, 5.0 * min(abs(tide_ft - lo_t), abs(tide_ft - hi_t)))
        raw_quality = 16.0 + size_score + period_score + peel_score + 10.0 * (dir_affinity - 0.85) + tide_pen + wind_delta
        break_quality_score = int(round(max(12.0, min(99.0, raw_quality))))

        tide_note = _optimal_tide_note(pdef, tide_ft, reef_depth_m)

        # Matches poc/hookipa-viewer/src/types.ts `PeakSurfMetrics` 100% verbatim
        peak_metric = {
            "id": pdef["id"],
            "name": pdef["name"],
            "subtitle": pdef["subtitle"],
            "lon": round(lon_act, 6),
            "lat": round(lat_act, 6),
            "gridX": round(gx, 1),
            "gridY": round(gy, 1),
            "faceHeightFt": face_height_ft,
            "setMaxFt": set_max_ft,
            "peelAngleDeg": peel_angle_deg,
            "breakQualityScore": break_quality_score,
            "windGrooming": wind_label,
            "sectionRisk": section_risk,
            "ripSpeedKt": rip_speed_kt,
            "optimalTideNote": tide_note,
            "r2RunupM": r2_runup_m,
            "overtoppingRisk": overtop_risk,
            "reefDepthM": round(reef_depth_m, 2),
        }
        peaks_ui.append(peak_metric)

        # GeoParquet row with full lineage columns
        peak_rows.append(
            {
                "geometry": gt.grid_circle_polygon_wgs84(gx, gy, pdef["radius_m"]),
                "peak_id": pdef["id"],
                "name": pdef["name"],
                "subtitle": pdef["subtitle"],
                "lon": round(lon_act, 6),
                "lat": round(lat_act, 6),
                "grid_x": round(gx, 1),
                "grid_y": round(gy, 1),
                "face_height_ft": face_height_ft,
                "set_max_ft": set_max_ft,
                "peel_angle_deg": peel_angle_deg,
                "break_quality_score": break_quality_score,
                "wind_grooming": wind_label,
                "section_risk": section_risk,
                "rip_speed_kt": rip_speed_kt,
                "optimal_tide_note": tide_note,
                "r2_runup_m": r2_runup_m,
                "overtopping_risk": overtop_risk,
                "reef_depth_m": round(reef_depth_m, 2),
                "scenario_id": scenario_id,
                "buoy_id": buoy_id,
                "tide_station": tide_station,
                "job_id": job_id,
                "attempt_id": attempt_id,
                "trace_step_ref": "hookipa_peak_analytics",
            }
        )

        # 1D cross-shore bathymetry & wave-height profile through this peak
        step_y = max(1, ny // 60)
        prof: list[dict[str, float]] = []
        shore_y = float(np.median(sim.runup_shoreline_y[x0:x1]))
        for j in range(0, ny, step_y):
            prof.append(
                {
                    "distanceOffshoreM": round((shore_y - j) * sim.dy, 1),
                    "elevM": round(float(bathy_m[j, ix]), 2),
                    "hsM": round(float(sim.hs_grid_m[j, ix]), 2),
                }
            )
        bathy_profiles[pdef["id"]] = prof

    # Build continuous R2% shoreline run-up LineString in WGS84
    col_stride = max(1, nx // 64)
    runup_coords = [
        gt.grid_to_lonlat(float(i), float(sim.runup_shoreline_y[i]))
        for i in range(4, nx - 4, col_stride)
    ]
    runup_line = LineString(runup_coords) if len(runup_coords) >= 2 else LineString([gt.grid_to_lonlat(0, ny - 1), gt.grid_to_lonlat(nx - 1, ny - 1)])

    # Coastal Hazard transects (for coastal_runup.parquet + GeoJSON)
    runup_rows: list[dict[str, Any]] = []
    runup_features: list[dict[str, Any]] = [
        {
            "type": "Feature",
            "properties": {
                "transect_id": "hookipa_r2_contour",
                "name": "Hoʻokipa 2% Wave Run-Up Envelope (R2%)",
                "r2_runup_m": round(float(np.percentile(runup_r2_mllw[8:-8], 90)), 2),
                "king_tide_flag": king_tide_flag,
            },
            "geometry": {
                "type": "LineString",
                "coordinates": [[round(c[0], 6), round(c[1], 6)] for c in runup_coords],
            },
        }
    ]

    for tr in CANONICAL_HAZARD_TRANSECTS:
        i0 = max(4, int(round(tr["frac_x_range"][0] * (nx - 1))))
        i1 = min(nx - 4, int(round(tr["frac_x_range"][1] * (nx - 1))))
        if i1 <= i0 + 1:
            i0, i1 = 4, nx - 4
        r2_seg = float(np.percentile(runup_r2_mllw[i0:i1], 90))
        rmax_seg = float(np.max(runup_max_mllw[i0:i1]))
        berm = float(tr["berm_elev_m"])
        overtop_m = round(max(0.0, r2_seg - berm), 2)
        risk = _overtopping_risk(r2_seg, berm, tide_ft)

        seg_stride = max(1, (i1 - i0) // 16)
        seg_pts = [gt.grid_to_lonlat(float(i), float(sim.runup_shoreline_y[i])) for i in range(i0, i1, seg_stride)]
        if len(seg_pts) < 2:
            seg_pts = [gt.grid_to_lonlat(float(i0), float(sim.runup_shoreline_y[i0])), gt.grid_to_lonlat(float(i1), float(sim.runup_shoreline_y[i1]))]
        seg_geom = LineString(seg_pts)

        runup_rows.append(
            {
                "geometry": seg_geom,
                "transect_id": tr["id"],
                "name": tr["name"],
                "r2_runup_m": round(r2_seg, 2),
                "r2_runup_ft": round(r2_seg * M_TO_FT, 2),
                "max_swash_m": round(rmax_seg, 2),
                "berm_elev_m": berm,
                "overtopping_depth_m": overtop_m,
                "overtopping_risk": risk,
                "king_tide_flag": king_tide_flag,
                "tide_ft_mllw": round(tide_ft, 2),
                "scenario_id": scenario_id,
                "buoy_id": buoy_id,
                "tide_station": tide_station,
                "job_id": job_id,
                "attempt_id": attempt_id,
                "trace_step_ref": "coastal_runup_analysis",
            }
        )
        runup_features.append(
            {
                "type": "Feature",
                "properties": {
                    "transect_id": tr["id"],
                    "name": tr["name"],
                    "r2_runup_m": round(r2_seg, 2),
                    "overtopping_depth_m": overtop_m,
                    "overtopping_risk": risk,
                    "king_tide_flag": king_tide_flag,
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[round(c[0], 6), round(c[1], 6)] for c in seg_pts],
                },
            }
        )

    r2_max_m = round(float(max((r["r2_runup_m"] for r in runup_rows), default=sim.tide_m)), 2)
    worst_risk = "none"
    risk_rank = {"none": 0, "watch": 1, "advisory": 2, "warning": 3}
    for r in runup_rows:
        if risk_rank[r["overtopping_risk"]] > risk_rank[worst_risk]:
            worst_risk = r["overtopping_risk"]

    if worst_risk == "warning":
        hazard_summary = f"WARNING: King-tide wave run-up R2%={r2_max_m:.2f} m ({r2_max_m * M_TO_FT:.1f} ft) overtopping Hoʻokipa beach berm & Pavilions access."
    elif worst_risk == "advisory":
        hazard_summary = f"ADVISORY: Elevated run-up R2%={r2_max_m:.2f} m ({r2_max_m * M_TO_FT:.1f} ft) reaching upper sandy beach and bluff toe."
    elif worst_risk == "watch":
        hazard_summary = f"WATCH: Moderate shorebreak swash R2%={r2_max_m:.2f} m ({r2_max_m * M_TO_FT:.1f} ft) along Hoʻokipa lower beach."
    else:
        hazard_summary = f"Nominal coastal run-up R2%={r2_max_m:.2f} m ({r2_max_m * M_TO_FT:.1f} ft) — well below bluff/access thresholds."

    peaks_gdf = gpd.GeoDataFrame(peak_rows, crs="EPSG:4326")
    runup_gdf = gpd.GeoDataFrame(runup_rows, crs="EPSG:4326")
    rip_clean = [{k: v for k, v in rz.items() if k != "geometry"} for rz in rip_zones_out]

    return {
        "peaks": peaks_ui,
        "ripZones": rip_clean,
        "r2MaxM": r2_max_m,
        "hazardSummary": hazard_summary,
        "kingTideFlag": king_tide_flag,
        "windGrooming": wind_label,
        "runupGeojson": {"type": "FeatureCollection", "features": runup_features},
        "bathymetryProfiles": bathy_profiles,
        "peaks_gdf": peaks_gdf,
        "runup_gdf": runup_gdf,
        "runup_line": runup_line,
    }
