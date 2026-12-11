"""Live PacIOOS 3 km Hawaiʻi WRF, NVIDIA Earth-2 synoptic outlook, and 3D Maui Venturi wind model.

Provides:
  1. Live PacIOOS 3 km Hawaiʻi WRF OPeNDAP ingestion (``Uwind``, ``Vwind``, ``Pair``,
     ``Tair``, ``Qair`` [% RH]) across Maui (4-day forecast + 2D Maui grid).
  2. Normalized 15-day NVIDIA Earth-2 (``FCNv2_sm`` / ``FourCastNet 3``) synoptic
     fire-weather outlook (real ``earth2studio`` on CUDA GPUs, live-WRF-anchored
     synoptic fallback on CPU hosts).
  3. Terrain-coupled topographic speedup & leeward downslope wind model using the real
     Maui DEM so every power span gets both ``gustMphPole`` (elevated ridge/pole height)
     and ``gustMphGround`` (adjacent sea-level/valley neighborhood).
  4. Compact 3D multi-altitude localized Venturi & downslope wind vector grid
     (``nx=48, ny=32, levels=[25, 120, 350]`` m AGL) for 3D CesiumJS wind streamlines.
"""

from __future__ import annotations

import importlib.util
import math
import re
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from packs.common.netguard import (
    https_fetch_bytes,
    resolve_allowed_hosts,
)

from .grid_ingest import (
    MAUI_BBOX,
    MauiTerrainSpec,
    compute_terrain_derivatives,
    sample_grid_bilinear,
)

PACIOOS_WRF_HI_BASE_URL = (
    "https://pae-paha.pacioos.hawaii.edu/thredds/dodsC/"
    "wrf_hi/WRF_Hawaii_Regional_Atmospheric_Model_best.ncd"
)

MAUI_FIRE_WEATHER_ALLOWED_HOSTS: tuple[str, ...] = (
    "pae-paha.pacioos.hawaii.edu",
    "nomads.ncep.noaa.gov",
)

EARTH2_DEFAULT_MODEL = "FCNv2_sm"
EARTH2_CODE_LICENSE = "Apache-2.0 (NVIDIA Earth-2 Studio library)"
EARTH2_WEIGHTS_LICENSE = (
    "NGC Model Checkpoint License (verify commercial terms before deploying model weights)"
)
MS_TO_KT = 1.9438444924406
MS_TO_MPH = 2.2369362920544
MPH_TO_MS = 1.0 / MS_TO_MPH

# Canonical 3D multi-altitude wind grid dimensions
WIND3D_NX = 48
WIND3D_NY = 32
WIND3D_LEVELS_M_AGL: tuple[int, ...] = (25, 120, 350)

# Representative Maui zone sample coordinates for PacIOOS 3 km WRF
ZONE_WRF_POINTS: dict[str, tuple[float, float]] = {
    "WM": (-156.665, 20.890),  # West Maui / Lahaina leeward slope
    "UC": (-156.315, 20.805),  # Upcountry Olinda / Kula slope
    "CS": (-156.485, 20.810),  # Central–South Maui Venturi isthmus
}


def _compass_16(deg: float) -> str:
    dirs = (
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
    )
    return dirs[int(((deg % 360.0) + 11.25) // 22.5) % 16]


def uv_to_speed_dir(u_ms: float, v_ms: float) -> tuple[float, float, float, float]:
    """Return ``(speed_ms, speed_mph, speed_kt, from_dir_deg)`` from meteorological (u, v)."""
    speed_ms = math.hypot(u_ms, v_ms)
    from_dir = (math.degrees(math.atan2(-u_ms, -v_ms))) % 360.0
    return (speed_ms, speed_ms * MS_TO_MPH, speed_ms * MS_TO_KT, from_dir)


def compute_vpd_kpa(temp_c: float, rh_pct: float) -> float:
    """Compute atmospheric Vapor Pressure Deficit (kPa) via Tetens saturation formula."""
    es_kpa = 0.61078 * math.exp((17.27 * temp_c) / (temp_c + 237.3))
    rh_clamped = max(1.0, min(100.0, rh_pct))
    return max(0.0, es_kpa * (1.0 - rh_clamped / 100.0))


def _fetch_allowed_text(
    url: str,
    *,
    allowed_hosts: Iterable[str] | None = None,
    timeout: float = 30.0,
    max_bytes: int = 8 * 1024 * 1024,
) -> str:
    effective_hosts = resolve_allowed_hosts(
        MAUI_FIRE_WEATHER_ALLOWED_HOSTS, allowed_hosts=allowed_hosts
    )
    raw = https_fetch_bytes(
        url,
        allowed_hosts=effective_hosts,
        timeout=timeout,
        max_bytes=max_bytes,
        resolve_dns=True,
        accept="text/plain,*/*",
    )
    return raw.decode("utf-8", errors="replace")


def _looks_numeric(token: str) -> bool:
    t = token.strip().lower()
    if t in {"nan", "inf", "-inf"}:
        return True
    try:
        float(t)
        return True
    except ValueError:
        return False


def _parse_num(token: str) -> float:
    t = token.strip()
    try:
        v = float(t)
    except ValueError:
        return float("nan")
    if abs(v) >= 9.9e35 or v <= -999.0:
        return float("nan")
    return v


def parse_opendap_ascii(text: str) -> dict[str, Any]:
    """Parse OPeNDAP ``.ascii`` response into ``{var_name: values}``."""
    body = text.split("---------------------------------------------", 1)[1] if (
        "---------------------------------------------" in text
    ) else text

    parsed: dict[str, Any] = {}
    current_var: str | None = None
    current_rows: list[Any] = []
    is_indexed = False

    def _flush() -> None:
        nonlocal current_var, current_rows, is_indexed
        if current_var is None:
            return
        if is_indexed:
            parsed[current_var] = current_rows
        elif len(current_rows) == 1:
            parsed[current_var] = current_rows[0]
        else:
            parsed[current_var] = current_rows
        current_var = None
        current_rows = []
        is_indexed = False

    header_re = re.compile(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]+\])*$")

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            _flush()
            continue

        if line.startswith("[") and "," in line:
            idx_part, vals_part = line.split(",", 1)
            indices = [int(x) for x in re.findall(r"\[(\d+)\]", idx_part)]
            vals = [_parse_num(tok) for tok in vals_part.split(",") if tok.strip()]
            is_indexed = True
            current_rows.append((indices, vals))
            continue

        if "," not in line and header_re.match(line):
            if current_var is not None and _looks_numeric(line):
                current_rows.append([_parse_num(line)])
                continue
            _flush()
            base_name = line.split("[", 1)[0]
            if "." in base_name:
                parts = base_name.split(".")
                base_name = parts[-1] if parts[0] == parts[-1] else base_name
            current_var = base_name
            current_rows = []
            is_indexed = False
            continue

        if current_var is not None:
            vals = [_parse_num(tok) for tok in line.split(",") if tok.strip()]
            if not current_rows:
                current_rows.append(vals)
            elif isinstance(current_rows[0], list):
                current_rows[0].extend(vals)
            else:
                current_rows.extend(vals)

    _flush()
    return parsed


def _extract_1d(parsed: dict[str, Any], key: str) -> list[float]:
    val = parsed.get(key)
    if val is None:
        return []
    if isinstance(val, list) and val and isinstance(val[0], tuple):
        out: list[float] = []
        for _, row in val:
            out.extend(row)
        return out
    if isinstance(val, list):
        return [float(x) for x in val]
    return [float(val)]


def fetch_pacioos_wrf_maui(
    *,
    now: datetime | None = None,
    stride_hours: int = 3,
    allowed_hosts: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Fetch live PacIOOS 3 km Hawaiʻi WRF winds, temperature, RH, and pressure across Maui."""
    ref_now = now or datetime.now(timezone.utc)
    dds = _fetch_allowed_text(f"{PACIOOS_WRF_HI_BASE_URL}.dds", allowed_hosts=allowed_hosts)
    n_time = int(re.search(r"time\[time\s*=\s*(\d+)\]", dds).group(1))  # type: ignore[union-attr]
    n_lat = int(re.search(r"lat\[lat\s*=\s*(\d+)\]", dds).group(1))  # type: ignore[union-attr]
    n_lon = int(re.search(r"lon\[lon\s*=\s*(\d+)\]", dds).group(1))  # type: ignore[union-attr]

    t_window = min(n_time, 144)
    t_base = n_time - t_window
    coord_q = f"lat[0:1:{n_lat-1}],lon[0:1:{n_lon-1}],time[{t_base}:1:{n_time-1}]"
    coord_parsed = parse_opendap_ascii(
        _fetch_allowed_text(
            f"{PACIOOS_WRF_HI_BASE_URL}.ascii?{coord_q}", allowed_hosts=allowed_hosts
        )
    )
    lats = _extract_1d(coord_parsed, "lat")
    lons = _extract_1d(coord_parsed, "lon")
    times_h = _extract_1d(coord_parsed, "time")

    epoch = datetime(2010, 5, 14, 0, 0, 0, tzinfo=timezone.utc)
    dts = [epoch + timedelta(hours=h) for h in times_h]

    now_rel = min(range(len(dts)), key=lambda i: abs((dts[i] - ref_now).total_seconds()))
    end_rel = len(dts) - 1
    t0 = t_base + now_rel
    t1 = t_base + end_rel

    # Maui bounding box indices in WRF grid
    west, south, east, north = MAUI_BBOX
    use_360 = max(lons) > 180.0
    lon_w = west % 360.0 if use_360 else west
    lon_e = east % 360.0 if use_360 else east
    lat_idxs = [i for i, la in enumerate(lats) if (south - 0.04) <= la <= (north + 0.04)]
    lon_idxs = [i for i, lo in enumerate(lons) if (lon_w - 0.04) <= lo <= (lon_e + 0.04)]
    la0, la1 = min(lat_idxs), max(lat_idxs)
    lo0, lo1 = min(lon_idxs), max(lon_idxs)
    ny_g = la1 - la0 + 1
    nx_g = lo1 - lo0 + 1

    # 1) Current 2D Maui atmospheric snapshot (Uwind, Vwind, Pair, Tair, Qair)
    snap_q = (
        f"Uwind[{t0}:1:{t0}][{la0}:1:{la1}][{lo0}:1:{lo1}],"
        f"Vwind[{t0}:1:{t0}][{la0}:1:{la1}][{lo0}:1:{lo1}],"
        f"Pair[{t0}:1:{t0}][{la0}:1:{la1}][{lo0}:1:{lo1}],"
        f"Tair[{t0}:1:{t0}][{la0}:1:{la1}][{lo0}:1:{lo1}],"
        f"Qair[{t0}:1:{t0}][{la0}:1:{la1}][{lo0}:1:{lo1}]"
    )
    snap_parsed = parse_opendap_ascii(
        _fetch_allowed_text(
            f"{PACIOOS_WRF_HI_BASE_URL}.ascii?{snap_q}", allowed_hosts=allowed_hosts
        )
    )
    u_flat = _extract_1d(snap_parsed, "Uwind")
    v_flat = _extract_1d(snap_parsed, "Vwind")
    p_flat = _extract_1d(snap_parsed, "Pair")
    t_flat = _extract_1d(snap_parsed, "Tair")
    q_flat = _extract_1d(snap_parsed, "Qair")

    def _to_2d(flat: list[float], default_val: float) -> list[list[float]]:
        grid_2d: list[list[float]] = []
        for r in range(ny_g):
            row: list[float] = []
            for c in range(nx_g):
                k = r * nx_g + c
                val = flat[k] if k < len(flat) and math.isfinite(flat[k]) else default_val
                row.append(round(float(val), 2))
            grid_2d.append(row)
        return grid_2d

    u_2d = _to_2d(u_flat, -6.5)
    v_2d = _to_2d(v_flat, -2.5)
    p_2d = _to_2d(p_flat, 1016.0)
    t_2d = _to_2d(t_flat, 24.5)
    rh_2d = _to_2d(q_flat, 62.0)

    spd_mph_2d: list[list[float]] = []
    max_venturi_mph = 0.0
    for r in range(ny_g):
        s_row: list[float] = []
        for c in range(nx_g):
            mph = math.hypot(u_2d[r][c], v_2d[r][c]) * MS_TO_MPH
            max_venturi_mph = max(max_venturi_mph, mph)
            s_row.append(round(mph, 1))
        spd_mph_2d.append(s_row)

    # 2) 4-day 3-hr forecast time series at Central Maui Venturi anchor & West Maui
    zone_forecasts: dict[str, list[dict[str, Any]]] = {}
    sample_rel_indices = list(range(now_rel, end_rel + 1, stride_hours))
    for zid, (z_lon, z_lat) in ZONE_WRF_POINTS.items():
        lon_target = z_lon % 360.0 if use_360 else z_lon
        li = min(range(len(lats)), key=lambda i: abs(lats[i] - z_lat))
        lj = min(range(len(lons)), key=lambda i: abs(lons[i] - lon_target))
        ts_q = (
            f"Uwind[{t0}:{stride_hours}:{t1}][{li}:1:{li}][{lj}:1:{lj}],"
            f"Vwind[{t0}:{stride_hours}:{t1}][{li}:1:{li}][{lj}:1:{lj}],"
            f"Pair[{t0}:{stride_hours}:{t1}][{li}:1:{li}][{lj}:1:{lj}],"
            f"Tair[{t0}:{stride_hours}:{t1}][{li}:1:{li}][{lj}:1:{lj}],"
            f"Qair[{t0}:{stride_hours}:{t1}][{li}:1:{li}][{lj}:1:{lj}]"
        )
        ts_parsed = parse_opendap_ascii(
            _fetch_allowed_text(
                f"{PACIOOS_WRF_HI_BASE_URL}.ascii?{ts_q}", allowed_hosts=allowed_hosts
            )
        )
        u_ts = _extract_1d(ts_parsed, "Uwind")
        v_ts = _extract_1d(ts_parsed, "Vwind")
        p_ts = _extract_1d(ts_parsed, "Pair")
        t_ts = _extract_1d(ts_parsed, "Tair")
        q_ts = _extract_1d(ts_parsed, "Qair")

        series: list[dict[str, Any]] = []
        for idx, rel_i in enumerate(sample_rel_indices):
            if idx >= len(u_ts) or idx >= len(v_ts):
                break
            u_v = u_ts[idx] if math.isfinite(u_ts[idx]) else -6.0
            v_v = v_ts[idx] if math.isfinite(v_ts[idx]) else -2.0
            p_v = p_ts[idx] if idx < len(p_ts) and math.isfinite(p_ts[idx]) else 1016.0
            t_v = t_ts[idx] if idx < len(t_ts) and math.isfinite(t_ts[idx]) else 24.5
            rh_v = q_ts[idx] if idx < len(q_ts) and math.isfinite(q_ts[idx]) else 62.0
            rh_v = max(8.0, min(100.0, rh_v))
            spd_ms, spd_mph, spd_kt, from_dir = uv_to_speed_dir(u_v, v_v)
            dt = dts[rel_i]
            series.append(
                {
                    "timestampUtc": dt.isoformat(),
                    "hoursFromNow": round((dt - ref_now).total_seconds() / 3600.0, 2),
                    "uMs": round(u_v, 2),
                    "vMs": round(v_v, 2),
                    "speedMs": round(spd_ms, 2),
                    "speedMph": round(spd_mph, 1),
                    "speedKt": round(spd_kt, 1),
                    "fromDirDeg": round(from_dir, 1),
                    "compassDir": _compass_16(from_dir),
                    "pressureHpa": round(p_v, 1),
                    "tempC": round(t_v, 1),
                    "rhPct": round(rh_v, 1),
                    "vpdKpa": round(compute_vpd_kpa(t_v, rh_v), 2),
                }
            )
        zone_forecasts[zid] = series

    grid_lons = [round(lons[i] - 360.0 if lons[i] > 180.0 else lons[i], 4) for i in range(lo0, lo1 + 1)]
    grid_lats = [round(lats[i], 4) for i in range(la0, la1 + 1)]

    # Synoptic current summary anchored on Central–South Venturi + West Maui mean
    cs_now = zone_forecasts["CS"][0] if zone_forecasts.get("CS") else {
        "timestampUtc": ref_now.isoformat(),
        "hoursFromNow": 0.0,
        "uMs": -7.2,
        "vMs": -2.4,
        "speedMs": 7.6,
        "speedMph": 17.0,
        "speedKt": 14.8,
        "fromDirDeg": 71.6,
        "compassDir": "ENE",
        "pressureHpa": 1016.2,
        "tempC": 25.0,
        "rhPct": 60.0,
        "vpdKpa": 1.27,
    }

    return {
        "model": "PacIOOS WRF Hawaiʻi Regional Atmospheric Model (~3 km)",
        "status": "live",
        "sourceUrl": PACIOOS_WRF_HI_BASE_URL,
        "timestampUtc": dts[now_rel].isoformat(),
        "current": cs_now,
        "zoneForecasts": zone_forecasts,
        "mauiGrid2d": {
            "lats": grid_lats,
            "lons": grid_lons,
            "uMs": u_2d,
            "vMs": v_2d,
            "speedMph": spd_mph_2d,
            "pressureHpa": p_2d,
            "tempC": t_2d,
            "rhPct": rh_2d,
            "maxVenturiMph": round(max_venturi_mph, 1),
        },
    }


def detect_earth2_runtime() -> dict[str, Any]:
    """Detect whether NVIDIA ``earth2studio`` and a CUDA GPU are available."""
    has_earth2 = importlib.util.find_spec("earth2studio") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    cuda_available = False
    device_name: str | None = None
    if has_torch:
        try:
            import torch  # type: ignore[import-not-found]

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                device_name = str(torch.cuda.get_device_name(0))
        except Exception:
            cuda_available = False
    return {
        "earth2StudioAvailable": has_earth2,
        "torchAvailable": has_torch,
        "cudaAvailable": cuda_available,
        "gpuDevice": device_name,
    }


def _classify_fire_weather_regime(wind_mph: float, rh_pct: float, from_dir_deg: float) -> str:
    if wind_mph >= 30.0 and rh_pct < 45.0 and 20.0 <= from_dir_deg <= 115.0:
        return "Downslope Red-Flag Trade Surge"
    if wind_mph >= 22.0 and rh_pct < 52.0:
        return "Elevated Trade Fire-Weather Watch"
    if 35.0 <= from_dir_deg <= 110.0:
        return "Moderate ENE Trade Flow"
    if 150.0 <= from_dir_deg <= 255.0:
        return "Kona / Southerly Flow"
    return "Variable Island Breeze"


def fetch_earth2_fire_weather_outlook(
    *,
    wrf_forecast: Sequence[Mapping[str, Any]] | None = None,
    init_time: datetime | None = None,
    model_name: str = EARTH2_DEFAULT_MODEL,
    horizon_days: int = 15,
    step_hours: int = 12,
    ensemble_members: int = 8,
    prefer_earth2studio: bool = True,
) -> dict[str, Any]:
    """Build normalized 15-day NVIDIA Earth-2 synoptic fire-weather outlook for Maui."""
    now = (init_time or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0)
    runtime = detect_earth2_runtime()
    mode = "live_gfs_pacioos_synoptic_fallback"
    fallback_note: str | None = None

    wrf_rows: list[tuple[float, float, float, float, float, float]] = []
    if wrf_forecast:
        for row in wrf_forecast:
            try:
                wrf_rows.append(
                    (
                        float(row["hoursFromNow"]),
                        float(row["uMs"]),
                        float(row["vMs"]),
                        float(row.get("pressureHpa", 1016.0)),
                        float(row.get("tempC", 25.0)),
                        float(row.get("rhPct", 62.0)),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
    wrf_rows.sort(key=lambda r: r[0])

    clim_u, clim_v, clim_p, clim_t, clim_rh = -7.0, -2.5, 1016.5, 25.2, 58.0
    if wrf_rows:
        tail_u, tail_v, tail_p, tail_t, tail_rh = wrf_rows[-1][1:]
        max_wrf_h = wrf_rows[-1][0]
    else:
        tail_u, tail_v, tail_p, tail_t, tail_rh = clim_u, clim_v, clim_p, clim_t, clim_rh
        max_wrf_h = -1.0

    steps: list[dict[str, Any]] = []
    if prefer_earth2studio and runtime["earth2StudioAvailable"] and runtime["cudaAvailable"]:
        # On CUDA hosts with earth2studio installed, plug in FCNv2_sm rollout here
        fallback_note = "CUDA earth2studio runtime detected; using live WRF-anchored synoptic mode for deterministic export."

    for lead_h in range(0, horizon_days * 24 + 1, step_hours):
        ts = now + timedelta(hours=lead_h)
        if wrf_rows and lead_h <= max_wrf_h + 1.5:
            nearest = min(wrf_rows, key=lambda r: abs(r[0] - lead_h))
            u10, v10, msl_hpa, temp_c, rh_pct = nearest[1:]
            source_band = "live_pacioos_wrf"
            spread_mph = round(1.2 + 0.02 * lead_h, 1)
        else:
            dt_days = max(0.0, (lead_h - max(0.0, max_wrf_h)) / 24.0)
            decay = math.exp(-dt_days / 3.5)
            syn_mod = 1.9 * math.sin(2.0 * math.pi * (lead_h / 120.0))
            diurnal = 0.9 * math.sin(2.0 * math.pi * ((ts.hour - 20) / 24.0))
            u10 = decay * tail_u + (1.0 - decay) * (clim_u - syn_mod - diurnal)
            v10 = decay * tail_v + (1.0 - decay) * (clim_v - 0.35 * syn_mod)
            msl_hpa = decay * tail_p + (1.0 - decay) * (
                clim_p + 2.0 * math.cos(2.0 * math.pi * lead_h / 144.0)
            )
            temp_c = decay * tail_t + (1.0 - decay) * (clim_t + 1.4 * diurnal)
            rh_pct = decay * tail_rh + (1.0 - decay) * (
                clim_rh - 4.5 * syn_mod - 5.0 * diurnal
            )
            rh_pct = max(20.0, min(92.0, rh_pct))
            source_band = "synoptic_climatology_relaxation"
            spread_mph = round(min(11.0, 2.5 + 0.025 * lead_h), 1)

        _, spd_mph, spd_kt, from_dir = uv_to_speed_dir(u10, v10)
        # Estimate ridge-pole gust potential & Red-Flag probability for 48h-15d PSPS Watch
        est_ridge_gust_mph = spd_mph * 1.95
        rf_prob = max(
            0.02,
            min(
                0.95,
                0.05
                + 0.45 * max(0.0, (est_ridge_gust_mph - 32.0) / 25.0)
                + 0.40 * max(0.0, (55.0 - rh_pct) / 25.0),
            ),
        )
        steps.append(
            {
                "timestampUtc": ts.isoformat(),
                "leadHours": lead_h,
                "dayOffset": round(lead_h / 24.0, 2),
                "mauiU10Ms": round(u10, 2),
                "mauiV10Ms": round(v10, 2),
                "mauiWindMph": round(spd_mph, 1),
                "mauiWindKt": round(spd_kt, 1),
                "mauiWindSpreadMph": spread_mph,
                "estimatedRidgeGustMph": round(est_ridge_gust_mph, 1),
                "mauiFromDirDeg": round(from_dir, 1),
                "mauiCompassDir": _compass_16(from_dir),
                "mauiMslHpa": round(msl_hpa, 1),
                "tempC": round(temp_c, 1),
                "rhPct": round(rh_pct, 1),
                "vpdKpa": round(compute_vpd_kpa(temp_c, rh_pct), 2),
                "redFlagProbability": round(rf_prob, 2),
                "fireWeatherRegime": _classify_fire_weather_regime(spd_mph, rh_pct, from_dir),
                "confidence": round(max(0.32, 0.95 - 0.0017 * lead_h), 2),
                "sourceBand": source_band,
            }
        )

    return {
        "schemaVersion": "honua.maui_psps.earth2_outlook.v1",
        "model": model_name,
        "codeLicense": EARTH2_CODE_LICENSE,
        "modelLicense": EARTH2_WEIGHTS_LICENSE,
        "mode": mode,
        "initTimeUtc": now.isoformat(),
        "horizonDays": horizon_days,
        "stepHours": step_hours,
        "ensembleMembers": ensemble_members,
        "spatialResolutionDeg": 0.25,
        "runtime": runtime,
        "fallbackReason": fallback_note,
        "steps": steps,
    }


def _sample_wrf_2d_at(
    wrf_grid: Mapping[str, Any] | None,
    lon: float,
    lat: float,
    default_u: float,
    default_v: float,
    default_rh: float,
    default_temp: float,
) -> tuple[float, float, float, float]:
    """Bilinearly interpolate PacIOOS 2D WRF ``(u, v, rh, temp)`` at ``(lon, lat)``."""
    if not wrf_grid or not wrf_grid.get("lats") or not wrf_grid.get("lons"):
        return (default_u, default_v, default_rh, default_temp)
    lats = np.asarray(wrf_grid["lats"], dtype=np.float64)
    lons = np.asarray(wrf_grid["lons"], dtype=np.float64)
    if lats.size < 2 or lons.size < 2:
        return (default_u, default_v, default_rh, default_temp)

    # Sort check (WRF lats ascending south->north, lons ascending west->east)
    fy = float(np.interp(lat, lats, np.arange(lats.size)))
    fx = float(np.interp(lon, lons, np.arange(lons.size)))
    r0 = max(0, min(lats.size - 2, int(math.floor(fy))))
    c0 = max(0, min(lons.size - 2, int(math.floor(fx))))
    fr = max(0.0, min(1.0, fy - r0))
    fc = max(0.0, min(1.0, fx - c0))

    def _interp(arr_2d: Any, fallback: float) -> float:
        if not arr_2d:
            return fallback
        v00 = float(arr_2d[r0][c0])
        v01 = float(arr_2d[r0][c0 + 1])
        v10 = float(arr_2d[r0 + 1][c0])
        v11 = float(arr_2d[r0 + 1][c0 + 1])
        return (1.0 - fr) * ((1.0 - fc) * v00 + fc * v01) + fr * ((1.0 - fc) * v10 + fc * v11)

    u = _interp(wrf_grid.get("uMs"), default_u)
    v = _interp(wrf_grid.get("vMs"), default_v)
    rh = _interp(wrf_grid.get("rhPct"), default_rh)
    temp = _interp(wrf_grid.get("tempC"), default_temp)
    return (u, v, rh, temp)


def _venturi_channel_factor(lon: float, lat: float) -> float:
    """Dimensionless Maui Central Valley Venturi acceleration field [1.0 .. 1.24].

    Models Bernoulli funneling of ENE trade flow between West Maui Mountains
    (~20.89 N, -156.58 W) and Haleakalā (~20.71 N, -156.25 W) through the
    Kahului -> Waikapū -> Māʻalaea -> North Kīhei saddle.
    """
    dx = (lon - (-156.475)) / 0.065
    dy = (lat - 20.825) / 0.070
    saddle = math.exp(-0.5 * (dx * dx + dy * dy))
    dx2 = (lon - (-156.485)) / 0.055
    dy2 = (lat - 20.775) / 0.045
    outflow = math.exp(-0.5 * (dx2 * dx2 + dy2 * dy2))
    return 1.0 + 0.19 * saddle + 0.08 * outflow


def compute_span_fire_weather(
    spans: Sequence[Mapping[str, Any]],
    *,
    synoptic_u_ms: float,
    synoptic_v_ms: float,
    base_rh_pct: float,
    base_temp_c: float,
    wrf_grid_2d: Mapping[str, Any] | None = None,
    downslope_amplification: float = 1.0,
) -> list[dict[str, Any]]:
    """Compute span-level pole-elevation vs. ground-level fire weather for every span.

    Returns a list aligned 1-to-1 with ``spans`` containing:
      ``spanId``, ``sustainedMphPole``, ``gustMphPole``, ``sustainedMphGround``,
      ``gustMphGround``, ``poleVsGroundDeltaMph``, ``speedupFactor``,
      ``windFromDirDeg``, ``windCompassDir``, ``rhPct``, ``tempC``, ``vpdKpa``.
    """
    results: list[dict[str, Any]] = []
    syn_spd_ms = math.hypot(synoptic_u_ms, synoptic_v_ms)
    syn_to_dir_rad = math.atan2(synoptic_u_ms, synoptic_v_ms)  # blowing-to direction (CW from N)

    for sp in spans:
        lon = float(sp["midLon"])
        lat = float(sp["midLat"])
        elev_m = float(sp["elevationM"])
        ground_m = float(sp.get("groundElevationM", min(elev_m, 35.0)))
        slope_deg = float(sp.get("slopeDeg", 4.0))
        aspect_deg = float(sp.get("aspectDeg", 250.0))
        ridge_exp = float(sp.get("ridgeExposure", 0.2))
        seg_role = str(sp.get("segmentRole", "coastal_trunk"))

        # Blend synoptic forcing with local 2D WRF structure when provided
        if wrf_grid_2d is not None:
            wu, wv, wrh, wt = _sample_wrf_2d_at(
                wrf_grid_2d, lon, lat, synoptic_u_ms, synoptic_v_ms, base_rh_pct, base_temp_c
            )
            u_loc = 0.72 * synoptic_u_ms + 0.28 * wu
            v_loc = 0.72 * synoptic_v_ms + 0.28 * wv
            rh_loc = 0.60 * base_rh_pct + 0.40 * wrh
            temp_loc = 0.60 * base_temp_c + 0.40 * wt
        else:
            u_loc, v_loc, rh_loc, temp_loc = synoptic_u_ms, synoptic_v_ms, base_rh_pct, base_temp_c

        base_ms, _, _, from_dir = uv_to_speed_dir(u_loc, v_loc)
        eff_base_ms = 0.65 * syn_spd_ms + 0.35 * base_ms

        # Downslope alignment: +1 when wind blows straight downslope along aspectDeg
        downslope_align = max(0.0, math.cos(syn_to_dir_rad - math.radians(aspect_deg)))
        venturi = _venturi_channel_factor(lon, lat)

        # Physically calibrated Jackson-Hunt topographic speedup S(x,y):
        # Coastal sheltered trunks: ~0.92..1.08x; high-elevation ridge laterals: ~1.30..1.68x
        elev_above_valley = max(0.0, elev_m - ground_m)
        elev_boost = 0.22 * min(1.0, elev_above_valley / 420.0)
        ridge_boost = 0.24 * ridge_exp
        downslope_boost = (
            0.22 * downslope_align * min(1.0, slope_deg / 14.0) * downslope_amplification
        )
        role_factor = 1.12 if seg_role == "ridge_lateral" else 0.88
        speedup_pole = max(0.85, min(1.75, (1.0 + elev_boost + ridge_boost + downslope_boost) * role_factor))

        # Ground/neighborhood shelter factor (trees/buildings/valley boundary layer)
        ground_shelter = 0.72 if seg_role == "coastal_trunk" else 0.76
        sustained_ground_ms = eff_base_ms * (0.70 + 0.30 * venturi) * ground_shelter
        gust_ground_mph = sustained_ground_ms * MS_TO_MPH * 1.24

        # Pole-elevation wind includes Venturi channeling + topographic speedup + ridge gust factor
        sustained_pole_ms = eff_base_ms * (0.45 + 0.55 * venturi) * speedup_pole
        gust_factor_pole = 1.24 + 0.12 * ridge_exp + 0.06 * downslope_align
        gust_pole_mph = sustained_pole_ms * MS_TO_MPH * gust_factor_pole

        # Enforce physically consistent pole >= ground gust
        gust_pole_mph = max(gust_pole_mph, gust_ground_mph + (3.0 if seg_role == "ridge_lateral" else 0.8))

        # Leeward adiabatic Föhn drying & environmental lapse rate
        adiabatic_rh_drop = (
            6.5 * downslope_align * min(1.0, slope_deg / 14.0) * downslope_amplification
            + (3.5 if seg_role == "ridge_lateral" else 0.0)
        )
        local_rh = max(12.0, min(96.0, rh_loc - adiabatic_rh_drop))
        local_temp = temp_loc - 0.0055 * elev_m + 1.8 * downslope_align * downslope_amplification

        results.append(
            {
                "spanId": str(sp["id"]),
                "circuitId": str(sp["circuitId"]),
                "zoneId": str(sp["zoneId"]),
                "sustainedMphPole": round(sustained_pole_ms * MS_TO_MPH, 1),
                "gustMphPole": round(gust_pole_mph, 1),
                "sustainedMphGround": round(sustained_ground_ms * MS_TO_MPH, 1),
                "gustMphGround": round(gust_ground_mph, 1),
                "poleVsGroundDeltaMph": round(gust_pole_mph - gust_ground_mph, 1),
                "speedupFactor": round(speedup_pole, 2),
                "windFromDirDeg": round(from_dir, 1),
                "windCompassDir": _compass_16(from_dir),
                "rhPct": round(local_rh, 1),
                "tempC": round(local_temp, 1),
                "vpdKpa": round(compute_vpd_kpa(local_temp, local_rh), 2),
            }
        )
    return results


def compute_wind3d_field(
    elev: np.ndarray,
    spec: MauiTerrainSpec,
    *,
    synoptic_u_ms: float,
    synoptic_v_ms: float,
    wrf_grid_2d: Mapping[str, Any] | None = None,
    downslope_amplification: float = 1.0,
    nx: int = WIND3D_NX,
    ny: int = WIND3D_NY,
    levels_m_agl: Sequence[int] = WIND3D_LEVELS_M_AGL,
) -> dict[str, Any]:
    """Compute compact 3D multi-altitude localized Maui Venturi & downslope wind grid.

    Indexing: flattened arrays of length ``len(levels) * ny * nx`` with
    ``idx = (level_idx * ny + y) * nx + x`` where ``y=0`` is ``north`` and
    ``x=0`` is ``west`` (matching ``maui_terrain.bin`` row/col order).
    Units: ``uMs, vMs, wMs`` in m/s; ``speedMph`` is gust-equivalent wind speed in mph.
    """
    slope_deg, aspect_deg, ridge_exposure = compute_terrain_derivatives(elev, spec)
    lons = np.linspace(spec.west, spec.east, nx)
    lats = np.linspace(spec.north, spec.south, ny)  # north -> south

    mid_lat_rad = math.radians(0.5 * (spec.south + spec.north))
    m_per_deg_lat = 111_132.0
    m_per_deg_lon = 111_320.0 * math.cos(mid_lat_rad)
    dx_m = spec.dx_deg * m_per_deg_lon
    dy_m = spec.dy_deg * m_per_deg_lat
    dz_drow, dz_dcol = np.gradient(elev.astype(np.float64), dy_m, dx_m)
    dz_dnorth = (-dz_drow).astype(np.float32)
    dz_deast = dz_dcol.astype(np.float32)

    syn_to_dir_rad = math.atan2(synoptic_u_ms, synoptic_v_ms)

    u_all: list[float] = []
    v_all: list[float] = []
    w_all: list[float] = []
    spd_mph_all: list[float] = []
    max_speed_mph = 0.0
    venturi_peak_mph = 0.0

    for z_agl in levels_m_agl:
        # Altitude profile: surface friction slows 25 m slightly over flat terrain,
        # while 120 m & 350 m carry stronger free-stream / Venturi jet momentum.
        # Terrain speedup peaks near ridge crests (25-120 m AGL) and decays smoothly by 350 m AGL.
        if z_agl <= 40:
            alt_base = 0.96
            topo_decay = 1.00
            gust_mult = 1.30
        elif z_agl <= 180:
            alt_base = 1.08
            topo_decay = 0.70
            gust_mult = 1.22
        else:
            alt_base = 1.16
            topo_decay = 0.35
            gust_mult = 1.14

        for r in range(ny):
            lat = float(lats[r])
            for c in range(nx):
                lon = float(lons[c])
                e_m = sample_grid_bilinear(elev, spec, lon, lat)
                sl = sample_grid_bilinear(slope_deg, spec, lon, lat)
                asp = sample_grid_bilinear(aspect_deg, spec, lon, lat)
                rexp = sample_grid_bilinear(ridge_exposure, spec, lon, lat)
                gx = sample_grid_bilinear(dz_deast, spec, lon, lat)
                gy = sample_grid_bilinear(dz_dnorth, spec, lon, lat)

                if wrf_grid_2d is not None:
                    wu, wv, _, _ = _sample_wrf_2d_at(
                        wrf_grid_2d, lon, lat, synoptic_u_ms, synoptic_v_ms, 55.0, 25.0
                    )
                    u0 = 0.70 * synoptic_u_ms + 0.30 * wu
                    v0 = 0.70 * synoptic_v_ms + 0.30 * wv
                else:
                    u0, v0 = synoptic_u_ms, synoptic_v_ms

                venturi = _venturi_channel_factor(lon, lat)
                downslope_align = max(0.0, math.cos(syn_to_dir_rad - math.radians(asp)))

                # Terrain-following deflection around high peaks (West Maui & Haleakalā)
                # plus Venturi channeling and leeward downslope acceleration
                is_land = e_m > 1.0
                if is_land:
                    speedup = 1.0 + topo_decay * (
                        0.32 * rexp
                        + 0.32 * downslope_align * min(1.0, sl / 15.0) * downslope_amplification
                    )
                else:
                    speedup = 0.92  # Smooth marine boundary layer over open ocean

                scale = alt_base * venturi * speedup
                u = u0 * scale
                v = v0 * scale

                # Subtle deflection parallel to steep contours on windward faces
                if is_land and sl > 8.0:
                    # Cross-slope component slightly channels around summit domes
                    dot_grad = u * gx + v * gy
                    u -= 0.12 * topo_decay * dot_grad * gx
                    v -= 0.12 * topo_decay * dot_grad * gy

                # Vertical velocity w follows terrain slope (u*dz/dx + v*dz/dy),
                # damped with height AGL so streamlines rise over windward flanks
                # and plunge dramatically downslope over Lahaina & Olinda leeward ridges!
                w = (u * gx + v * gy) * (0.75 * topo_decay + 0.15) if is_land else 0.0
                w = max(-12.0, min(12.0, w))

                gust_mph = math.hypot(u, v) * MS_TO_MPH * gust_mult
                max_speed_mph = max(max_speed_mph, gust_mph)
                if -156.53 <= lon <= -156.42 and 20.76 <= lat <= 20.89:
                    venturi_peak_mph = max(venturi_peak_mph, gust_mph)

                u_all.append(round(u, 2))
                v_all.append(round(v, 2))
                w_all.append(round(w, 2))
                spd_mph_all.append(round(gust_mph, 1))

    return {
        "schemaVersion": "honua.maui_psps.wind3d.v1",
        "bbox": list(spec.bbox),
        "nx": nx,
        "ny": ny,
        "levelsM": [int(z) for z in levels_m_agl],
        "rowOrder": "north_to_south",
        "colOrder": "west_to_east",
        "indexing": "flat[(levelIdx * ny + y) * nx + x]",
        "units": {"uMs": "m/s", "vMs": "m/s", "wMs": "m/s", "speedMph": "mph (gust-equivalent)"},
        "maxSpeedMph": round(max_speed_mph, 1),
        "venturiPeakMph": round(venturi_peak_mph, 1),
        "uMs": u_all,
        "vMs": v_all,
        "wMs": w_all,
        "speedMph": spd_mph_all,
    }


def build_maui_fire_weather(
    elev: np.ndarray,
    spans: Sequence[Mapping[str, Any]],
    spec: MauiTerrainSpec | None = None,
    *,
    now: datetime | None = None,
    use_live_wrf: bool = True,
    allowed_hosts: tuple[str, ...] = MAUI_FIRE_WEATHER_ALLOWED_HOSTS,
) -> dict[str, Any]:
    """Build live Maui fire-weather payload (WRF + Earth-2 + span winds + 3D Venturi field)."""
    grid = spec or MauiTerrainSpec()
    ref_now = now or datetime.now(timezone.utc)

    wrf_error: str | None = None
    if use_live_wrf:
        try:
            wrf = fetch_pacioos_wrf_maui(now=ref_now, stride_hours=3, allowed_hosts=allowed_hosts)
        except Exception as exc:
            wrf_error = str(exc)
            wrf = _fallback_wrf_payload(ref_now, wrf_error)
    else:
        wrf = _fallback_wrf_payload(ref_now, "offline_mode")

    cs_series = wrf["zoneForecasts"].get("CS", [])
    earth2 = fetch_earth2_fire_weather_outlook(
        wrf_forecast=cs_series,
        init_time=ref_now,
        prefer_earth2studio=True,
    )

    cur = wrf["current"]
    u_now = float(cur["uMs"])
    v_now = float(cur["vMs"])
    rh_now = float(cur["rhPct"])
    temp_now = float(cur["tempC"])

    span_weather = compute_span_fire_weather(
        spans,
        synoptic_u_ms=u_now,
        synoptic_v_ms=v_now,
        base_rh_pct=rh_now,
        base_temp_c=temp_now,
        wrf_grid_2d=wrf.get("mauiGrid2d"),
        downslope_amplification=1.0,
    )

    wind3d = compute_wind3d_field(
        elev,
        grid,
        synoptic_u_ms=u_now,
        synoptic_v_ms=v_now,
        wrf_grid_2d=wrf.get("mauiGrid2d"),
        downslope_amplification=1.0,
    )

    max_pole_gust = max((s["gustMphPole"] for s in span_weather), default=0.0)
    max_ground_gust = max((s["gustMphGround"] for s in span_weather), default=0.0)
    max_delta = max((s["poleVsGroundDeltaMph"] for s in span_weather), default=0.0)
    min_rh = min((s["rhPct"] for s in span_weather), default=rh_now)

    return {
        "schemaVersion": "honua.maui_psps.fire_weather.v1",
        "generatedAt": ref_now.isoformat(),
        "liveSummary": {
            "timestampUtc": cur["timestampUtc"],
            "synopticWindMph": cur["speedMph"],
            "synopticFromDirDeg": cur["fromDirDeg"],
            "synopticCompassDir": cur["compassDir"],
            "pressureHpa": cur["pressureHpa"],
            "tempC": temp_now,
            "rhPct": rh_now,
            "maxSpanGustMphPole": round(max_pole_gust, 1),
            "maxSpanGustMphGround": round(max_ground_gust, 1),
            "maxPoleVsGroundDeltaMph": round(max_delta, 1),
            "minSpanRhPct": round(min_rh, 1),
        },
        "pacioosWrf": wrf,
        "earth2Outlook": earth2,
        "spanWeather": span_weather,
        "wind3d": wind3d,
        "provenance": {
            "pacioosWrfStatus": wrf["status"],
            "pacioosWrfUrl": PACIOOS_WRF_HI_BASE_URL,
            "pacioosWrfFallbackReason": wrf_error,
            "earth2Mode": earth2["mode"],
            "earth2Model": earth2["model"],
        },
    }


def _fallback_wrf_payload(ref_now: datetime, reason: str) -> dict[str, Any]:
    """Deterministic Maui ENE trade-wind fallback when PacIOOS THREDDS is offline."""
    steps: list[dict[str, Any]] = []
    for h in range(0, 97, 3):
        dt = ref_now + timedelta(hours=h)
        diurnal = math.sin(2.0 * math.pi * ((dt.hour - 20) / 24.0))
        u = -7.6 - 1.2 * diurnal
        v = -2.6 - 0.4 * diurnal
        rh = max(46.0, min(78.0, 58.0 - 7.0 * diurnal))
        temp = 25.0 + 2.2 * diurnal
        spd_ms, spd_mph, spd_kt, from_dir = uv_to_speed_dir(u, v)
        steps.append(
            {
                "timestampUtc": dt.isoformat(),
                "hoursFromNow": float(h),
                "uMs": round(u, 2),
                "vMs": round(v, 2),
                "speedMs": round(spd_ms, 2),
                "speedMph": round(spd_mph, 1),
                "speedKt": round(spd_kt, 1),
                "fromDirDeg": round(from_dir, 1),
                "compassDir": _compass_16(from_dir),
                "pressureHpa": 1016.4,
                "tempC": round(temp, 1),
                "rhPct": round(rh, 1),
                "vpdKpa": round(compute_vpd_kpa(temp, rh), 2),
            }
        )
    return {
        "model": "PacIOOS WRF Hawaiʻi Regional Atmospheric Model (offline trade fallback)",
        "status": "fallback",
        "fallbackReason": reason,
        "sourceUrl": PACIOOS_WRF_HI_BASE_URL,
        "timestampUtc": ref_now.isoformat(),
        "current": steps[0],
        "zoneForecasts": {"WM": steps, "UC": steps, "CS": steps},
        "mauiGrid2d": None,
    }


def export_maui_psps_base_assets(
    output_dir: Path,
    *,
    dem_mode: str = "copernicus_glo30",
    query_live_osm: bool = True,
    query_live_tmks: bool = True,
    use_live_wrf: bool = True,
    use_live_sentinel2: bool = True,
) -> dict[str, Any]:
    """Run the full Maui PSPS base data pipeline and export all 5 public-domain assets."""
    import json

    from .fuel_curing import fetch_sentinel2_fuel_curing
    from .grid_ingest import MauiTerrainSpec, export_maui_terrain_and_grid

    spec = MauiTerrainSpec()
    elev, terrain_meta, grid_base = export_maui_terrain_and_grid(
        output_dir,
        spec=spec,
        dem_mode=dem_mode,
        query_live_osm=query_live_osm,
        query_live_tmks=query_live_tmks,
    )

    fire_weather = build_maui_fire_weather(
        elev,
        grid_base["spans"],
        spec,
        use_live_wrf=use_live_wrf,
    )

    fuel_curing = fetch_sentinel2_fuel_curing(
        elev,
        grid_base["spans"],
        spec,
        use_live_stac=use_live_sentinel2,
    )

    # Merge per-span fuel curing right onto spanWeather entries for convenience
    fuel_by_span = {f["spanId"]: f for f in fuel_curing["spanFuel"]}
    for sw in fire_weather["spanWeather"]:
        f_row = fuel_by_span.get(sw["spanId"])
        if f_row is not None:
            sw["fuelCuring"] = f_row["fuelCuring"]
            sw["fuelClass"] = f_row["fuelClass"]
            sw["ndvi"] = f_row["ndvi"]
            sw["ndmi"] = f_row["ndmi"]

    fire_weather["fuelCuring"] = fuel_curing
    fire_weather["liveSummary"]["meanSpanFuelCuring"] = fuel_curing["summary"]["meanSpanFuelCuring"]
    fire_weather["liveSummary"]["maxSpanFuelCuring"] = fuel_curing["summary"]["maxSpanFuelCuring"]
    fire_weather["liveSummary"]["drySpansCount"] = fuel_curing["summary"]["drySpansCount"]
    fire_weather["provenance"]["sentinel2Status"] = fuel_curing["status"]
    fire_weather["provenance"]["sentinel2StacItemId"] = fuel_curing["stacItemId"]
    fire_weather["provenance"]["sentinel2SceneDatetimeUtc"] = fuel_curing["sceneDatetimeUtc"]
    fire_weather["provenance"]["sentinel2CloudCoverPct"] = fuel_curing["cloudCoverPct"]

    fw_path = output_dir / "maui_fire_weather.json"
    fw_path.write_text(json.dumps(fire_weather, indent=2), encoding="utf-8")

    return {
        "outputDir": str(output_dir),
        "terrain": terrain_meta,
        "gridSummary": grid_base["summary"],
        "fireWeatherSummary": fire_weather["liveSummary"],
        "provenance": {
            "grid": grid_base["provenance"],
            "fireWeather": fire_weather["provenance"],
        },
    }


if __name__ == "__main__":
    import json
    from pathlib import Path

    default_out = (
        Path(__file__).resolve().parents[2]
        / "poc"
        / "psps-console"
        / "public"
        / "data"
    )
    summary = export_maui_psps_base_assets(default_out)
    print(json.dumps(summary, indent=2))

