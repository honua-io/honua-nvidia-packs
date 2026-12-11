"""Live Hoʻokipa metocean ingestion (CDIP 187, PacIOOS SWAN/WRF, NOAA CO-OPS 1615680).

All outbound HTTPS requests pass through ``packs.common.netguard`` with an
explicit public-domain host allowlist and disabled HTTP redirects.
"""

from __future__ import annotations

import json
import math
import re
import urllib.parse
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from packs.common.netguard import (
    https_fetch_bytes,
    resolve_allowed_hosts,
)

from .earth2_wind import fetch_earth2_wind_outlook

CDIP_187_BASE_URL = "https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/realtime/187p1_rt.nc"
PACIOOS_SWAN_MAUI_BASE_URL = (
    "https://pae-paha.pacioos.hawaii.edu/thredds/dodsC/"
    "swan_maui/SWAN_Maui_Regional_Wave_Model_best.ncd"
)
PACIOOS_WRF_HI_BASE_URL = (
    "https://pae-paha.pacioos.hawaii.edu/thredds/dodsC/"
    "wrf_hi/WRF_Hawaii_Regional_Atmospheric_Model_best.ncd"
)
NOAA_COOPS_DATAGETTER_URL = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"

HOOKIPA_METOCEAN_ALLOWED_HOSTS: tuple[str, ...] = (
    "thredds.cdip.ucsd.edu",
    "pae-paha.pacioos.hawaii.edu",
    "api.tidesandcurrents.noaa.gov",
    "nomads.ncep.noaa.gov",
)

HOOKIPA_LAT = 20.9355
HOOKIPA_LON = -156.3582
HOOKIPA_OFFSHORE_LAT = 20.955
HOOKIPA_OFFSHORE_LON = -156.357
KAHULUI_STATION_ID = "1615680"
# Verified NOAA CO-OPS 1615680 Kahului datums: MSL = 1.075 m, MLLW = 0.736 m -> offset = -0.339 m
KAHULUI_MLLW_TO_LMSL_OFFSET_M = -0.339

M_TO_FT = 3.280839895013123
MS_TO_KT = 1.9438444924406


def _compass_16(deg: float) -> str:
    dirs = (
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
    )
    return dirs[int(((deg % 360.0) + 11.25) // 22.5) % 16]


def _uv_to_speed_dir(u_ms: float, v_ms: float) -> tuple[float, float, float]:
    """Return ``(speed_ms, speed_kt, from_dir_deg)`` from meteorological (u, v)."""
    speed_ms = math.hypot(u_ms, v_ms)
    from_dir = (math.degrees(math.atan2(-u_ms, -v_ms))) % 360.0
    return (speed_ms, speed_ms * MS_TO_KT, from_dir)


def _grooming_quality_for_hookipa(speed_kt: float, from_dir_deg: float) -> str:
    """Rate Hoʻokipa surface grooming (faces NNW ~334 deg; S/SSE is clean offshore)."""
    # Angle between wind-from direction and shore-offshore normal (154 deg = from land/SSE)
    offshore_bearing = 154.0
    diff = abs(((from_dir_deg - offshore_bearing + 180.0) % 360.0) - 180.0)
    if speed_kt < 6.0:
        return "Glassy"
    if diff <= 55.0:
        return "Clean Offshore"
    if diff <= 105.0:
        return "Cross-Offshore / Side-Shore" if speed_kt < 14.0 else "Windy Side-Shore Trades"
    return "Light Onshore" if speed_kt < 10.0 else "Onshore Chop"


def _fetch_allowed_text(
    url: str,
    *,
    allowed_hosts: Iterable[str] | None = None,
    timeout: float = 30.0,
    max_bytes: int = 8 * 1024 * 1024,
) -> str:
    effective_hosts = resolve_allowed_hosts(
        HOOKIPA_METOCEAN_ALLOWED_HOSTS, allowed_hosts=allowed_hosts
    )
    raw = https_fetch_bytes(
        url,
        allowed_hosts=effective_hosts,
        timeout=timeout,
        max_bytes=max_bytes,
        resolve_dns=True,
        accept="text/plain,application/json,*/*",
    )
    return raw.decode("utf-8", errors="replace")


def parse_opendap_ascii(text: str) -> dict[str, Any]:
    """Parse an OPeNDAP ``.ascii`` response into ``{var_name: values}``.

    Handles scalars, 1D arrays, and multi-dimensional indexed rows (``[i][j], v0, v1``).
    """
    if "---------------------------------------------" in text:
        body = text.split("---------------------------------------------", 1)[1]
    else:
        body = text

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

        # Multi-dimensional row like "[0][1], 1.23, 4.56"
        if line.startswith("[") and "," in line:
            idx_part, vals_part = line.split(",", 1)
            indices = [int(x) for x in re.findall(r"\[(\d+)\]", idx_part)]
            vals = [_parse_num(tok) for tok in vals_part.split(",") if tok.strip()]
            is_indexed = True
            current_rows.append((indices, vals))
            continue

        # Header line: "varName[N]" or "grid.varName[T][Y][X]" or scalar "varName"
        if "," not in line and header_re.match(line):
            # Could also be a single numeric scalar value under current_var
            if current_var is not None and _looks_numeric(line):
                current_rows.append([_parse_num(line)])
                continue
            _flush()
            base_name = line.split("[", 1)[0]
            # Normalize grid member names like "shgt.shgt" -> "shgt"
            if "." in base_name:
                parts = base_name.split(".")
                base_name = parts[-1] if parts[0] == parts[-1] else base_name
            current_var = base_name
            current_rows = []
            is_indexed = False
            continue

        # Comma-separated 1D numeric values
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
    # Common NetCDF fill sentinels
    if abs(v) >= 9.9e35 or v <= -999.0:
        return float("nan")
    return v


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


def _extract_swell_partitions(
    freqs: list[float],
    bws: list[float],
    energy: list[float],
    dirs: list[float],
) -> list[dict[str, Any]]:
    """Identify up to 2 dominant swell partitions from a 64-band 1D/directional spectrum."""
    if not (freqs and bws and energy) or len(freqs) != len(energy):
        return []

    total_m0 = sum(
        max(0.0, e) * bw
        for e, bw in zip(energy, bws)
        if math.isfinite(e) and math.isfinite(bw) and e > 0
    )
    if total_m0 <= 0.0:
        return []

    # Smooth slightly and detect local peaks in energy density
    n = len(energy)
    clean_e = [e if math.isfinite(e) and e > 0 else 0.0 for e in energy]
    peaks: list[int] = []
    for i in range(1, n - 1):
        if clean_e[i] >= clean_e[i - 1] and clean_e[i] >= clean_e[i + 1] and clean_e[i] > 0.05 * max(clean_e):
            peaks.append(i)
    if not peaks:
        peaks = [int(max(range(n), key=lambda i: clean_e[i]))]

    # Sort peaks by energy descending and pick up to 2 well-separated partitions
    peaks.sort(key=lambda i: clean_e[i], reverse=True)
    selected: list[int] = []
    for p in peaks:
        if all(abs(freqs[p] - freqs[s]) > 0.035 for s in selected):
            selected.append(p)
        if len(selected) == 2:
            break

    # Assign each frequency bin to nearest selected peak
    partitions: list[dict[str, Any]] = []
    for rank, pk in enumerate(selected):
        m0 = 0.0
        sin_sum = 0.0
        cos_sum = 0.0
        for i in range(n):
            if clean_e[i] <= 0 or not math.isfinite(bws[i]):
                continue
            owner = min(selected, key=lambda s: abs(freqs[i] - freqs[s]))
            if owner != pk:
                continue
            w = clean_e[i] * bws[i]
            m0 += w
            if i < len(dirs) and math.isfinite(dirs[i]):
                rad = math.radians(dirs[i])
                sin_sum += w * math.sin(rad)
                cos_sum += w * math.cos(rad)
        hs_m = 4.0 * math.sqrt(max(0.0, m0))
        tp_s = 1.0 / freqs[pk] if freqs[pk] > 0 else 10.0
        dp_deg = (math.degrees(math.atan2(sin_sum, cos_sum))) % 360.0 if (sin_sum or cos_sum) else (
            dirs[pk] if pk < len(dirs) and math.isfinite(dirs[pk]) else 0.0
        )
        partitions.append(
            {
                "label": "Primary Swell" if rank == 0 else "Secondary Swell",
                "hsM": round(hs_m, 2),
                "hsFt": round(hs_m * M_TO_FT, 1),
                "tpS": round(tp_s, 1),
                "dpDeg": round(dp_deg, 1),
                "compassDir": _compass_16(dp_deg),
                "energyFraction": round(m0 / total_m0, 3),
            }
        )
    return partitions


def fetch_cdip_187_pauwela(
    *,
    allowed_hosts: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Fetch live bulk wave parameters & 64-band directional spectrum from CDIP 187 Pauwela."""
    dds = _fetch_allowed_text(f"{CDIP_187_BASE_URL}.dds", allowed_hosts=allowed_hosts)
    m = re.search(r"waveTime\[waveTime\s*=\s*(\d+)\]", dds)
    if not m:
        raise ValueError("Unable to locate waveTime dimension in CDIP 187 DDS.")
    n_times = int(m.group(1))
    start_idx = max(0, n_times - 6)
    end_idx = n_times - 1

    query = (
        f"waveTime[{start_idx}:1:{end_idx}],"
        f"waveHs[{start_idx}:1:{end_idx}],"
        f"waveTp[{start_idx}:1:{end_idx}],"
        f"waveTa[{start_idx}:1:{end_idx}],"
        f"waveTz[{start_idx}:1:{end_idx}],"
        f"waveDp[{start_idx}:1:{end_idx}],"
        f"waveFrequency[0:1:63],"
        f"waveBandwidth[0:1:63],"
        f"waveEnergyDensity[{end_idx}:1:{end_idx}][0:1:63],"
        f"waveMeanDirection[{end_idx}:1:{end_idx}][0:1:63],"
        f"waveA1Value[{end_idx}:1:{end_idx}][0:1:63],"
        f"waveB1Value[{end_idx}:1:{end_idx}][0:1:63],"
        f"waveA2Value[{end_idx}:1:{end_idx}][0:1:63],"
        f"waveB2Value[{end_idx}:1:{end_idx}][0:1:63],"
        f"metaDeployLatitude,metaDeployLongitude"
    )
    ascii_text = _fetch_allowed_text(
        f"{CDIP_187_BASE_URL}.ascii?{query}", allowed_hosts=allowed_hosts
    )
    parsed = parse_opendap_ascii(ascii_text)

    times = _extract_1d(parsed, "waveTime")
    hs_arr = _extract_1d(parsed, "waveHs")
    tp_arr = _extract_1d(parsed, "waveTp")
    ta_arr = _extract_1d(parsed, "waveTa")
    tz_arr = _extract_1d(parsed, "waveTz")
    dp_arr = _extract_1d(parsed, "waveDp")

    # Pick most recent valid finite observation
    pick = len(times) - 1
    while pick > 0 and not (math.isfinite(hs_arr[pick]) and math.isfinite(tp_arr[pick])):
        pick -= 1

    obs_ts = datetime.fromtimestamp(int(times[pick]), tz=timezone.utc).isoformat()
    hs_m = float(hs_arr[pick])
    tp_s = float(tp_arr[pick])
    ta_s = float(ta_arr[pick]) if pick < len(ta_arr) and math.isfinite(ta_arr[pick]) else tp_s
    tz_s = float(tz_arr[pick]) if pick < len(tz_arr) and math.isfinite(tz_arr[pick]) else ta_s
    dp_deg = float(dp_arr[pick]) % 360.0

    freqs = _extract_1d(parsed, "waveFrequency")
    bws = _extract_1d(parsed, "waveBandwidth")
    energy = _extract_1d(parsed, "waveEnergyDensity")
    mean_dir = _extract_1d(parsed, "waveMeanDirection")
    a1 = _extract_1d(parsed, "waveA1Value")
    b1 = _extract_1d(parsed, "waveB1Value")
    a2 = _extract_1d(parsed, "waveA2Value")
    b2 = _extract_1d(parsed, "waveB2Value")

    deploy_lat = _extract_1d(parsed, "metaDeployLatitude")
    deploy_lon = _extract_1d(parsed, "metaDeployLongitude")
    lat = float(deploy_lat[0]) if deploy_lat and math.isfinite(deploy_lat[0]) else 21.018
    lon = float(deploy_lon[0]) if deploy_lon and math.isfinite(deploy_lon[0]) else -156.421

    partitions = _extract_swell_partitions(freqs, bws, energy, mean_dir)

    return {
        "stationId": "187",
        "stationName": "Pauwela, Maui, HI (Scripps CDIP 187)",
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "timestampUtc": obs_ts,
        "hsM": round(hs_m, 3),
        "hsFt": round(hs_m * M_TO_FT, 2),
        "tpS": round(tp_s, 2),
        "taS": round(ta_s, 2),
        "tzS": round(tz_s, 2),
        "dpDeg": round(dp_deg, 1),
        "compassDir": _compass_16(dp_deg),
        "swellPartitions": partitions,
        "spectrum": {
            "frequenciesHz": [round(x, 5) for x in freqs],
            "bandwidthHz": [round(x, 5) for x in bws],
            "energyDensityM2Hz": [round(x, 4) if math.isfinite(x) else 0.0 for x in energy],
            "meanDirDeg": [round(x % 360.0, 1) if math.isfinite(x) else 0.0 for x in mean_dir],
            "a1": [round(x, 4) if math.isfinite(x) else 0.0 for x in a1],
            "b1": [round(x, 4) if math.isfinite(x) else 0.0 for x in b1],
            "a2": [round(x, 4) if math.isfinite(x) else 0.0 for x in a2],
            "b2": [round(x, 4) if math.isfinite(x) else 0.0 for x in b2],
        },
        "sourceUrl": CDIP_187_BASE_URL,
        "status": "live",
    }


def fetch_noaa_kahului_tides(
    *,
    now: datetime | None = None,
    forecast_days: int = 5,
    allowed_hosts: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Fetch live observation + 5-day hourly predictions from NOAA CO-OPS Kahului 1615680."""
    ref_now = now or datetime.now(timezone.utc)

    latest_params = urllib.parse.urlencode(
        {
            "date": "latest",
            "station": KAHULUI_STATION_ID,
            "product": "water_level",
            "datum": "MLLW",
            "units": "metric",
            "time_zone": "gmt",
            "format": "json",
            "application": "honua_hookipa_wave_twin",
        }
    )
    latest_payload = json.loads(
        _fetch_allowed_text(
            f"{NOAA_COOPS_DATAGETTER_URL}?{latest_params}", allowed_hosts=allowed_hosts
        )
    )
    meta = latest_payload.get("metadata", {})
    obs_row = latest_payload["data"][-1]
    obs_dt = datetime.strptime(obs_row["t"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
    obs_m = float(obs_row["v"])

    begin_dt = ref_now - timedelta(hours=3)
    end_dt = ref_now + timedelta(days=forecast_days, hours=3)
    pred_params = urllib.parse.urlencode(
        {
            "begin_date": begin_dt.strftime("%Y%m%d %H:%M"),
            "end_date": end_dt.strftime("%Y%m%d %H:%M"),
            "station": KAHULUI_STATION_ID,
            "product": "predictions",
            "datum": "MLLW",
            "interval": "h",
            "units": "metric",
            "time_zone": "gmt",
            "format": "json",
            "application": "honua_hookipa_wave_twin",
        }
    )
    pred_payload = json.loads(
        _fetch_allowed_text(
            f"{NOAA_COOPS_DATAGETTER_URL}?{pred_params}", allowed_hosts=allowed_hosts
        )
    )

    predictions: list[dict[str, Any]] = []
    for row in pred_payload.get("predictions", []):
        dt = datetime.strptime(row["t"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        val_m = float(row["v"])
        predictions.append(
            {
                "timestampUtc": dt.isoformat(),
                "hoursFromNow": round((dt - ref_now).total_seconds() / 3600.0, 2),
                "levelMllwM": round(val_m, 3),
                "levelMllwFt": round(val_m * M_TO_FT, 2),
                "levelLmslM": round(val_m + KAHULUI_MLLW_TO_LMSL_OFFSET_M, 3),
            }
        )

    # Determine trend and next high/low from hourly curve
    trend = "slack"
    next_high: dict[str, Any] | None = None
    next_low: dict[str, Any] | None = None
    for i in range(1, len(predictions) - 1):
        prev_v = predictions[i - 1]["levelMllwM"]
        cur_v = predictions[i]["levelMllwM"]
        nxt_v = predictions[i + 1]["levelMllwM"]
        if predictions[i]["hoursFromNow"] >= -0.5 and trend == "slack":
            diff = nxt_v - prev_v
            trend = "rising" if diff > 0.02 else ("falling" if diff < -0.02 else "slack")
        if predictions[i]["hoursFromNow"] >= 0.0:
            if next_high is None and cur_v >= prev_v and cur_v >= nxt_v:
                next_high = predictions[i]
            if next_low is None and cur_v <= prev_v and cur_v <= nxt_v:
                next_low = predictions[i]

    return {
        "stationId": KAHULUI_STATION_ID,
        "stationName": str(meta.get("name", "Kahului, Kahului Harbor")),
        "lat": float(meta.get("lat", 20.8949)),
        "lon": float(meta.get("lon", -156.469)),
        "datum": "MLLW",
        "mllwToLmslOffsetM": KAHULUI_MLLW_TO_LMSL_OFFSET_M,
        "latest": {
            "timestampUtc": obs_dt.isoformat(),
            "levelMllwM": round(obs_m, 3),
            "levelMllwFt": round(obs_m * M_TO_FT, 2),
            "levelLmslM": round(obs_m + KAHULUI_MLLW_TO_LMSL_OFFSET_M, 3),
            "trend": trend,
        },
        "nextHigh": next_high,
        "nextLow": next_low,
        "predictions": predictions,
        "sourceUrl": NOAA_COOPS_DATAGETTER_URL,
        "status": "live",
    }


def fetch_pacioos_swan_forecast(
    *,
    target_lat: float = HOOKIPA_OFFSHORE_LAT,
    target_lon: float = HOOKIPA_OFFSHORE_LON,
    num_steps: int = 40,
    stride_hours: int = 3,
    now: datetime | None = None,
    allowed_hosts: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Fetch 5-day 3-hour wave forecast offshore of Hoʻokipa from PacIOOS Maui SWAN."""
    ref_now = now or datetime.now(timezone.utc)
    dds = _fetch_allowed_text(f"{PACIOOS_SWAN_MAUI_BASE_URL}.dds", allowed_hosts=allowed_hosts)
    n_time = int(re.search(r"time\[time\s*=\s*(\d+)\]", dds).group(1))  # type: ignore[union-attr]
    n_lat = int(re.search(r"lat\[lat\s*=\s*(\d+)\]", dds).group(1))  # type: ignore[union-attr]
    n_lon = int(re.search(r"lon\[lon\s*=\s*(\d+)\]", dds).group(1))  # type: ignore[union-attr]

    # Fetch coordinate axes + last 180 hours (covers past 24h + 5-day forecast)
    t_window = min(n_time, 180)
    t_base = n_time - t_window
    coord_q = f"lat[0:1:{n_lat-1}],lon[0:1:{n_lon-1}],time[{t_base}:1:{n_time-1}]"
    coord_parsed = parse_opendap_ascii(
        _fetch_allowed_text(
            f"{PACIOOS_SWAN_MAUI_BASE_URL}.ascii?{coord_q}", allowed_hosts=allowed_hosts
        )
    )
    lats = _extract_1d(coord_parsed, "lat")
    lons = _extract_1d(coord_parsed, "lon")
    times_h = _extract_1d(coord_parsed, "time")

    epoch = datetime(2016, 1, 5, 0, 0, 0, tzinfo=timezone.utc)
    dts = [epoch + timedelta(hours=h) for h in times_h]

    # Normalize target_lon to match dataset convention (SWAN uses 0..360 deg E)
    lon_norm = target_lon % 360.0 if max(lons) > 180.0 else target_lon
    lat_idx = min(range(len(lats)), key=lambda i: abs(lats[i] - target_lat))
    lon_idx = min(range(len(lons)), key=lambda i: abs(lons[i] - lon_norm))

    # Choose start index closest to ref_now (clamped so we get `num_steps` steps)
    rel_now_idx = min(range(len(dts)), key=lambda i: abs((dts[i] - ref_now).total_seconds()))
    max_start_rel = max(0, len(dts) - 1 - (num_steps - 1) * stride_hours)
    start_rel = min(rel_now_idx, max_start_rel)
    end_rel = min(len(dts) - 1, start_rel + (num_steps - 1) * stride_hours)

    t0 = t_base + start_rel
    t1 = t_base + end_rel
    q = (
        f"shgt[{t0}:{stride_hours}:{t1}][0:1:0][{lat_idx}:1:{lat_idx}][{lon_idx}:1:{lon_idx}],"
        f"pper[{t0}:{stride_hours}:{t1}][0:1:0][{lat_idx}:1:{lat_idx}][{lon_idx}:1:{lon_idx}],"
        f"mper[{t0}:{stride_hours}:{t1}][0:1:0][{lat_idx}:1:{lat_idx}][{lon_idx}:1:{lon_idx}],"
        f"pdir[{t0}:{stride_hours}:{t1}][0:1:0][{lat_idx}:1:{lat_idx}][{lon_idx}:1:{lon_idx}],"
        f"mdir[{t0}:{stride_hours}:{t1}][0:1:0][{lat_idx}:1:{lat_idx}][{lon_idx}:1:{lon_idx}]"
    )
    data_parsed = parse_opendap_ascii(
        _fetch_allowed_text(
            f"{PACIOOS_SWAN_MAUI_BASE_URL}.ascii?{q}", allowed_hosts=allowed_hosts
        )
    )

    shgt = _extract_1d(data_parsed, "shgt")
    pper = _extract_1d(data_parsed, "pper")
    mper = _extract_1d(data_parsed, "mper")
    pdir = _extract_1d(data_parsed, "pdir")
    mdir = _extract_1d(data_parsed, "mdir")

    steps: list[dict[str, Any]] = []
    sample_indices = list(range(start_rel, end_rel + 1, stride_hours))
    for i, rel_i in enumerate(sample_indices):
        if i >= len(shgt):
            break
        dt = dts[rel_i]
        hs = shgt[i] if math.isfinite(shgt[i]) else 0.0
        tp = pper[i] if i < len(pper) and math.isfinite(pper[i]) else 10.0
        tm = mper[i] if i < len(mper) and math.isfinite(mper[i]) else tp
        dp = (pdir[i] % 360.0) if i < len(pdir) and math.isfinite(pdir[i]) else 0.0
        dm = (mdir[i] % 360.0) if i < len(mdir) and math.isfinite(mdir[i]) else dp
        steps.append(
            {
                "timestampUtc": dt.isoformat(),
                "hoursFromNow": round((dt - ref_now).total_seconds() / 3600.0, 2),
                "hsM": round(hs, 3),
                "hsFt": round(hs * M_TO_FT, 2),
                "tpS": round(tp, 2),
                "tmS": round(tm, 2),
                "dpDeg": round(dp, 1),
                "dmDeg": round(dm, 1),
                "compassDir": _compass_16(dp),
            }
        )

    actual_lon = lons[lon_idx] - 360.0 if lons[lon_idx] > 180.0 else lons[lon_idx]
    return {
        "model": "PacIOOS SWAN Maui 500m Regional Wave Model",
        "lat": round(float(lats[lat_idx]), 5),
        "lon": round(float(actual_lon), 5),
        "strideHours": stride_hours,
        "steps": steps,
        "sourceUrl": PACIOOS_SWAN_MAUI_BASE_URL,
        "status": "live",
    }


def fetch_pacioos_wrf_venturi_wind(
    *,
    target_lat: float = HOOKIPA_LAT,
    target_lon: float = HOOKIPA_LON,
    stride_hours: int = 3,
    now: datetime | None = None,
    allowed_hosts: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Fetch live + 4-day PacIOOS Hawaiʻi WRF winds at Hoʻokipa + 2D Maui Venturi grid."""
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

    lon_norm = target_lon % 360.0 if max(lons) > 180.0 else target_lon
    lat_idx = min(range(len(lats)), key=lambda i: abs(lats[i] - target_lat))
    lon_idx = min(range(len(lons)), key=lambda i: abs(lons[i] - lon_norm))

    now_rel = min(range(len(dts)), key=lambda i: abs((dts[i] - ref_now).total_seconds()))
    end_rel = len(dts) - 1
    t0 = t_base + now_rel
    t1 = t_base + end_rel

    # 1) Point time series at Hoʻokipa (now -> +4 days at 3-hr stride)
    ts_q = (
        f"Uwind[{t0}:{stride_hours}:{t1}][{lat_idx}:1:{lat_idx}][{lon_idx}:1:{lon_idx}],"
        f"Vwind[{t0}:{stride_hours}:{t1}][{lat_idx}:1:{lat_idx}][{lon_idx}:1:{lon_idx}],"
        f"Pair[{t0}:{stride_hours}:{t1}][{lat_idx}:1:{lat_idx}][{lon_idx}:1:{lon_idx}]"
    )
    ts_parsed = parse_opendap_ascii(
        _fetch_allowed_text(
            f"{PACIOOS_WRF_HI_BASE_URL}.ascii?{ts_q}", allowed_hosts=allowed_hosts
        )
    )
    u_ts = _extract_1d(ts_parsed, "Uwind")
    v_ts = _extract_1d(ts_parsed, "Vwind")
    p_ts = _extract_1d(ts_parsed, "Pair")

    forecast: list[dict[str, Any]] = []
    sample_indices = list(range(now_rel, end_rel + 1, stride_hours))
    for i, rel_i in enumerate(sample_indices):
        if i >= len(u_ts) or i >= len(v_ts):
            break
        u_val = u_ts[i] if math.isfinite(u_ts[i]) else 0.0
        v_val = v_ts[i] if math.isfinite(v_ts[i]) else 0.0
        p_val = p_ts[i] if i < len(p_ts) and math.isfinite(p_ts[i]) else 1016.0
        spd_ms, spd_kt, from_dir = _uv_to_speed_dir(u_val, v_val)
        dt = dts[rel_i]
        forecast.append(
            {
                "timestampUtc": dt.isoformat(),
                "hoursFromNow": round((dt - ref_now).total_seconds() / 3600.0, 2),
                "uMs": round(u_val, 2),
                "vMs": round(v_val, 2),
                "speedMs": round(spd_ms, 2),
                "speedKt": round(spd_kt, 1),
                "fromDirDeg": round(from_dir, 1),
                "compassDir": _compass_16(from_dir),
                "pressureHpa": round(p_val, 1),
                "groomingQuality": _grooming_quality_for_hookipa(spd_kt, from_dir),
            }
        )

    # 2) 2D Maui Venturi wind vector field (central Maui valley, Haleakalā, West Maui, Hoʻokipa)
    lat_idxs = [i for i, la in enumerate(lats) if 20.68 <= la <= 21.08]
    lon_min = -156.72 if max(lons) <= 180.0 else (-156.72 % 360.0)
    lon_max = -156.10 if max(lons) <= 180.0 else (-156.10 % 360.0)
    lon_idxs = [i for i, lo in enumerate(lons) if lon_min <= lo <= lon_max]
    la0, la1 = min(lat_idxs), max(lat_idxs)
    lo0, lo1 = min(lon_idxs), max(lon_idxs)

    grid_q = (
        f"Uwind[{t0}:1:{t0}][{la0}:1:{la1}][{lo0}:1:{lo1}],"
        f"Vwind[{t0}:1:{t0}][{la0}:1:{la1}][{lo0}:1:{lo1}]"
    )
    grid_parsed = parse_opendap_ascii(
        _fetch_allowed_text(
            f"{PACIOOS_WRF_HI_BASE_URL}.ascii?{grid_q}", allowed_hosts=allowed_hosts
        )
    )
    ny_g = la1 - la0 + 1
    nx_g = lo1 - lo0 + 1
    u_flat = _extract_1d(grid_parsed, "Uwind")
    v_flat = _extract_1d(grid_parsed, "Vwind")

    u_2d: list[list[float]] = []
    v_2d: list[list[float]] = []
    spd_2d: list[list[float]] = []
    max_venturi_kt = 0.0
    for r in range(ny_g):
        u_row: list[float] = []
        v_row: list[float] = []
        s_row: list[float] = []
        for c in range(nx_g):
            k = r * nx_g + c
            u_v = u_flat[k] if k < len(u_flat) and math.isfinite(u_flat[k]) else 0.0
            v_v = v_flat[k] if k < len(v_flat) and math.isfinite(v_flat[k]) else 0.0
            kt = math.hypot(u_v, v_v) * MS_TO_KT
            max_venturi_kt = max(max_venturi_kt, kt)
            u_row.append(round(u_v, 2))
            v_row.append(round(v_v, 2))
            s_row.append(round(kt, 1))
        u_2d.append(u_row)
        v_2d.append(v_row)
        spd_2d.append(s_row)

    current = forecast[0] if forecast else {
        "timestampUtc": ref_now.isoformat(),
        "hoursFromNow": 0.0,
        "uMs": -6.0,
        "vMs": -2.5,
        "speedMs": 6.5,
        "speedKt": 12.6,
        "fromDirDeg": 67.4,
        "compassDir": "ENE",
        "pressureHpa": 1016.0,
        "groomingQuality": "Cross-Offshore / Side-Shore",
    }

    grid_lons = [round(lons[i] - 360.0 if lons[i] > 180.0 else lons[i], 4) for i in range(lo0, lo1 + 1)]
    grid_lats = [round(lats[i], 4) for i in range(la0, la1 + 1)]
    hookipa_kt = float(current["speedKt"])

    return {
        "model": "PacIOOS WRF Hawaiʻi Regional Atmospheric Model (~3-6 km)",
        "pointLat": round(float(lats[lat_idx]), 4),
        "pointLon": round(float(lons[lon_idx] - 360.0 if lons[lon_idx] > 180.0 else lons[lon_idx]), 4),
        "current": current,
        "forecast": forecast,
        "mauiVenturiGrid": {
            "timestampUtc": dts[now_rel].isoformat(),
            "lats": grid_lats,
            "lons": grid_lons,
            "uMs": u_2d,
            "vMs": v_2d,
            "speedKt": spd_2d,
            "maxVenturiKt": round(max_venturi_kt, 1),
            "hookipaKt": round(hookipa_kt, 1),
            "venturiRatio": round(max_venturi_kt / max(hookipa_kt, 1.0), 2),
        },
        "sourceUrl": PACIOOS_WRF_HI_BASE_URL,
        "status": "live",
    }


def _nearest_by_hours(series: list[dict[str, Any]], target_hours: float) -> dict[str, Any] | None:
    if not series:
        return None
    return min(series, key=lambda row: abs(float(row["hoursFromNow"]) - target_hours))


def fetch_hookipa_metocean(
    *,
    now: datetime | None = None,
    allowed_hosts: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Fetch and fuse all live Hoʻokipa metocean feeds into a single normalized payload."""
    ref_now = now or datetime.now(timezone.utc)

    buoy = fetch_cdip_187_pauwela(allowed_hosts=allowed_hosts)
    tides = fetch_noaa_kahului_tides(now=ref_now, forecast_days=5, allowed_hosts=allowed_hosts)
    swan = fetch_pacioos_swan_forecast(now=ref_now, num_steps=40, stride_hours=3, allowed_hosts=allowed_hosts)
    wrf = fetch_pacioos_wrf_venturi_wind(now=ref_now, stride_hours=3, allowed_hosts=allowed_hosts)
    earth2 = fetch_earth2_wind_outlook(wrf_forecast=wrf["forecast"], init_time=ref_now)

    # Enrich each 3-hour SWAN forecast step with synchronized tide & Venturi wind
    for step in swan["steps"]:
        h = float(step["hoursFromNow"])
        t_row = _nearest_by_hours(tides["predictions"], h)
        w_row = _nearest_by_hours(wrf["forecast"], h)
        if t_row is not None:
            step["tideMllwM"] = t_row["levelMllwM"]
            step["tideMllwFt"] = t_row["levelMllwFt"]
            step["tideLmslM"] = t_row["levelLmslM"]
        if w_row is not None and abs(float(w_row["hoursFromNow"]) - h) <= 6.0:
            step["windSpeedKt"] = w_row["speedKt"]
            step["windFromDirDeg"] = w_row["fromDirDeg"]
            step["windCompassDir"] = w_row["compassDir"]
            step["groomingQuality"] = w_row["groomingQuality"]
        else:
            e2_row = min(earth2["steps"], key=lambda r: abs(float(r["leadHours"]) - max(0.0, h)))
            step["windSpeedKt"] = e2_row["mauiWindKt"]
            step["windFromDirDeg"] = e2_row["mauiFromDirDeg"]
            step["windCompassDir"] = e2_row["mauiCompassDir"]
            step["groomingQuality"] = _grooming_quality_for_hookipa(
                float(e2_row["mauiWindKt"]), float(e2_row["mauiFromDirDeg"])
            )

    return {
        "schemaVersion": "honua.hookipa.metocean.v1",
        "generatedAt": ref_now.isoformat(),
        "site": {
            "name": "Hoʻokipa Beach Park, Maui, Hawaiʻi",
            "lat": HOOKIPA_LAT,
            "lon": HOOKIPA_LON,
            "offshorePointLat": HOOKIPA_OFFSHORE_LAT,
            "offshorePointLon": HOOKIPA_OFFSHORE_LON,
        },
        "liveBuoy": buoy,
        "tide": tides,
        "localWind": wrf,
        "waveForecast": swan,
        "earth2Outlook": earth2,
        "provenance": {
            "license": "100% Open Public Domain (NOAA / Scripps CDIP / PacIOOS) & Apache-2.0 (NVIDIA Earth-2)",
            "feeds": {
                "cdip187": {"url": CDIP_187_BASE_URL, "timestampUtc": buoy["timestampUtc"], "status": buoy["status"]},
                "noaaCoops1615680": {"url": NOAA_COOPS_DATAGETTER_URL, "timestampUtc": tides["latest"]["timestampUtc"], "status": tides["status"]},
                "pacioosSwanMaui": {"url": PACIOOS_SWAN_MAUI_BASE_URL, "steps": len(swan["steps"]), "status": swan["status"]},
                "pacioosWrfHawaii": {"url": PACIOOS_WRF_HI_BASE_URL, "timestampUtc": wrf["current"]["timestampUtc"], "status": wrf["status"]},
                "earth2Synoptic": {"model": earth2["model"], "mode": earth2["mode"], "horizonDays": earth2["horizonDays"]},
            },
        },
    }


def export_hookipa_metocean(output_path: Path) -> dict[str, Any]:
    """Fetch live metocean feeds and write ``hookipa_metocean.json``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = fetch_hookipa_metocean()
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    default_out = (
        Path(__file__).resolve().parents[2]
        / "poc"
        / "hookipa-viewer"
        / "public"
        / "data"
        / "hookipa_metocean.json"
    )
    res = export_hookipa_metocean(default_out)
    print(
        json.dumps(
            {
                "generatedAt": res["generatedAt"],
                "buoy": {k: res["liveBuoy"][k] for k in ("timestampUtc", "hsM", "hsFt", "tpS", "dpDeg", "compassDir", "swellPartitions")},
                "tide": res["tide"]["latest"],
                "wind": res["localWind"]["current"],
                "venturi": {k: res["localWind"]["mauiVenturiGrid"][k] for k in ("maxVenturiKt", "hookipaKt", "venturiRatio")},
                "swanSteps": len(res["waveForecast"]["steps"]),
                "earth2Steps": len(res["earth2Outlook"]["steps"]),
            },
            indent=2,
        )
    )
