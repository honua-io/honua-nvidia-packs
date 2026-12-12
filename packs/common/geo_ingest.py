"""Reusable resilient geospatial ingest, route-alias deduplication, and bias auditing (RS-12).

Encapsulates three empirically motivated geospatial ingest safeguards:
  1. ``deduplicate_corridor_lines`` — Per-corridor and global ``unary_union`` +
     near-parallel (``<= 2 m``) centerline and cross-corridor route-alias
     deduplication in metric CRS (eliminating 1.39x–1.72x TIGERweb/OSM route-alias
     double-counting without truncating genuine branching spur roads).
  2. ``fetch_with_fallback`` — Bounded-retry, ordered multi-endpoint HTTPS fetch
     strictly routed through ``packs.common.netguard`` (fail-closed on SSRF,
     allowlist, redirect, or size-cap violations; fast fallback on 403/404).
  3. ``audit_polygon_match_bias`` — Class-conditional spatial match-rate bias
     auditor (Pearson chi-squared test + match-rate gap) catching vintage/canopy
     selection bias so footprint presence is never leaked as a model feature.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import math
import re
import time
import urllib.error
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import geopandas as gpd
import numpy as np
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .netguard import (
    OutboundUrlRejectedError,
    https_fetch_bytes,
    validate_outbound_https_url,
)

DEFAULT_CORRIDOR_NAME_COLUMNS: tuple[str, ...] = (
    "corridor_name",
    "corridor",
    "name",
    "road_name",
    "ref",
    "NAME",
    "REF",
)

DEFAULT_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

_ROUTE_NUMBER_RE = re.compile(
    r"\b(?:highway|hwy|state\s+rte|state\s+route|sr|rte|route|us|interstate|i|ca)[-\s#]*(\d+[a-z]?)\b",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 1. Corridor Line & Route-Alias Deduplication
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorridorDeduplicationResult:
    """Deduplicated linear corridor geometries and length inflation telemetry."""

    corridor_unions: dict[str, BaseGeometry]
    all_lines_union: BaseGeometry | None
    raw_total_km: float
    deduplicated_total_km: float
    corridor_totals_km: dict[str, float]
    inflation_factor: float
    cross_corridor_aliases_removed: int
    metric_crs: str


def extract_route_number(label: str) -> str | None:
    """Extract canonical highway/route number token from a road label (e.g. 'Highway 236' -> '236')."""
    if not label:
        return None
    match = _ROUTE_NUMBER_RE.search(str(label))
    return match.group(1).lower() if match else None


def _detect_corridor_column(gdf: gpd.GeoDataFrame) -> str | None:
    for col in DEFAULT_CORRIDOR_NAME_COLUMNS:
        if col in gdf.columns:
            return col
    return None


def _resolve_metric_crs(gdf: gpd.GeoDataFrame, metric_crs: str | None) -> str:
    if metric_crs is not None and str(metric_crs).strip():
        return str(metric_crs).strip()
    if gdf.crs is not None and gdf.crs.is_projected:
        return gdf.crs.to_string()
    work = gdf if gdf.crs is not None else gdf.set_crs("EPSG:4326")
    try:
        estimated = work.estimate_utm_crs()
        if estimated is not None:
            return estimated.to_string()
    except Exception:
        pass
    return "EPSG:3857"


def deduplicate_line_geometries(
    geoms: Sequence[BaseGeometry],
    *,
    parallel_tol_m: float = 2.0,
) -> BaseGeometry | None:
    """Merge exact and near-parallel (``<= parallel_tol_m``) duplicate centerlines in metric CRS.

    Removes exact collinear overlap via ``unary_union`` / ``difference``, then checks
    whether remaining segments lie predominantly within ``parallel_tol_m`` of an
    already-kept centerline (eliminating reprojection chord sag or dual-digitized
    route aliases without truncating genuine branching spur roads).
    """
    if parallel_tol_m < 0.0 or not math.isfinite(parallel_tol_m):
        raise ValueError(f"parallel_tol_m must be finite and >= 0; got {parallel_tol_m}.")

    feats = [g for g in geoms if g is not None and not g.is_empty and float(g.length) > 1e-3]
    if not feats:
        return None
    if len(feats) == 1:
        return feats[0]

    feats.sort(key=lambda g: float(g.length), reverse=True)
    kept: list[BaseGeometry] = [feats[0]]
    accum_union: BaseGeometry = feats[0]
    accum_buf: BaseGeometry | None = (
        feats[0].buffer(parallel_tol_m, quad_segs=2) if parallel_tol_m > 0.0 else None
    )

    for g in feats[1:]:
        if accum_buf is not None and not g.intersects(accum_buf):
            kept.append(g)
            accum_union = unary_union([accum_union, g])
            accum_buf = unary_union([accum_buf, g.buffer(parallel_tol_m, quad_segs=2)])
            continue

        rem_exact = g.difference(accum_union)
        if rem_exact.is_empty or float(rem_exact.length) <= 1e-3:
            continue

        if accum_buf is not None:
            rem_buf = rem_exact.difference(accum_buf)
            if rem_buf.is_empty or float(rem_buf.length) <= parallel_tol_m:
                continue
            chosen = rem_buf if (float(rem_buf.length) / float(rem_exact.length) < 0.90) else rem_exact
            accum_buf = unary_union([accum_buf, chosen.buffer(parallel_tol_m, quad_segs=2)])
        else:
            chosen = rem_exact

        kept.append(chosen)
        accum_union = unary_union([accum_union, chosen])

    return unary_union(kept)


def deduplicate_corridor_lines(
    lines: gpd.GeoDataFrame | None,
    *,
    corridor_col: str | None = None,
    subname_col: str | None = None,
    metric_crs: str | None = None,
    parallel_tol_m: float = 2.0,
    cross_corridor_overlap_threshold: float = 0.99,
) -> CorridorDeduplicationResult:
    """Deduplicate overlapping linear route aliases per-corridor and globally in metric CRS.

    Handles both:
      1. Within-corridor TIGERweb/OSM route aliases sharing identical or near-parallel
         (``<= parallel_tol_m``) centerlines via ``unary_union`` and buffered difference.
      2. Cross-corridor mis-attributed alias segments (a non-numbered alias row in
         corridor A that is ``>= cross_corridor_overlap_threshold`` collinear with
         another corridor B's officially numbered route).
    """
    if parallel_tol_m < 0.0 or not math.isfinite(parallel_tol_m):
        raise ValueError(f"parallel_tol_m must be finite and >= 0; got {parallel_tol_m}.")
    if not (0.0 < cross_corridor_overlap_threshold <= 1.0):
        raise ValueError(
            "cross_corridor_overlap_threshold must be in (0, 1]; "
            f"got {cross_corridor_overlap_threshold}."
        )

    if lines is None or lines.empty:
        return CorridorDeduplicationResult(
            corridor_unions={},
            all_lines_union=None,
            raw_total_km=0.0,
            deduplicated_total_km=0.0,
            corridor_totals_km={},
            inflation_factor=1.0,
            cross_corridor_aliases_removed=0,
            metric_crs=metric_crs or "EPSG:3857",
        )

    valid_rows = lines[lines.geometry.notna() & (~lines.geometry.is_empty)].copy()
    if valid_rows.empty:
        return CorridorDeduplicationResult(
            corridor_unions={},
            all_lines_union=None,
            raw_total_km=0.0,
            deduplicated_total_km=0.0,
            corridor_totals_km={},
            inflation_factor=1.0,
            cross_corridor_aliases_removed=0,
            metric_crs=metric_crs or "EPSG:3857",
        )

    target_crs = _resolve_metric_crs(valid_rows, metric_crs)
    if valid_rows.crs is None:
        valid_rows = valid_rows.set_crs("EPSG:4326").to_crs(target_crs)
    elif valid_rows.crs.to_string() != target_crs:
        valid_rows = valid_rows.to_crs(target_crs)

    raw_total_km = float(valid_rows.geometry.length.sum() / 1000.0)
    eff_corridor_col = corridor_col if (corridor_col and corridor_col in valid_rows.columns) else _detect_corridor_column(valid_rows)

    if eff_corridor_col is None:
        all_union = deduplicate_line_geometries(list(valid_rows.geometry), parallel_tol_m=parallel_tol_m)
        dedup_km = float(all_union.length / 1000.0) if all_union is not None else 0.0
        inflation = (raw_total_km / dedup_km) if dedup_km > 0.0 else 1.0
        return CorridorDeduplicationResult(
            corridor_unions={},
            all_lines_union=all_union,
            raw_total_km=round(raw_total_km, 6),
            deduplicated_total_km=round(dedup_km, 6),
            corridor_totals_km={},
            inflation_factor=round(inflation, 6),
            cross_corridor_aliases_removed=0,
            metric_crs=target_crs,
        )

    valid_rows["_corridor_key"] = (
        valid_rows[eff_corridor_col]
        .fillna("Unnamed Corridor")
        .astype(str)
        .str.strip()
        .replace("", "Unnamed Corridor")
    )

    if subname_col is not None and subname_col in valid_rows.columns:
        eff_subname_col: str | None = subname_col
    elif "name" in valid_rows.columns and eff_corridor_col != "name":
        eff_subname_col = "name"
    else:
        eff_subname_col = None

    corridor_route_nums: dict[str, str | None] = {
        str(cname): extract_route_number(str(cname))
        for cname in valid_rows["_corridor_key"].unique()
    }
    primary_route_unions: dict[str, BaseGeometry] = {}
    if eff_subname_col is not None:
        for cname_raw, grp in valid_rows.groupby("_corridor_key"):
            cname = str(cname_raw)
            rnum = corridor_route_nums[cname]
            if rnum is None:
                continue
            sub_names = grp[eff_subname_col].fillna("").astype(str)
            matching = grp[sub_names.map(lambda s: extract_route_number(s) == rnum)]
            if not matching.empty:
                primary_route_unions[cname] = unary_union(list(matching.geometry))

    corridor_unions: dict[str, BaseGeometry] = {}
    cross_removed = 0

    for cname_raw, grp in valid_rows.groupby("_corridor_key"):
        cname = str(cname_raw)
        kept_geoms: list[BaseGeometry] = []
        rnum = corridor_route_nums[cname]

        for _, row in grp.iterrows():
            geom = row.geometry
            seg_len = float(geom.length)
            if seg_len <= 1e-6:
                continue
            is_cross_alias = False
            if eff_subname_col is not None and primary_route_unions:
                seg_rnum = extract_route_number(str(row[eff_subname_col] or ""))
                # Only test rows that do NOT carry this corridor's own official route number
                if rnum is None or seg_rnum != rnum:
                    for other_cname, other_geom in primary_route_unions.items():
                        if other_cname == cname:
                            continue
                        if geom.intersects(other_geom):
                            overlap_frac = float(geom.intersection(other_geom).length) / seg_len
                            if overlap_frac >= cross_corridor_overlap_threshold:
                                is_cross_alias = True
                                cross_removed += 1
                                break
            if not is_cross_alias:
                kept_geoms.append(geom)

        if kept_geoms:
            merged = deduplicate_line_geometries(kept_geoms, parallel_tol_m=parallel_tol_m)
            if merged is not None and not merged.is_empty:
                corridor_unions[cname] = merged

    all_union = (
        deduplicate_line_geometries(list(corridor_unions.values()), parallel_tol_m=parallel_tol_m)
        if corridor_unions
        else None
    )
    dedup_km = float(all_union.length / 1000.0) if all_union is not None else 0.0
    corridor_totals_km = {
        cname: round(float(geom.length / 1000.0), 6)
        for cname, geom in sorted(corridor_unions.items(), key=lambda kv: -kv[1].length)
    }
    inflation = (raw_total_km / dedup_km) if dedup_km > 0.0 else 1.0

    return CorridorDeduplicationResult(
        corridor_unions=corridor_unions,
        all_lines_union=all_union,
        raw_total_km=round(raw_total_km, 6),
        deduplicated_total_km=round(dedup_km, 6),
        corridor_totals_km=corridor_totals_km,
        inflation_factor=round(inflation, 6),
        cross_corridor_aliases_removed=cross_removed,
        metric_crs=target_crs,
    )


# ---------------------------------------------------------------------------
# 2. Resilient Multi-Endpoint HTTPS Fetch via `netguard`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FetchAttempt:
    """Single attempt record inside ``fetch_with_fallback``."""

    endpoint: str
    attempt: int
    ok: bool
    status_code: int | None
    error: str | None
    elapsed_ms: float


@dataclass(frozen=True)
class FetchFallbackResult:
    """Successful response payload plus complete attempt/fallback audit trail."""

    url: str
    endpoint_index: int
    payload: bytes
    attempts: tuple[FetchAttempt, ...]
    used_fallback: bool


class AllEndpointsFailedError(RuntimeError):
    """Raised when every configured endpoint fails after bounded retries."""

    def __init__(self, message: str, attempts: Sequence[FetchAttempt]) -> None:
        super().__init__(message)
        self.attempts = tuple(attempts)


def fetch_with_fallback(
    urls: Sequence[str],
    *,
    allowed_hosts: Iterable[str] | None = None,
    allowed_host_suffixes: Iterable[str] | None = None,
    max_retries_per_endpoint: int = 2,
    backoff_seconds: float = 0.5,
    max_backoff_seconds: float = 5.0,
    timeout: float = 30.0,
    max_bytes: int = 8 * 1024 * 1024,
    resolve_dns: bool = True,
    headers: Mapping[str, str] | None = None,
    accept: str = "*/*",
    retryable_status_codes: frozenset[int] = DEFAULT_RETRYABLE_STATUS_CODES,
    sleep_fn: Callable[[float], None] = time.sleep,
    fetch_fn: Callable[..., bytes] | None = None,
) -> FetchFallbackResult:
    """Fetch bounded bytes across ordered fallback endpoints strictly via ``packs.common.netguard``.

    Security & resilience guarantees:
      - Every candidate URL is validated upfront through ``validate_outbound_https_url``
        (HTTPS-only, host/suffix allowlist, no raw IPs/IMDS, no ``/vsi*``, global DNS).
        Any ``OutboundUrlRejectedError`` fails closed IMMEDIATELY without retry.
      - Transient HTTP errors (408/429/5xx) and network timeouts retry up to
        ``max_retries_per_endpoint`` with bounded exponential backoff.
      - Non-retryable endpoint HTTP errors (e.g. 403/404) advance immediately to
        the next fallback endpoint without wasting retry budget.
    """
    if not urls:
        raise ValueError("fetch_with_fallback requires at least one candidate URL.")
    if max_retries_per_endpoint < 0:
        raise ValueError(f"max_retries_per_endpoint must be >= 0; got {max_retries_per_endpoint}.")
    if backoff_seconds < 0.0 or max_backoff_seconds < 0.0:
        raise ValueError("backoff_seconds and max_backoff_seconds must be >= 0.")

    # Fail closed immediately if ANY configured endpoint violates netguard policy
    validated_urls = [
        validate_outbound_https_url(
            url,
            allowed_hosts=allowed_hosts,
            allowed_host_suffixes=allowed_host_suffixes,
            resolve_dns=resolve_dns,
        )
        for url in urls
    ]

    effective_fetch = fetch_fn if fetch_fn is not None else https_fetch_bytes
    attempts: list[FetchAttempt] = []
    max_attempts = 1 + int(max_retries_per_endpoint)

    for ep_idx, url in enumerate(validated_urls):
        for attempt_idx in range(max_attempts):
            t0 = time.perf_counter()
            try:
                payload = effective_fetch(
                    url,
                    allowed_hosts=allowed_hosts,
                    allowed_host_suffixes=allowed_host_suffixes,
                    timeout=timeout,
                    max_bytes=max_bytes,
                    resolve_dns=resolve_dns,
                    headers=headers,
                    accept=accept,
                )
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                attempts.append(
                    FetchAttempt(
                        endpoint=url,
                        attempt=attempt_idx + 1,
                        ok=True,
                        status_code=200,
                        error=None,
                        elapsed_ms=elapsed,
                    )
                )
                return FetchFallbackResult(
                    url=url,
                    endpoint_index=ep_idx,
                    payload=payload,
                    attempts=tuple(attempts),
                    used_fallback=ep_idx > 0,
                )
            except OutboundUrlRejectedError:
                # Security policy violations (SSRF, redirects, size-cap) NEVER retry or fallback
                raise
            except urllib.error.HTTPError as exc:
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                code = int(getattr(exc, "code", 0) or 0)
                attempts.append(
                    FetchAttempt(
                        endpoint=url,
                        attempt=attempt_idx + 1,
                        ok=False,
                        status_code=code,
                        error=f"HTTP {code}: {exc.reason}",
                        elapsed_ms=elapsed,
                    )
                )
                if code not in retryable_status_codes or attempt_idx + 1 >= max_attempts:
                    break
                delay = min(backoff_seconds * (2.0**attempt_idx), max_backoff_seconds)
                if delay > 0.0:
                    sleep_fn(delay)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                attempts.append(
                    FetchAttempt(
                        endpoint=url,
                        attempt=attempt_idx + 1,
                        ok=False,
                        status_code=None,
                        error=str(exc),
                        elapsed_ms=elapsed,
                    )
                )
                if attempt_idx + 1 >= max_attempts:
                    break
                delay = min(backoff_seconds * (2.0**attempt_idx), max_backoff_seconds)
                if delay > 0.0:
                    sleep_fn(delay)

    summary = "; ".join(f"{a.endpoint} (attempt {a.attempt}: {a.error})" for a in attempts)
    raise AllEndpointsFailedError(
        f"All {len(validated_urls)} endpoint(s) failed after {len(attempts)} attempt(s): {summary}",
        attempts=attempts,
    )


# ---------------------------------------------------------------------------
# 3. Polygon Vintage / Class Selection Bias Auditor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassMatchRate:
    """Spatial match rate summary for one target class."""

    label: str
    total: int
    matched: int
    match_rate: float
    eligible_for_test: bool


@dataclass(frozen=True)
class PolygonMatchBiasAudit:
    """Statistical audit detecting vintage/canopy selection bias in polygon joins."""

    total_records: int
    overall_match_rate: float
    per_class: tuple[ClassMatchRate, ...]
    max_rate_gap: float
    min_to_max_ratio: float
    chi2_statistic: float
    degrees_of_freedom: int
    p_value: float
    bias_detected: bool
    severity: Literal["none", "moderate", "high"]
    recommendation: str


def _gamma_p_series(a: float, z: float) -> float:
    term = 1.0 / a
    total = term
    for n in range(1, 250):
        term *= z / (a + n)
        total += term
        if abs(term) <= abs(total) * 1e-13:
            break
    return total * math.exp(-z + a * math.log(z) - math.lgamma(a))


def _gamma_q_cf(a: float, z: float) -> float:
    fpmin = 1e-30
    b = z + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) >= fpmin else 1.0 / fpmin
    h = d
    for i in range(1, 250):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-13:
            break
    return h * math.exp(-z + a * math.log(z) - math.lgamma(a))


def _chi2_sf(chi2: float, df: int) -> float:
    """Pure-stdlib upper-tail chi-squared survival function ``P(X >= chi2)``."""
    if df <= 0 or chi2 <= 0.0:
        return 1.0
    a = 0.5 * float(df)
    z = 0.5 * float(chi2)
    if z < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _gamma_p_series(a, z)))
    return max(0.0, min(1.0, _gamma_q_cf(a, z)))


def audit_polygon_match_bias(
    labels: Sequence[Any] | np.ndarray,
    matched: Sequence[bool] | np.ndarray,
    *,
    max_rate_gap_threshold: float = 0.05,
    alpha: float = 0.01,
    min_class_count: int = 10,
) -> PolygonMatchBiasAudit:
    """Detect class-conditional vintage/canopy selection bias in polygon footprint joins.

    Computes per-class spatial match rates, maximum match-rate gap, min/max match
    ratio, and Pearson's chi-squared test of independence across all classes with
    at least ``min_class_count`` records. Flags ``bias_detected=True`` when BOTH
    ``max_rate_gap >= max_rate_gap_threshold`` AND ``p_value <= alpha`` (catching
    anti-leakage hazards such as post-fire building footprint dropout where
    Destroyed structures match at 42.3% vs 64.9% for No Damage).
    """
    if max_rate_gap_threshold < 0.0 or max_rate_gap_threshold > 1.0:
        raise ValueError(f"max_rate_gap_threshold must be in [0, 1]; got {max_rate_gap_threshold}.")
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1]; got {alpha}.")
    if min_class_count < 1:
        raise ValueError(f"min_class_count must be >= 1; got {min_class_count}.")

    lbl_arr = np.asarray(labels, dtype=object)
    m_arr = np.asarray(matched, dtype=bool)
    if lbl_arr.ndim != 1 or m_arr.ndim != 1 or len(lbl_arr) != len(m_arr):
        raise ValueError(
            f"labels and matched must be 1D sequences of equal length; got {lbl_arr.shape} and {m_arr.shape}."
        )
    total_n = int(len(lbl_arr))
    if total_n == 0:
        return PolygonMatchBiasAudit(
            total_records=0,
            overall_match_rate=0.0,
            per_class=(),
            max_rate_gap=0.0,
            min_to_max_ratio=1.0,
            chi2_statistic=0.0,
            degrees_of_freedom=0,
            p_value=1.0,
            bias_detected=False,
            severity="none",
            recommendation="No records supplied for polygon match bias audit.",
        )

    overall_matched = int(np.count_nonzero(m_arr))
    overall_rate = overall_matched / float(total_n)

    grouped_totals: dict[str, int] = {}
    grouped_matched: dict[str, int] = {}
    for lbl_raw, is_hit in zip(lbl_arr.tolist(), m_arr.tolist()):
        key = "Unknown" if lbl_raw is None else str(lbl_raw)
        grouped_totals[key] = grouped_totals.get(key, 0) + 1
        if is_hit:
            grouped_matched[key] = grouped_matched.get(key, 0) + 1

    per_class: list[ClassMatchRate] = []
    for key in sorted(grouped_totals.keys()):
        tot = grouped_totals[key]
        hit = grouped_matched.get(key, 0)
        per_class.append(
            ClassMatchRate(
                label=key,
                total=tot,
                matched=hit,
                match_rate=round(hit / float(tot), 6),
                eligible_for_test=tot >= min_class_count,
            )
        )

    eligible = [c for c in per_class if c.eligible_for_test]
    if len(eligible) < 2:
        return PolygonMatchBiasAudit(
            total_records=total_n,
            overall_match_rate=round(overall_rate, 6),
            per_class=tuple(per_class),
            max_rate_gap=0.0,
            min_to_max_ratio=1.0,
            chi2_statistic=0.0,
            degrees_of_freedom=0,
            p_value=1.0,
            bias_detected=False,
            severity="none",
            recommendation="Fewer than 2 classes meet min_class_count; insufficient data for bias test.",
        )

    rates = [c.matched / float(c.total) for c in eligible]
    min_rate = min(rates)
    max_rate = max(rates)
    max_gap = max_rate - min_rate
    ratio = (min_rate / max_rate) if max_rate > 0.0 else 1.0

    # Pearson chi-squared test on K x 2 contingency table ([matched, unmatched])
    elig_total = sum(c.total for c in eligible)
    elig_matched = sum(c.matched for c in eligible)
    elig_unmatched = elig_total - elig_matched
    chi2 = 0.0
    df = len(eligible) - 1
    if elig_matched > 0 and elig_unmatched > 0:
        p_hit = elig_matched / float(elig_total)
        p_miss = elig_unmatched / float(elig_total)
        for c in eligible:
            exp_hit = c.total * p_hit
            exp_miss = c.total * p_miss
            obs_miss = c.total - c.matched
            if exp_hit > 0.0:
                chi2 += ((c.matched - exp_hit) ** 2) / exp_hit
            if exp_miss > 0.0:
                chi2 += ((obs_miss - exp_miss) ** 2) / exp_miss
        p_val = _chi2_sf(chi2, df)
    else:
        p_val = 1.0

    bias_detected = (max_gap >= max_rate_gap_threshold) and (p_val <= alpha)
    severity: Literal["none", "moderate", "high"]
    if bias_detected and max_gap >= 0.15:
        severity = "high"
    elif bias_detected:
        severity = "moderate"
    else:
        severity = "none"

    if bias_detected:
        rec = (
            f"Selection/vintage bias detected ({severity}; gap={max_gap:.1%}, p={p_val:.3g}): "
            "DO NOT use polygon match presence, footprint area, or join-null indicators as model features; "
            "restrict footprint polygons strictly to spatial masks or pre-event verified layers."
        )
    else:
        rec = (
            f"No statistically significant class-conditional match bias detected "
            f"(gap={max_gap:.1%}, p={p_val:.3g})."
        )

    return PolygonMatchBiasAudit(
        total_records=total_n,
        overall_match_rate=round(overall_rate, 6),
        per_class=tuple(per_class),
        max_rate_gap=round(max_gap, 6),
        min_to_max_ratio=round(ratio, 6),
        chi2_statistic=round(chi2, 6),
        degrees_of_freedom=df,
        p_value=float(p_val),
        bias_detected=bias_detected,
        severity=severity,
        recommendation=rec,
    )


def audit_spatial_join_match_bias(
    points_gdf: gpd.GeoDataFrame,
    polygons_gdf: gpd.GeoDataFrame,
    label_col: str,
    *,
    predicate: str = "intersects",
    max_rate_gap_threshold: float = 0.05,
    alpha: float = 0.01,
    min_class_count: int = 10,
) -> PolygonMatchBiasAudit:
    """Run a spatial join between ``points_gdf`` and ``polygons_gdf`` and audit match-rate bias."""
    if label_col not in points_gdf.columns:
        raise ValueError(f"Column {label_col!r} not found in points_gdf.")
    if points_gdf.empty:
        return audit_polygon_match_bias([], [])

    polys = polygons_gdf
    if points_gdf.crs is not None and polys.crs is not None and polys.crs != points_gdf.crs:
        polys = polys.to_crs(points_gdf.crs)

    if polys.empty:
        matched_flags = np.zeros(len(points_gdf), dtype=bool)
    else:
        work_pts = points_gdf[[label_col, "geometry"]].copy()
        work_pts["_orig_idx"] = np.arange(len(work_pts), dtype=np.int64)
        joined = gpd.sjoin(work_pts, polys[["geometry"]], how="left", predicate=predicate)
        hit_indices = set(joined.loc[joined["index_right"].notna(), "_orig_idx"].tolist())
        matched_flags = np.array([i in hit_indices for i in range(len(work_pts))], dtype=bool)

    return audit_polygon_match_bias(
        points_gdf[label_col].tolist(),
        matched_flags,
        max_rate_gap_threshold=max_rate_gap_threshold,
        alpha=alpha,
        min_class_count=min_class_count,
    )


__all__ = [
    "AllEndpointsFailedError",
    "ClassMatchRate",
    "CorridorDeduplicationResult",
    "DEFAULT_CORRIDOR_NAME_COLUMNS",
    "DEFAULT_RETRYABLE_STATUS_CODES",
    "FetchAttempt",
    "FetchFallbackResult",
    "PolygonMatchBiasAudit",
    "audit_polygon_match_bias",
    "audit_spatial_join_match_bias",
    "deduplicate_corridor_lines",
    "deduplicate_line_geometries",
    "extract_route_number",
    "fetch_with_fallback",
]
