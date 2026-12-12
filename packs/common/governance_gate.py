"""Fail-closed dataset governance gate for wildfire and geospatial ML packs (RS-23).

Enforces four non-negotiable data governance invariants before training or
inference:
1. Commercial-safe license check (rejects ``CC-BY-NC-*``, ShareAlike ``*-SA*``,
   copyleft, proprietary, and unknown licenses).
2. Pre-event temporal cutoff check (``acquisition_date < event_ignition``).
3. Stuck/flatlined sensor audit (flags broken ``0.0 mph`` RAWS stations such as
   ``PPEC1`` before MOS fitting or verification).
4. Asymmetric NoData vs. target-rate leakage audit (catches field-only or
   post-fire missingness patterns that leak the target label before modeling).

Apache-2.0. Pure NumPy + Pandas.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

COMMERCIAL_SAFE_LICENSES: frozenset[str] = frozenset(
    {
        "APACHE-2.0",
        "MIT",
        "BSD-2-CLAUSE",
        "BSD-3-CLAUSE",
        "ISC",
        "CC0-1.0",
        "CC-BY-4.0",
        "CC-BY-3.0",
        "CC-BY-2.0",
        "OPENMDW-1.1",
        "MPL-2.0",
        "ODC-BY-1.0",
        "PUBLIC-DOMAIN",
        "US-PUBLIC-DOMAIN",
        "USGS-PUBLIC-DOMAIN",
        "NOAA-PUBLIC-DOMAIN",
        "NASA-PUBLIC-DOMAIN",
        "USDA-PUBLIC-DOMAIN",
        "PD",
    }
)

_FORBIDDEN_LICENSE_TOKENS = re.compile(
    r"(^|[-_\s])(NC|SA|ND|GPL|AGPL|LGPL|NONCOMMERCIAL|PROPRIETARY|UNKNOWN|UNSPECIFIED)($|[-_\s0-9])",
    re.IGNORECASE,
)


class GovernanceViolationError(ValueError):
    """Fail-closed exception raised when a dataset fails governance validation."""


def _normalize_license(license_id: str) -> str:
    raw = str(license_id or "").strip()
    if not raw:
        return ""
    norm = re.sub(r"[\s_]+", "-", raw.upper())
    norm = re.sub(r"-+", "-", norm).strip("-")
    # Normalize common public-domain spellings
    if norm in {"PUBLIC-DOMAIN-US-GOVERNMENT", "U.S.-PUBLIC-DOMAIN", "PUBLICDOMAIN"}:
        return "PUBLIC-DOMAIN"
    return norm


def _parse_utc(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


@dataclass
class DatasetGovernanceGate:
    """Fail-closed governance gate for commercial licensing, temporal cutoffs, and data QA."""

    allowed_licenses: frozenset[str] = field(default_factory=lambda: COMMERCIAL_SAFE_LICENSES)

    def assert_commercial_license(self, license_id: str, *, dataset_name: str = "") -> str:
        """Verify ``license_id`` is on the commercial-safe allowlist.

        Rejects ``CC-BY-NC-*``, ``*-SA*`` (ShareAlike), copyleft, proprietary,
        empty, or unknown licenses with :class:`GovernanceViolationError`.
        """
        label = dataset_name or "<unnamed>"
        norm = _normalize_license(license_id)
        if not norm:
            raise GovernanceViolationError(
                f"Dataset {label} has empty/unknown license; commercial-safe license required"
            )
        if _FORBIDDEN_LICENSE_TOKENS.search(norm):
            raise GovernanceViolationError(
                f"Dataset {label} license {license_id!r} is rejected (non-commercial, ShareAlike, copyleft, or unknown)"
            )
        if norm not in self.allowed_licenses:
            raise GovernanceViolationError(
                f"Dataset {label} license {license_id!r} (normalized: {norm!r}) is not in the "
                "commercial-safe allowlist"
            )
        return norm

    def assert_temporal_cutoff(
        self,
        acquisition_date: datetime | str,
        event_ignition: datetime | str,
        *,
        dataset_name: str = "",
        strict_before: bool = True,
    ) -> dict[str, Any]:
        """Verify ``acquisition_date < event_ignition`` (fail-closed anti-leakage guard)."""
        label = dataset_name or "<unnamed>"
        acq_dt = _parse_utc(acquisition_date)
        ign_dt = _parse_utc(event_ignition)
        lead_hours = (ign_dt - acq_dt).total_seconds() / 3600.0
        violated = (acq_dt >= ign_dt) if strict_before else (acq_dt > ign_dt)
        if violated:
            op = "<" if strict_before else "<="
            raise GovernanceViolationError(
                f"Temporal cutoff violation for {label}: acquisition_date {acq_dt.isoformat()} "
                f"must be {op} event_ignition {ign_dt.isoformat()}"
            )
        return {
            "dataset_name": label,
            "acquisition_date_utc": acq_dt.isoformat(),
            "event_ignition_utc": ign_dt.isoformat(),
            "lead_hours_before_ignition": round(lead_hours, 4),
            "passed": True,
        }

    def audit_stuck_sensors(
        self,
        df: pd.DataFrame,
        *,
        station_col: str = "station_id",
        value_col: str = "obs_wind_ms",
        min_obs: int = 6,
        max_epsilon: float = 0.05,
        raise_on_stuck: bool = False,
    ) -> dict[str, Any]:
        """Detect and flag flatlined/stuck sensors (e.g., 0.0 mph RAWS stations like ``PPEC1``).

        A station with ``>= min_obs`` finite observations whose maximum recorded
        value is ``<= max_epsilon`` (e.g., stuck zero anemometer) is flagged and
        removed from ``clean_df``.
        """
        if station_col not in df.columns or value_col not in df.columns:
            raise GovernanceViolationError(
                f"DataFrame missing required columns ({station_col!r}, {value_col!r})"
            )

        flagged: list[dict[str, Any]] = []
        bad_ids: set[str] = set()
        for sid, grp in df.groupby(station_col):
            vals = pd.to_numeric(grp[value_col], errors="coerce").dropna()
            if len(vals) >= min_obs and float(vals.max()) <= max_epsilon:
                sid_str = str(sid)
                bad_ids.add(sid_str)
                flagged.append(
                    {
                        "station_id": sid_str,
                        "reason": "stuck_zero_sensor",
                        "n_obs": int(len(vals)),
                        "max_value": round(float(vals.max()), 6),
                    }
                )

        clean_df = df[~df[station_col].astype(str).isin(bad_ids)].copy()
        report: dict[str, Any] = {
            "clean_df": clean_df,
            "flagged_stations": flagged,
            "n_flagged": len(flagged),
            "n_total_stations": int(df[station_col].nunique()),
        }
        if raise_on_stuck and flagged:
            ids = ", ".join(item["station_id"] for item in flagged)
            raise GovernanceViolationError(
                f"Stuck/flatlined sensor(s) detected in {value_col!r}: {ids}"
            )
        return report

    def audit_nodata_target_leakage(
        self,
        feature_values: ArrayLike,
        labels: ArrayLike,
        *,
        feature_name: str = "",
        nodata_value: float | None = None,
        max_missing_rate_diff: float = 0.10,
        max_abs_corr: float = 0.15,
        raise_on_leakage: bool = True,
    ) -> dict[str, Any]:
        """Flag asymmetric NoData/missingness rates correlated with binary targets before modeling.

        Prevents label leakage where post-fire field crews populate an attribute
        on Destroyed structures (label=1) while leaving No Damage (label=0) as
        NoData/Unknown (or vice versa).
        """
        vals = np.asarray(feature_values)
        y = np.asarray(labels, dtype=np.float64).ravel()
        if vals.ravel().shape[0] != y.shape[0]:
            raise ValueError("feature_values and labels must have the same length")

        if np.issubdtype(vals.dtype, np.number):
            vf = vals.astype(np.float64).ravel()
            is_missing = ~np.isfinite(vf)
            if nodata_value is not None:
                is_missing = is_missing | (vf == float(nodata_value))
        else:
            vs = pd.Series(vals.ravel())
            lower = vs.astype(str).str.strip().str.lower()
            is_missing = (
                vs.isna().to_numpy()
                | lower.isin({"", "none", "nan", "null", "unknown", "n/a"}).to_numpy()
            )

        valid_y = (y == 0.0) | (y == 1.0)
        if not np.any(valid_y):
            raise ValueError("labels must contain binary {0, 1} entries")

        yv = y[valid_y]
        mv = is_missing[valid_y].astype(np.float64)
        pos_mask = yv == 1.0
        neg_mask = yv == 0.0
        if not (np.any(pos_mask) and np.any(neg_mask)):
            raise ValueError("labels must contain both positive (1) and negative (0) examples")

        pos_rate = float(np.mean(mv[pos_mask]))
        neg_rate = float(np.mean(mv[neg_mask]))
        rate_diff = abs(pos_rate - neg_rate)

        if np.std(mv) > 1e-12 and np.std(yv) > 1e-12:
            corr = float(np.corrcoef(mv, yv)[0, 1])
        else:
            corr = 0.0

        leakage = (rate_diff > max_missing_rate_diff) or (abs(corr) > max_abs_corr)
        report = {
            "feature_name": feature_name or "<unnamed>",
            "n_samples": int(len(yv)),
            "pos_missing_rate": round(pos_rate, 6),
            "neg_missing_rate": round(neg_rate, 6),
            "missing_rate_diff": round(rate_diff, 6),
            "missing_target_corr": round(corr, 6),
            "leakage_detected": bool(leakage),
        }
        if leakage and raise_on_leakage:
            raise GovernanceViolationError(
                f"Asymmetric NoData target leakage detected in {report['feature_name']}: "
                f"pos_missing={pos_rate:.3f}, neg_missing={neg_rate:.3f}, "
                f"diff={rate_diff:.3f} (limit {max_missing_rate_diff:.3f}), "
                f"corr={corr:.3f} (limit {max_abs_corr:.3f})"
            )
        return report
