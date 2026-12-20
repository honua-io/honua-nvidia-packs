"""GeoNeMo knowledge base entries built from honua-fire evidence bundles."""

import json
import math
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import honua_fire
from honua_fire import bundle as _bundle
from honua_fire import claims, report

__all__ = [
    "CLAIM_NAMESPACE",
    "GKB_SCHEMA",
    "claim_extension",
    "claim_artifact",
]

CLAIM_NAMESPACE = "honua.fire-claim/v1"
GKB_SCHEMA = "1.0"

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", re.ASCII)
_VISIBILITIES = frozenset({"private", "shared", "public"})
_CONFIDENCE_NOTE = (
    "The confidence value was stated by the publisher of this entry. honua-fire did not compute it."
)


def _validate_id(value: object, name: str) -> str:
    if not isinstance(value, str) or _ID_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must match the GeoNeMo identifier pattern.")
    return value


def _validate_created_at(value: object) -> str:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("created_at must be a timezone-aware datetime.")
    utc = value.astimezone(UTC)
    return (
        f"{utc.year:04d}-{utc.month:02d}-{utc.day:02d}"
        f"T{utc.hour:02d}:{utc.minute:02d}:{utc.second:02d}Z"
    )


def _validate_confidence(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("confidence must be an int or float from 0 to 1.")
    if not math.isfinite(value) or value < 0 or value > 1:
        raise ValueError("confidence must be a finite int or float from 0 to 1.")
    return float(value)


def _validate_uri(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or any(ch.isspace() or not ch.isprintable() for ch in value)
    ):
        raise ValueError("evidence_uri must be a non-empty printable string without white space.")
    return value


def _read_bundle_bytes(bundle: Path) -> bytes:
    with bundle.open("rb") as handle:
        raw = handle.read(_bundle.MAX_BUNDLE_BYTES + 1)
    if len(raw) > _bundle.MAX_BUNDLE_BYTES:
        raise _bundle.BundleError("bundle size exceeds MAX_BUNDLE_BYTES.")
    return raw


def _front_matter_lines(fields: Sequence[tuple[str, object]]) -> list[str]:
    lines: list[str] = []
    for key, value in fields:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(", ", ": "),
            allow_nan=False,
        )
        lines.append(f"{key}: {encoded}")
    return lines


def claim_extension(claim: claims.Claim, receipt: _bundle.Receipt) -> dict[str, object]:
    """Build the namespaced honua.fire-claim/v1 extension dictionary."""
    if not isinstance(claim, claims.Claim):
        raise ValueError("claim must be a Claim.")
    if not isinstance(receipt, _bundle.Receipt):
        raise ValueError("receipt must be a Receipt.")
    if receipt.problems:
        raise ValueError("receipt has problems.")
    if receipt.level is not _bundle.Level.L2_RECOMPUTED:
        raise ValueError("receipt evidence level must be L2_RECOMPUTED.")
    if receipt.run_id != claim.run_id:
        raise ValueError("receipt run_id does not match claim.")
    if receipt.contract_digest != claim.contract_digest:
        raise ValueError("receipt contract_digest does not match claim.")
    if receipt.verdict != claim.verdict:
        raise ValueError("receipt verdict does not match claim.")
    return {
        "claim_schema": claim.schema_version,
        "contract_digest": claim.contract_digest,
        "contract_id": claim.contract_id,
        "study_id": claim.study_id,
        "run_id": claim.run_id,
        "question": claim.question,
        "verdict": claim.verdict.value,
        "stamps": [stamp.value for stamp in claim.stamps],
        "candidate": claim.candidate,
        "baseline": claim.baseline,
        "metric": claim.metric.value,
        "units": claim.units,
        "rule": claim.rule.value,
        "bar": claim.bar,
        "level": claim.level,
        "effect": claim.effect,
        "interval_low": claim.interval_low,
        "interval_high": claim.interval_high,
        "n_clusters": claim.n_clusters,
        "checks": [{"check": item.check, "status": item.status.value} for item in claim.checks],
        "bundle_sha256": receipt.bundle_sha256,
        "evidence_level": receipt.level.value,
        "honua_fire_version": honua_fire.__version__,
    }


def claim_artifact(
    bundle: Path,
    *,
    artifact_id: str,
    project_id: str,
    visibility: str,
    created_at: datetime,
    confidence: float,
    evidence_uri: str,
) -> str:
    """Render a GeoNeMo knowledge base Markdown entry from an L2_RECOMPUTED bundle."""
    if not isinstance(bundle, Path) or not bundle.is_file():
        raise ValueError("bundle must be a Path to an existing file.")
    clean_artifact_id = _validate_id(artifact_id, "artifact_id")
    clean_project_id = _validate_id(project_id, "project_id")
    if not isinstance(visibility, str) or visibility not in _VISIBILITIES:
        raise ValueError("visibility must be one of 'private', 'shared', or 'public'.")
    created_utc = _validate_created_at(created_at)
    clean_confidence = _validate_confidence(confidence)
    clean_uri = _validate_uri(evidence_uri)

    raw = _read_bundle_bytes(bundle)
    receipt = _bundle.replay_bundle(bundle)
    if receipt.problems or receipt.level != _bundle.Level.L2_RECOMPUTED:
        raise ValueError("bundle replay must succeed at level L2_RECOMPUTED without problems.")
    claim = report.bundle_claim(raw, receipt)
    if visibility == "public" and claims.Stamp.SYNTHETIC in claim.stamps:
        raise ValueError("public visibility is refused for claims carrying the SYNTHETIC stamp.")

    title = f"{claim.study_id}: {claim.contract_id}: {claim.verdict.value}"
    tags = [
        "honua-fire",
        claim.verdict.value.lower(),
        *(stamp.value.lower() for stamp in claim.stamps),
    ]
    evidence = [
        {
            "media_type": "application/zip",
            "role": "evidence-bundle",
            "sha256": receipt.bundle_sha256,
            "uri": clean_uri,
        }
    ]
    front_matter: tuple[tuple[str, object], ...] = (
        ("gkb_schema", GKB_SCHEMA),
        ("artifact_id", clean_artifact_id),
        ("document_type", "finding"),
        ("kind", "inference"),
        ("project_id", clean_project_id),
        ("visibility", visibility),
        ("title", title),
        ("summary", claim.wording),
        ("source", {"name": "honua-fire", "version": honua_fire.__version__}),
        ("created_at", created_utc),
        ("confidence", clean_confidence),
        ("tags", tags),
        ("evidence", evidence),
        ("extensions", {CLAIM_NAMESPACE: claim_extension(claim, receipt)}),
    )
    lines = [
        "---",
        *_front_matter_lines(front_matter),
        "---",
        "",
        f"# {title}",
        "",
        "## Finding",
        "",
        claim.wording,
        "",
        "## Evidence",
        "",
        f"- Evidence bundle: {clean_uri}",
        f"- Bundle SHA-256: {receipt.bundle_sha256}",
        f"- Evidence level: {_bundle.Level.L2_RECOMPUTED.value}",
        f"- Contract digest: {claim.contract_digest}",
        f"- Run: {claim.run_id}",
        *(f"- Check {item.check}: {item.status.value}" for item in claim.checks),
        "",
        "## Limitations",
        "",
        *(f"- {item}" for item in claim.does_not_show),
        *(f"- {item}" for item in _bundle.NOT_SHOWN),
        f"- {_CONFIDENCE_NOTE}",
    ]
    return "\n".join(lines) + "\n"
