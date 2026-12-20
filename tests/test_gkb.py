"""Tests for GeoNeMo knowledge base entry rendering in honua_nvidia.gkb."""

import json
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

import honua_fire
import pytest
import yaml
from honua_fire import bundle as hf_bundle
from honua_fire import contract as hf_contract
from honua_fire import predictions as hf_predictions
from honua_fire import priorwork as hf_priorwork
from honua_fire import run as hf_run
from honua_fire import steps
from honua_fire.bundle import NOT_SHOWN, BundleError, Level, Receipt, replay_bundle
from honua_fire.claims import Claim, Stamp, Verdict
from honua_fire.demo import write_demo
from honua_fire.policy import default_policy
from honua_fire.report import bundle_claim
from honua_fire.workspace import open_workspace

from honua_nvidia.gkb import CLAIM_NAMESPACE, GKB_SCHEMA, claim_artifact, claim_extension

_REGISTER_DIR = Path(__file__).resolve().parent / "fixtures" / "register_example"
_RERUNS = (
    ("rerun_control.json", "rerun_control.parquet"),
    ("rerun_mirror.json", "rerun_mirror.parquet"),
    ("rerun_draw.json", "rerun_draw.parquet"),
)
_SCHEMA_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "honua_nvidia"
    / "data"
    / "gkb"
    / "honua.fire-claim-v1.schema.json"
)
_EXPECTED_FRONT_MATTER_KEYS = [
    "gkb_schema",
    "artifact_id",
    "document_type",
    "kind",
    "project_id",
    "visibility",
    "title",
    "summary",
    "source",
    "created_at",
    "confidence",
    "tags",
    "evidence",
    "extensions",
]


class _NullOffsetTz(tzinfo):
    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return None

    def dst(self, dt: datetime | None) -> timedelta | None:
        return None

    def tzname(self, dt: datetime | None) -> str | None:
        return "NULL"


def _make_demo_bundle(
    workspace_dir: Path,
    case: str,
    *,
    include_truth: bool = True,
    synthetic: bool = True,
) -> tuple[Path, Claim, Receipt]:
    workspace_dir.mkdir(parents=True, exist_ok=True)
    ws = open_workspace(workspace_dir)
    write_demo(ws, case)
    if not synthetic:
        _clear_synthetic_flag(workspace_dir)
    policy = (
        default_policy()
        if synthetic
        else default_policy().model_copy(update={"register_dir": str(_REGISTER_DIR)})
    )
    session = steps.Session(workspace=ws, policy=policy)
    steps.declare(session, "contract.json", at=datetime(2024, 8, 1, 1, 0, tzinfo=UTC))
    steps.check_fit(session, "contract.json", "plan.json")
    steps.evaluate(
        session,
        "contract.json",
        "record.json",
        "predictions.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=_RERUNS,
        at=datetime(2024, 8, 1, 2, 0, tzinfo=UTC),
    )
    steps.bundle(
        session,
        "contract.json",
        "record.json",
        "predictions.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=_RERUNS,
        out="study.firebundle",
        include_truth=include_truth,
    )
    bundle_path = workspace_dir / "study.firebundle"
    receipt = replay_bundle(bundle_path)
    claim = bundle_claim(bundle_path.read_bytes(), receipt)
    return bundle_path, claim, receipt


def _clear_synthetic_flag(workspace_dir: Path) -> None:
    ct = hf_contract.load_contract(workspace_dir / "contract.json")
    prior = hf_priorwork.PriorWork(
        register_digest=hf_priorwork.register_digest(_REGISTER_DIR),
        register_version=2,
        parts=(hf_priorwork.PriorPart(part=ct.question, verdict="not_found"),),
        search=hf_priorwork.SearchRecord(
            searched_at="2026-12-18",
            queries=("demo",),
            searched_by="test-fixture",
        ),
    )
    assert hf_priorwork.check_prior_work(prior, _REGISTER_DIR) == ()
    ct_real = ct.model_copy(update={"synthetic": False, "prior_work": prior})
    (workspace_dir / "contract.json").write_text(f"{ct_real.canonical_json()}\n", encoding="utf-8")

    for rec_name in ("record.json", "rerun_control.json", "rerun_mirror.json", "rerun_draw.json"):
        rec = hf_run.load_run_record(workspace_dir / rec_name)
        rec_real = rec.model_copy(update={"synthetic": False})
        (workspace_dir / rec_name).write_text(
            f"{hf_contract.canonical_json(rec_real.model_dump(mode='json'))}\n",
            encoding="utf-8",
        )

    for pred_name in (
        "predictions.parquet",
        "rerun_control.parquet",
        "rerun_mirror.parquet",
        "rerun_draw.parquet",
    ):
        preds = hf_predictions.read_predictions(workspace_dir / pred_name)
        cols = {
            name: preds.table[name].to_pylist()
            for name in ("unit_id", "cluster_id", "arm", "valid_at", "prediction")
        }
        preds_real = hf_predictions.make_predictions(
            cols, units=preds.units, synthetic=False, run_id=preds.run_id
        )
        hf_predictions.write_predictions(preds_real, workspace_dir / pred_name)

    truth = hf_predictions.read_truth(workspace_dir / "truth.parquet")
    t_cols = {name: truth.table[name].to_pylist() for name in ("unit_id", "cluster_id", "truth")}
    truth_real = hf_predictions.make_truth(
        t_cols, units=truth.units, synthetic=False, label_version=truth.label_version
    )
    hf_predictions.write_truth(truth_real, workspace_dir / "truth.parquet")


def _dump_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(", ", ": "),
        allow_nan=False,
    )


def _expected_markdown(
    claim: Claim,
    receipt: Receipt,
    *,
    artifact_id: str,
    project_id: str,
    visibility: str,
    created_utc: str,
    confidence: float,
    evidence_uri: str,
) -> str:
    title = f"{claim.study_id}: {claim.contract_id}: {claim.verdict.value}"
    extension = {
        "claim_schema": claim.schema_version,
        "contract_digest": claim.contract_digest,
        "contract_id": claim.contract_id,
        "study_id": claim.study_id,
        "run_id": claim.run_id,
        "question": claim.question,
        "verdict": claim.verdict.value,
        "stamps": [s.value for s in claim.stamps],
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
        "checks": [{"check": c.check, "status": c.status.value} for c in claim.checks],
        "bundle_sha256": receipt.bundle_sha256,
        "evidence_level": "L2_RECOMPUTED",
        "honua_fire_version": honua_fire.__version__,
    }
    fm_items = [
        ("gkb_schema", "1.0"),
        ("artifact_id", artifact_id),
        ("document_type", "finding"),
        ("kind", "inference"),
        ("project_id", project_id),
        ("visibility", visibility),
        ("title", title),
        ("summary", claim.wording),
        ("source", {"name": "honua-fire", "version": honua_fire.__version__}),
        ("created_at", created_utc),
        ("confidence", float(confidence)),
        (
            "tags",
            ["honua-fire", claim.verdict.value.lower(), *(s.value.lower() for s in claim.stamps)],
        ),
        (
            "evidence",
            [
                {
                    "media_type": "application/zip",
                    "role": "evidence-bundle",
                    "sha256": receipt.bundle_sha256,
                    "uri": evidence_uri,
                }
            ],
        ),
        ("extensions", {"honua.fire-claim/v1": extension}),
    ]
    lines = [
        "---",
        *(f"{k}: {_dump_json(v)}" for k, v in fm_items),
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
        f"- Evidence bundle: {evidence_uri}",
        f"- Bundle SHA-256: {receipt.bundle_sha256}",
        "- Evidence level: L2_RECOMPUTED",
        f"- Contract digest: {claim.contract_digest}",
        f"- Run: {claim.run_id}",
        *(f"- Check {c.check}: {c.status.value}" for c in claim.checks),
        "",
        "## Limitations",
        "",
        *(f"- {item}" for item in claim.does_not_show),
        *(f"- {item}" for item in NOT_SHOWN),
        (
            "- The confidence value was stated by the publisher of this entry. "
            "honua-fire did not compute it."
        ),
    ]
    return "\n".join(lines) + "\n"


def _parse_front_matter(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    assert lines[0] == "---"
    end = lines.index("---", 1)
    loaded = yaml.safe_load("\n".join(lines[1:end]))
    assert isinstance(loaded, dict)
    return loaded


def test_public_constants_match_standard() -> None:
    """GKB: CLAIM_NAMESPACE and GKB_SCHEMA expose the standard literal values."""
    assert CLAIM_NAMESPACE == "honua.fire-claim/v1"
    assert GKB_SCHEMA == "1.0"


def test_claim_artifact_matches_exact_text_for_clean_and_leak_bundles(tmp_path: Path) -> None:
    """GKB: claim_artifact reproduces exact Markdown text for clean and leak bundles."""
    clean_bundle, clean_claim, clean_receipt = _make_demo_bundle(tmp_path / "clean", "clean")
    assert clean_claim.verdict == Verdict.SUPERIOR

    clean_text = claim_artifact(
        clean_bundle,
        artifact_id="art-clean.1_a",
        project_id="proj-fire.2024",
        visibility="private",
        created_at=datetime(2026, 12, 15, 18, 30, 45, tzinfo=UTC),
        confidence=0.85,
        evidence_uri="s3://bucket/studies/clean/study.firebundle",
    )
    expected_clean = _expected_markdown(
        clean_claim,
        clean_receipt,
        artifact_id="art-clean.1_a",
        project_id="proj-fire.2024",
        visibility="private",
        created_utc="2026-12-15T18:30:45Z",
        confidence=0.85,
        evidence_uri="s3://bucket/studies/clean/study.firebundle",
    )
    assert clean_text == expected_clean
    assert clean_text.endswith("\n")
    assert not clean_text.endswith("\n\n")

    leak_bundle, leak_claim, leak_receipt = _make_demo_bundle(tmp_path / "leak", "leak")
    assert leak_claim.verdict == Verdict.INVALID_EVALUATION

    leak_text = claim_artifact(
        leak_bundle,
        artifact_id="art-leak-01",
        project_id="proj-fire-02",
        visibility="shared",
        created_at=datetime(2026, 12, 15, 19, 0, 0, tzinfo=UTC),
        confidence=1,
        evidence_uri="file:///archive/leak.firebundle",
    )
    expected_leak = _expected_markdown(
        leak_claim,
        leak_receipt,
        artifact_id="art-leak-01",
        project_id="proj-fire-02",
        visibility="shared",
        created_utc="2026-12-15T19:00:00Z",
        confidence=1.0,
        evidence_uri="file:///archive/leak.firebundle",
    )
    assert leak_text == expected_leak


def test_front_matter_yaml_roundtrip_has_fourteen_keys_in_order(tmp_path: Path) -> None:
    """GKB: yaml.safe_load parses the fourteen front-matter keys in exact order and values."""
    bundle_path, claim, receipt = _make_demo_bundle(tmp_path / "clean", "clean")
    uri = "https://example.org/bundles/clean.firebundle"
    text = claim_artifact(
        bundle_path,
        artifact_id="A0",
        project_id="P0",
        visibility="shared",
        created_at=datetime(2026, 5, 4, 3, 2, 1, tzinfo=UTC),
        confidence=0,
        evidence_uri=uri,
    )
    fm = _parse_front_matter(text)
    assert list(fm.keys()) == _EXPECTED_FRONT_MATTER_KEYS
    assert fm["gkb_schema"] == "1.0"
    assert fm["artifact_id"] == "A0"
    assert fm["document_type"] == "finding"
    assert fm["kind"] == "inference"
    assert fm["project_id"] == "P0"
    assert fm["visibility"] == "shared"
    assert fm["title"] == f"{claim.study_id}: {claim.contract_id}: {claim.verdict.value}"
    assert fm["summary"] == claim.wording
    assert fm["source"] == {"name": "honua-fire", "version": honua_fire.__version__}
    assert fm["created_at"] == "2026-05-04T03:02:01Z"
    assert type(fm["confidence"]) is float
    assert fm["confidence"] == 0.0
    assert fm["tags"] == [
        "honua-fire",
        claim.verdict.value.lower(),
        *(stamp.value.lower() for stamp in claim.stamps),
    ]
    assert fm["evidence"] == [
        {
            "media_type": "application/zip",
            "role": "evidence-bundle",
            "sha256": receipt.bundle_sha256,
            "uri": uri,
        }
    ]
    assert list(fm["extensions"].keys()) == [CLAIM_NAMESPACE]


def test_extension_matches_schema_required_keys_and_values(tmp_path: Path) -> None:
    """GKB: claim_extension produces exact schema keys and values for clean and leak bundles."""
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    required_keys = set(schema["required"])
    assert required_keys == set(schema["properties"].keys())

    for case in ("clean", "leak"):
        bundle_path, claim, receipt = _make_demo_bundle(tmp_path / case, case)
        ext = claim_extension(claim, receipt)
        assert set(ext.keys()) == required_keys
        assert ext["claim_schema"] == claim.schema_version
        assert ext["contract_digest"] == claim.contract_digest
        assert ext["contract_id"] == claim.contract_id
        assert ext["study_id"] == claim.study_id
        assert ext["run_id"] == claim.run_id
        assert ext["question"] == claim.question
        assert type(ext["verdict"]) is str
        assert ext["verdict"] == claim.verdict.value
        assert ext["stamps"] == [s.value for s in claim.stamps]
        assert all(type(item) is str for item in ext["stamps"])
        assert ext["candidate"] == claim.candidate
        assert ext["baseline"] == claim.baseline
        assert type(ext["metric"]) is str
        assert ext["metric"] == claim.metric.value
        assert ext["units"] == claim.units
        assert type(ext["rule"]) is str
        assert ext["rule"] == claim.rule.value
        assert ext["bar"] == claim.bar
        assert ext["level"] == claim.level
        assert ext["effect"] == claim.effect
        assert ext["interval_low"] == claim.interval_low
        assert ext["interval_high"] == claim.interval_high
        assert ext["n_clusters"] == claim.n_clusters
        assert ext["checks"] == [
            {"check": item.check, "status": item.status.value} for item in claim.checks
        ]
        assert all(type(item["status"]) is str for item in ext["checks"])
        assert ext["bundle_sha256"] == receipt.bundle_sha256
        assert type(ext["evidence_level"]) is str
        assert ext["evidence_level"] == receipt.level.value
        assert ext["honua_fire_version"] == honua_fire.__version__

        text = claim_artifact(
            bundle_path,
            artifact_id=f"ext-{case}",
            project_id="proj-ext",
            visibility="private",
            created_at=datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC),
            confidence=0.5,
            evidence_uri=f"s3://bucket/{case}.firebundle",
        )
        fm = _parse_front_matter(text)
        assert fm["extensions"][CLAIM_NAMESPACE] == ext


def test_claim_extension_refuses_bad_types_problems_and_non_l2_levels(tmp_path: Path) -> None:
    """GKB: claim_extension refuses invalid types, problem receipts, missing or L1 levels."""
    _, claim, receipt = _make_demo_bundle(tmp_path / "clean", "clean")

    with pytest.raises(ValueError):
        claim_extension("not-a-claim", receipt)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        claim_extension(claim, "not-a-receipt")  # type: ignore[arg-type]

    bad_problems = receipt.model_copy(update={"problems": ("digest mismatch",)})
    with pytest.raises(ValueError):
        claim_extension(claim, bad_problems)

    no_level = receipt.model_copy(update={"level": None})
    with pytest.raises(ValueError):
        claim_extension(claim, no_level)

    l1_receipt = receipt.model_copy(update={"level": Level.L1_INTACT})
    with pytest.raises(ValueError):
        claim_extension(claim, l1_receipt)


def test_claim_extension_refuses_other_bundle_l1_and_each_mismatched_field(
    tmp_path: Path,
) -> None:
    """GKB: claim_extension refuses another bundle's receipt, L1 receipt, or any field mismatch."""
    _, clean_claim, clean_receipt = _make_demo_bundle(tmp_path / "clean", "clean")
    _, leak_claim, leak_receipt = _make_demo_bundle(tmp_path / "leak", "leak")
    _, l1_claim, l1_receipt = _make_demo_bundle(tmp_path / "l1", "clean", include_truth=False)
    assert l1_receipt.level == Level.L1_INTACT
    assert not l1_receipt.problems

    # Claim of one bundle paired with the receipt of another bundle.
    with pytest.raises(ValueError):
        claim_extension(clean_claim, leak_receipt)
    with pytest.raises(ValueError):
        claim_extension(leak_claim, clean_receipt)

    # Real L1_INTACT receipt (without problems) is refused.
    with pytest.raises(ValueError):
        claim_extension(l1_claim, l1_receipt)
    with pytest.raises(ValueError):
        claim_extension(clean_claim, l1_receipt)

    # Each of run_id, contract_digest, and verdict changed alone on the matching L2 receipt.
    other_verdict = (
        Verdict.INFERIOR if clean_claim.verdict != Verdict.INFERIOR else Verdict.SUPERIOR
    )
    for update in (
        {"run_id": f"{clean_claim.run_id}-different"},
        {"run_id": None},
        {"contract_digest": "0" * 64},
        {"contract_digest": None},
        {"verdict": other_verdict},
        {"verdict": None},
    ):
        mismatched = clean_receipt.model_copy(update=update)
        with pytest.raises(ValueError):
            claim_extension(clean_claim, mismatched)


def test_created_at_converts_other_timezones_to_utc(tmp_path: Path) -> None:
    """GKB: claim_artifact converts non-UTC created_at timestamps into UTC Z format."""
    bundle_path, _, _ = _make_demo_bundle(tmp_path / "clean", "clean")
    hst = timezone(timedelta(hours=-10))
    ist = timezone(timedelta(hours=5, minutes=30))

    text_hst = claim_artifact(
        bundle_path,
        artifact_id="tz-hst",
        project_id="proj-tz",
        visibility="private",
        created_at=datetime(2026, 12, 15, 22, 15, 30, 987654, tzinfo=hst),
        confidence=0.5,
        evidence_uri="s3://bucket/tz-hst.firebundle",
    )
    assert _parse_front_matter(text_hst)["created_at"] == "2026-12-16T08:15:30Z"

    text_ist = claim_artifact(
        bundle_path,
        artifact_id="tz-ist",
        project_id="proj-tz",
        visibility="private",
        created_at=datetime(2026, 1, 1, 2, 10, 5, tzinfo=ist),
        confidence=0.5,
        evidence_uri="s3://bucket/tz-ist.firebundle",
    )
    assert _parse_front_matter(text_ist)["created_at"] == "2025-12-31T20:40:05Z"


def test_public_visibility_refused_for_synthetic_and_accepted_for_non_synthetic(
    tmp_path: Path,
) -> None:
    """GKB: visibility public is refused when SYNTHETIC is present and accepted without it."""
    synth_bundle, synth_claim, _ = _make_demo_bundle(tmp_path / "synth", "clean", synthetic=True)
    assert Stamp.SYNTHETIC in synth_claim.stamps
    with pytest.raises(ValueError):
        claim_artifact(
            synth_bundle,
            artifact_id="pub-synth",
            project_id="proj-pub",
            visibility="public",
            created_at=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
            confidence=0.5,
            evidence_uri="s3://bucket/synth.firebundle",
        )

    real_bundle, real_claim, _ = _make_demo_bundle(tmp_path / "real", "clean", synthetic=False)
    assert Stamp.SYNTHETIC not in real_claim.stamps
    text = claim_artifact(
        real_bundle,
        artifact_id="pub-real",
        project_id="proj-pub",
        visibility="public",
        created_at=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
        confidence=0.5,
        evidence_uri="s3://bucket/real.firebundle",
    )
    assert _parse_front_matter(text)["visibility"] == "public"


def test_refuses_bad_bundle_paths_corrupt_bytes_l1_and_oversize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GKB: claim_artifact refuses bad paths, mutated bytes, L1 bundles, and oversized files."""
    valid_bundle, _, valid_receipt = _make_demo_bundle(tmp_path / "valid", "clean")
    kwargs: dict[str, Any] = {
        "artifact_id": "art-1",
        "project_id": "proj-1",
        "visibility": "private",
        "created_at": datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
        "confidence": 0.5,
        "evidence_uri": "s3://bucket/b.firebundle",
    }

    with pytest.raises(ValueError):
        claim_artifact(str(valid_bundle), **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        claim_artifact(tmp_path / "missing.firebundle", **kwargs)
    with pytest.raises(ValueError):
        claim_artifact(tmp_path, **kwargs)

    not_zip = tmp_path / "plain.firebundle"
    not_zip.write_bytes(b"not a zip archive")
    with pytest.raises(ValueError):
        claim_artifact(not_zip, **kwargs)

    tampered = tmp_path / "tampered.firebundle"
    raw = bytearray(valid_bundle.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    tampered.write_bytes(bytes(raw))
    with pytest.raises(ValueError):
        claim_artifact(tampered, **kwargs)

    l1_bundle, _, l1_receipt = _make_demo_bundle(tmp_path / "l1_only", "clean", include_truth=False)
    assert l1_receipt.level == Level.L1_INTACT
    assert not l1_receipt.problems
    with pytest.raises(ValueError):
        claim_artifact(l1_bundle, **kwargs)

    size = valid_bundle.stat().st_size
    monkeypatch.setattr(hf_bundle, "MAX_BUNDLE_BYTES", size - 1)
    with pytest.raises(BundleError):
        claim_artifact(valid_bundle, **kwargs)

    monkeypatch.setattr(hf_bundle, "MAX_BUNDLE_BYTES", size)
    monkeypatch.setattr(hf_bundle, "replay_bundle", lambda _path: valid_receipt)
    assert claim_artifact(valid_bundle, **kwargs).startswith("---\n")


def test_refuses_l2_receipt_with_problems_and_mismatched_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GKB: claim_artifact refuses an L2 receipt with problems or mismatched bundle bytes."""
    valid_bundle, _, receipt = _make_demo_bundle(tmp_path / "valid", "clean")
    kwargs: dict[str, Any] = {
        "artifact_id": "art-1",
        "project_id": "proj-1",
        "visibility": "private",
        "created_at": datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
        "confidence": 0.5,
        "evidence_uri": "s3://bucket/b.firebundle",
    }

    bad_receipt = receipt.model_copy(update={"problems": ("forced problem",)})
    monkeypatch.setattr(hf_bundle, "replay_bundle", lambda _path: bad_receipt)
    with pytest.raises(ValueError):
        claim_artifact(valid_bundle, **kwargs)

    wrong_hash = receipt.model_copy(update={"bundle_sha256": "0" * 64})
    monkeypatch.setattr(hf_bundle, "replay_bundle", lambda _path: wrong_hash)
    with pytest.raises(ValueError):
        claim_artifact(valid_bundle, **kwargs)


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "-leading-dash",
        ".leading-dot",
        "_leading-underscore",
        "has space",
        "slash/id",
        "trailing\n",
        "a" * 129,
        "café",
        123,
        None,
    ],
)
def test_refuses_invalid_artifact_and_project_ids(tmp_path: Path, bad_id: Any) -> None:
    """GKB: claim_artifact refuses invalid artifact_id and project_id values with ValueError."""
    bundle_path, _, _ = _make_demo_bundle(tmp_path / "clean", "clean")
    base: dict[str, Any] = {
        "artifact_id": "ok-1",
        "project_id": "proj-1",
        "visibility": "private",
        "created_at": datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
        "confidence": 0.5,
        "evidence_uri": "s3://bucket/clean.firebundle",
    }
    with pytest.raises(ValueError):
        claim_artifact(bundle_path, **{**base, "artifact_id": bad_id})
    with pytest.raises(ValueError):
        claim_artifact(bundle_path, **{**base, "project_id": bad_id})


def test_accepts_boundary_lengths_for_ids(tmp_path: Path) -> None:
    """GKB: claim_artifact accepts 1-character and 128-character valid GeoNeMo identifiers."""
    bundle_path, _, _ = _make_demo_bundle(tmp_path / "clean", "clean")
    id_128 = "A" + "b._-9" * 25 + "xy"
    assert len(id_128) == 128
    text = claim_artifact(
        bundle_path,
        artifact_id="9",
        project_id=id_128,
        visibility="private",
        created_at=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
        confidence=0.5,
        evidence_uri="https://example.org/caf\u00e9.firebundle",
    )
    assert '"uri": "https://example.org/caf\u00e9.firebundle"' in text
    fm = _parse_front_matter(text)
    assert fm["artifact_id"] == "9"
    assert fm["project_id"] == id_128


@pytest.mark.parametrize("bad_vis", ["", "PRIVATE", "internal", "public ", None, 1])
def test_refuses_invalid_visibility(tmp_path: Path, bad_vis: Any) -> None:
    """GKB: claim_artifact refuses any visibility other than private, shared, or public."""
    bundle_path, _, _ = _make_demo_bundle(tmp_path / "clean", "clean")
    with pytest.raises(ValueError):
        claim_artifact(
            bundle_path,
            artifact_id="art-1",
            project_id="proj-1",
            visibility=bad_vis,
            created_at=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
            confidence=0.5,
            evidence_uri="s3://bucket/clean.firebundle",
        )


@pytest.mark.parametrize(
    "bad_dt",
    [
        datetime(2026, 1, 1, 0, 0, 0),
        datetime(2026, 1, 1, 0, 0, 0, tzinfo=_NullOffsetTz()),
        date(2026, 1, 1),
        "2026-01-01T00:00:00Z",
        None,
    ],
)
def test_refuses_invalid_created_at(tmp_path: Path, bad_dt: Any) -> None:
    """GKB: claim_artifact refuses naive datetimes and non-datetime created_at values."""
    bundle_path, _, _ = _make_demo_bundle(tmp_path / "clean", "clean")
    with pytest.raises(ValueError):
        claim_artifact(
            bundle_path,
            artifact_id="art-1",
            project_id="proj-1",
            visibility="private",
            created_at=bad_dt,
            confidence=0.5,
            evidence_uri="s3://bucket/clean.firebundle",
        )


@pytest.mark.parametrize(
    "bad_conf",
    [True, False, -0.0001, -1, 1.0001, 2, float("nan"), float("inf"), float("-inf"), "0.5", None],
)
def test_refuses_invalid_confidence(tmp_path: Path, bad_conf: Any) -> None:
    """GKB: claim_artifact refuses bool, out-of-range, non-finite, and non-numeric confidence."""
    bundle_path, _, _ = _make_demo_bundle(tmp_path / "clean", "clean")
    with pytest.raises(ValueError):
        claim_artifact(
            bundle_path,
            artifact_id="art-1",
            project_id="proj-1",
            visibility="private",
            created_at=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
            confidence=bad_conf,
            evidence_uri="s3://bucket/clean.firebundle",
        )


def test_confidence_and_other_keyword_args_have_no_defaults(tmp_path: Path) -> None:
    """GKB: claim_artifact requires confidence and all keyword arguments with no defaults."""
    bundle_path, _, _ = _make_demo_bundle(tmp_path / "clean", "clean")
    with pytest.raises(TypeError):
        claim_artifact(  # type: ignore[call-arg]
            bundle_path,
            artifact_id="art-1",
            project_id="proj-1",
            visibility="private",
            created_at=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
            evidence_uri="s3://bucket/clean.firebundle",
        )


@pytest.mark.parametrize(
    "bad_uri",
    [
        "",
        " ",
        "s3://bucket/has space.zip",
        "s3://b/\ttab",
        "s3://b/\nline",
        "\u00a0uri",
        "s3://b/\x00nul",
        "s3://b/\x07bell",
        "s3://b/\x1besc",
        "s3://b/\u200bzwsp",
        None,
        42,
    ],
)
def test_refuses_invalid_evidence_uri(tmp_path: Path, bad_uri: Any) -> None:
    """GKB: claim_artifact refuses empty, whitespace, non-printable, or non-str evidence_uri."""
    bundle_path, _, _ = _make_demo_bundle(tmp_path / "clean", "clean")
    with pytest.raises(ValueError):
        claim_artifact(
            bundle_path,
            artifact_id="art-1",
            project_id="proj-1",
            visibility="private",
            created_at=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
            confidence=0.5,
            evidence_uri=bad_uri,
        )
