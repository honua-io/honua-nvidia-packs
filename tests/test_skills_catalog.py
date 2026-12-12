"""Unit tests validating the canonical Apache-2.0 skills catalog, SHA-256 parity, and evals."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = REPO_ROOT / "skills"
CATALOG_PATH = SKILLS_DIR / "catalog.json"

EXPECTED_SKILLS: tuple[str, ...] = (
    "geonemo-postfire-triage",
    "geonemo-prefire-wui-risk",
    "earth2-fire-weather",
    "gpu-raster-and-lidar-ops",
    "wrf-sfire-bridge",
)

PROPRIETARY_VENDOR_RE = re.compile(
    r"\b(maxar|planet\s*labs|nearmap|esri|arcgis|vexcel|eagleview|blacksky|capella|iceye|spire)\b",
    re.IGNORECASE,
)
AWS_ACCOUNT_ID_RE = re.compile(r"\b\d{12}\b")


def _parse_frontmatter(skill_md: Path) -> dict[str, str]:
    text = skill_md.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{skill_md} must start with YAML frontmatter"
    end = text.find("\n---\n", 4)
    assert end != -1, f"{skill_md} missing closing YAML frontmatter delimiter"
    fm: dict[str, str] = {}
    for line in text[4:end].splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            fm[key.strip()] = val.strip().strip('"').strip("'")
    return fm


def test_skills_catalog_structure_and_expected_skills() -> None:
    assert CATALOG_PATH.is_file(), "skills/catalog.json must exist"
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    assert catalog["license"] == "Apache-2.0"
    assert catalog["specVersion"] == "1.0"
    names = [entry["name"] for entry in catalog["skills"]]
    assert names == list(EXPECTED_SKILLS)


def test_skills_frontmatter_sha256_and_openai_manifests() -> None:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    for entry in catalog["skills"]:
        name = entry["name"]
        skill_dir = SKILLS_DIR / entry["path"]
        skill_md = skill_dir / "SKILL.md"
        assert skill_md.is_file(), f"Missing SKILL.md for {name}"

        # SHA-256 parity
        actual_sha = hashlib.sha256(skill_md.read_bytes()).hexdigest()
        assert entry["skillMdSha256"] == actual_sha, f"SHA-256 mismatch for {name}"

        # Frontmatter parity
        fm = _parse_frontmatter(skill_md)
        assert fm.get("name") == name
        assert fm.get("description", "").startswith("Use when ")
        assert fm.get("description") == entry["description"]

        # Agent manifest
        agent_yaml = SKILLS_DIR / entry["agentManifest"]
        assert agent_yaml.is_file(), f"Missing agent manifest for {name}"
        assert agent_yaml.read_text(encoding="utf-8").strip()


def test_skills_predeclared_evals_exist_and_parse() -> None:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    for entry in catalog["skills"]:
        name = entry["name"]
        scenario_path = SKILLS_DIR / entry["evals"]["scenario"]
        rubric_path = SKILLS_DIR / entry["evals"]["rubric"]
        assert scenario_path.is_file(), f"Missing scenario.json for {name}"
        assert rubric_path.is_file(), f"Missing rubric.json for {name}"

        scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
        rubric = json.loads(rubric_path.read_text(encoding="utf-8"))
        assert isinstance(scenario, dict) and scenario
        assert isinstance(rubric, dict) and rubric


def test_skills_zero_proprietary_vendors_and_zero_aws_account_ids() -> None:
    files = sorted(p for p in SKILLS_DIR.rglob("*") if p.is_file())
    assert len(files) >= 21  # catalog + 5 * (SKILL.md, openai.yaml, scenario.json, rubric.json)
    for path in files:
        content = path.read_text(encoding="utf-8")
        vendor_match = PROPRIETARY_VENDOR_RE.search(content)
        assert vendor_match is None, f"Proprietary vendor term {vendor_match.group(0)!r} found in {path}"
        acct_match = AWS_ACCOUNT_ID_RE.search(content)
        assert acct_match is None, f"12-digit AWS account-like ID {acct_match.group(0)!r} found in {path}"
