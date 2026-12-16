"""Standard test, owned by the outside checker. Commit unchanged.

The lint and type settings cannot be loosened, suppressions are counted, and every dependency
is on the approved list.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
SCOPE = tomllib.loads((Path(__file__).parent / "scope.toml").read_text(encoding="utf-8"))
TOOLING = SCOPE["tooling"]
ROOT = REPO / SCOPE["package_root"]
SUPPRESSION = re.compile(r"#\s*(noqa|type:\s*ignore|pragma:\s*no cover|fmt:\s*(off|skip))", re.I)
SPECIFIC = re.compile(r"#\s*(noqa:\s*[A-Z]+\d+|type:\s*ignore\[[a-z-]+(,\s*[a-z-]+)*\])")


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))


def _name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement.strip())
    assert match, f"cannot read a package name from {requirement!r}"
    return re.sub(r"[-_.]+", "-", match.group(0)).lower()


def test_ruff_settings() -> None:
    ruff = _pyproject()["tool"]["ruff"]
    lint = ruff["lint"]
    assert ruff.get("line-length", 88) <= TOOLING["line_length"]
    selected = set(lint.get("select", [])) | set(lint.get("extend-select", []))
    missing = [code for code in TOOLING["ruff_select"] if code not in selected]
    assert not missing, f"ruff rules not selected: {missing}"
    ignored = set(lint.get("ignore", [])) | set(lint.get("extend-ignore", []))
    banned = sorted(ignored & set(TOOLING["ruff_never_ignored"]))
    assert not banned, f"ruff rules that may not be ignored: {banned}"
    assert lint.get("mccabe", {}).get("max-complexity", 99) <= TOOLING["max_complexity"]
    assert lint.get("pylint", {}).get("max-statements", 999) <= TOOLING["max_statements"]
    loosened = [key for key in lint.get("per-file-ignores", {}) if not key.startswith("tests/")]
    assert not loosened, f"lint rules switched off outside tests: {loosened}"
    assert not ruff.get("exclude") and not ruff.get("extend-exclude"), "ruff may not exclude paths"


def test_mypy_settings() -> None:
    mypy = _pyproject()["tool"]["mypy"]
    assert mypy.get("strict") is True, "mypy must run in strict mode"
    assert not mypy.get("exclude"), "mypy may not exclude paths"
    for override in mypy.get("overrides", []):
        extra = sorted(set(override) - set(TOOLING["mypy_override_keys"]))
        assert not extra, (
            f"mypy override may only set {TOOLING['mypy_override_keys']}, found {extra}"
        )


def test_inline_suppressions() -> None:
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if SUPPRESSION.search(line):
                found.append((f"{path.relative_to(REPO).as_posix()}:{number}", line.strip()))
    bare = [where for where, line in found if not SPECIFIC.search(line)]
    assert not bare, f"suppressions must name the exact rule: {bare}"
    limit = TOOLING["max_inline_suppressions"]
    assert len(found) <= limit, f"{len(found)} inline suppressions, limit {limit}: {found}"


def test_dependencies_are_approved() -> None:
    project = _pyproject()["project"]
    requirements = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        requirements.extend(extra)
    for group in _pyproject().get("dependency-groups", {}).values():
        requirements.extend(item for item in group if isinstance(item, str))
    allowed = {_name(name) for name in SCOPE["dependencies"]["allowed"]}
    unapproved = sorted({_name(req) for req in requirements} - allowed)
    assert not unapproved, f"dependencies not on the approved list: {unapproved}"
