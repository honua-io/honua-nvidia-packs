"""Standard test, owned by the outside checker. Commit unchanged.

Keeps the package small: every source file belongs to a budgeted module, and every budgeted
module stays under its line ceiling.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCOPE = tomllib.loads((Path(__file__).parent / "scope.toml").read_text(encoding="utf-8"))
ROOT = REPO / SCOPE["package_root"]
ACTIVE: list[str] = SCOPE["active"]["modules"]
CEILINGS: dict[str, int] = SCOPE["ceilings"]


def _lines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def _module_of(rel: str) -> str | None:
    """The active budget key that covers a file, or None."""
    for key in ACTIVE:
        if rel == key or (key.endswith("/") and rel.startswith(key)):
            return key
    return None


def _source_files() -> list[str]:
    return sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.py"))


def test_package_exists() -> None:
    assert ROOT.is_dir(), f"package folder not found: {ROOT}"
    assert _source_files(), f"no Python files under {ROOT}"


def test_active_modules_have_a_ceiling() -> None:
    unknown = [key for key in ACTIVE if key not in CEILINGS]
    assert not unknown, f"active modules without a ceiling: {unknown}"


def test_every_source_file_belongs_to_an_active_module() -> None:
    stray = [rel for rel in _source_files() if _module_of(rel) is None]
    assert not stray, f"source files outside the modules allowed at this stage: {stray}"


def test_line_ceilings() -> None:
    totals = dict.fromkeys(ACTIVE, 0)
    for rel in _source_files():
        key = _module_of(rel)
        if key is not None:
            totals[key] += _lines(ROOT / rel)
    over = {key: (count, CEILINGS[key]) for key, count in totals.items() if count > CEILINGS[key]}
    assert not over, f"over the line ceiling (lines, ceiling): {over}"


def test_total_ceiling() -> None:
    total = sum(_lines(ROOT / rel) for rel in _source_files())
    ceiling = SCOPE["total_ceiling"]
    assert total <= ceiling, f"package is {total} lines, ceiling {ceiling}"


def test_ceilings_fit_in_the_total() -> None:
    budget = sum(CEILINGS.values())
    ceiling = SCOPE["total_ceiling"]
    assert budget <= ceiling, f"the module ceilings add up to {budget}, total ceiling {ceiling}"
