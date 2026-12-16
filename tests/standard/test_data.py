"""Standard test, owned by the outside checker. Commit unchanged.

The data files of the package are the ones the standard lists, byte for byte, and the package
holds no other file that is not Python source.
"""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCOPE = tomllib.loads((Path(__file__).parent / "scope.toml").read_text(encoding="utf-8"))
ROOT = REPO / SCOPE["package_root"]
FILES: dict[str, str] = SCOPE["data"]["files"]


def _other_files() -> list[str]:
    """Files under the package that are not Python source, compiled caches left out."""
    found = []
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.suffix != ".py" and "__pycache__" not in path.parts:
            found.append(path.relative_to(ROOT).as_posix())
    return found


def test_data_files_are_exactly_the_listed_ones() -> None:
    found = _other_files()
    missing = sorted(set(FILES) - set(found))
    unlisted = sorted(set(found) - set(FILES))
    assert not missing, f"data files of the standard that are not in the package: {missing}"
    assert not unlisted, f"files in the package that the standard does not list: {unlisted}"


def test_data_files_are_unchanged() -> None:
    changed = []
    for rel, expected in FILES.items():
        path = ROOT / rel
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            changed.append(rel)
    assert not changed, f"data files that differ from the standard: {changed}"
