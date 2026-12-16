"""Standard test, owned by the outside checker. Commit unchanged.

A word that says a check happened ("verified", "validated", ...) may appear in a scoped file
only when tests/claims_allow.toml names what was checked against what and the test that does it.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCOPE = tomllib.loads((Path(__file__).parent / "scope.toml").read_text(encoding="utf-8"))["wording"]
ALLOW_FILE = REPO / "tests" / "claims_allow.toml"
WORDS = "|".join(re.escape(word) for word in SCOPE["words"])
PATTERN = re.compile(rf"(?<![A-Za-z])({WORDS})(?![A-Za-z])", re.IGNORECASE)
REQUIRED = ("file", "line_contains", "backed_by", "checked")
MIN_WORDS_IN_EXPLANATION = 5
SKIPPED_FOLDERS = {"__pycache__", ".git"}


def _entries() -> list[dict[str, str]]:
    if not ALLOW_FILE.is_file():
        return []
    return list(tomllib.loads(ALLOW_FILE.read_text(encoding="utf-8")).get("word", []))


def _scoped_files() -> list[Path]:
    excluded = {p for glob in SCOPE["exclude"] for p in REPO.glob(glob)}
    files = {p for glob in SCOPE["scope"] for p in REPO.glob(glob) if p.is_file()}
    return sorted(p for p in files - excluded if not SKIPPED_FOLDERS & set(p.parts))


def _test_exists(node_id: str) -> bool:
    path, _, name = node_id.partition("::")
    target = REPO / path
    if not name or not target.is_file():
        return False
    tree = ast.parse(target.read_text(encoding="utf-8"))
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    return any(isinstance(node, functions) and node.name == name for node in ast.walk(tree))


def test_allow_entries_are_complete() -> None:
    problems = []
    for entry in _entries():
        label = f"{entry.get('file')}: {entry.get('line_contains')!r}"
        if not all(entry.get(key) for key in REQUIRED):
            problems.append(f"{label}: needs {', '.join(REQUIRED)}")
            continue
        if not _test_exists(entry["backed_by"]):
            problems.append(f"{label}: backed_by test not found: {entry['backed_by']}")
        if len(entry["checked"].split()) < MIN_WORDS_IN_EXPLANATION:
            problems.append(f"{label}: 'checked' must say what was checked against what")
    assert not problems, "\n".join(problems)


def test_claim_words_are_backed() -> None:
    entries = _entries()
    used = set()
    unbacked = []
    for path in _scoped_files():
        rel = path.relative_to(REPO).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            if not PATTERN.search(line):
                continue
            matching = [
                index
                for index, entry in enumerate(entries)
                if entry.get("file") == rel and entry.get("line_contains", "\0") in line
            ]
            if matching:
                used.update(matching)
            else:
                unbacked.append(f"{rel}:{number}: {line.strip()[:120]}")
    message = "claim words with no [[word]] entry in tests/claims_allow.toml:\n"
    assert not unbacked, message + "\n".join(unbacked)
    unused = [
        f"{entry.get('file')}: {entry.get('line_contains')!r}"
        for index, entry in enumerate(entries)
        if index not in used
    ]
    assert not unused, "[[word]] entries that match nothing:\n" + "\n".join(unused)
