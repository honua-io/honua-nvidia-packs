"""Standard test, owned by the outside checker. Commit unchanged.

Every test outside tests/standard says which rule it proves and checks something: its docstring
starts with a tag such as "R5:" followed by what it shows, and its body contains an assertion.
"""

from __future__ import annotations

import ast
import tomllib
from collections.abc import Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCOPE = tomllib.loads((Path(__file__).parent / "scope.toml").read_text(encoding="utf-8"))
TAGS = {f"R{number}" for number in range(1, SCOPE["rule_tags"]["rules"] + 1)}
TAGS |= set(SCOPE["rule_tags"]["other"])
MIN_WORDS_AFTER_TAG = 4
RAISING = {"raises", "warns", "fail"}
FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def _tests() -> Iterator[tuple[str, FunctionNode]]:
    for path in sorted((REPO / "tests").rglob("test_*.py")):
        rel = path.relative_to(REPO).as_posix()
        if rel.startswith("tests/standard/") or "__pycache__" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=rel)):
            if isinstance(node, FunctionNode) and node.name.startswith("test_"):
                yield f"{rel}::{node.name}", node


def _is_tagged(node: FunctionNode) -> bool:
    first_line = (ast.get_docstring(node) or "").partition("\n")[0]
    head, colon, rest = first_line.partition(":")
    tags = [tag.strip() for tag in head.split(",")]
    return bool(colon) and set(tags) <= TAGS and len(rest.split()) >= MIN_WORDS_AFTER_TAG


def _asserts(node: FunctionNode) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Assert):
            return True
        if isinstance(child, ast.Call):
            name = ast.unparse(child.func).rpartition(".")[2]
            if name in RAISING or name.startswith("assert"):
                return True
    return False


def test_there_are_tests() -> None:
    assert list(_tests()), "no tests found outside tests/standard"


def test_every_test_names_its_rule() -> None:
    untagged = [name for name, node in _tests() if not _is_tagged(node)]
    assert not untagged, (
        f"docstring must start with one of {sorted(TAGS)} and a colon, "
        "then say what the test shows:\n" + "\n".join(untagged)
    )


def test_every_test_asserts_something() -> None:
    empty = [name for name, node in _tests() if not _asserts(node)]
    assert not empty, "tests with no assertion:\n" + "\n".join(empty)
