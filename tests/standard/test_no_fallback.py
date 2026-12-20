"""Standard test, owned by the outside checker. Commit unchanged.

Rule R9: nothing invented. Inside the package no number may stand in for a missing value, no
call may fill or skip missing values silently, and no error may be swallowed. A finding is
allowed only by a [[fallback]] entry in tests/claims_allow.toml that says why it is not one.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCOPE = tomllib.loads((Path(__file__).parent / "scope.toml").read_text(encoding="utf-8"))
RULES = SCOPE["no_fallback"]
ROOT = REPO / SCOPE["package_root"]
ALLOW_FILE = REPO / "tests" / "claims_allow.toml"
MIN_WORDS_IN_REASON = 5
DEFAULTING = {"get", "getattr", "pop", "setdefault"}


def _is_number(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node = node.operand
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def _tests_for_none(node: ast.AST) -> bool:
    return any(
        isinstance(child, ast.Compare)
        and any(isinstance(op, (ast.Is, ast.IsNot)) for op in child.ops)
        and any(isinstance(c, ast.Constant) and c.value is None for c in child.comparators)
        for child in ast.walk(node)
    )


def _handler_swallows(handler: ast.ExceptHandler) -> bool:
    raises = any(isinstance(child, ast.Raise) for child in ast.walk(handler))
    uses_error = handler.name is not None and any(
        isinstance(child, ast.Name) and child.id == handler.name
        for statement in handler.body
        for child in ast.walk(statement)
    )
    return not raises and not uses_error


def _findings(tree: ast.AST) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            if any(_is_number(value) for value in node.values[1:]):
                found.append((node.lineno, "`or <number>` stands in for a missing value"))
        elif isinstance(node, ast.Call):
            name = ast.unparse(node.func).rpartition(".")[2]
            if name in RULES["calls"]:
                found.append((node.lineno, f"`{name}` fills or skips missing values"))
            elif name in DEFAULTING and len(node.args) >= 2 and _is_number(node.args[-1]):
                found.append((node.lineno, f"`{name}` with a number as the default"))
        elif isinstance(node, ast.IfExp) and _tests_for_none(node.test):
            if _is_number(node.body) or _is_number(node.orelse):
                found.append((node.lineno, "a number is used when the value is None"))
        elif isinstance(node, ast.If) and _tests_for_none(node.test):
            if any(isinstance(s, ast.Assign) and _is_number(s.value) for s in node.body):
                found.append((node.lineno, "a number is assigned when the value is None"))
        elif isinstance(node, ast.ExceptHandler) and _handler_swallows(node):
            found.append(
                (
                    node.lineno,
                    "an error is caught and neither raised again nor reported",
                )
            )
    return sorted(found)


def _entries() -> list[dict[str, str]]:
    if not ALLOW_FILE.is_file():
        return []
    return list(tomllib.loads(ALLOW_FILE.read_text(encoding="utf-8")).get("fallback", []))


def test_allow_entries_give_a_reason() -> None:
    problems = [
        f"{entry.get('file')}: {entry.get('line_contains')!r}"
        for entry in _entries()
        if not entry.get("file")
        or not entry.get("line_contains")
        or len(str(entry.get("why", "")).split()) < MIN_WORDS_IN_REASON
    ]
    assert not problems, "[[fallback]] entries need file, line_contains and why:\n" + "\n".join(
        problems
    )


def test_nothing_stands_in_for_missing_data() -> None:
    entries = _entries()
    used = set()
    unexplained = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(REPO).as_posix()
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        for number, what in _findings(ast.parse(text, filename=rel)):
            line = lines[number - 1]
            matching = [
                index
                for index, entry in enumerate(entries)
                if entry.get("file") == rel and entry.get("line_contains", "\0") in line
            ]
            if matching:
                used.update(matching)
            else:
                unexplained.append(f"{rel}:{number}: {what}: {line.strip()[:100]}")
    assert not unexplained, "possible stand-ins for missing data:\n" + "\n".join(unexplained)
    unused = [
        f"{entry.get('file')}: {entry.get('line_contains')!r}"
        for index, entry in enumerate(entries)
        if index not in used
    ]
    assert not unused, "[[fallback]] entries that match nothing:\n" + "\n".join(unused)
