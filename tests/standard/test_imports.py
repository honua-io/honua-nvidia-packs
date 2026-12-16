"""Standard test, owned by the outside checker. Commit unchanged.

The package never imports code-execution, serialisation or GPU libraries, never imports the
compute repository, and reaches the network only from the guard module.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCOPE = tomllib.loads((Path(__file__).parent / "scope.toml").read_text(encoding="utf-8"))
RULES = SCOPE["imports"]
ROOT = REPO / SCOPE["package_root"]


def _imported_names(tree: ast.AST) -> list[tuple[int, str]]:
    names: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append((node.lineno, node.module))
            names.extend((node.lineno, f"{node.module}.{alias.name}") for alias in node.names)
    return names


def _matches(name: str, prefixes: list[str]) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


def _package_trees() -> list[tuple[str, ast.AST]]:
    trees = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        trees.append((rel, ast.parse(path.read_text(encoding="utf-8"), filename=rel)))
    return trees


def test_no_forbidden_imports() -> None:
    found = [
        f"{rel}:{line}: {name}"
        for rel, tree in _package_trees()
        for line, name in _imported_names(tree)
        if _matches(name, RULES["forbidden"])
    ]
    assert not found, "forbidden imports:\n" + "\n".join(found)


def test_network_only_in_the_guard() -> None:
    found = [
        f"{rel}:{line}: {name}"
        for rel, tree in _package_trees()
        if rel not in RULES["network_allowed_in"]
        for line, name in _imported_names(tree)
        if _matches(name, RULES["network"])
    ]
    assert not found, "network libraries outside the guard module:\n" + "\n".join(found)


def test_no_forbidden_calls() -> None:
    found = [
        f"{rel}:{node.lineno}: {ast.unparse(node.func)}"
        for rel, tree in _package_trees()
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) in RULES["forbidden_calls"]
    ]
    assert not found, "forbidden calls:\n" + "\n".join(found)
