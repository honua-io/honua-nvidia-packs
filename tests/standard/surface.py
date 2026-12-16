"""Standard helper, owned by the outside checker. Commit unchanged.

Reads the tool-author surface of a job-contract module from its source text, without importing it:
for every public class its bases, annotated fields, constants and public methods with
their arguments.
"""

from __future__ import annotations

import ast
from typing import Any


def _args(node: ast.FunctionDef) -> dict[str, Any]:
    a = node.args
    plain = [x.arg for x in [*a.posonlyargs, *a.args]]
    return {
        "args": plain,
        "kwonly": [x.arg for x in a.kwonlyargs],
        "defaults": len(a.defaults),
        "kw_defaults": sum(d is not None for d in a.kw_defaults),
        "returns": ast.unparse(node.returns) if node.returns is not None else None,
        "decorators": sorted(ast.unparse(d) for d in node.decorator_list),
        "annotations": {
            x.arg: ast.unparse(x.annotation)
            for x in [*a.posonlyargs, *a.args, *a.kwonlyargs]
            if x.annotation is not None
        },
    }


def _class(node: ast.ClassDef) -> dict[str, Any]:
    out: dict[str, Any] = {
        "bases": [ast.unparse(b) for b in node.bases],
        "decorators": sorted(ast.unparse(d) for d in node.decorator_list),
        "fields": {},
        "constants": {},
        "methods": {},
    }
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            out["fields"][item.target.id] = {
                "annotation": ast.unparse(item.annotation),
                "has_default": item.value is not None,
            }
        elif (
            isinstance(item, ast.Assign)
            and len(item.targets) == 1
            and isinstance(item.targets[0], ast.Name)
        ):
            out["constants"][item.targets[0].id] = ast.unparse(item.value)
        elif isinstance(item, ast.FunctionDef) and (
            not item.name.startswith("_") or item.name == "__init__"
        ):
            out["methods"][item.name] = _args(item)
    return out


def surface(source: str) -> dict[str, Any]:
    """The public classes of a module, by name."""
    tree = ast.parse(source)
    return {
        n.name: _class(n)
        for n in tree.body
        if isinstance(n, ast.ClassDef) and not n.name.startswith("_")
    }
