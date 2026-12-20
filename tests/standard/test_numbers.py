"""Standard test, owned by the outside checker. Commit unchanged.

A result-like number (a decimal, a percentage, a multiplier such as 4x, a money amount, or a
count written with thousands separators) may appear in a scoped file only when
tests/claims_allow.toml says where it comes from: a key in a generated or settings file, a named
constant in the code, or a published source. Plain whole numbers are not checked here.
In Python files the text read is every string and every comment.
"""

from __future__ import annotations

import ast
import io
import json
import re
import tokenize
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
SCOPE = tomllib.loads((Path(__file__).parent / "scope.toml").read_text(encoding="utf-8"))["numbers"]
ALLOW_FILE = REPO / "tests" / "claims_allow.toml"
TOKEN = re.compile(
    r"""
    (?<![\w.])(?<![A-Za-z]-)                    # not part of a word or a name like Apache-2.0
    [+\-−]?
    (?:
        \$\d[\d,]*(?:\.\d+)?                    # money
      | \d{1,3}(?:,\d{3})+(?:\.\d+)?            # thousands separators
      | \d+(?:\.\d+)?\s?%                       # percentage
      | \d+(?:\.\d+)?x                          # multiplier
      | \d+\.\d+(?:[eE][+\-]?\d+)?              # decimal
      | \d+[eE][+\-]\d+                        # whole number with an exponent
    )
    (?![\w]|\.\d)                               # not a version string or a longer word
    """,
    re.VERBOSE,
)
IGNORE_AFTER = re.compile(rf"(?:^|[^a-z])(?:{'|'.join(SCOPE['ignore_after'])})$")
BACKINGS = ("from", "constant", "cited")
MIN_WORDS_IN_CITATION = 5
ROUNDING_SLACK = 1e-9
SKIPPED_FOLDERS = {"__pycache__", ".git"}


def _entries() -> list[dict[str, Any]]:
    if not ALLOW_FILE.is_file():
        return []
    return list(tomllib.loads(ALLOW_FILE.read_text(encoding="utf-8")).get("number", []))


def _scoped_files() -> list[Path]:
    excluded = {p for glob in SCOPE["exclude"] for p in REPO.glob(glob)}
    files = {p for glob in SCOPE["scope"] for p in REPO.glob(glob) if p.is_file()}
    return sorted(p for p in files - excluded if not SKIPPED_FOLDERS & set(p.parts))


def _prose(path: Path) -> Iterator[tuple[int, str]]:
    """Lines of human-readable text in a file, with their line numbers."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix != ".py":
        yield from enumerate(text.splitlines(), start=1)
        return
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for offset, line in enumerate(node.value.splitlines()):
                yield node.lineno + offset, line
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            yield token.start[0], token.string


def _numbers(line: str) -> Iterator[str]:
    for match in TOKEN.finditer(line):
        before = line[: match.start()].rstrip().lower()
        if IGNORE_AFTER.search(before) or re.fullmatch(r"#+", before):
            continue
        yield re.sub(r"\s", "", match.group(0))


def _same(printed: str, source: float) -> bool:
    """True when the text is within half a unit of its last printed digit of the source."""
    cleaned = re.sub(r"[$,%x]", "", printed).replace("−", "-").lstrip("+").lower()
    mantissa, _, exponent = cleaned.partition("e")
    decimals = len(mantissa.partition(".")[2])
    half_unit = 0.5 * 10.0 ** (int(exponent or 0) - decimals)
    return abs(source - float(cleaned)) <= half_unit * (1 + ROUNDING_SLACK)


def _lookup(path: Path, key: str) -> Any:
    text = path.read_text(encoding="utf-8")
    data: Any = tomllib.loads(text) if path.suffix == ".toml" else json.loads(text)
    for part in key.split("."):
        data = data[int(part)] if isinstance(data, list) else data[part]
    return data


def _constant(spec: str) -> Any:
    path, _, name = spec.partition(":")
    for node in ast.parse((REPO / path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            targets: list[ast.expr] = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        named = any(isinstance(target, ast.Name) and target.id == name for target in targets)
        if named and node.value is not None:
            return ast.literal_eval(node.value)
    raise LookupError(f"no module-level constant {name} in {path}")


def _problem(entry: dict[str, Any]) -> str | None:
    """Why an entry does not back its number, or None when it does."""
    if not entry.get("file") or not TOKEN.fullmatch(str(entry.get("text", ""))):
        return "needs 'file' and a 'text' that is one number as printed"
    if sum(key in entry for key in BACKINGS) != 1:
        return f"needs exactly one of {', '.join(BACKINGS)}"
    if "cited" in entry:
        enough = len(str(entry["cited"]).split()) >= MIN_WORDS_IN_CITATION
        located = str(entry.get("where", "")).startswith(("https://", "doi:"))
        return None if enough and located else "'cited' needs the source in words and a 'where'"
    try:
        if "constant" in entry:
            value = _constant(entry["constant"])
        else:
            if not str(entry["from"]).startswith(tuple(SCOPE["value_roots"])):
                return f"'from' must be under one of {SCOPE['value_roots']}"
            value = _lookup(REPO / entry["from"], str(entry.get("key", "")))
    except (OSError, LookupError, ValueError, TypeError, SyntaxError) as error:
        return f"cannot read the source value: {error!r}"
    if isinstance(value, bool) or not isinstance(value, int | float):
        return f"the source value is not a number: {value!r}"
    value = 1 - value if entry.get("complement") else value
    value = value * entry.get("scale", 1)
    return None if _same(entry["text"], value) else f"the source gives {value!r}"


def test_allow_entries_are_complete() -> None:
    problems = [
        f"{entry.get('file')}: {entry.get('text')!r}: {problem}"
        for entry in _entries()
        if (problem := _problem(entry)) is not None
    ]
    assert not problems, "\n".join(problems)


def test_numbers_are_backed() -> None:
    backed = {
        (entry.get("file"), re.sub(r"\s", "", str(entry.get("text")))) for entry in _entries()
    }
    seen = set()
    unbacked = []
    for path in _scoped_files():
        rel = path.relative_to(REPO).as_posix()
        for line_number, line in _prose(path):
            for number in _numbers(line):
                seen.add((rel, number))
                if (rel, number) not in backed:
                    unbacked.append(f"{rel}:{line_number}: {number}")
    message = "numbers with no [[number]] entry in tests/claims_allow.toml:\n"
    assert not unbacked, message + "\n".join(sorted(set(unbacked)))
    unused = sorted(f"{file}: {text}" for file, text in backed - seen)
    assert not unused, "[[number]] entries that match nothing:\n" + "\n".join(unused)
