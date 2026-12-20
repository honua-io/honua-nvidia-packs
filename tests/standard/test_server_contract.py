"""Standard test, owned by the outside checker. Commit unchanged.

The job contract of this package offers exactly the tool-author surface the server's own harness
offers, as recorded in server_contract_snapshot.json: the same public classes with the same bases,
fields, constants and public methods. A tool written against this package runs unchanged on the
server, and a change on either side shows here.
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import surface  # noqa: E402

REPO = HERE.parents[1]
SCOPE = tomllib.loads((HERE / "scope.toml").read_text(encoding="utf-8"))
SNAPSHOT = json.loads((HERE / "server_contract_snapshot.json").read_text(encoding="utf-8"))[
    "surface"
]
OURS = surface.surface((REPO / SCOPE["package_root"] / "contract.py").read_text(encoding="utf-8"))


def test_every_server_class_is_offered_unchanged() -> None:
    missing = sorted(set(SNAPSHOT) - set(OURS))
    assert not missing, f"classes of the server contract that this package lacks: {missing}"
    differing = {
        name: (OURS[name], SNAPSHOT[name]) for name in SNAPSHOT if OURS[name] != SNAPSHOT[name]
    }
    assert not differing, f"classes that differ from the server contract: {sorted(differing)}"


def test_no_class_beyond_the_server_contract() -> None:
    extra = sorted(set(OURS) - set(SNAPSHOT))
    assert not extra, f"public classes the server contract does not have: {extra}"
