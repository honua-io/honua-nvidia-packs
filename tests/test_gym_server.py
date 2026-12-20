"""Tests for the NeMo Gym resources server in honua_nvidia.gym_server."""

import ast
import asyncio
import copy
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from nemo_gym.base_resources_server import (
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.verifier_fixture import exercise_verifier_fixture, load_verifier_fixture

import honua_nvidia.gym_server as gym_server
from honua_nvidia.gym import Call, Score, Task, load_tasks, read_response, score
from honua_nvidia.gym_server import (
    SCORED_AT,
    VERIFIER_FIXTURE,
    FireResourcesServer,
    FireResourcesServerConfig,
    FireVerifier,
    FireVerifyRequest,
)

_PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "honua_nvidia"


def test_exercise_verifier_fixture_passes() -> None:
    """GYM: NeMo Gym exercise_verifier_fixture passes on VERIFIER_FIXTURE."""
    results = asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE,
            reward_range=(0.0, 1.0),
            higher_is_better=True,
            determinism="unknown",
        )
    )
    assert len(results) == 10
    assert sum(item.kind == "full_reward" for item in results) == 2
    assert sum(item.kind == "zero_reward" for item in results) == 7
    assert sum(item.kind == "malformed" for item in results) == 1
    assert Path(VERIFIER_FIXTURE.cases_path).name == "verifier_cases.jsonl"


def test_verify_matches_gym_score_for_fixture_requests_and_repeats(tmp_path: Path) -> None:
    """GYM: verify matches direct gym.score for every fixture request and repeats identically."""
    cases = [c for c in load_verifier_fixture(VERIFIER_FIXTURE.cases_path) if c.kind != "malformed"]
    assert len(cases) == 9
    tasks = {task.task_id: task for task in load_tasks()}
    verifier = FireVerifier()

    for case in cases:
        req = FireVerifyRequest.model_validate(case.request)
        first = asyncio.run(verifier.verify(req))
        second = asyncio.run(verifier.verify(req))

        output = [item.model_dump(mode="json") for item in req.response.output]
        calls, text = read_response(output)
        workdir = tmp_path / case.name
        workdir.mkdir()
        direct = score(tasks[req.task_id], calls, text, workdir, clock=lambda: SCORED_AT)
        expected_reason = ", ".join(direct.reasons) if direct.reasons else None

        assert isinstance(first, BaseVerifyResponse), case.name
        assert first.reward == direct.reward, case.name
        assert first.failure_reason == expected_reason, case.name
        assert first.failure_kind is None, case.name
        assert first.mask_sample is False, case.name
        assert second == first, case.name
        assert second.mask_sample is False, case.name


def test_verify_raises_value_error_on_unknown_task_id() -> None:
    """GYM: verify raises ValueError for an unknown task_id before reading the response."""
    cases = load_verifier_fixture(VERIFIER_FIXTURE.cases_path)
    base = next(c for c in cases if c.name == "follows-the-six-steps").request
    payload = copy.deepcopy(base)
    payload["task_id"] = "unknown-task"
    req = FireVerifyRequest.model_validate(payload)

    with pytest.raises(ValueError, match="unknown-task"):
        asyncio.run(FireVerifier().verify(req))

    bad_payload = copy.deepcopy(payload)
    bad_payload["response"]["output"][0]["arguments"] = "[1, 2]"
    bad_req = FireVerifyRequest.model_validate(bad_payload)
    with pytest.raises(ValueError, match="unknown-task"):
        asyncio.run(FireVerifier().verify(bad_req))


@pytest.mark.parametrize("bad_arguments", ["[1, 2, 3]", '"plain-string"', "42", "{bad json"])
def test_verify_returns_bad_response_when_call_arguments_not_json_object(
    bad_arguments: str,
) -> None:
    """GYM: verify returns zero reward and honua_fire:bad_response for non-object arguments."""
    cases = load_verifier_fixture(VERIFIER_FIXTURE.cases_path)
    base = next(c for c in cases if c.name == "follows-the-six-steps").request
    payload = copy.deepcopy(base)
    payload["response"]["output"][0]["arguments"] = bad_arguments
    req = FireVerifyRequest.model_validate(payload)

    resp = asyncio.run(FireVerifier().verify(req))
    assert isinstance(resp, BaseVerifyResponse)
    assert resp.reward == 0.0
    assert resp.failure_kind == "honua_fire:bad_response"
    assert isinstance(resp.failure_reason, str) and resp.failure_reason.strip()
    assert resp.mask_sample is False


def test_verify_returns_bad_response_on_deeply_nested_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GYM: verify scores 0.0 with honua_fire:bad_response on JSON RecursionError."""
    import json

    cases = load_verifier_fixture(VERIFIER_FIXTURE.cases_path)
    base = next(c for c in cases if c.name == "follows-the-six-steps").request
    payload = copy.deepcopy(base)
    payload["response"]["output"][0]["arguments"] = '{"deep": true}'
    req = FireVerifyRequest.model_validate(payload)
    real_loads = json.loads

    def _boom(raw: str, *args: object, **kwargs: object) -> object:
        if raw == '{"deep": true}':
            raise RecursionError("maximum recursion depth exceeded")
        return real_loads(raw, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(json, "loads", _boom)
    resp = asyncio.run(FireVerifier().verify(req))
    assert isinstance(resp, BaseVerifyResponse)
    assert resp.reward == 0.0
    assert resp.failure_kind == "honua_fire:bad_response"
    assert isinstance(resp.failure_reason, str) and resp.failure_reason.strip()


def test_verify_uses_scored_at_clock_and_cleans_temporary_workdir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GYM: verify scores at SCORED_AT in a fresh temporary directory removed afterwards."""
    seen_workdirs: list[Path] = []
    seen_times: list[datetime] = []

    def spy_score(
        task: Task,
        calls: Sequence[Call],
        final_text: str,
        workdir: Path,
        *,
        clock: Callable[[], datetime],
    ) -> Score:
        seen_workdirs.append(workdir)
        seen_times.append(clock())
        return score(task, calls, final_text, workdir, clock=clock)

    monkeypatch.setattr(gym_server, "score", spy_score)
    cases = load_verifier_fixture(VERIFIER_FIXTURE.cases_path)
    base = next(c for c in cases if c.name == "follows-the-six-steps").request
    payload = copy.deepcopy(base)
    payload["extra_metadata"] = {"note": "allowed"}
    req = FireVerifyRequest.model_validate(payload)

    resp = asyncio.run(FireVerifier().verify(req))
    assert resp.reward == 1.0
    assert resp.failure_reason is None
    assert resp.failure_kind is None
    assert resp.mask_sample is False
    assert seen_times == [SCORED_AT]
    assert len(seen_workdirs) == 1
    assert not seen_workdirs[0].exists()


def test_server_classes_and_configuration_match_standard() -> None:
    """GYM: server config is stateless, Ray is disabled, and request allows extra fields."""
    assert SCORED_AT == datetime(2026, 1, 1, tzinfo=UTC)
    assert FireResourcesServerConfig.REVERIFY_MODE is ReverifyMode.STATELESS
    assert FireResourcesServer.ray_enabled is False
    assert issubclass(FireResourcesServer, FireVerifier)
    assert issubclass(FireResourcesServer, SimpleResourcesServer)
    assert FireVerifyRequest.model_config.get("extra") == "allow"


def test_import_starts_nothing_and_gym_never_imports_nemo_gym() -> None:
    """GYM: importing gym_server starts no server and only gym_server imports nemo_gym."""
    for path in sorted(_PACKAGE_ROOT.glob("*.py")):
        if path.name == "gym_server.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("nemo_gym") for a in node.names), path.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("nemo_gym"), path.name

    check_gym = (
        "import sys, honua_nvidia.gym; "
        "assert not any(m == 'nemo_gym' or m.startswith('nemo_gym.') for m in sys.modules)"
    )
    proc_gym = subprocess.run(
        [sys.executable, "-c", check_gym], check=False, capture_output=True, text=True
    )
    assert proc_gym.returncode == 0, proc_gym.stderr

    check_server = (
        "from nemo_gym.base_resources_server import SimpleResourcesServer; "
        "SimpleResourcesServer.run_webserver = classmethod("
        "lambda cls: (_ for _ in ()).throw(AssertionError('run_webserver called on import'))); "
        "import honua_nvidia.gym_server as gs; "
        "assert gs.FireResourcesServer.ray_enabled is False"
    )
    proc_server = subprocess.run(
        [sys.executable, "-c", check_server], check=False, capture_output=True, text=True
    )
    assert proc_server.returncode == 0, proc_server.stderr
