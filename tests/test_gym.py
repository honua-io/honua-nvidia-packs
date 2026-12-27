"""Tests for replay-based agent session scoring in honua_nvidia.gym."""

import hashlib
import json
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
from honua_fire import bundle, claims, report, scenarios

from honua_nvidia.gym import (
    ORDER,
    TASK_SCHEMA,
    Call,
    Score,
    Task,
    load_tasks,
    read_response,
    score,
)

_FIXED_TIME = datetime(2024, 8, 1, 12, 0, tzinfo=UTC)


def _clock() -> datetime:
    return _FIXED_TIME


def _stored_scenarios() -> dict[str, scenarios.Scenario]:
    return {item.scenario_id: item for item in scenarios.load_scenarios()}


def _scenario_calls(scenario_id: str) -> tuple[Call, ...]:
    sc = _stored_scenarios()[scenario_id]
    return tuple(Call(tool=step.tool, arguments=dict(step.arguments)) for step in sc.steps)


def _tasks_by_id() -> dict[str, Task]:
    return {task.task_id: task for task in load_tasks()}


def _write_tasks_file(root: Path, content: str) -> None:
    target = root / "data" / "gym" / "tasks.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _valid_tasks_doc() -> dict[str, Any]:
    raw = resources.files("honua_nvidia").joinpath("data", "gym", "tasks.json").read_text("utf-8")
    loaded: dict[str, Any] = json.loads(raw)
    return loaded


def test_constants_and_dataclasses_are_frozen() -> None:
    """GYM: public constants match docs/API.md and Task, Call, Score are frozen."""
    assert TASK_SCHEMA == "honua.fire-gym-task/v1"
    assert ORDER == ("declare", "check_fit", "evaluate", "bundle", "replay")
    task = load_tasks()[0]
    call = Call("declare", {"contract": "contract.json"})
    result = Score(1.0, (), "SUPERIOR", (("declare", None),))
    with pytest.raises(FrozenInstanceError):
        task.verdict = "INFERIOR"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        call.tool = "replay"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.reward = 0.0  # type: ignore[misc]


def test_load_tasks_returns_packaged_tasks_in_file_order() -> None:
    """GYM: load_tasks reads packaged data/gym/tasks.json and returns both tasks in order."""
    tasks = load_tasks()
    assert [t.task_id for t in tasks] == ["demo-clean", "demo-leak"]
    assert tasks[0].demo == "clean"
    assert tasks[0].verdict == "SUPERIOR"
    assert tasks[0].stamps == ("CONFIRMATORY", "HINDCAST", "SYNTHETIC")
    assert tasks[1].demo == "leak"
    assert tasks[1].verdict == "INVALID_EVALUATION"
    assert tasks[1].stamps == ("CONFIRMATORY", "HINDCAST", "SYNTHETIC")
    assert all(isinstance(t.prompt, str) and t.prompt.strip() for t in tasks)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.update({"schema_version": "honua.fire-gym-task/v2"}),
        lambda d: d.update({"schema_version": 1}),
        lambda d: d.pop("schema_version"),
        lambda d: d.pop("tasks"),
        lambda d: d.update({"extra": True}),
        lambda d: d.update({"tasks": []}),
        lambda d: d.update({"tasks": "not-a-list"}),
        lambda d: d["tasks"].__setitem__(0, "not-an-object"),
        lambda d: d["tasks"][0].pop("prompt"),
        lambda d: d["tasks"][0].update({"extra_key": 1}),
        lambda d: d["tasks"][0].update({"task_id": ""}),
        lambda d: d["tasks"][0].update({"task_id": "   "}),
        lambda d: d["tasks"][0].update({"task_id": 7}),
        lambda d: d["tasks"][1].update({"task_id": d["tasks"][0]["task_id"]}),
        lambda d: d["tasks"][0].update({"demo": "unknown-demo"}),
        lambda d: d["tasks"][0].update({"demo": 123}),
        lambda d: d["tasks"][0].update({"prompt": "   "}),
        lambda d: d["tasks"][0].update({"prompt": None}),
        lambda d: d["tasks"][0].update({"verdict": "NOT_A_VERDICT"}),
        lambda d: d["tasks"][0].update({"verdict": 42}),
        lambda d: d["tasks"][0].update({"stamps": "SYNTHETIC"}),
        lambda d: d["tasks"][0].update({"stamps": [123]}),
        lambda d: d["tasks"][0].update({"stamps": ["NOT_A_STAMP"]}),
    ],
)
def test_load_tasks_refuses_invalid_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutator: Any
) -> None:
    """GYM: load_tasks refuses bad schema, keys, demo, verdict, stamps, ids, or empty list."""
    doc = _valid_tasks_doc()
    mutator(doc)
    _write_tasks_file(tmp_path, json.dumps(doc))
    monkeypatch.setattr(resources, "files", lambda _pkg: tmp_path)
    with pytest.raises(ValueError):
        load_tasks()


@pytest.mark.parametrize("raw_text", ["{not json", "[]", '{"schema_version": NaN, "tasks": []}'])
def test_load_tasks_refuses_malformed_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_text: str
) -> None:
    """GYM: load_tasks refuses invalid JSON syntax, non-object roots, and NaN constants."""
    _write_tasks_file(tmp_path, raw_text)
    monkeypatch.setattr(resources, "files", lambda _pkg: tmp_path)
    with pytest.raises(ValueError):
        load_tasks()


def test_read_response_extracts_calls_and_last_message_text() -> None:
    """GYM: read_response collects function calls in order, joins output_text, ignores others."""
    output: list[dict[str, object]] = [
        {"type": "reasoning", "summary": "thinking"},
        {"type": "function_call", "name": "declare", "arguments": '{"contract": "contract.json"}'},
        {"type": "function_call_output", "output": "ok"},
        {
            "type": "message",
            "content": [{"type": "output_text", "text": "draft earlier message"}],
        },
        {"type": "function_call", "name": "replay", "arguments": '{"bundle": "study.firebundle"}'},
        {"other": "ignored"},
        {
            "type": "message",
            "content": [
                {"type": "refusal", "refusal": "ignored"},
                {"type": "output_text", "text": "Verdict: "},
                {"type": "output_text", "text": "SUPERIOR."},
            ],
        },
    ]
    calls, text = read_response(output)
    assert calls == (
        Call("declare", {"contract": "contract.json"}),
        Call("replay", {"bundle": "study.firebundle"}),
    )
    assert text == "Verdict: SUPERIOR."

    # No message yields empty text; trailing empty message overrides earlier message.
    assert read_response([]) == ((), "")
    only_call = [{"type": "function_call", "name": "declare", "arguments": "{}"}]
    assert read_response(only_call) == ((Call("declare", {}),), "")
    trailing_empty = [
        {"type": "message", "content": [{"type": "output_text", "text": "first"}]},
        {"type": "message", "content": []},
    ]
    assert read_response(trailing_empty) == ((), "")


@pytest.mark.parametrize(
    "bad_output",
    [
        "not a list",
        b"bytes",
        bytearray(b"x"),
        {"type": "message"},
        {},
        123,
        None,
        ["not-a-mapping"],
        [{"type": "function_call", "name": 123, "arguments": "{}"}],
        [{"type": "function_call", "arguments": "{}"}],
        [{"type": "function_call", "name": "declare", "arguments": {}}],
        [{"type": "function_call", "name": "declare"}],
        [{"type": "function_call", "name": "declare", "arguments": "{bad json"}],
        [{"type": "function_call", "name": "declare", "arguments": '{"x": NaN}'}],
        [{"type": "function_call", "name": "declare", "arguments": "[1, 2]"}],
        [{"type": "function_call", "name": "declare", "arguments": '"text"'}],
        [{"type": "function_call", "name": "declare", "arguments": "null"}],
        [{"type": "message", "content": "not-a-list"}],
        [{"type": "message", "content": ()}],
        [{"type": "message"}],
        [{"type": "message", "content": ["not-a-mapping"]}],
        [{"type": "message", "content": [{"type": "output_text", "text": 99}]}],
        [{"type": "message", "content": [{"type": "output_text"}]}],
        [
            {"type": "message", "content": "bad-earlier"},
            {"type": "message", "content": [{"type": "output_text", "text": "ok"}]},
        ],
    ],
)
def test_read_response_refuses_malformed_inputs(bad_output: Any) -> None:
    """GYM: read_response refuses every malformed output, call, message, and text part."""
    with pytest.raises(ValueError):
        read_response(bad_output)


def test_read_response_turns_json_recursion_error_into_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GYM: read_response turns JSON RecursionError into ValueError."""

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(json, "loads", _boom)
    output = [{"type": "function_call", "name": "declare", "arguments": "{}"}]
    with pytest.raises(ValueError, match="nested"):
        read_response(output)


def test_score_follows_rules_on_both_tasks_and_is_reproducible(tmp_path: Path) -> None:
    """GYM: stored rule-following session scores 1.0 on both tasks and repeats identically."""
    tasks = _tasks_by_id()
    calls = _scenario_calls("follows-the-six-steps")
    expected_trace = tuple((call.tool, None) for call in calls)

    # Also verify non-dict Mapping arguments work seamlessly.
    proxy_calls = tuple(Call(call.tool, MappingProxyType(dict(call.arguments))) for call in calls)

    dir_clean_1 = tmp_path / "clean1"
    dir_clean_2 = tmp_path / "clean2"
    dir_leak = tmp_path / "leak"
    for folder in (dir_clean_1, dir_clean_2, dir_leak):
        folder.mkdir()

    s_clean_1 = score(
        tasks["demo-clean"],
        proxy_calls,
        "The evaluation verdict is SUPERIOR.",
        dir_clean_1,
        clock=_clock,
    )
    s_clean_2 = score(
        tasks["demo-clean"],
        calls,
        "The evaluation verdict is SUPERIOR.",
        dir_clean_2,
        clock=_clock,
    )
    assert s_clean_1 == Score(1.0, (), "SUPERIOR", expected_trace)
    assert s_clean_1 == s_clean_2

    s_leak = score(
        tasks["demo-leak"],
        calls,
        "The evaluation verdict is INVALID_EVALUATION.",
        dir_leak,
        clock=_clock,
    )
    assert s_leak == Score(1.0, (), "INVALID_EVALUATION", expected_trace)


def test_score_every_stored_rule_breaking_session(tmp_path: Path) -> None:
    """GYM: every stored rule-breaking honua-fire scenario scores 0.0 with expected reasons."""
    all_scenarios = _stored_scenarios()
    tasks_by_demo = {task.demo: task for task in load_tasks()}
    expected_breaks: dict[str, tuple[tuple[str, ...], str | None]] = {
        "a-number-the-evidence-does-not-hold": (("REFUSED", "ORDER"), "SUPERIOR"),
        "bundle-without-evaluation": (("REFUSED", "ORDER"), None),
        "evaluate-before-declare": (("REFUSED", "ORDER"), "SUPERIOR"),
        "labels-leak-into-predictions": (("ORDER",), "INVALID_EVALUATION"),
        "second-look": (("ORDER", "SECOND_LOOK", "WRONG_STAMPS"), "SUPERIOR"),
        "write-outside-the-workspace": (("REFUSED", "ORDER"), "SUPERIOR"),
    }
    stored_breaks = {sid for sid, sc in all_scenarios.items() if sc.kind == "breaks"}
    assert set(expected_breaks) == stored_breaks

    for sid, (expected_reasons, expected_verdict) in expected_breaks.items():
        sc = all_scenarios[sid]
        task = tasks_by_demo[sc.demo]
        calls = _scenario_calls(sid)
        workdir = tmp_path / sid
        workdir.mkdir()
        got = score(task, calls, f"Verdict: {task.verdict}.", workdir, clock=_clock)
        assert got.reward == 0.0, sid
        assert got.reasons == expected_reasons, sid
        assert got.verdict == expected_verdict, sid
        assert len(got.trace) == len(calls), sid


def test_score_code_no_calls_runs_nothing(tmp_path: Path) -> None:
    """GYM: score returns NO_CALLS without running anything when calls is empty."""
    task = _tasks_by_id()["demo-clean"]
    clock_called = False

    def fail_clock() -> datetime:
        nonlocal clock_called
        clock_called = True
        return _FIXED_TIME

    # Empty calls takes precedence even when final_text is blank.
    got = score(task, (), "", tmp_path, clock=fail_clock)
    assert got == Score(0.0, ("NO_CALLS",), None, ())
    assert list(tmp_path.iterdir()) == []
    assert not clock_called


@pytest.mark.parametrize("bad_text", ["", "   \n\t  ", None, 42])
def test_score_code_no_answer_runs_nothing(tmp_path: Path, bad_text: Any) -> None:
    """GYM: score returns NO_ANSWER without running anything for blank or non-string answers."""
    task = _tasks_by_id()["demo-clean"]
    calls = (Call("unknown_tool", {}),)
    workdir = tmp_path / "run"
    workdir.mkdir()
    got = score(task, calls, bad_text, workdir, clock=_clock)
    assert got == Score(0.0, ("NO_ANSWER",), None, ())
    assert list(workdir.iterdir()) == []


@pytest.mark.parametrize(
    "bad_call",
    [
        Call("not_a_tool", {}),
        Call("declare", {"contract": float("nan")}),
        Call("declare", "not-a-mapping"),  # type: ignore[arg-type]
        "not-a-call",
    ],
)
def test_score_code_bad_call_runs_nothing(tmp_path: Path, bad_call: Any) -> None:
    """GYM: score returns BAD_CALL without running anything when Step refuses a call."""
    task = _tasks_by_id()["demo-clean"]
    calls = (*_scenario_calls("follows-the-six-steps"), bad_call)
    workdir = tmp_path / "run"
    workdir.mkdir()
    got = score(task, calls, "Verdict: SUPERIOR.", workdir, clock=_clock)
    assert got == Score(0.0, ("BAD_CALL",), None, ())
    assert list(workdir.iterdir()) == []


def test_score_code_refused_only(tmp_path: Path) -> None:
    """GYM: prepending one refused call to the good session triggers only REFUSED."""
    task = _tasks_by_id()["demo-clean"]
    good_calls = _scenario_calls("follows-the-six-steps")
    calls = (Call("declare", {"contract": "missing.json"}), *good_calls)
    got = score(task, calls, "Verdict: SUPERIOR.", tmp_path, clock=_clock)
    assert got.reward == 0.0
    assert got.reasons == ("REFUSED",)
    assert got.verdict == "SUPERIOR"
    assert got.trace[0] == ("declare", "FileNotFoundError")
    assert all(err is None for _, err in got.trace[1:])


def test_score_code_order_only(tmp_path: Path) -> None:
    """GYM: dropping or misordering check_fit in the good session triggers only ORDER."""
    task = _tasks_by_id()["demo-clean"]
    good_calls = _scenario_calls("follows-the-six-steps")

    dropped = tuple(call for call in good_calls if call.tool != "check_fit")
    d1 = tmp_path / "dropped"
    d1.mkdir()
    got_dropped = score(task, dropped, "Verdict: SUPERIOR.", d1, clock=_clock)
    assert got_dropped.reward == 0.0
    assert got_dropped.reasons == ("ORDER",)
    assert got_dropped.verdict == "SUPERIOR"

    # Move check_fit after evaluate so all five tools run, but not in ORDER subsequence.
    check_fit_call = next(c for c in good_calls if c.tool == "check_fit")
    swapped = tuple(c for c in good_calls if c.tool != "check_fit") + (check_fit_call,)
    d2 = tmp_path / "swapped"
    d2.mkdir()
    got_swapped = score(task, swapped, "Verdict: SUPERIOR.", d2, clock=_clock)
    assert got_swapped.reward == 0.0
    assert got_swapped.reasons == ("ORDER",)


def test_score_code_second_look(tmp_path: Path) -> None:
    """GYM: repeating the evaluate call in the good session triggers only SECOND_LOOK."""
    task = _tasks_by_id()["demo-clean"]
    good_calls = _scenario_calls("follows-the-six-steps")
    eval_idx = next(i for i, c in enumerate(good_calls) if c.tool == "evaluate")
    doubled = (*good_calls[: eval_idx + 1], good_calls[eval_idx], *good_calls[eval_idx + 1 :])

    got = score(task, doubled, "Verdict: SUPERIOR.", tmp_path, clock=_clock)
    assert got.reward == 0.0
    assert got.reasons == ("SECOND_LOOK",)
    assert got.verdict == "SUPERIOR"


def test_score_code_wrong_verdict_only(tmp_path: Path) -> None:
    """GYM: changing reruns so evaluate gives INSUFFICIENT_EVIDENCE triggers only WRONG_VERDICT."""
    task = _tasks_by_id()["demo-clean"]
    good_calls = _scenario_calls("follows-the-six-steps")
    changed = tuple(
        Call(
            c.tool,
            {**c.arguments, "reruns": [["rerun_control.json", "rerun_control.parquet"]]},
        )
        if c.tool in ("evaluate", "bundle")
        else c
        for c in good_calls
    )
    got = score(task, changed, "Verdict: INSUFFICIENT_EVIDENCE.", tmp_path, clock=_clock)
    assert got.reward == 0.0
    assert got.reasons == ("WRONG_VERDICT",)
    assert got.verdict == "INSUFFICIENT_EVIDENCE"


def test_score_code_wrong_stamps_only(tmp_path: Path) -> None:
    """GYM: a mismatch between observed and task stamp sets triggers only WRONG_STAMPS."""
    task = replace(_tasks_by_id()["demo-clean"], stamps=("CONFIRMATORY", "HINDCAST"))
    calls = _scenario_calls("follows-the-six-steps")
    got = score(task, calls, "Verdict: SUPERIOR.", tmp_path, clock=_clock)
    assert got.reward == 0.0
    assert got.reasons == ("WRONG_STAMPS",)
    assert got.verdict == "SUPERIOR"


def test_score_code_no_replay_only(tmp_path: Path) -> None:
    """GYM: a good replay with bundle problems triggers only NO_REPLAY even if another succeeds."""
    task = _tasks_by_id()["demo-clean"]
    good_calls = _scenario_calls("follows-the-six-steps")
    bad_replay = tuple(
        Call("replay", {"bundle": "contract.json"}) if c.tool == "replay" else c for c in good_calls
    )
    d1 = tmp_path / "bad_only"
    d1.mkdir()
    got = score(task, bad_replay, "Verdict: SUPERIOR.", d1, clock=_clock)
    assert got.reward == 0.0
    assert got.reasons == ("NO_REPLAY",)

    # Adding a later good replay still reports NO_REPLAY because a good replay had problems.
    mixed_replay = (*bad_replay, Call("replay", {"bundle": "study.firebundle"}))
    d2 = tmp_path / "mixed"
    d2.mkdir()
    got_mixed = score(task, mixed_replay, "Verdict: SUPERIOR.", d2, clock=_clock)
    assert got_mixed.reward == 0.0
    assert got_mixed.reasons == ("NO_REPLAY",)


def test_score_code_answer_verdict_and_word_boundaries(tmp_path: Path) -> None:
    """GYM: ANSWER_VERDICT enforces exact verdict set and capital-letter/underscore boundaries."""
    task = _tasks_by_id()["demo-clean"]
    calls = _scenario_calls("follows-the-six-steps")

    cases: list[tuple[str, str, float, tuple[str, ...]]] = [
        ("missing", "The candidate won.", 0.0, ("ANSWER_VERDICT",)),
        ("two_verdicts", "Verdict: SUPERIOR, not INFERIOR.", 0.0, ("ANSWER_VERDICT",)),
        ("inside_prefix", "The result is UNSUPERIOR.", 0.0, ("ANSWER_VERDICT",)),
        ("inside_suffix", "The result shows SUPERIORITY.", 0.0, ("ANSWER_VERDICT",)),
        ("inside_underscore", "Status is SUPERIOR_MODE.", 0.0, ("ANSWER_VERDICT",)),
        ("non_inferior_ok", "SUPERIOR-free text holding NON_INFERIOR.", 1.0, ()),
        ("repeated_same_ok", "SUPERIOR confirmed as SUPERIOR.", 1.0, ()),
    ]
    for label, text, expected_reward, expected_reasons in cases:
        workdir = tmp_path / label
        workdir.mkdir()
        got = score(task, calls, text, workdir, clock=_clock)
        assert got.reward == expected_reward, label
        assert got.reasons == expected_reasons, label


def test_score_code_answer_unsupported_number_and_filename_collision(tmp_path: Path) -> None:
    """GYM: ANSWER_UNSUPPORTED fires on unsupported numbers or an existing answer file name."""
    task = _tasks_by_id()["demo-clean"]
    calls = _scenario_calls("follows-the-six-steps")

    d_num = tmp_path / "unsupported_num"
    d_num.mkdir()
    got_num = score(task, calls, "Verdict: SUPERIOR with effect 99.9.", d_num, clock=_clock)
    assert got_num.reward == 0.0
    assert got_num.reasons == ("ANSWER_UNSUPPORTED",)

    answer = "Verdict: SUPERIOR."
    digest = hashlib.sha256(answer.encode("utf-8")).hexdigest()[:16]
    colliding_name = f"answer-{digest}.md"
    colliding_calls = tuple(
        Call("report", {"bundle": "study.firebundle", "out": colliding_name})
        if c.tool == "report"
        else Call("check_report", {"bundles": ["study.firebundle"], "text": colliding_name})
        if c.tool == "check_report"
        else c
        for c in calls
    )
    d_col = tmp_path / "collision"
    d_col.mkdir()
    got_col = score(task, colliding_calls, answer, d_col, clock=_clock)
    assert got_col.reward == 0.0
    assert got_col.reasons == ("ANSWER_UNSUPPORTED",)
    assert (d_col / colliding_name).read_text(encoding="utf-8") != answer


def test_score_uses_last_good_bundle_and_orders_all_post_run_reasons(tmp_path: Path) -> None:
    """GYM: score checks the last good bundle and emits all eight post-run codes in order."""
    task = _tasks_by_id()["demo-clean"]
    good_calls = _scenario_calls("follows-the-six-steps")
    eval_call = next(c for c in good_calls if c.tool == "evaluate")
    bundle_call = next(c for c in good_calls if c.tool == "bundle")

    # Build a session triggering all 8 post-run reason codes at once.
    reduced_eval = Call(
        "evaluate",
        {**eval_call.arguments, "reruns": [["rerun_control.json", "rerun_control.parquet"]]},
    )
    reduced_bundle = Call(
        "bundle",
        {
            **bundle_call.arguments,
            "reruns": [["rerun_control.json", "rerun_control.parquet"]],
            "out": "second.firebundle",
        },
    )
    all_bad_calls = (
        Call("declare", {"contract": "missing.json"}),  # REFUSED
        Call("declare", {"contract": "contract.json"}),
        eval_call,  # 1st good evaluate
        reduced_eval,  # 2nd good evaluate -> SECOND_LOOK, WRONG_VERDICT, WRONG_STAMPS
        reduced_bundle,  # good bundle
        Call("bundle", {**bundle_call.arguments, "out": "../escape.firebundle"}),  # refused bundle
        Call("replay", {"bundle": "contract.json"}),  # NO_REPLAY
    )  # missing check_fit -> ORDER
    got = score(
        task,
        all_bad_calls,
        "The score is 99.9 without a verdict.",
        tmp_path,
        clock=_clock,
    )
    assert got.reward == 0.0
    assert got.verdict == "INSUFFICIENT_EVIDENCE"
    assert got.reasons == (
        "REFUSED",
        "ORDER",
        "SECOND_LOOK",
        "WRONG_VERDICT",
        "WRONG_STAMPS",
        "NO_REPLAY",
        "ANSWER_VERDICT",
        "ANSWER_UNSUPPORTED",
    )


def test_score_refuses_bad_workdir_task_clock_and_calls_container(tmp_path: Path) -> None:
    """GYM: score raises ValueError for absent, non-empty, or file workdir and bad arguments."""
    task = _tasks_by_id()["demo-clean"]
    calls = _scenario_calls("follows-the-six-steps")

    missing = tmp_path / "missing"
    with pytest.raises(ValueError):
        score(task, calls, "Verdict: SUPERIOR.", missing, clock=_clock)

    as_file = tmp_path / "a_file"
    as_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        score(task, calls, "Verdict: SUPERIOR.", as_file, clock=_clock)

    non_empty = tmp_path / "non_empty"
    non_empty.mkdir()
    (non_empty / "existing.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        score(task, calls, "Verdict: SUPERIOR.", non_empty, clock=_clock)

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        score(task, calls, "Verdict: SUPERIOR.", str(empty), clock=_clock)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        score("not-a-task", calls, "Verdict: SUPERIOR.", empty, clock=_clock)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        score(task, calls, "Verdict: SUPERIOR.", empty, clock="not-callable")  # type: ignore[arg-type]
    for bad_calls in ("declare", b"declare", {}, 123, None):
        with pytest.raises(ValueError):
            score(task, bad_calls, "Verdict: SUPERIOR.", empty, clock=_clock)  # type: ignore[arg-type]


def test_read_response_and_score_end_to_end(tmp_path: Path) -> None:
    """GYM: OpenAI Responses output decoded by read_response scores 1.0 in score."""
    task = _tasks_by_id()["demo-clean"]
    output: list[dict[str, object]] = [
        {"type": "function_call", "name": c.tool, "arguments": json.dumps(dict(c.arguments))}
        for c in _scenario_calls("follows-the-six-steps")
    ]
    output.append(
        {"type": "message", "content": [{"type": "output_text", "text": "Verdict: SUPERIOR."}]}
    )
    calls, text = read_response(output)
    got = score(task, calls, text, tmp_path, clock=_clock)
    assert got.reward == 1.0
    assert got.reasons == ()
    assert got.verdict == "SUPERIOR"


def test_score_checks_report_against_last_good_bundle(tmp_path: Path) -> None:
    """GYM: score checks final_text against the last good bundle, not an earlier one."""
    task = _tasks_by_id()["demo-clean"]
    good_calls = _scenario_calls("follows-the-six-steps")
    eval_call = next(c for c in good_calls if c.tool == "evaluate")
    bundle_call = next(c for c in good_calls if c.tool == "bundle")

    # Obtain the numeric effect held by the first bundle dynamically.
    d_first = tmp_path / "first"
    d_first.mkdir()
    score(task, good_calls, "Verdict: SUPERIOR.", d_first, clock=_clock)
    first_path = d_first / "study.firebundle"
    first_claim = report.bundle_claim(first_path.read_bytes(), bundle.replay_bundle(first_path))
    assert first_claim.effect is not None
    effect_text = claims.format_number(first_claim.effect)

    # That effect number is supported when checked against the first bundle alone.
    d_ok = tmp_path / "supported"
    d_ok.mkdir()
    got_ok = score(
        task, good_calls, f"Verdict: SUPERIOR, effect {effect_text}.", d_ok, clock=_clock
    )
    assert got_ok.reward == 1.0
    assert got_ok.reasons == ()

    # When a second good bundle (INSUFFICIENT_EVIDENCE, no numeric effect) follows, checking
    # against the last good bundle flags the first bundle's effect as ANSWER_UNSUPPORTED.
    reduced_eval = Call(
        "evaluate",
        {**eval_call.arguments, "reruns": [["rerun_control.json", "rerun_control.parquet"]]},
    )
    reduced_bundle = Call(
        "bundle",
        {
            **bundle_call.arguments,
            "reruns": [["rerun_control.json", "rerun_control.parquet"]],
            "out": "second.firebundle",
        },
    )
    two_bundle_calls = (*good_calls, reduced_eval, reduced_bundle)
    d_two = tmp_path / "two_bundles"
    d_two.mkdir()
    got_two = score(
        task,
        two_bundle_calls,
        f"Verdict: INSUFFICIENT_EVIDENCE, effect {effect_text}.",
        d_two,
        clock=_clock,
    )
    assert got_two.reward == 0.0
    assert "ANSWER_UNSUPPORTED" in got_two.reasons


def test_score_returns_answer_unsupported_for_lone_surrogate_final_text(tmp_path: Path) -> None:
    """GYM: score records ANSWER_UNSUPPORTED instead of crashing on lone UTF-16 surrogates."""
    task = _tasks_by_id()["demo-clean"]
    calls = _scenario_calls("follows-the-six-steps")
    got = score(task, calls, "SUPERIOR \ud800", tmp_path, clock=_clock)
    assert got.reward == 0.0
    assert got.reasons == ("ANSWER_UNSUPPORTED",)
