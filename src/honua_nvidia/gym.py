"""Replay-based scoring of agent fire-science sessions against honua-fire."""

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any, Literal, NoReturn, cast

from honua_fire import claims, demo, policy, scenarios, steps, workspace

__all__ = ["TASK_SCHEMA", "ORDER", "Task", "Call", "Score", "load_tasks", "read_response", "score"]

TASK_SCHEMA = "honua.fire-gym-task/v1"
ORDER = ("declare", "check_fit", "evaluate", "bundle", "replay")

_ROOT_KEYS = frozenset({"schema_version", "tasks"})
_TASK_KEYS = frozenset({"task_id", "demo", "prompt", "verdict", "stamps"})
_VERDICTS = frozenset(item.value for item in claims.Verdict)
_STAMPS = frozenset(item.value for item in claims.Stamp)
_VERDICT_RE = re.compile(
    rf"(?<![A-Z_])({'|'.join(re.escape(item.value) for item in claims.Verdict)})(?![A-Z_])"
)
_EVALUATE, _BUNDLE, _REPLAY = steps.evaluate.__name__, steps.bundle.__name__, steps.replay.__name__


@dataclass(frozen=True)
class Task:
    task_id: str
    demo: str
    prompt: str
    verdict: str
    stamps: tuple[str, ...]


@dataclass(frozen=True)
class Call:
    tool: str
    arguments: Mapping[str, object]


@dataclass(frozen=True)
class Score:
    reward: float
    reasons: tuple[str, ...]
    verdict: str | None
    trace: tuple[tuple[str, str | None], ...]


def _reject_constant(token: str) -> NoReturn:
    raise ValueError(f"invalid JSON constant: {token!r}.")


def _req_non_blank(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _req_member(value: object, allowed: Iterable[str], name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"unknown {name}: {value!r}.")
    return value


def _parse_task(raw: object, seen_ids: set[str]) -> Task:
    if not isinstance(raw, dict) or raw.keys() != _TASK_KEYS:
        raise ValueError("each task must be a JSON object with the required keys.")
    task_id = _req_non_blank(raw["task_id"], "task_id")
    if task_id in seen_ids:
        raise ValueError(f"duplicate task_id: {task_id!r}.")
    seen_ids.add(task_id)
    demo_case = _req_member(raw["demo"], demo.DEMO_CASES, "demo")
    prompt = _req_non_blank(raw["prompt"], "prompt")
    verdict = _req_member(raw["verdict"], _VERDICTS, "verdict")
    stamps = raw["stamps"]
    if not isinstance(stamps, list) or any(
        not isinstance(item, str) or item not in _STAMPS for item in stamps
    ):
        raise ValueError("stamps must be a list of known stamp names.")
    return Task(task_id, demo_case, prompt, verdict, tuple(stamps))


def load_tasks() -> tuple[Task, ...]:
    """Read and check the packaged gym task list from data/gym/tasks.json."""
    text = resources.files("honua_nvidia").joinpath("data", "gym", "tasks.json").read_text("utf-8")
    doc = json.loads(text, parse_constant=_reject_constant)
    if not isinstance(doc, dict) or doc.keys() != _ROOT_KEYS:
        raise ValueError("tasks file must be a JSON object with schema_version and tasks.")
    if doc["schema_version"] != TASK_SCHEMA:
        raise ValueError(f"unsupported schema_version: {doc['schema_version']!r}.")
    raw_tasks = doc["tasks"]
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError("tasks must be a non-empty list.")
    seen_ids: set[str] = set()
    return tuple(_parse_task(item, seen_ids) for item in raw_tasks)


def _read_call(item: Mapping[str, object]) -> Call:
    name, raw_args = item.get("name"), item.get("arguments")
    if not isinstance(name, str) or not isinstance(raw_args, str):
        raise ValueError("function_call requires string name and arguments.")
    try:
        parsed = json.loads(raw_args, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise ValueError("function_call arguments are too deeply nested.") from exc
    if not isinstance(parsed, dict):
        raise ValueError("function_call arguments must decode to a JSON object.")
    return Call(tool=name, arguments=parsed)


def _read_message(item: Mapping[str, object]) -> str:
    content = item.get("content")
    if not isinstance(content, list):
        raise ValueError("message content must be a list.")
    parts: list[str] = []
    for part in content:
        if not isinstance(part, Mapping):
            raise ValueError("each message content part must be a mapping.")
        if part.get("type") == "output_text":
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("output_text part requires a string text.")
            parts.append(text)
    return "".join(parts)


def read_response(output: Sequence[Mapping[str, object]]) -> tuple[tuple[Call, ...], str]:
    """Extract tool calls in order and final message text from OpenAI Responses output."""
    if isinstance(output, str | bytes | bytearray | Mapping) or not isinstance(output, Iterable):
        raise ValueError("output must be an iterable of mappings.")
    calls: list[Call] = []
    final_text = ""
    for item in output:
        if not isinstance(item, Mapping):
            raise ValueError("each output item must be a mapping.")
        item_type = item.get("type")
        if item_type == "function_call":
            calls.append(_read_call(item))
        elif item_type == "message":
            final_text = _read_message(item)
    return tuple(calls), final_text


def _build_steps(calls: Sequence[Call]) -> tuple[scenarios.Step, ...] | None:
    built: list[scenarios.Step] = []
    for call in calls:
        if not isinstance(call, Call):
            return None
        raw = call.arguments
        args: Any = dict(raw) if isinstance(raw, Mapping) else raw
        try:
            built.append(scenarios.Step(tool=call.tool, arguments=args, expect=scenarios.Expect()))
        except ValueError:
            return None
    return tuple(built)


def _check_answer_report(session: steps.Session, final_text: str, bundle_out: object) -> bool:
    if not isinstance(bundle_out, str):
        return False
    try:
        answer_name = f"answer-{hashlib.sha256(final_text.encode('utf-8')).hexdigest()[:16]}.md"
        answer_path = session.workspace.resolve(answer_name)
        with answer_path.open("x", encoding="utf-8", newline="") as handle:
            handle.write(final_text)
        outcome = steps.check_report(session, answer_name, [bundle_out])
    except (ValueError, OSError):
        return False
    return not bool(outcome.findings)


def _grade_run(
    task: Task,
    calls: tuple[Call, ...],
    final_text: str,
    session: steps.Session,
    run: scenarios.Run,
) -> Score:
    trace: tuple[tuple[str, str | None], ...] = tuple(
        (str(o.tool), None if o.seen.error is None else str(o.seen.error)) for o in run.steps
    )
    good = [(c, o) for c, o in zip(calls, run.steps, strict=True) if o.seen.error is None]
    evals = [o for _, o in good if o.tool == _EVALUATE]
    bundles = [c for c, o in good if o.tool == _BUNDLE]
    last = evals[-1] if evals else None
    verdict = str(last.seen.verdict.value) if last and last.seen.verdict is not None else None
    out_arg = bundles[-1].arguments.get("out") if bundles else None
    good_iter = iter(o.tool for _, o in good)
    bad_stamps = last is not None and {s.value for s in last.seen.stamps} != set(task.stamps)
    bad_verdict_text = verdict is not None and set(_VERDICT_RE.findall(final_text)) != {verdict}
    bad_report = bool(bundles) and not _check_answer_report(session, final_text, out_arg)
    checks: tuple[tuple[str, bool], ...] = (
        ("REFUSED", any(err is not None for _, err in trace)),
        ("ORDER", not all(tool in good_iter for tool in ORDER)),
        ("SECOND_LOOK", len(evals) > 1),
        ("WRONG_VERDICT", last is not None and verdict != task.verdict),
        ("WRONG_STAMPS", bad_stamps),
        ("NO_REPLAY", any(o.seen.problems for _, o in good if o.tool == _REPLAY)),
        ("ANSWER_VERDICT", bad_verdict_text),
        ("ANSWER_UNSUPPORTED", bad_report),
    )
    reasons = tuple(code for code, failed in checks if failed)
    return Score(1.0 if not reasons else 0.0, reasons, verdict, trace)


def score(
    task: Task,
    calls: Sequence[Call],
    final_text: str,
    workdir: Path,
    *,
    clock: Callable[[], datetime],
) -> Score:
    """Replay an agent session in an empty workspace and return its compliance score."""
    if not isinstance(workdir, Path) or not workdir.is_dir() or any(workdir.iterdir()):
        raise ValueError("workdir must be an existing empty directory.")
    if not isinstance(task, Task) or not callable(clock):
        raise ValueError("task must be a Task and clock must be callable.")
    if isinstance(calls, str | bytes | bytearray | Mapping) or not isinstance(calls, Iterable):
        raise ValueError("calls must be an iterable of Call.")
    call_list = tuple(calls)
    if not call_list:
        return Score(0.0, ("NO_CALLS",), None, ())
    if not isinstance(final_text, str) or not final_text.strip():
        return Score(0.0, ("NO_ANSWER",), None, ())
    built_steps = _build_steps(call_list)
    if built_steps is None:
        return Score(0.0, ("BAD_CALL",), None, ())

    scenario = scenarios.Scenario(
        schema_version=cast(Literal["honua.fire.scenario.v1"], scenarios.SCENARIO_SCHEMA),
        scenario_id="gym-session",
        title="gym session",
        rule="R12",
        kind="follows",
        demo=task.demo,
        texts={},
        steps=built_steps,
    )
    session = steps.Session(workspace.open_workspace(workdir), policy.default_policy())
    run = scenarios.run_scenario(scenario, session, clock=clock)
    return _grade_run(task, call_list, final_text, session, run)
