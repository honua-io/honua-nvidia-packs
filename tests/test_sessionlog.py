"""Tests for Inspect JSON session log serialization in honua_nvidia.sessionlog."""

import json
import math
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from honua_nvidia.gym import TASK_SCHEMA, Call, Score, Task, load_tasks
from honua_nvidia.sessionlog import LOG_VERSION, SCORER, session_log, write_session_log

_START = datetime(2026, 12, 18, 12, 0, 0, tzinfo=UTC)
_FINISH = datetime(2026, 12, 18, 12, 0, 5, tzinfo=UTC)
_TASK = Task(
    task_id="demo-clean",
    demo="clean",
    prompt="Evaluate the clean demo case.",
    verdict="SUPERIOR",
    stamps=("CONFIRMATORY", "HINDCAST", "SYNTHETIC"),
)


def test_constants_match_standard() -> None:
    """GYM: sessionlog constants match docs/API.md."""
    assert LOG_VERSION == 2
    assert SCORER == "honua_fire_gym"


def test_session_log_exact_mapping_two_calls_one_refused() -> None:
    """GYM: session_log builds the exact Inspect v2 mapping for two calls with one refused."""
    calls = (
        Call(tool="declare", arguments={"contract": "contract.json"}),
        Call(tool="evaluate", arguments={"predictions": "pred.parquet", "step": 2}),
    )
    score = Score(
        reward=0.0,
        reasons=("REFUSED", "ORDER"),
        verdict=None,
        trace=(("declare", None), ("evaluate", "PolicyRefusal")),
    )
    actual = session_log(
        _TASK,
        calls,
        "Refused before verdict.",
        score,
        started=_START,
        finished=_FINISH,
        model="test/model-1",
        session_id="sess-001",
    )
    expected = {
        "version": 2,
        "status": "success",
        "eval": {
            "created": "2026-12-18T12:00:00+00:00",
            "task": "honua-fire-gym/demo-clean",
            "task_id": "demo-clean",
            "run_id": "sess-001",
            "eval_id": "sess-001",
            "dataset": {"name": TASK_SCHEMA, "samples": 1},
            "model": "test/model-1",
            "config": {},
            "metadata": {"tool": "honua-nvidia-packs", "demo": "clean"},
        },
        "plan": {"name": "agent-session", "steps": []},
        "results": {
            "total_samples": 1,
            "completed_samples": 1,
            "scores": [
                {
                    "name": "honua_fire_gym",
                    "scorer": "honua_fire_gym",
                    "metrics": {"mean": {"name": "mean", "value": 0.0}},
                }
            ],
        },
        "stats": {
            "started_at": "2026-12-18T12:00:00+00:00",
            "completed_at": "2026-12-18T12:00:05+00:00",
        },
        "invalidated": False,
        "samples": [
            {
                "id": "demo-clean",
                "epoch": 1,
                "input": "Evaluate the clean demo case.",
                "target": "SUPERIOR",
                "messages": [
                    {"role": "user", "content": "Evaluate the clean demo case."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-0",
                                "function": "declare",
                                "arguments": {"contract": "contract.json"},
                                "type": "function",
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "content": "ok",
                        "tool_call_id": "call-0",
                        "function": "declare",
                    },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": "evaluate",
                                "arguments": {"predictions": "pred.parquet", "step": 2},
                                "type": "function",
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "content": "refused: PolicyRefusal",
                        "tool_call_id": "call-1",
                        "function": "evaluate",
                    },
                    {"role": "assistant", "content": "Refused before verdict."},
                ],
                "output": {
                    "model": "test/model-1",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Refused before verdict.",
                            },
                            "stop_reason": "stop",
                        }
                    ],
                },
                "scores": {
                    "honua_fire_gym": {
                        "value": 0.0,
                        "answer": "",
                        "explanation": "REFUSED, ORDER",
                        "metadata": {"reasons": ["REFUSED", "ORDER"]},
                    }
                },
                "metadata": {"trace": [["declare", None], ["evaluate", "PolicyRefusal"]]},
            }
        ],
    }
    assert actual == expected


def test_session_log_empty_trace_marks_calls_not_run() -> None:
    """GYM: empty score.trace marks every call as not run and preserves metadata trace."""
    calls = (Call(tool="declare", arguments={"contract": "c.json"}),)
    score = Score(reward=0.0, reasons=("NO_ANSWER",), verdict=None, trace=())
    actual = session_log(
        load_tasks()[0],
        calls,
        "   ",
        score,
        started=_START,
        finished=_START,
        model="test/model-1",
        session_id="sess-empty",
    )
    sample = actual["samples"][0]
    assert sample["messages"][2] == {
        "role": "tool",
        "content": "not run",
        "tool_call_id": "call-0",
        "function": "declare",
    }
    assert sample["metadata"] == {"trace": []}


def test_session_log_converts_timezone_and_handles_non_string_final_text() -> None:
    """GYM: non-UTC aware timestamps convert to UTC and non-text final_text logs as empty."""
    hst = timezone(timedelta(hours=-10))
    started = datetime(2026, 12, 18, 2, 0, 0, tzinfo=hst)
    finished = datetime(2026, 12, 18, 2, 1, 0, tzinfo=hst)
    score = Score(reward=1.0, reasons=(), verdict="SUPERIOR", trace=())
    actual = session_log(
        _TASK,
        (),
        123,  # type: ignore[arg-type]
        score,
        started=started,
        finished=finished,
        model="test/model-1",
        session_id="sess-tz",
    )
    assert actual["eval"]["created"] == "2026-12-18T12:00:00+00:00"
    assert actual["stats"] == {
        "started_at": "2026-12-18T12:00:00+00:00",
        "completed_at": "2026-12-18T12:01:00+00:00",
    }
    sample = actual["samples"][0]
    assert sample["messages"][-1] == {"role": "assistant", "content": ""}
    assert sample["output"]["choices"][0]["message"]["content"] == ""
    assert sample["scores"][SCORER]["answer"] == "SUPERIOR"


def test_session_log_copies_call_arguments() -> None:
    """GYM: session_log copies call arguments so caller mutation does not alter the log."""
    args = {"contract": "a.json"}
    calls = (Call(tool="declare", arguments=args),)
    score = Score(reward=0.0, reasons=("ORDER",), verdict=None, trace=(("declare", None),))
    log = session_log(
        _TASK,
        calls,
        "done",
        score,
        started=_START,
        finished=_FINISH,
        model="m",
        session_id="s",
    )
    args["contract"] = "b.json"
    assert log["samples"][0]["messages"][1]["tool_calls"][0]["arguments"] == {"contract": "a.json"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"started": datetime(2026, 12, 18, 12, 0, 0)},
        {"finished": datetime(2026, 12, 18, 12, 0, 5)},
        {
            "started": _FINISH,
            "finished": _START,
        },
        {"model": ""},
        {"model": "   "},
        {"model": 42},
        {"session_id": ""},
        {"session_id": "\t\n"},
        {"session_id": None},
    ],
)
def test_session_log_refuses_invalid_inputs(kwargs: dict[str, Any]) -> None:
    """GYM: session_log refuses naive or inverted timestamps and blank or non-text identifiers."""
    params: dict[str, Any] = {
        "started": _START,
        "finished": _FINISH,
        "model": "test/model-1",
        "session_id": "sess-1",
    }
    params.update(kwargs)
    score = Score(reward=0.0, reasons=(), verdict=None, trace=())
    with pytest.raises(ValueError):
        session_log(_TASK, (), "answer", score, **params)


def test_session_log_refuses_mismatched_trace_length() -> None:
    """GYM: session_log refuses a trace whose length is neither zero nor the call count."""
    calls = (
        Call(tool="declare", arguments={}),
        Call(tool="check_fit", arguments={}),
    )
    score = Score(reward=0.0, reasons=("REFUSED",), verdict=None, trace=(("declare", None),))
    with pytest.raises(ValueError, match="trace"):
        session_log(
            _TASK,
            calls,
            "answer",
            score,
            started=_START,
            finished=_FINISH,
            model="test/model-1",
            session_id="sess-1",
        )


def test_write_session_log_round_trips_exact_json(tmp_path: Path) -> None:
    """GYM: write_session_log writes sorted UTF-8 JSON with a trailing LF that reads back equal."""
    calls = (
        Call(tool="declare", arguments={"note": "café"}),
        Call(tool="evaluate", arguments={"predictions": "p.parquet"}),
    )
    score = Score(
        reward=0.0,
        reasons=("REFUSED",),
        verdict=None,
        trace=(("declare", None), ("evaluate", "FormatError")),
    )
    log = session_log(
        _TASK,
        calls,
        "Summary: café",
        score,
        started=_START,
        finished=_FINISH,
        model="test/model-1",
        session_id="sess-roundtrip",
    )
    target = tmp_path / "session.json"
    write_session_log(target, log)
    raw = target.read_bytes()
    expected_bytes = (
        json.dumps(log, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    assert raw == expected_bytes
    assert json.loads(raw.decode("utf-8")) == log


def test_write_session_log_creates_exclusively(tmp_path: Path) -> None:
    """GYM: write_session_log refuses to overwrite an existing file."""
    target = tmp_path / "existing.json"
    target.write_text('{"keep": true}\n', encoding="utf-8")
    score = Score(reward=1.0, reasons=(), verdict="SUPERIOR", trace=())
    log = session_log(
        _TASK,
        (),
        "SUPERIOR",
        score,
        started=_START,
        finished=_FINISH,
        model="test/model-1",
        session_id="sess-excl",
    )
    with pytest.raises(FileExistsError):
        write_session_log(target, log)
    assert target.read_text(encoding="utf-8") == '{"keep": true}\n'


@pytest.mark.parametrize("name", ["log.jsonl", "log.txt", "log.JSON", "log"])
def test_write_session_log_refuses_wrong_suffix(tmp_path: Path, name: str) -> None:
    """GYM: write_session_log refuses any path whose suffix is not .json."""
    target = tmp_path / name
    score = Score(reward=1.0, reasons=(), verdict="SUPERIOR", trace=())
    log = session_log(
        _TASK,
        (),
        "SUPERIOR",
        score,
        started=_START,
        finished=_FINISH,
        model="test/model-1",
        session_id="sess-suffix",
    )
    with pytest.raises(ValueError, match=".json"):
        write_session_log(target, log)
    assert not target.exists()


@pytest.mark.parametrize("bad_version", [1, 3, None, "2", 2.0, True])
def test_write_session_log_refuses_wrong_version(tmp_path: Path, bad_version: object) -> None:
    """GYM: write_session_log refuses logs whose version is not integer LOG_VERSION."""
    target = tmp_path / "bad_version.json"
    with pytest.raises(ValueError, match="version"):
        write_session_log(target, {"version": bad_version})
    assert not target.exists()


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_write_session_log_refuses_non_finite_numbers(tmp_path: Path, bad_value: float) -> None:
    """GYM: write_session_log refuses NaN and infinite values without creating the file."""
    target = tmp_path / "nan.json"
    score = Score(reward=bad_value, reasons=(), verdict=None, trace=())
    log = session_log(
        _TASK,
        (),
        "text",
        score,
        started=_START,
        finished=_FINISH,
        model="test/model-1",
        session_id="sess-nan",
    )
    with pytest.raises(ValueError):
        write_session_log(target, log)
    assert not target.exists()


def test_write_session_log_refuses_non_path_and_non_mapping(tmp_path: Path) -> None:
    """GYM: write_session_log raises ValueError for a string path or non-mapping log."""
    target = tmp_path / "valid.json"
    with pytest.raises(ValueError, match="Path"):
        write_session_log(str(target), {"version": LOG_VERSION})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mapping"):
        write_session_log(target, ["not-a-mapping"])  # type: ignore[arg-type]
    assert not target.exists()
