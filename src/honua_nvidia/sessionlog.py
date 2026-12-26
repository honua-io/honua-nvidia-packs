"""Write scored agent sessions in the Inspect JSON evaluation log format."""

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from honua_nvidia.gym import TASK_SCHEMA, Call, Score, Task

__all__ = ["LOG_VERSION", "SCORER", "session_log", "write_session_log"]

LOG_VERSION = 2
SCORER = "honua_fire_gym"


def _utc_iso(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime.")
    return value.astimezone(UTC)


def _require_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string.")
    return value


def _messages(
    task: Task, calls: Sequence[Call], trace: tuple[tuple[str, str | None], ...], final_text: str
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": task.prompt}]
    for index, call in enumerate(calls):
        call_id = f"call-{index}"
        error = None if not trace else trace[index][1]
        result = "not run" if not trace else ("ok" if not error else f"refused: {error}")
        tool_call = {
            "id": call_id,
            "function": call.tool,
            "arguments": dict(call.arguments),
            "type": "function",
        }
        messages.append({"role": "assistant", "content": "", "tool_calls": [tool_call]})
        messages.append(
            {"role": "tool", "content": result, "tool_call_id": call_id, "function": call.tool}
        )
    messages.append({"role": "assistant", "content": final_text})
    return messages


def session_log(
    task: Task,
    calls: Sequence[Call],
    final_text: str,
    score: Score,
    *,
    started: datetime,
    finished: datetime,
    model: str,
    session_id: str,
) -> dict[str, Any]:
    """Build an Inspect v2 log mapping describing what the scorer saw for one session."""
    start_utc, finish_utc = _utc_iso(started, "started"), _utc_iso(finished, "finished")
    if finish_utc < start_utc:
        raise ValueError("finished must not be before started.")
    model_name = _require_text(model, "model")
    run_id = _require_text(session_id, "session_id")
    if len(score.trace) not in (0, len(calls)):
        raise ValueError("score.trace length must be zero or match the number of calls.")

    s_iso, f_iso = start_utc.isoformat(), finish_utc.isoformat()
    answer = final_text if isinstance(final_text, str) else ""
    reasons = list(score.reasons)
    return {
        "version": LOG_VERSION,
        "status": "success",
        "eval": {
            "created": s_iso,
            "task": f"honua-fire-gym/{task.task_id}",
            "task_id": task.task_id,
            "run_id": run_id,
            "eval_id": run_id,
            "dataset": {"name": TASK_SCHEMA, "samples": 1},
            "model": model_name,
            "config": {},
            "metadata": {"tool": "honua-nvidia-packs", "demo": task.demo},
        },
        "plan": {"name": "agent-session", "steps": []},
        "results": {
            "total_samples": 1,
            "completed_samples": 1,
            "scores": [
                {
                    "name": SCORER,
                    "scorer": SCORER,
                    "metrics": {"mean": {"name": "mean", "value": score.reward}},
                }
            ],
        },
        "stats": {"started_at": s_iso, "completed_at": f_iso},
        "invalidated": False,
        "samples": [
            {
                "id": task.task_id,
                "epoch": 1,
                "input": task.prompt,
                "target": task.verdict,
                "messages": _messages(task, calls, score.trace, answer),
                "output": {
                    "model": model_name,
                    "choices": [
                        {"message": {"role": "assistant", "content": answer}, "stop_reason": "stop"}
                    ],
                },
                "scores": {
                    SCORER: {
                        "value": score.reward,
                        "answer": score.verdict or "",
                        "explanation": ", ".join(reasons),
                        "metadata": {"reasons": reasons},
                    }
                },
                "metadata": {"trace": [[tool, error or None] for tool, error in score.trace]},
            }
        ],
    }


def write_session_log(path: Path, log: Mapping[str, Any]) -> None:
    """Write a session log mapping as UTF-8 JSON to a new .json file."""
    if not isinstance(path, Path) or path.suffix != ".json":
        raise ValueError("session log path must be a Path ending in '.json'.")
    if not isinstance(log, Mapping):
        raise ValueError("log must be a mapping.")
    version = log.get("version")
    if type(version) is not int or version != LOG_VERSION:
        raise ValueError(f"log version must be {LOG_VERSION}.")
    encoded = json.dumps(log, sort_keys=True, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded + "\n")
