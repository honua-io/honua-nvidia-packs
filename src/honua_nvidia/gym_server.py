"""NeMo Gym resources server wrapping honua_nvidia.gym replay scoring."""

import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.verifier_fixture import VerifierFixture
from pydantic import ConfigDict

from honua_nvidia.gym import Task, load_tasks, read_response, score

__all__ = [
    "SCORED_AT",
    "FireVerifyRequest",
    "FireVerifier",
    "FireResourcesServerConfig",
    "FireResourcesServer",
    "VERIFIER_FIXTURE",
]

SCORED_AT = datetime(2026, 1, 1, tzinfo=UTC)

_CASES_PATH = Path(__file__).resolve().parent / "data" / "gym" / "verifier_cases.jsonl"


def _clock() -> datetime:
    return SCORED_AT


def _task_for(task_id: str) -> Task:
    for task in load_tasks():
        if task.task_id == task_id:
            return task
    raise ValueError(f"unknown task_id: {task_id!r}.")


class FireVerifyRequest(BaseVerifyRequest):  # type: ignore[misc]
    """Verify request carrying a honua-fire gym task identifier."""

    model_config = ConfigDict(extra="allow")
    task_id: str


class FireVerifier:
    """Stateless verifier that scores one session with honua_nvidia.gym."""

    async def verify(self, body: FireVerifyRequest) -> BaseVerifyResponse:
        task = _task_for(body.task_id)
        output = [item.model_dump(mode="json") for item in body.response.output]
        try:
            calls, text = read_response(output)
        except ValueError as exc:
            return BaseVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                failure_kind="honua_fire:bad_response",
                failure_reason=str(exc),
            )
        with tempfile.TemporaryDirectory() as tmpdir:
            result = score(task, calls, text, Path(tmpdir), clock=_clock)
        failure_reason = ", ".join(result.reasons) if result.reasons else None
        return BaseVerifyResponse(
            **body.model_dump(),
            reward=result.reward,
            failure_reason=failure_reason,
        )


class FireResourcesServerConfig(BaseResourcesServerConfig):  # type: ignore[misc]
    """Configuration for the stateless honua-fire NeMo Gym resources server."""

    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class FireResourcesServer(FireVerifier, SimpleResourcesServer):  # type: ignore[misc]
    """NeMo Gym resources server backed by FireVerifier."""

    ray_enabled: ClassVar[bool] = False
    config: FireResourcesServerConfig


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=FireVerifier,
    request_model=FireVerifyRequest,
    cases_path=_CASES_PATH,
)

if __name__ == "__main__":
    FireResourcesServer.run_webserver()
