"""Job contract for Honua custom-code GP tools and local runs.

Repeats the server harness tool-author surface so a tool written and tested
against this package runs unchanged on Honua Server.
"""

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from honua_sdk import HonuaClient

__all__ = [
    "Artifact",
    "CancellationToken",
    "GpContext",
    "GpResult",
    "GpStatus",
    "JobCancelled",
    "Logger",
    "OutputSink",
    "OutputSizeExceeded",
    "ProgressReporter",
    "local_context",
]


class GpStatus:
    """Terminal status labels for a GpResult."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True)
class GpResult:
    """Terminal result returned from execute(context)."""

    status: str
    message: str | None = None

    @classmethod
    def succeeded(cls, message: str | None = None) -> "GpResult":
        return cls(status=GpStatus.SUCCEEDED, message=message)

    @classmethod
    def failed(cls, message: str) -> "GpResult":
        if not message:
            raise ValueError("GpResult.failed() requires a non-empty message.")
        return cls(status=GpStatus.FAILED, message=message)

    @property
    def ok(self) -> bool:
        return self.status == GpStatus.SUCCEEDED


@dataclass(frozen=True)
class Artifact:
    """Named output file registered for a job."""

    name: str
    path: Path
    size_bytes: int


class OutputSizeExceeded(RuntimeError):
    """Raised when staged artifacts exceed the job's output-size cap."""


class OutputSink:
    """Collects output artifacts and enforces the per-job output-size cap."""

    def __init__(self, *, max_total_bytes: int) -> None:
        if max_total_bytes <= 0:
            raise ValueError("max_total_bytes must be positive.")
        self._max_total_bytes = max_total_bytes
        self._artifacts: list[Artifact] = []
        self._total_bytes = 0

    def add_artifact(self, name: str, path: str | os.PathLike[str]) -> Artifact:
        """Register an existing file under name, enforcing naming and size limits."""
        if not name or any(char in name for char in "/\\:") or name in {".", ".."}:
            raise ValueError(f"Artifact name {name!r} must be a simple file name.")
        if any(artifact.name.casefold() == name.casefold() for artifact in self._artifacts):
            raise ValueError(f"Artifact name {name!r} is already registered.")
        resolved = Path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Artifact {name!r} path does not exist: {resolved}")
        size = resolved.stat().st_size
        projected = self._total_bytes + size
        if projected > self._max_total_bytes:
            raise OutputSizeExceeded(
                f"Adding artifact {name!r} ({size} bytes) would exceed the "
                f"output cap of {self._max_total_bytes} bytes "
                f"(already staged {self._total_bytes} bytes)."
            )
        artifact = Artifact(name=name, path=resolved, size_bytes=size)
        self._artifacts.append(artifact)
        self._total_bytes = projected
        return artifact

    @property
    def artifacts(self) -> tuple[Artifact, ...]:
        return tuple(self._artifacts)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def max_total_bytes(self) -> int:
        return self._max_total_bytes


class ProgressReporter(Protocol):
    """Reports coarse progress back to the job."""

    def report(self, pct: float, phase: str) -> None:
        raise NotImplementedError


class Logger(Protocol):
    """Structured-ish logger surface for tools."""

    def info(self, message: str) -> None:
        raise NotImplementedError

    def warn(self, message: str) -> None:
        raise NotImplementedError


class _LoggingProgressReporter:
    def __init__(self, log: Logger) -> None:
        self._log = log

    def report(self, pct: float, phase: str) -> None:
        clamped = max(0.0, min(100.0, float(pct)))
        self._log.info(f"progress {clamped:5.1f}% — {phase}")


class _StdLogger:
    """Tiny stderr logger so tool output uses the server log line format."""

    def info(self, message: str) -> None:
        print(f"[tool] INFO  {message}", file=sys.stderr, flush=True)

    def warn(self, message: str) -> None:
        print(f"[tool] WARN  {message}", file=sys.stderr, flush=True)


class JobCancelled(RuntimeError):
    """Raised by CancellationToken.raise_if_cancelled."""


class CancellationToken:
    """Cooperative cancellation token a long-running tool can poll."""

    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise JobCancelled("Job was cancelled.")


@dataclass(frozen=True)
class GpContext:
    """The object passed to a tool's execute(context)."""

    params: Mapping[str, Any]
    inputs: Mapping[str, Path]
    client: "HonuaClient | None"
    output: OutputSink
    progress: ProgressReporter
    log: Logger
    cancellation: CancellationToken
    workdir: Path = field(default_factory=lambda: Path("/work/out"))


def local_context(
    params: Mapping[str, Any],
    inputs: Mapping[str, Path],
    workdir: Path,
    *,
    max_total_bytes: int,
) -> GpContext:
    """Build a GpContext for a local run outside Honua Server."""
    if not isinstance(params, Mapping):
        raise ValueError("params must be a mapping.")
    if not isinstance(inputs, Mapping):
        raise ValueError("inputs must be a mapping.")
    if isinstance(max_total_bytes, bool) or not isinstance(max_total_bytes, int):
        raise ValueError("max_total_bytes must be a positive int.")
    if max_total_bytes <= 0:
        raise ValueError("max_total_bytes must be a positive int.")
    if not isinstance(workdir, str | os.PathLike):
        raise ValueError("workdir must be an existing folder.")
    workdir_path = Path(workdir)
    if not workdir_path.is_dir():
        raise ValueError(f"workdir is not an existing folder: {workdir_path}")

    copied_params: dict[str, Any] = dict(params)
    copied_inputs: dict[str, Path] = {}
    for key, value in inputs.items():
        if not isinstance(value, str | os.PathLike):
            raise ValueError(f"Input {key!r} path is not an existing file: {value!r}")
        input_path = Path(value)
        if not input_path.is_file():
            raise ValueError(f"Input {key!r} path is not an existing file: {input_path}")
        copied_inputs[key] = input_path

    log = _StdLogger()
    return GpContext(
        params=copied_params,
        inputs=copied_inputs,
        client=None,
        output=OutputSink(max_total_bytes=max_total_bytes),
        progress=_LoggingProgressReporter(log),
        log=log,
        cancellation=CancellationToken(),
        workdir=workdir_path,
    )
