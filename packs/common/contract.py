"""Pure Apache-2.0 Honua GP `execute(context) -> GpResult` contract.

Duck-typed via ``typing.Protocol`` so packs stay 100% Apache-2.0 with zero
dependency on Honua Server's FCL-licensed ``honua_customcode_harness`` while
running seamlessly inside either ``honua-customcode-harness`` (in Honua Server's
commercial worker image) or standalone ``honua-nvidia-runner``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

BROKER_MAX_TOTAL_BYTES = 64 * 1024 * 1024  # 64 MiB Job Artifact Broker cap


class GpStatus:
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True)
class GpResult:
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
    name: str
    path: Path
    size_bytes: int


class OutputSizeExceeded(RuntimeError):
    pass


class OutputSink:
    def __init__(self, *, max_total_bytes: int = BROKER_MAX_TOTAL_BYTES) -> None:
        if max_total_bytes <= 0:
            raise ValueError("max_total_bytes must be positive.")
        self._max_total_bytes = max_total_bytes
        self._artifacts: list[Artifact] = []
        self._total_bytes = 0

    def add_artifact(self, name: str, path: str | os.PathLike[str]) -> Artifact:
        if not name or any(ch in name for ch in "/\\:") or name in {".", ".."}:
            raise ValueError(f"Artifact name {name!r} must be a simple file name.")
        if any(a.name.casefold() == name.casefold() for a in self._artifacts):
            raise ValueError(f"Artifact name {name!r} is already registered.")
        resolved = Path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Artifact {name!r} does not exist: {resolved}")
        size = resolved.stat().st_size
        projected = self._total_bytes + size
        if projected > self._max_total_bytes:
            raise OutputSizeExceeded(
                f"Adding artifact {name!r} ({size} bytes) exceeds cap of "
                f"{self._max_total_bytes} bytes (already staged {self._total_bytes} bytes)."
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
    def report(self, pct: float, phase: str) -> None: ...


class Logger(Protocol):
    def info(self, message: str) -> None: ...
    def warn(self, message: str) -> None: ...


class _StdLogger:
    def __init__(self, stream: Any = None) -> None:
        self._stream = stream if stream is not None else sys.stderr

    def info(self, message: str) -> None:
        print(f"[honua-gpu] INFO  {message}", file=self._stream, flush=True)

    def warn(self, message: str) -> None:
        print(f"[honua-gpu] WARN  {message}", file=self._stream, flush=True)


class _LoggingProgressReporter:
    def __init__(self, log: Logger) -> None:
        self._log = log

    def report(self, pct: float, phase: str) -> None:
        clamped = max(0.0, min(100.0, float(pct)))
        self._log.info(f"progress {clamped:5.1f}% — {phase}")


class JobCancelled(RuntimeError):
    pass


class CancellationToken:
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


class GpContextProtocol(Protocol):
    """Structural protocol accepted by pack ``execute(context)`` entrypoints."""

    params: Mapping[str, Any]
    inputs: Mapping[str, Path]
    client: Any
    output: Any
    progress: ProgressReporter
    log: Logger
    cancellation: Any
    workdir: Path


@dataclass(frozen=True)
class GpContext:
    params: Mapping[str, Any]
    inputs: Mapping[str, Path]
    client: Any
    output: OutputSink
    progress: ProgressReporter
    log: Logger
    cancellation: CancellationToken
    workdir: Path = field(default_factory=lambda: Path("/work/out"))


def create_local_context(
    *,
    params: Mapping[str, Any],
    workdir: Path,
    inputs: Mapping[str, Path] | None = None,
    client: Any = None,
    max_total_bytes: int = BROKER_MAX_TOTAL_BYTES,
) -> GpContext:
    """Construct a local GpContext matching honua-customcode-harness semantics."""
    workdir.mkdir(parents=True, exist_ok=True)

    class _SimpleLog:
        def info(self, message: str) -> None:
            print(f"[honua-gpu] INFO  {message}", file=sys.stderr, flush=True)

        def warn(self, message: str) -> None:
            print(f"[honua-gpu] WARN  {message}", file=sys.stderr, flush=True)

    log = _SimpleLog()

    class _SimpleProgress:
        def report(self, pct: float, phase: str) -> None:
            clamped = max(0.0, min(100.0, float(pct)))
            log.info(f"progress {clamped:5.1f}% — {phase}")

    return GpContext(
        params=dict(params),
        inputs={k: Path(v) for k, v in (inputs or {}).items()},
        client=client,
        output=OutputSink(max_total_bytes=max_total_bytes),
        progress=_SimpleProgress(),
        log=log,
        cancellation=CancellationToken(),
        workdir=workdir,
    )


def _stage_presigned_inputs(raw_json: str, dest_dir: Path) -> dict[str, Path]:
    """Download pre-signed HTTPS input files (zero AWS IAM creds in container)."""
    if not raw_json.strip():
        return {}
    import urllib.request

    mapping = json.loads(raw_json)
    dest_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}
    for name, url in mapping.items():
        if not name or any(ch in name for ch in "/\\:"):
            raise ValueError(f"Invalid input filename: {name!r}")
        target = dest_dir / name
        req = urllib.request.Request(str(url), headers={"User-Agent": "honua-nvidia-packs/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            target.write_bytes(resp.read())
        staged[name] = target
    return staged


def _upload_presigned_outputs(raw_json: str, sink: OutputSink) -> dict[str, int]:
    """Upload staged artifacts via pre-signed HTTPS PUT URLs (credential-free Option A)."""
    if not raw_json.strip():
        return {}
    import urllib.request

    mapping = json.loads(raw_json)
    uploaded: dict[str, int] = {}
    for artifact in sink.artifacts:
        put_url = mapping.get(artifact.name)
        if not put_url:
            continue
        data = artifact.path.read_bytes()
        req = urllib.request.Request(
            str(put_url),
            data=data,
            method="PUT",
            headers={"Content-Type": "application/octet-stream"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            uploaded[artifact.name] = int(getattr(resp, "status", 200))
    return uploaded


def cli_main(argv: list[str] | None = None) -> int:
    """Standalone container CLI entrypoint (`honua-nvidia-runner`)."""
    parser = argparse.ArgumentParser(description="Honua NVIDIA GeoAI GPU Pack Runner")
    parser.add_argument(
        "--entrypoint",
        default=os.environ.get(
            "HONUA_PACK_ENTRYPOINT",
            "packs.wildfire_burn_impact.tool:execute",
        ),
        help="module:function entrypoint spec",
    )
    parser.add_argument(
        "--params-json",
        default=os.environ.get("HONUA_PARAMS_JSON", "{}"),
        help="JSON object string or path to a JSON file",
    )
    parser.add_argument(
        "--workdir",
        default=os.environ.get("HONUA_CUSTOMCODE_WORKDIR", "/work/out"),
        help="Output scratch directory",
    )
    args = parser.parse_args(argv)

    raw_params = args.params_json.strip()
    if raw_params and Path(raw_params).is_file():
        params = json.loads(Path(raw_params).read_text(encoding="utf-8"))
    else:
        params = json.loads(raw_params or "{}")

    workdir = Path(args.workdir)
    staged_inputs = _stage_presigned_inputs(
        os.environ.get("HONUA_INPUT_URLS_JSON", ""),
        workdir.parent / "src",
    )

    mod_name, func_name = args.entrypoint.split(":", 1)
    module = importlib.import_module(mod_name)
    fn = getattr(module, func_name)

    ctx = create_local_context(params=params, workdir=workdir, inputs=staged_inputs)
    result = fn(ctx)

    uploaded = {}
    if result.ok:
        uploaded = _upload_presigned_outputs(
            os.environ.get("HONUA_UPLOAD_URLS_JSON", ""),
            ctx.output,
        )

    summary = {
        "status": result.status,
        "message": result.message,
        "total_bytes": ctx.output.total_bytes,
        "uploaded": uploaded,
        "artifacts": [
            {"name": a.name, "path": str(a.path), "size_bytes": a.size_bytes}
            for a in ctx.output.artifacts
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0 if result.ok else 1
