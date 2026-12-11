"""3-Layer Drill-Down Provenance builder (`trace.json` DAG + `provenance.json`)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class TraceStep:
    step_index: int
    step_id: str
    name: str
    started_at: str
    duration_ms: float
    status: str
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class ProvenanceBuilder:
    """Collects durable step-by-step DAG telemetry (`trace.json`) and summary (`provenance.json`)."""

    def __init__(
        self,
        *,
        process_id: str,
        job_id: str | None = None,
        attempt_id: str | None = None,
        model_id: str = "clay-v1.5-sentinel2",
        model_weights_sha256: str = "unverified-offline-fallback",
        compute_device: str = "cpu",
    ) -> None:
        self.process_id = process_id
        self.job_id = job_id or os.environ.get("AWS_BATCH_JOB_ID", "local-poc-run")
        self.attempt_id = attempt_id or os.environ.get("AWS_BATCH_JOB_ATTEMPT", "1")
        self.model_id = model_id
        self.model_weights_sha256 = model_weights_sha256
        self.compute_device = compute_device
        self.created_at = datetime.now(timezone.utc).isoformat()
        self._steps: list[TraceStep] = []
        self._active_t0: float | None = None

    def record_step(
        self,
        *,
        step_id: str,
        name: str,
        duration_ms: float,
        details: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
        status: str = "ok",
    ) -> TraceStep:
        step = TraceStep(
            step_index=len(self._steps) + 1,
            step_id=step_id,
            name=name,
            started_at=datetime.now(timezone.utc).isoformat(),
            duration_ms=round(float(duration_ms), 2),
            status=status,
            details=dict(details or {}),
            warnings=list(warnings or []),
        )
        self._steps.append(step)
        return step

    def start_timer(self) -> float:
        return time.perf_counter()

    def elapsed_ms(self, t0: float) -> float:
        return (time.perf_counter() - t0) * 1000.0

    def write_trace(self, path: Path) -> dict[str, Any]:
        payload = {
            "schemaVersion": "honua.gp.trace.v1",
            "processId": self.process_id,
            "jobId": self.job_id,
            "attemptId": self.attempt_id,
            "createdAt": self.created_at,
            "computeDevice": self.compute_device,
            "model": {
                "id": self.model_id,
                "weightsSha256": self.model_weights_sha256,
            },
            "steps": [
                {
                    "index": s.step_index,
                    "stepId": s.step_id,
                    "name": s.name,
                    "startedAt": s.started_at,
                    "durationMs": s.duration_ms,
                    "status": s.status,
                    "details": s.details,
                    "warnings": s.warnings,
                }
                for s in self._steps
            ],
            "totalDurationMs": round(sum(s.duration_ms for s in self._steps), 2),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    def write_provenance(
        self,
        path: Path,
        *,
        inputs: dict[str, Any],
        summary: dict[str, Any],
        artifact_paths: dict[str, Path],
    ) -> dict[str, Any]:
        artifacts_meta = {
            name: {
                "sizeBytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for name, p in artifact_paths.items()
            if p.is_file()
        }
        payload = {
            "schemaVersion": "honua.gp.provenance.v1",
            "processId": self.process_id,
            "jobId": self.job_id,
            "attemptId": self.attempt_id,
            "createdAt": self.created_at,
            "compute": {
                "device": self.compute_device,
                "uid": os.getuid() if hasattr(os, "getuid") else -1,
                "imdsDisabled": os.environ.get("AWS_EC2_METADATA_DISABLED", "").lower() == "true",
            },
            "model": {
                "id": self.model_id,
                "weightsSha256": self.model_weights_sha256,
            },
            "inputs": inputs,
            "summary": summary,
            "artifacts": artifacts_meta,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
