"""Model weights resolution and fail-closed SHA-256 verification for `/work/models`."""

from __future__ import annotations

import hmac
import os
import re
from pathlib import Path

from .provenance import sha256_file

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class WeightsVerificationError(ValueError):
    """Raised when a model checkpoint fails SHA-256 verification or lacks an expected digest."""


def normalize_sha256_digest(raw: str | None) -> str:
    """Normalize an expected SHA-256 digest (stripping optional ``sha256:`` prefix)."""
    if raw is None:
        raise WeightsVerificationError(
            "Expected model checkpoint SHA-256 digest is missing (fail closed; "
            "set HONUA_MODEL_WEIGHTS_SHA256 or pass expected_sha256)."
        )
    cleaned = str(raw).strip().lower()
    if cleaned.startswith("sha256:"):
        cleaned = cleaned[len("sha256:") :].strip()
    if not _HEX64_RE.match(cleaned):
        raise WeightsVerificationError(
            f"Expected model checkpoint SHA-256 digest is invalid: {raw!r} (must be 64 hex chars)."
        )
    return cleaned


def verify_checkpoint_sha256(path: str | Path, expected_sha256: str | None) -> str:
    """Verify a checkpoint file's SHA-256 digest before deserialization (fail closed)."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Model checkpoint file does not exist: {ckpt_path}")

    expected = normalize_sha256_digest(expected_sha256)
    actual = sha256_file(ckpt_path).lower()
    if not hmac.compare_digest(actual, expected):
        raise WeightsVerificationError(
            f"Model checkpoint SHA-256 mismatch for {ckpt_path.name}: "
            f"expected {expected}, got {actual}."
        )
    return actual


def resolve_model_weights(
    *,
    models_dir: Path | None = None,
    filename_glob: str = "*.ckpt",
    expected_sha256: str | None = None,
    require_verified: bool = True,
) -> tuple[Path | None, str]:
    """Locate cached model weights in ``/work/models`` and verify SHA-256 before loading.

    Fails closed (raises ``WeightsVerificationError``) whenever a checkpoint file is present
    and ``require_verified=True`` if ``expected_sha256`` (or ``HONUA_MODEL_WEIGHTS_SHA256``)
    is missing or does not match the file's computed SHA-256 digest.
    """
    root = models_dir or Path(os.environ.get("HONUA_MODELS_DIR", "/work/models"))
    if not root.is_dir():
        return None, "no-local-checkpoint-spectral-patch-encoder"

    expected = expected_sha256 if expected_sha256 is not None else os.environ.get("HONUA_MODEL_WEIGHTS_SHA256")

    for pattern in (filename_glob, "*.pt", "*.safetensors"):
        matches = sorted(root.glob(pattern))
        if matches:
            ckpt = matches[0]
            if require_verified:
                digest = verify_checkpoint_sha256(ckpt, expected)
            else:
                digest = sha256_file(ckpt)
            return ckpt, digest

    return None, "no-local-checkpoint-spectral-patch-encoder"
