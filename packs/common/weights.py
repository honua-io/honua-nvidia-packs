"""Model weights resolution and SHA-256 verification for `/work/models`."""

from __future__ import annotations

import os
from pathlib import Path

from .provenance import sha256_file


def resolve_model_weights(
    *,
    models_dir: Path | None = None,
    filename_glob: str = "*.ckpt",
) -> tuple[Path | None, str]:
    """Locate cached model weights in `/work/models` (populated via S3 s5cmd) and hash them."""
    root = models_dir or Path(os.environ.get("HONUA_MODELS_DIR", "/work/models"))
    if not root.is_dir():
        return None, "no-local-checkpoint-spectral-patch-encoder"

    for pattern in (filename_glob, "*.pt", "*.safetensors"):
        matches = sorted(root.glob(pattern))
        if matches:
            ckpt = matches[0]
            return ckpt, sha256_file(ckpt)

    return None, "no-local-checkpoint-spectral-patch-encoder"
