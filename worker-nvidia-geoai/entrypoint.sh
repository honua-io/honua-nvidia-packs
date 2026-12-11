#!/usr/bin/env bash
set -euo pipefail

# Refuse to run as root even if an orchestrator overrides USER.
if [[ "$(id -u)" -eq 0 ]]; then
  echo "[honua-gpu] FATAL: refusing to execute GPU pack as uid 0" >&2
  exit 1
fi

MODELS_DIR="${HONUA_MODELS_DIR:-/work/models}"
mkdir -p "$MODELS_DIR" "${HONUA_CUSTOMCODE_WORKDIR:-/work/out}"

# Option A credential-free model weight fetch into local NVMe /work/models:
#   1) Pre-signed HTTPS GET URL (zero container JobRoleArn!)
#   2) Or public/anonymous S3 URI via s5cmd
if [[ -n "${HONUA_MODEL_WEIGHTS_URL:-}" && ! -f "${MODELS_DIR}/clay-v1.5.ckpt" ]]; then
  echo "[honua-gpu] Pulling clay-v1.5.ckpt via pre-signed HTTPS into ${MODELS_DIR}..." >&2
  curl -fsSL --retry 3 -o "${MODELS_DIR}/clay-v1.5.ckpt" "${HONUA_MODEL_WEIGHTS_URL}"
elif [[ -n "${HONUA_MODEL_WEIGHTS_S3_URI:-}" ]]; then
  echo "[honua-gpu] Syncing model weights via s5cmd from ${HONUA_MODEL_WEIGHTS_S3_URI} -> ${MODELS_DIR}" >&2
  S5CMD_ARGS=()
  if [[ "${HONUA_MODEL_WEIGHTS_NO_SIGN:-true}" == "true" ]]; then
    S5CMD_ARGS+=(--no-sign-request)
  fi
  s5cmd "${S5CMD_ARGS[@]}" sync "${HONUA_MODEL_WEIGHTS_S3_URI}" "${MODELS_DIR}/"
fi

# Prefer honua-customcode-harness when bundled in a Honua Server production image;
# otherwise run the standalone Apache-2.0 honua-nvidia-runner CLI (same GpContext contract).
if command -v honua-customcode-harness >/dev/null 2>&1; then
  exec honua-customcode-harness "$@"
else
  exec honua-nvidia-runner "$@"
fi
