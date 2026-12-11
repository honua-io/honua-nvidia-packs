#!/usr/bin/env bash
set -euo pipefail

# Refuse to run as root even if an orchestrator overrides USER.
if [[ "$(id -u)" -eq 0 ]]; then
  echo "[honua-gpu] FATAL: refusing to execute GPU pack as uid 0" >&2
  exit 1
fi

MODELS_DIR="${HONUA_MODELS_DIR:-/work/models}"
mkdir -p "$MODELS_DIR" "${HONUA_CUSTOMCODE_WORKDIR:-/work/out}"

verify_ckpt_sha256() {
  local ckpt_path="$1"
  local raw_expected="${HONUA_MODEL_WEIGHTS_SHA256:-}"
  local expected="${raw_expected#sha256:}"
  expected="$(printf '%s' "$expected" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"

  if [[ -z "$expected" ]]; then
    echo "[honua-gpu] FATAL: refusing to load checkpoint ${ckpt_path} without HONUA_MODEL_WEIGHTS_SHA256 (fail closed)" >&2
    rm -f "$ckpt_path"
    exit 1
  fi
  if [[ ! "$expected" =~ ^[0-9a-f]{64}$ ]]; then
    echo "[honua-gpu] FATAL: invalid HONUA_MODEL_WEIGHTS_SHA256 format (expected 64 lowercase hex chars)" >&2
    rm -f "$ckpt_path"
    exit 1
  fi

  local actual
  actual="$(sha256sum "$ckpt_path" | awk '{print tolower($1)}')"
  if [[ "$actual" != "$expected" ]]; then
    echo "[honua-gpu] FATAL: SHA-256 mismatch for ${ckpt_path} (expected=${expected}, actual=${actual})" >&2
    rm -f "$ckpt_path"
    exit 1
  fi
  echo "[honua-gpu] Verified SHA-256 for ${ckpt_path} (${actual:0:12}...)" >&2
}

# Option A credential-free model weight fetch into local NVMe /work/models:
#   1) Pre-signed HTTPS GET URL (redirects disabled, SHA-256 verified before rename)
#   2) Or public/anonymous S3 URI via s5cmd (SHA-256 verified before execution)
if [[ -n "${HONUA_MODEL_WEIGHTS_URL:-}" && ! -f "${MODELS_DIR}/clay-v1.5.ckpt" ]]; then
  if [[ -z "${HONUA_MODEL_WEIGHTS_SHA256:-}" ]]; then
    echo "[honua-gpu] FATAL: HONUA_MODEL_WEIGHTS_SHA256 is required when HONUA_MODEL_WEIGHTS_URL is set" >&2
    exit 1
  fi
  echo "[honua-gpu] Pulling clay-v1.5.ckpt via pre-signed HTTPS into ${MODELS_DIR}..." >&2
  TMP_CKPT="${MODELS_DIR}/.clay-v1.5.ckpt.tmp"
  rm -f "$TMP_CKPT"
  curl -fsS --max-redirs 0 --retry 3 -o "$TMP_CKPT" "${HONUA_MODEL_WEIGHTS_URL}"
  verify_ckpt_sha256 "$TMP_CKPT"
  mv -f "$TMP_CKPT" "${MODELS_DIR}/clay-v1.5.ckpt"
elif [[ -n "${HONUA_MODEL_WEIGHTS_S3_URI:-}" ]]; then
  if [[ -z "${HONUA_MODEL_WEIGHTS_SHA256:-}" ]]; then
    echo "[honua-gpu] FATAL: HONUA_MODEL_WEIGHTS_SHA256 is required when HONUA_MODEL_WEIGHTS_S3_URI is set" >&2
    exit 1
  fi
  echo "[honua-gpu] Syncing model weights via s5cmd from ${HONUA_MODEL_WEIGHTS_S3_URI} -> ${MODELS_DIR}" >&2
  S5CMD_ARGS=()
  if [[ "${HONUA_MODEL_WEIGHTS_NO_SIGN:-true}" == "true" ]]; then
    S5CMD_ARGS+=(--no-sign-request)
  fi
  s5cmd "${S5CMD_ARGS[@]}" sync "${HONUA_MODEL_WEIGHTS_S3_URI}" "${MODELS_DIR}/"
fi

# Verify any .ckpt file already present in MODELS_DIR before launching worker/unpickling
shopt -s nullglob
for ckpt in "${MODELS_DIR}"/*.ckpt; do
  verify_ckpt_sha256 "$ckpt"
done
shopt -u nullglob

# Prefer honua-customcode-harness when bundled in a Honua Server production image;
# otherwise run the standalone Apache-2.0 honua-nvidia-runner CLI (same GpContext contract).
if command -v honua-customcode-harness >/dev/null 2>&1; then
  exec honua-customcode-harness "$@"
else
  exec honua-nvidia-runner "$@"
fi
