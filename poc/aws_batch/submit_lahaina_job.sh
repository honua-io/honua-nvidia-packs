#!/usr/bin/env bash
set -euo pipefail

# Submit a credential-free (Option A) Lahaina wildfire run to AWS Batch Managed GPU.
#
# Security policy:
#   - NEVER inject pre-signed S3 GET/PUT URLs or long-lived tokens into AWS Batch
#     --container-overrides (Batch stores overrides in plaintext visible to batch:DescribeJobs).
#   - In brokered production deployments, submit through Honua Server's capability broker
#     (HONUA_BASE_URL + single-use HONUA_JOB_REDEMPTION_CODE).
#   - For standalone public-STAC smoke runs, pass only non-secret parameters and an expected
#     SHA-256 checkpoint digest (HONUA_MODEL_WEIGHTS_SHA256).

AWS_REGION="${AWS_REGION:-us-west-2}"
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-${ACCOUNT_ID:-}}"
: "${AWS_ACCOUNT_ID:?Set AWS_ACCOUNT_ID (12-digit AWS account ID, e.g. 123456789012)}"

QUEUE_NAME="${QUEUE_NAME:-honua-geonemo-gpu-queue}"
JOB_DEF_NAME="${JOB_DEF_NAME:-honua-geonemo-wildfire-gpu}"
WEIGHTS_S3_URI="${HONUA_MODEL_WEIGHTS_S3_URI:-}"
WEIGHTS_SHA256="${HONUA_MODEL_WEIGHTS_SHA256:-21432069250b9b3fc6312d429805be1b5a044b6d8a6427182d394b0030b8cc93}"
RUN_ID="${RUN_ID:-lahaina-$(date -u +%Y%m%d-%H%M%S)}"

PARAMS_JSON='{
  "pre_stac_item_url": "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2A_4QGJ_20230803_0_L2A",
  "post_stac_item_url": "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2A_4QGJ_20230813_0_L2A",
  "aoi_geojson": [-156.71, 20.83, -156.63, 20.94],
  "confidence_threshold": 0.55
}'

OVERRIDES_JSON=$(python3 - "$PARAMS_JSON" "$WEIGHTS_S3_URI" "$WEIGHTS_SHA256" <<'PY'
import json, sys

params_s, weights_s3, weights_sha256 = sys.argv[1:4]
env = [
    {"name": "HONUA_PARAMS_JSON", "value": params_s},
    {"name": "HONUA_PACK_STRICT_INPUTS", "value": "1"},
    {"name": "HONUA_MODEL_WEIGHTS_SHA256", "value": weights_sha256},
    {"name": "CURL_CA_BUNDLE", "value": "/etc/ssl/certs/ca-certificates.crt"},
    {"name": "GDAL_HTTP_MAX_REDIRECTS", "value": "0"},
    {"name": "GDAL_HTTP_MAX_RETRY", "value": "3"},
    {"name": "GDAL_HTTP_RETRY_DELAY", "value": "1"},
]
if weights_s3:
    env.append({"name": "HONUA_MODEL_WEIGHTS_S3_URI", "value": weights_s3})
print(json.dumps({"environment": env}))
PY
)

JOB_ID=$(aws batch submit-job \
  --region "$AWS_REGION" \
  --job-name "$RUN_ID" \
  --job-queue "$QUEUE_NAME" \
  --job-definition "$JOB_DEF_NAME" \
  --container-overrides "$OVERRIDES_JSON" \
  --query 'jobId' --output text)

echo "[batch] Account: ${AWS_ACCOUNT_ID}"
echo "[batch] Run ID:  ${RUN_ID}"
echo "[batch] Job ID:  ${JOB_ID}"
echo "[batch] Status:  aws batch describe-jobs --region ${AWS_REGION} --jobs ${JOB_ID} --query 'jobs[0].{status:status,reason:statusReason}'"
