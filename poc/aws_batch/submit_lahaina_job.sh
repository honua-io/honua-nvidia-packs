#!/usr/bin/env bash
set -euo pipefail

# Submit a credential-free (Option A) Lahaina wildfire run to AWS Batch Managed GPU.
# Uses short-lived pre-signed HTTPS URLs for input parcels & 6 Job Artifact Broker outputs
# (zero container JobRoleArn, IMDSv2 hop_limit=1, non-root uid 1001).

AWS_REGION="${AWS_REGION:-us-west-2}"
ACCOUNT_ID="${ACCOUNT_ID:-585192672263}"
BUCKET="${BUCKET:-honua-geonemo-poc-${ACCOUNT_ID}}"
QUEUE_NAME="${QUEUE_NAME:-honua-geonemo-gpu-queue}"
JOB_DEF_NAME="${JOB_DEF_NAME:-honua-geonemo-wildfire-gpu}"
WEIGHTS_S3_URI="${HONUA_MODEL_WEIGHTS_S3_URI:-}"
RUN_ID="${RUN_ID:-lahaina-$(date -u +%Y%m%d-%H%M%S)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PY_BIN="${REPO_ROOT}/.venv/bin/python"
[[ -x "$PY_BIN" ]] || PY_BIN="python3"

# Generate short-lived (1 hour) pre-signed HTTPS URLs outside the container
# Emit one JSON object per line + optional Clay v1.5 checkpoint URL (Option A credential-free!)
{
  IFS= read -r INPUT_URLS_JSON
  IFS= read -r UPLOAD_URLS_JSON
  IFS= read -r CLAY_WEIGHTS_URL
} < <("$PY_BIN" - "$BUCKET" "$RUN_ID" "$AWS_REGION" <<'PY'
import json, subprocess, sys

bucket, run_id, region = sys.argv[1], sys.argv[2], sys.argv[3]

def presign(method, key):
    cmd = ["aws", "s3", "presign", f"s3://{bucket}/{key}", "--region", region, "--expires-in", "3600"]
    if method == "PUT":
        # aws s3 presign only signs GET; use boto3 if available else aws cli fallback
        import boto3
        s3 = boto3.client("s3", region_name=region)
        return s3.generate_presigned_url(
            "put_object",
            Params={"Bucket": bucket, "Key": key, "ContentType": "application/octet-stream"},
            ExpiresIn=3600,
        )
    return subprocess.check_output(cmd, text=True).strip()

# Generate both GET and PUT with boto3 when available
try:
    import boto3
    from botocore.config import Config
    s3 = boto3.client(
        "s3",
        region_name=region,
        endpoint_url=f"https://s3.{region}.amazonaws.com",
        config=Config(signature_version="s3v4"),
    )
    input_urls = {
        "maui_parcels.parquet": s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": "inputs/maui_parcels.parquet"},
            ExpiresIn=3600,
        )
    }
    artifacts = [
        "burn_scars.parquet",
        "impacted_parcels.parquet",
        "impacted_buildings.parquet",
        "burn_severity_preview.tif",
        "provenance.json",
        "trace.json",
    ]
    upload_urls = {
        name: s3.generate_presigned_url(
            "put_object",
            Params={"Bucket": bucket, "Key": f"runs/{run_id}/{name}", "ContentType": "application/octet-stream"},
            ExpiresIn=3600,
        )
        for name in artifacts
    }
    weights_url = ""
    try:
        s3.head_object(Bucket=bucket, Key="models/clay/clay-v1.5.ckpt")
        weights_url = s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": "models/clay/clay-v1.5.ckpt"},
            ExpiresIn=3600,
        )
    except Exception:
        weights_url = ""
except ImportError:
    raise SystemExit("boto3 is required to generate pre-signed PUT URLs (pip install boto3)")

print(json.dumps(input_urls, separators=(",", ":")))
print(json.dumps(upload_urls, separators=(",", ":")))
print(weights_url)
PY
)

PARAMS_JSON='{
  "pre_stac_item_url": "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2A_4QGJ_20230803_0_L2A",
  "post_stac_item_url": "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2A_4QGJ_20230813_0_L2A",
  "aoi_geojson": [-156.71, 20.83, -156.63, 20.94],
  "confidence_threshold": 0.55
}'

OVERRIDES_JSON=$(python3 - "$PARAMS_JSON" "$INPUT_URLS_JSON" "$UPLOAD_URLS_JSON" "$WEIGHTS_S3_URI" "$CLAY_WEIGHTS_URL" <<'PY'
import json, sys
params_s, inputs_s, uploads_s, weights_s3, weights_url = sys.argv[1:6]
env = [
    {"name": "HONUA_PARAMS_JSON", "value": params_s},
    {"name": "HONUA_INPUT_URLS_JSON", "value": inputs_s},
    {"name": "HONUA_UPLOAD_URLS_JSON", "value": uploads_s},
    {"name": "CURL_CA_BUNDLE", "value": "/etc/ssl/certs/ca-certificates.crt"},
    {"name": "GDAL_HTTP_MAX_RETRY", "value": "3"},
    {"name": "GDAL_HTTP_RETRY_DELAY", "value": "1"},
]
if weights_url:
    env.append({"name": "HONUA_MODEL_WEIGHTS_URL", "value": weights_url})
elif weights_s3:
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

echo "[batch] Run ID:  ${RUN_ID}"
echo "[batch] Job ID:  ${JOB_ID}"
echo "[batch] Outputs: s3://${BUCKET}/runs/${RUN_ID}/"
echo "[batch] Status:  aws batch describe-jobs --region ${AWS_REGION} --jobs ${JOB_ID} --query 'jobs[0].{status:status,reason:statusReason}'"
