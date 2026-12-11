#!/usr/bin/env bash
set -euo pipefail

# Idempotent bootstrap for Honua AWS Batch Managed GPU POC (Option A + S3 s5cmd weights).
# Scale-to-zero (minvCpus=0), g6.xlarge Spot in us-west-2, IMDSv2 hop_limit=1, empty jobRoleArn.

AWS_REGION="${AWS_REGION:-us-west-2}"
ACCOUNT_ID="${ACCOUNT_ID:-585192672263}"
CE_NAME="${CE_NAME:-honua-geonemo-gpu-ce}"
QUEUE_NAME="${QUEUE_NAME:-honua-geonemo-gpu-queue}"
JOB_DEF_NAME="${JOB_DEF_NAME:-honua-geonemo-wildfire-gpu}"
LT_NAME="${LT_NAME:-honua-geonemo-gpu-imds-lock}"
IMAGE_URI="${IMAGE_URI:-${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/honua-worker-nvidia-geoai:poc-v1}"

: "${SUBNET_IDS:?Set SUBNET_IDS (comma-separated private subnet IDs)}"
: "${SECURITY_GROUP_IDS:?Set SECURITY_GROUP_IDS (comma-separated SG IDs)}"
: "${INSTANCE_ROLE_ARN:?Set INSTANCE_ROLE_ARN (ECS instance profile ARN)}"
: "${BATCH_SERVICE_ROLE_ARN:?Set BATCH_SERVICE_ROLE_ARN (AWS Batch service role ARN)}"

echo "[batch] 1/4 Creating/verifying IMDSv2 hop_limit=1 Launch Template (${LT_NAME})..."
if ! aws ec2 describe-launch-templates --launch-template-names "$LT_NAME" --region "$AWS_REGION" >/dev/null 2>&1; then
  aws ec2 create-launch-template \
    --region "$AWS_REGION" \
    --launch-template-name "$LT_NAME" \
    --launch-template-data '{
      "MetadataOptions": {
        "HttpTokens": "required",
        "HttpPutResponseHopLimit": 1,
        "HttpEndpoint": "enabled"
      }
    }' >/dev/null
fi

echo "[batch] 2/4 Creating AWS Batch Managed GPU Compute Environment (${CE_NAME}, minvCpus=0)..."
SUBNET_JSON=$(printf '"%s",' ${SUBNET_IDS//,/ } | sed 's/,$//')
SG_JSON=$(printf '"%s",' ${SECURITY_GROUP_IDS//,/ } | sed 's/,$//')

if ! aws batch describe-compute-environments --compute-environments "$CE_NAME" --region "$AWS_REGION" \
     --query 'computeEnvironments[0].computeEnvironmentName' --output text 2>/dev/null | grep -qx "$CE_NAME"; then
  aws batch create-compute-environment \
    --region "$AWS_REGION" \
    --compute-environment-name "$CE_NAME" \
    --type MANAGED \
    --state ENABLED \
    --service-role "$BATCH_SERVICE_ROLE_ARN" \
    --compute-resources "{
      \"type\": \"SPOT\",
      \"allocationStrategy\": \"SPOT_CAPACITY_OPTIMIZED\",
      \"minvCpus\": 0,
      \"maxvCpus\": 16,
      \"desiredvCpus\": 0,
      \"instanceTypes\": [\"g6.xlarge\", \"g5.xlarge\"],
      \"subnets\": [${SUBNET_JSON}],
      \"securityGroupIds\": [${SG_JSON}],
      \"instanceRole\": \"${INSTANCE_ROLE_ARN}\",
      \"launchTemplate\": { \"launchTemplateName\": \"${LT_NAME}\", \"version\": \"\$Latest\" }
    }" >/dev/null
fi

echo "[batch] 3/4 Creating Job Queue (${QUEUE_NAME})..."
if ! aws batch describe-job-queues --job-queues "$QUEUE_NAME" --region "$AWS_REGION" \
     --query 'jobQueues[0].jobQueueName' --output text 2>/dev/null | grep -qx "$QUEUE_NAME"; then
  aws batch create-job-queue \
    --region "$AWS_REGION" \
    --job-queue-name "$QUEUE_NAME" \
    --state ENABLED \
    --priority 10 \
    --compute-environment-order "order=1,computeEnvironment=${CE_NAME}" >/dev/null
fi

echo "[batch] 4/4 Registering Credential-Free GPU Job Definition (${JOB_DEF_NAME})..."
aws batch register-job-definition \
  --region "$AWS_REGION" \
  --job-definition-name "$JOB_DEF_NAME" \
  --type container \
  --platform-capabilities EC2 \
  --timeout attemptDurationSeconds=1800 \
  --container-properties "{
    \"image\": \"${IMAGE_URI}\",
    \"user\": \"1001:1001\",
    \"privileged\": false,
    \"resourceRequirements\": [
      {\"type\": \"GPU\", \"value\": \"1\"},
      {\"type\": \"VCPU\", \"value\": \"4\"},
      {\"type\": \"MEMORY\", \"value\": \"14336\"}
    ],
    \"linuxParameters\": {
      \"sharedMemorySize\": 8192
    },
    \"environment\": [
      {\"name\": \"AWS_EC2_METADATA_DISABLED\", \"value\": \"true\"},
      {\"name\": \"CURL_CA_BUNDLE\", \"value\": \"/etc/ssl/certs/ca-certificates.crt\"},
      {\"name\": \"GDAL_HTTP_MAX_RETRY\", \"value\": \"3\"},
      {\"name\": \"HONUA_MODELS_DIR\", \"value\": \"/work/models\"},
      {\"name\": \"HONUA_PACK_ENTRYPOINT\", \"value\": \"packs.wildfire_burn_impact.tool:execute\"}
    ]
  }" --query 'jobDefinitionArn' --output text

echo "[batch] Done! Zero idle compute is running (minvCpus=0)."
