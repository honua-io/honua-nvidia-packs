# AWS Batch Managed GPU POC Runbook (`us-west-2`, Account `585192672263`)

Deploys Honua's **Option A (Credential-Free AWS Batch Managed GPU)** POC lane with **Option (a) S3 + `s5cmd` model weights storage** (`$0` idle cost; ~$0.30/hr Spot only while a job runs).

## Architecture Guarantees (Option A)

| Setting | Value | Why |
| :--- | :--- | :--- |
| Compute Environment | AWS Batch Managed `EC2_SPOT` (`g6.xlarge`, `g5.xlarge`) | 100% AWS Batch–managed, `min_vcpus = 0` scale-to-zero, zero standalone EC2 servers |
| Launch Template IMDS | `HttpTokens=required`, **`HttpPutResponseHopLimit=1`** | Blocks container access to host instance credentials (`169.254.169.254`) |
| Container `jobRoleArn` | *Omitted / Empty* | Zero AWS IAM credentials inside the GPU worker container |
| Container `user` | `1001:1001` (`non-root`) | Matches `honua-server` `worker-customcode-python` security floor |
| Shared Memory (`shm`) | `8192 MiB` | Prevents PyTorch / CUDA DataLoader `/dev/shm` crashes |
| Model Weights | `s3://<bucket>/models/clay-v1.5/` → `s5cmd` → `/work/models` | `$0` idle monthly cost; ~8s parallel pull in `us-west-2` |

## 1. Build & Push Worker Image to ECR

```bash
AWS_REGION=us-west-2
ACCOUNT_ID=585192672263
REPO=honua-worker-nvidia-geoai

aws ecr create-repository --repository-name "$REPO" --region "$AWS_REGION" || true
aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

docker build -f worker-nvidia-geoai/Dockerfile \
  -t "${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${REPO}:poc-v1" .
docker push "${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${REPO}:poc-v1"
```

## 2. Bootstrap Managed GPU Compute Environment, Queue & Job Definition

```bash
export SUBNET_IDS="subnet-xxxx,subnet-yyyy"
export SECURITY_GROUP_IDS="sg-xxxx"
export INSTANCE_ROLE_ARN="arn:aws:iam::585192672263:instance-profile/ecsInstanceRole"
export BATCH_SERVICE_ROLE_ARN="arn:aws:iam::585192672263:role/aws-service-role/batch.amazonaws.com/AWSServiceRoleForBatch"

./poc/aws_batch/bootstrap_batch_poc.sh
```

## 3. Submit Lahaina Wildfire GPU Job

```bash
./poc/aws_batch/submit_lahaina_job.sh
```

## 4. Clean Up (Zero Idle Cost)

The Managed GPU Compute Environment automatically scales down to `0 vCPUs` (`$0/hr`) after jobs finish. To remove all POC Batch definitions afterward, disable & delete `honua-geonemo-gpu-queue` and `honua-geonemo-gpu-ce`.
