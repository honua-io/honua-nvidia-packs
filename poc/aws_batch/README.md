# AWS Batch Managed GPU POC Runbook (`us-west-2`)

Deploys Honua's **Option A (Credential-Free AWS Batch Managed GPU)** POC lane with **Option (a) S3 + brokered/verified model weights storage** (`$0` idle cost; Spot compute only while a job runs).

## Architecture Guarantees (Option A)

| Setting | Value | Why |
| :--- | :--- | :--- |
| Compute Environment | AWS Batch Managed `EC2_SPOT` (`g6.xlarge`, `g5.xlarge`, `g4dn.xlarge`) | 100% AWS Batch–managed, `min_vcpus = 0` scale-to-zero, zero standalone EC2 servers |
| Launch Template IMDS | `HttpTokens=required`, **`HttpPutResponseHopLimit=1`** + host `iptables`/`ip6tables` | Blocks container access to host instance credentials (`169.254.169.254`, `fd00:ec2::254`, `169.254.170.2`, `127.0.0.1:51678`) |
| Container `jobRoleArn` | *Omitted / Empty* | Zero AWS IAM credentials inside the GPU worker container |
| Container `user` | `1001:1001` (`non-root`, `drop: ["ALL"]`) | Matches `honua-server` `worker-customcode-python` security floor |
| Shared Memory (`shm`) | `8192 MiB` | Prevents PyTorch / CUDA DataLoader `/dev/shm` crashes |
| Model Weights | Brokered single-use capability → SHA-256 verified `/work/models` | Zero pre-signed URLs in Batch container overrides (`batch:DescribeJobs` safe) |

## 1. Build & Push Worker Image to ECR

```bash
export AWS_REGION=us-west-2
export AWS_ACCOUNT_ID=123456789012
REPO=honua-worker-nvidia-geoai

aws ecr create-repository --repository-name "$REPO" --region "$AWS_REGION" || true
aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

docker build -f worker-nvidia-geoai/Dockerfile \
  -t "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${REPO}:v0.2.0" .
docker push "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${REPO}:v0.2.0"
```

## 2. Bootstrap Managed GPU Compute Environment, Queue & Job Definition

```bash
export AWS_ACCOUNT_ID=123456789012
export SUBNET_IDS="subnet-xxxx,subnet-yyyy"
export SECURITY_GROUP_IDS="sg-xxxx"
export INSTANCE_ROLE_ARN="arn:aws:iam::${AWS_ACCOUNT_ID}:instance-profile/ecsInstanceRole"
export BATCH_SERVICE_ROLE_ARN="arn:aws:iam::${AWS_ACCOUNT_ID}:role/aws-service-role/batch.amazonaws.com/AWSServiceRoleForBatch"

./poc/aws_batch/bootstrap_batch_poc.sh
```

## 3. Submit Lahaina Wildfire GPU Job

```bash
export AWS_ACCOUNT_ID=123456789012
export HONUA_MODEL_WEIGHTS_SHA256="21432069250b9b3fc6312d429805be1b5a044b6d8a6427182d394b0030b8cc93"
./poc/aws_batch/submit_lahaina_job.sh
```

> **Security Note:** Never inject pre-signed S3 GET/PUT URLs or bearer tokens into AWS Batch `--container-overrides` (they are stored in plaintext and readable via `batch:DescribeJobs`). In production, Honua Server mints a short-lived single-use capability code redeemed at container startup against the Honua Job Artifact Broker.

## 4. Clean Up (Zero Idle Cost)

The Managed GPU Compute Environment automatically scales down to `0 vCPUs` (`$0/hr`) after jobs finish. To remove all POC Batch definitions afterward, disable & delete `honua-geonemo-gpu-queue` and `honua-geonemo-gpu-ce`.
