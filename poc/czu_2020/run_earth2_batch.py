"""Submit, monitor, and collect outputs from a live AWS Batch Spot GPU Earth-2 run.

Executes `packs.earth2_fire_weather.tool:execute` on `honua-geonemo-gpu-queue` (us-west-2)
using `vcpus=8, memory=24576, gpu=1` (selecting `g5.2xlarge` A10G 24 GB or `g6.2xlarge` L4 24 GB),
stages cached NOAA HRRR 3 km, Santa Cruz RAWS+ASOS stations, and SJSU WIRC DFMC verification files
plus a compact tarball of `packs/` via short-lived pre-signed S3 HTTPS URLs, downloads all
artifacts into `poc/czu_2020/out/earth2/`, computes exact EC2 Spot cost, and deregisters the
temporary Batch job definition cleanly.

Zero hardcoded AWS account IDs — resolves dynamically from `AWS_ACCOUNT_ID` or AWS STS.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGION = "us-west-2"
DEFAULT_QUEUE = "honua-geonemo-gpu-queue"
DEFAULT_BASE_IMAGE = "pytorch/pytorch:2.9.0-cuda12.6-cudnn9-runtime"
TMP_JOB_DEF_NAME = "honua-earth2-czu-poc-tmp"

OUTPUT_ARTIFACTS = (
    "earth2_corrdiff_wind_fwi_3km.tif",
    "earth2_fuel_drying_3km.tif",
    "earth2_ensemble_vectors.parquet",
    "earth2_verification_scorecard.json",
    "provenance.json",
    "trace.json",
)


def _aws_json(args: list[str]) -> Any:
    res = subprocess.run(
        ["aws", *args, "--output", "json"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"aws {' '.join(args[:3])} failed ({res.returncode}): {res.stderr.strip()}")
    return json.loads(res.stdout)


def _aws_text(args: list[str]) -> str:
    res = subprocess.run(
        ["aws", *args, "--output", "text"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"aws {' '.join(args[:3])} failed ({res.returncode}): {res.stderr.strip()}")
    return res.stdout.strip()


def resolve_aws_account_id() -> str:
    env_id = os.environ.get("AWS_ACCOUNT_ID", "").strip()
    if env_id:
        return env_id
    return _aws_text(["sts", "get-caller-identity", "--query", "Account"])


def presign_s3_get(bucket: str, key: str, region: str, expires: int = 3600) -> str:
    return _aws_text(
        [
            "s3",
            "presign",
            f"s3://{bucket}/{key}",
            "--region",
            region,
            "--expires-in",
            str(expires),
        ]
    )


def presign_s3_put(bucket: str, key: str, region: str, expires: int = 3600) -> str:
    """Generate a SigV4 presigned S3 PUT URL using boto3 (falls back to system python3 if needed)."""
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        script = (
            "import boto3, sys; from botocore.config import Config; "
            "c = boto3.client('s3', region_name=sys.argv[1], config=Config(signature_version='s3v4')); "
            "print(c.generate_presigned_url('put_object', "
            "Params={'Bucket': sys.argv[2], 'Key': sys.argv[3]}, ExpiresIn=int(sys.argv[4])))"
        )
        res = subprocess.run(
            ["python3", "-c", script, region, bucket, key, str(expires)],
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()
    client = boto3.client("s3", region_name=region, config=Config(signature_version="s3v4"))
    return str(
        client.generate_presigned_url(
            "put_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=expires,
        )
    )


def build_and_stage_code_bundle(bucket: str, prefix: str, region: str) -> str:
    """Package `packs/common/` and `packs/earth2_fire_weather/` into a tiny tarball on S3."""
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "earth2_pack_code.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for rel in (
                "packs/__init__.py",
                "packs/common",
                "packs/earth2_fire_weather",
            ):
                src = REPO_ROOT / rel
                if src.exists():
                    tf.add(
                        src,
                        arcname=rel,
                        filter=lambda ti: None if ("__pycache__" in ti.name or ti.name.endswith(".pyc")) else ti,
                    )
        key = f"{prefix}/code/earth2_pack_code.tar.gz"
        print(
            f"[batch] Staging code bundle ({tar_path.stat().st_size / 1e3:.1f} KB) -> s3://{bucket}/{key}",
            flush=True,
        )
        subprocess.run(
            ["aws", "s3", "cp", str(tar_path), f"s3://{bucket}/{key}", "--region", region, "--quiet"],
            check=True,
        )
        return presign_s3_get(bucket, key, region, expires=3600)


def stage_inputs_to_s3(
    cache_dir: Path,
    bucket: str,
    prefix: str,
    region: str,
) -> dict[str, str]:
    """Resolve pre-signed GET URLs for CZU verification inputs (reusing shared S3 cache if present)."""
    candidates = [
        "czu_hrrr_norcal_202008.nc",
        "czu_station_obs_202008.parquet",
        "czu_wirc_dfmc_2020_08.nc",
        "fmrp_coordinates.nc",
    ]
    input_urls: dict[str, str] = {}
    for fname in candidates:
        shared_key = f"benchmarks/czu-2020/inputs/{fname}"
        chk = subprocess.run(
            ["aws", "s3api", "head-object", "--bucket", bucket, "--key", shared_key, "--region", region],
            capture_output=True,
        )
        if chk.returncode == 0:
            print(f"[batch] Reusing cached S3 input s3://{bucket}/{shared_key}", flush=True)
            input_urls[fname] = presign_s3_get(bucket, shared_key, region, expires=3600)
            continue
        local = cache_dir / fname
        if not local.is_file():
            print(f"[batch] WARN: optional verification input missing: {local}", flush=True)
            continue
        key = f"{prefix}/inputs/{fname}"
        print(
            f"[batch] Staging {local.name} ({local.stat().st_size / 1e6:.2f} MB) -> s3://{bucket}/{key}",
            flush=True,
        )
        subprocess.run(
            ["aws", "s3", "cp", str(local), f"s3://{bucket}/{key}", "--region", region, "--quiet"],
            check=True,
        )
        input_urls[fname] = presign_s3_get(bucket, key, region, expires=3600)
    return input_urls


def stage_bootstrap_script(
    bucket: str,
    prefix: str,
    region: str,
    *,
    code_url: str,
    params: dict[str, Any],
    input_urls: dict[str, str],
    upload_urls: dict[str, str],
    archive_upload_url: str | None = None,
    stage_b_checkpoint_url: str | None = None,
) -> str:
    """Upload the non-root container bootstrap script + embedded run config to S3."""
    cfg_json = json.dumps(
        {
            "code_url": code_url,
            "params": params,
            "input_urls": input_urls,
            "upload_urls": upload_urls,
            "archive_upload_url": archive_upload_url,
            "stage_b_checkpoint_url": stage_b_checkpoint_url,
        }
    )
    with tempfile.TemporaryDirectory() as td:
        cfg_path = Path(td) / "run_config.json"
        cfg_path.write_text(cfg_json, encoding="utf-8")
        cfg_key = f"{prefix}/code/run_config.json"
        subprocess.run(
            ["aws", "s3", "cp", str(cfg_path), f"s3://{bucket}/{cfg_key}", "--region", region, "--quiet"],
            check=True,
        )
        cfg_url = presign_s3_get(bucket, cfg_key, region, expires=3600)

        bootstrap_sh = f"""#!/usr/bin/env bash
set -euo pipefail

echo "[earth2-batch] uid=$(id -u) host=$(hostname) pwd=$(pwd)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
df -h /tmp / || true

mkdir -p /tmp/work/src /tmp/work/out /tmp/work/models/hf /tmp/work/models/e2s /tmp/work/code /tmp/work/.cache/warp /tmp/work/.cache/torchinductor /tmp/work/.cache/triton
export USER=honua
export LOGNAME=honua
export HOME=/tmp/work
export XDG_CACHE_HOME=/tmp/work/.cache
export WARP_CACHE_DIR=/tmp/work/.cache/warp
export TORCHINDUCTOR_CACHE_DIR=/tmp/work/.cache/torchinductor
export TRITON_CACHE_DIR=/tmp/work/.cache/triton
export EARTH2STUDIO_DISABLE_RMM=1
export EARTH2STUDIO_ARRAY_BACKEND=torch
export EARTH2STUDIO_CACHE=/tmp/work/models/e2s
export HF_HOME=/tmp/work/models/hf
export HONUA_CUSTOMCODE_WORKDIR=/tmp/work/out
export PIP_NO_CACHE_DIR=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

PYTAG=$(python3 -c 'import sys; print(f"cp{{sys.version_info.major}}{{sys.version_info.minor}}")')
TORCH_VER=$(python3 -c 'import torch; print(torch.__version__)')
echo "[earth2-batch] Python=${{PYTAG}} Torch=${{TORCH_VER}}"

python3 -m venv --system-site-packages /tmp/venv
VENV_PIP=/tmp/venv/bin/pip
VENV_PY=/tmp/venv/bin/python

echo "[earth2-batch] Installing prebuilt NATTEN 0.21.5 (${{PYTAG}}) + Earth2Studio 1.0.0 + PhysicsNeMo 2.3.0..."
"$VENV_PIP" install --no-cache-dir --quiet --no-deps \\
  "https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.5/natten-0.21.5%2Btorch290cu126-${{PYTAG}}-${{PYTAG}}-linux_x86_64.whl"

"$VENV_PIP" install --no-cache-dir --quiet \\
  "numpy>=1.26,<2.3" "scipy>=1.15.2" "pandas>=2.2" "pyarrow>=18.0" \\
  "xarray>=2024.10" "zarr>=3.1.3" "cftime" "fsspec>=2024.2.0" "gcsfs" "s3fs>=2023.5.0" \\
  "h5py>=3.10" "h5netcdf>=1.3" "netCDF4>=1.6.4,<1.7.3" "huggingface-hub>=0.27.0" \\
  "loguru" "obspec>=0.1" "obstore>=0.8" "pyproj>=3.7.1" "python-dotenv" "rich" "tqdm>=4.65.0" \\
  "omegaconf>=2.3.0" "hydra-core>=1.3.2" "nvtx>=0.2.11" "einops>=0.8.1" \\
  "cloudpickle" "orjson" "pyyaml" "safetensors" \\
  "rasterio>=1.4" "geopandas>=1.0" "shapely>=2.0" "affine>=2.4" "requests>=2.32" \\
  "warp-lang" "jaxtyping" "termcolor" "treelib" "gitpython" "psutil" "pyvers" \\
  "importlib-metadata" "pygrib"

"$VENV_PIP" install --no-cache-dir --quiet --no-deps \\
  "tensordict>=0.6,<0.11" "timm>=1.0.15" "earth2studio==1.0.0" "nvidia-physicsnemo==2.3.0"

echo "[earth2-batch] Fetching run config & Honua earth2_fire_weather code bundle..."
"$VENV_PY" -c "
import json, tarfile, urllib.request
urllib.request.urlretrieve({cfg_url!r}, '/tmp/work/run_config.json')
cfg = json.loads(open('/tmp/work/run_config.json').read())
urllib.request.urlretrieve(cfg['code_url'], '/tmp/work/code.tar.gz')
with tarfile.open('/tmp/work/code.tar.gz', 'r:gz') as tf:
    tf.extractall('/tmp/work/code')
"
export PYTHONPATH=/tmp/work/code

"$VENV_PY" -c "
import json, os, sys, urllib.request, torch, natten, earth2studio, physicsnemo
from pathlib import Path
from earth2studio.models.dx import CorrDiffEra5Hrrr
from earth2studio.models.px import StormCastCONUS
from packs.common.contract import cli_main
print('[earth2-batch] Imports OK:', torch.__version__, 'cuda_avail=', torch.cuda.is_available(), 'gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', flush=True)
cfg = json.loads(open('/tmp/work/run_config.json').read())
os.environ['HONUA_PARAMS_JSON'] = json.dumps(cfg['params'])
os.environ['HONUA_INPUT_URLS_JSON'] = json.dumps(cfg['input_urls'])
os.environ['HONUA_UPLOAD_URLS_JSON'] = json.dumps(cfg['upload_urls'])
if cfg.get('stage_b_checkpoint_url'):
    os.environ['HONUA_STAGE_B_CHECKPOINT_PUT_URL'] = cfg['stage_b_checkpoint_url']
rc = cli_main(['--entrypoint', 'packs.earth2_fire_weather.tool:execute', '--workdir', '/tmp/work/out'])
archive_p = Path('/tmp/work/out/earth2_cascade_archive.npz')
archive_put = cfg.get('archive_upload_url')
if rc == 0 and archive_p.is_file() and archive_put:
    data = archive_p.read_bytes()
    print('[earth2-batch] Uploading earth2_cascade_archive.npz MB=', round(len(data)/1e6, 2), flush=True)
    req = urllib.request.Request(archive_put, data=data, method='PUT', headers={{'Content-Type': 'application/octet-stream'}})
    with urllib.request.urlopen(req, timeout=180) as resp:
        print('[earth2-batch] Archive upload status=', resp.status, flush=True)
sys.exit(rc)
"
"""
        sh_path = Path(td) / "bootstrap_earth2.sh"
        sh_path.write_text(bootstrap_sh, encoding="utf-8")
        key = f"{prefix}/code/bootstrap_earth2.sh"
        subprocess.run(
            ["aws", "s3", "cp", str(sh_path), f"s3://{bucket}/{key}", "--region", region, "--quiet"],
            check=True,
        )
        return presign_s3_get(bucket, key, region, expires=3600)


def fetch_spot_price_usd(instance_type: str, region: str) -> float | None:
    """Query latest EC2 Spot price for ``instance_type`` in ``region``."""
    try:
        start = (datetime.now(timezone.utc) - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
        resp = _aws_json(
            [
                "ec2",
                "describe-spot-price-history",
                "--region",
                region,
                "--instance-types",
                instance_type,
                "--product-descriptions",
                "Linux/UNIX",
                "--start-time",
                start,
                "--max-items",
                "5",
            ]
        )
        prices = [float(p["SpotPrice"]) for p in resp.get("SpotPriceHistory", []) if "SpotPrice" in p]
        return round(sum(prices) / len(prices), 4) if prices else None
    except Exception:
        return None


def resolve_instance_type_for_job(job: dict[str, Any], region: str) -> str | None:
    """Resolve the EC2 instance type that ran a Batch job via ECS container instance ARN."""
    try:
        container = job.get("container", {})
        ci_arn = container.get("containerInstanceArn")
        if not ci_arn:
            return None
        parts = ci_arn.split(":")[-1].split("/")
        cluster = parts[1] if len(parts) >= 3 else "default"
        desc = _aws_json(
            [
                "ecs",
                "describe-container-instances",
                "--region",
                region,
                "--cluster",
                cluster,
                "--container-instances",
                ci_arn,
            ]
        )
        ci = desc["containerInstances"][0]
        ec2_id = ci.get("ec2InstanceId")
        if not ec2_id:
            return None
        ec2 = _aws_json(
            [
                "ec2",
                "describe-instances",
                "--region",
                region,
                "--instance-ids",
                ec2_id,
            ]
        )
        return str(ec2["Reservations"][0]["Instances"][0]["InstanceType"])
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live Earth-2 CZU fire-weather cascade on AWS Batch Spot GPU")
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--queue", default=DEFAULT_QUEUE)
    parser.add_argument("--image", default=DEFAULT_BASE_IMAGE)
    parser.add_argument("--cache-dir", default=str(REPO_ROOT / "poc" / "czu_2020" / "cache"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "poc" / "czu_2020" / "out" / "earth2"))
    parser.add_argument("--ensemble-members", type=int, default=10)
    parser.add_argument("--stormcast-lead-hours", type=int, default=48)
    parser.add_argument("--stormcast-members", type=int, default=2)
    parser.add_argument(
        "--run-fcn3",
        action="store_true",
        default=False,
        help="Attempt 80 GB FourCastNet 3 stage (off by default on 24 GB Spot GPUs).",
    )
    parser.add_argument("--skip-stormcast", action="store_true", default=False)
    parser.add_argument("--use-teacher-corrdiff", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    account_id = resolve_aws_account_id()
    region = args.region
    bucket = f"honua-geonemo-poc-{account_id}"
    image_uri = args.image
    run_id = f"earth2-czu-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    s3_prefix = f"benchmarks/czu-2020/{run_id}"
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    code_url = build_and_stage_code_bundle(bucket, s3_prefix, region)
    input_urls = stage_inputs_to_s3(cache_dir, bucket, s3_prefix, region)
    upload_urls = {
        name: presign_s3_put(bucket, f"{s3_prefix}/out/{name}", region, expires=5400)
        for name in OUTPUT_ARTIFACTS
    }

    params = {
        "init_time_utc": "2020-08-15T00:00:00Z",
        "lead_hours": 72,
        "bbox": [-124.0, 36.0, -120.0, 39.0],
        "ensemble_members": args.ensemble_members,
        "use_distilled_corrdiff": not args.use_teacher_corrdiff,
        "run_fcn3_stage": bool(args.run_fcn3),
        "run_era5_downscale": True,
        "run_stormcast_stage": not args.skip_stormcast,
        "stormcast_init_utc": "2020-08-18T00:00:00Z",
        "stormcast_lead_hours": args.stormcast_lead_hours,
        "stormcast_members": args.stormcast_members,
        "verify_timestamps_utc": [
            "2020-08-16T12:00:00Z",
            "2020-08-17T00:00:00Z",
            "2020-08-18T00:00:00Z",
            "2020-08-19T00:00:00Z",
            "2020-08-19T12:00:00Z",
            "2020-08-20T00:00:00Z",
        ],
        "vector_stride": 2,
        "save_archive_npz": True,
        "seed": args.seed,
    }

    archive_upload_url = presign_s3_put(bucket, f"{s3_prefix}/out/earth2_cascade_archive.npz", region, expires=5400)
    stage_b_checkpoint_url = presign_s3_put(bucket, f"{s3_prefix}/out/earth2_stage_b_archive.npz", region, expires=5400)
    bootstrap_url = stage_bootstrap_script(
        bucket,
        s3_prefix,
        region,
        code_url=code_url,
        params=params,
        input_urls=input_urls,
        upload_urls=upload_urls,
        archive_upload_url=archive_upload_url,
        stage_b_checkpoint_url=stage_b_checkpoint_url,
    )

    # Register temporary 24 GB VRAM job definition (8 vCPU, 24 GiB RAM forces g5.2xlarge / g6.2xlarge)
    container_props = {
        "image": image_uri,
        "user": "1001:1001",
        "privileged": False,
        "command": [
            "bash",
            "-lc",
            'python3 -c "import os, urllib.request; urllib.request.urlretrieve(os.environ[\'HONUA_BOOTSTRAP_URL\'], \'/tmp/bootstrap.sh\')" && bash /tmp/bootstrap.sh',
        ],
        "resourceRequirements": [
            {"type": "GPU", "value": "1"},
            {"type": "VCPU", "value": "8"},
            {"type": "MEMORY", "value": "28672"},
        ],
        "linuxParameters": {
            "sharedMemorySize": 8192,
        },
        "environment": [
            {"name": "AWS_EC2_METADATA_DISABLED", "value": "true"},
            {"name": "EARTH2STUDIO_DISABLE_RMM", "value": "1"},
            {"name": "EARTH2STUDIO_ARRAY_BACKEND", "value": "torch"},
            {"name": "HONUA_BOOTSTRAP_URL", "value": bootstrap_url},
        ],
    }

    print(f"[batch] Registering temporary job definition {TMP_JOB_DEF_NAME} ({image_uri})...", flush=True)
    reg = _aws_json(
        [
            "batch",
            "register-job-definition",
            "--region",
            region,
            "--job-definition-name",
            TMP_JOB_DEF_NAME,
            "--type",
            "container",
            "--platform-capabilities",
            "EC2",
            "--timeout",
            "attemptDurationSeconds=3600",
            "--retry-strategy",
            json.dumps(
                {
                    "attempts": 3,
                    "evaluateOnExit": [
                        {"onStatusReason": "Host EC2*", "action": "RETRY"},
                        {"onReason": "*", "action": "EXIT"},
                    ],
                }
            ),
            "--container-properties",
            json.dumps(container_props),
        ]
    )
    job_def_arn = reg["jobDefinitionArn"]
    print(f"[batch] Registered: {job_def_arn}", flush=True)

    try:
        sub = _aws_json(
            [
                "batch",
                "submit-job",
                "--region",
                region,
                "--job-name",
                run_id,
                "--job-queue",
                args.queue,
                "--job-definition",
                job_def_arn,
            ]
        )
        job_id = sub["jobId"]
        print(f"[batch] Submitted Job ID: {job_id} (queue={args.queue})", flush=True)

        last_status = ""
        log_stream = None
        next_token = None
        while True:
            desc = _aws_json(["batch", "describe-jobs", "--region", region, "--jobs", job_id])
            job = desc["jobs"][0]
            status = job["status"]
            if status != last_status:
                print(
                    f"[batch] [{datetime.now(timezone.utc).strftime('%H:%M:%SZ')}] status={status} "
                    f"reason={job.get('statusReason', '')}",
                    flush=True,
                )
                last_status = status

            ls = job.get("container", {}).get("logStreamName")
            if ls:
                log_stream = ls
                try:
                    log_args = [
                        "logs",
                        "get-log-events",
                        "--region",
                        region,
                        "--log-group-name",
                        "/aws/batch/job",
                        "--log-stream-name",
                        log_stream,
                        "--start-from-head",
                    ]
                    if next_token:
                        log_args += ["--next-token", next_token]
                    ev = _aws_json(log_args)
                    for item in ev.get("events", []):
                        print(f"  [gpu] {item['message']}", flush=True)
                    next_token = ev.get("nextForwardToken", next_token)
                except Exception:
                    pass

            if status in ("SUCCEEDED", "FAILED"):
                break
            time.sleep(10)

        started_ms = job.get("startedAt", 0)
        stopped_ms = job.get("stoppedAt", 0)
        wall_s = round((stopped_ms - started_ms) / 1000.0, 2) if started_ms and stopped_ms else None
        instance_type = resolve_instance_type_for_job(job, region)
        spot_hr = fetch_spot_price_usd(instance_type, region) if instance_type else None
        spot_cost = (
            round((wall_s / 3600.0) * spot_hr, 4) if (wall_s is not None and spot_hr is not None) else None
        )

        if status != "SUCCEEDED":
            print(f"[batch] ERROR: Job {job_id} FAILED: {job.get('statusReason', '')}", file=sys.stderr)
            return 1

        # Download outputs from S3 (plus optional replay archive if present)
        downloaded: list[str] = []
        for name in OUTPUT_ARTIFACTS:
            dst = out_dir / name
            key = f"{s3_prefix}/out/{name}"
            subprocess.run(
                ["aws", "s3", "cp", f"s3://{bucket}/{key}", str(dst), "--region", region, "--quiet"],
                check=True,
            )
            downloaded.append(str(dst))
        archive_dst = out_dir / "earth2_cascade_archive.npz"
        archive_chk = subprocess.run(
            [
                "aws",
                "s3",
                "cp",
                f"s3://{bucket}/{s3_prefix}/out/earth2_cascade_archive.npz",
                str(archive_dst),
                "--region",
                region,
                "--quiet",
            ],
            capture_output=True,
        )
        if archive_chk.returncode == 0:
            downloaded.append(str(archive_dst))

        meta = {
            "job_id": job_id,
            "run_id": run_id,
            "region": region,
            "queue": args.queue,
            "status": status,
            "log_stream": log_stream,
            "instance_type": instance_type,
            "spot_price_usd_hr": spot_hr,
            "wall_seconds": wall_s,
            "estimated_spot_cost_usd": spot_cost,
            "downloaded_artifacts": downloaded,
        }
        meta_path = out_dir / "batch_run_metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[batch] SUCCESS! Metadata written to {meta_path}", flush=True)
        print(json.dumps(meta, indent=2), flush=True)
        return 0
    finally:
        print(f"[batch] Cleaning up temporary job definition {job_def_arn}...", flush=True)
        subprocess.run(
            [
                "aws",
                "batch",
                "deregister-job-definition",
                "--region",
                region,
                "--job-definition",
                job_def_arn,
            ],
            check=False,
            capture_output=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
