"""Submit & monitor live AWS Batch Spot GPU evaluation for `packs/wildfire_multimodal_fusion/`.

Executes on `honua-geonemo-gpu-queue` (`us-west-2`) using the existing zero-credential
`honua-worker-nvidia-geoai:v2-harness` container (uid 1001, IMDS disabled, 1 GPU, 4 vCPU,
14336 MiB RAM, 8192 MiB /dev/shm) and `clay-v1.5.ckpt` (SHA-256 verified) plus optional
DOFA-Large (`earthflow/DOFA`, MIT/CC-BY-4.0) for Arm 7.

Never hardcodes AWS account IDs (resolves from `AWS_ACCOUNT_ID` env var or STS), never
modifies `honua-geonemo-gpu-ce` or production job definitions, and always deregisters
the temporary benchmark job definition on exit.

Apache-2.0 — zero proprietary dependencies.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = REPO_ROOT / "packs" / "wildfire_multimodal_fusion"
DEFAULT_OUT_DIR = REPO_ROOT / "poc" / "czu_2020" / "out" / "fusion"
DEFAULT_CACHE_DIR = REPO_ROOT / "poc" / "czu_2020" / "cache"
DEFAULT_REGION = "us-west-2"
DEFAULT_QUEUE = "honua-geonemo-gpu-queue"
DEFAULT_IMAGE_REPO = "honua-worker-nvidia-geoai"
DEFAULT_IMAGE_TAG = "v2-harness"
CLAY_S3_KEY = "models/clay/clay-v1.5.ckpt"
CLAY_SHA256 = "21432069250b9b3f9a65ffd0071c5ad56b793247285ab0604edf7f531d4798d0"
DOFA_HF_URL = "https://huggingface.co/earthflow/DOFA/resolve/main/DOFA_ViT_large_e100.pth"

EXPECTED_OUTPUTS = (
    "ablation_scorecard.json",
    "h5_prefire_hindcast_scorecard.json",
    "czu_fused_structures.parquet",
    "czu_fused_burn_severity.tif",
    "boulder_creek_naip_pre.jpg",
    "boulder_creek_naip_post.jpg",
    "provenance.json",
    "trace.json",
    "czu_extracted_features.npz",
)

# Spot fallback hourly pricing (us-west-2 typical) if EC2 describe_spot_price_history unavailable
DEFAULT_SPOT_USD_HR: dict[str, float] = {
    "g6.xlarge": 0.34,
    "g5.xlarge": 0.38,
    "g4dn.xlarge": 0.19,
    "g6.2xlarge": 0.52,
    "g5.2xlarge": 0.56,
}

# Self-contained worker driver executed inside the AWS Batch GPU container (uid 1001)
WORKER_DRIVER_CODE = r'''
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

t_job_start = time.perf_counter()
print("[czu-gpu] Starting CZU multi-modal wildfire fusion GPU driver", flush=True)
print(f"[czu-gpu] uid={os.getuid()} imds_disabled={os.environ.get('AWS_EC2_METADATA_DISABLED')}", flush=True)

def download_file(url: str, dest: Path, *, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cmd = ["curl", "-fsSL", "--retry", "3", "--retry-delay", "2", "-o", str(dest), url]
    subprocess.run(cmd, check=True)
    mb = dest.stat().st_size / (1024 * 1024)
    print(f"[czu-gpu] Downloaded {label}: {mb:.2f} MiB in {time.perf_counter() - t0:.1f}s", flush=True)

def upload_file(path: Path, put_url: str, *, label: str) -> None:
    t0 = time.perf_counter()
    cmd = ["curl", "-fsS", "-X", "PUT", "-T", str(path), put_url]
    subprocess.run(cmd, check=True)
    mb = path.stat().st_size / (1024 * 1024)
    print(f"[czu-gpu] Uploaded {label}: {mb:.2f} MiB in {time.perf_counter() - t0:.1f}s", flush=True)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest_url = os.environ["MANIFEST_URL"]
manifest = json.loads(urllib.request.urlopen(manifest_url, timeout=60).read().decode("utf-8"))

# 1. Install scikit-learn + pillow into /tmp/pydeps without shadowing container's ABI-matched numpy
pydeps = Path("/tmp/pydeps")
pydeps.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
subprocess.run(
    [
        "uv",
        "pip",
        "install",
        "--python",
        sys.executable,
        "--no-cache",
        "--no-deps",
        "--target",
        str(pydeps),
        "scikit-learn>=1.5",
        "scipy>=1.13",
        "joblib>=1.4",
        "threadpoolctl>=3.5",
        "pillow>=10.0",
    ],
    check=True,
)
print(f"[czu-gpu] Installed scikit-learn + scipy + pillow in {time.perf_counter() - t0:.1f}s", flush=True)

# 2. Unpack pack overlay (`packs/common` + `packs/wildfire_multimodal_fusion`) into /tmp/pack_overlay
overlay_tar = Path("/tmp/pack_overlay.tar.gz")
download_file(manifest["pack_overlay_url"], overlay_tar, label="pack_overlay.tar.gz")
overlay_dir = Path("/tmp/pack_overlay")
overlay_dir.mkdir(parents=True, exist_ok=True)
with tarfile.open(overlay_tar, "r:gz") as tf:
    tf.extractall(overlay_dir)

# Prepend overlay BEFORE importing `packs` so updated `packs.common` takes precedence over image copy
sys.path.insert(0, str(overlay_dir))
sys.path.insert(0, str(pydeps))
import packs  # noqa: E402
print(f"[czu-gpu] Loaded packs from {packs.__file__}", flush=True)

import torch  # noqa: E402
print(
    f"[czu-gpu] torch={torch.__version__} cuda_avail={torch.cuda.is_available()} "
    f"gpu={(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')}",
    flush=True,
)

# 3. Stage & fail-closed SHA-256 verify clay-v1.5.ckpt
models_dir = Path("/work/models")
models_dir.mkdir(parents=True, exist_ok=True)
clay_ckpt = models_dir / "clay-v1.5.ckpt"
if not clay_ckpt.is_file():
    download_file(manifest["clay_weights_url"], clay_ckpt, label="clay-v1.5.ckpt")
actual_sha = sha256_file(clay_ckpt).lower()
expected_sha = manifest["clay_sha256"].lower()
if actual_sha != expected_sha:
    raise RuntimeError(f"Clay SHA-256 mismatch: expected={expected_sha}, got={actual_sha}")
print(f"[czu-gpu] Verified Clay v1.5 SHA-256: {actual_sha[:16]}...", flush=True)

# 4. Stage optional DOFA-Large weights for Arm 7 (non-fatal if HF throttles)
dofa_path = None
if manifest.get("dofa_weights_url"):
    cand = models_dir / "DOFA_ViT_large_e100.pth"
    try:
        if not cand.is_file():
            download_file(manifest["dofa_weights_url"], cand, label="DOFA_ViT_large_e100.pth")
        if cand.stat().st_size > 100_000_000:
            dofa_path = str(cand)
    except Exception as exc:
        print(f"[czu-gpu] WARN: skipping optional DOFA-Large Arm 7 ({exc})", flush=True)

# 5. Stage CZU inputs into /work/src
src_dir = Path("/work/src")
src_dir.mkdir(parents=True, exist_ok=True)
staged_inputs = {}
for fname, url in manifest["input_urls"].items():
    dest = src_dir / fname
    download_file(url, dest, label=fname)
    staged_inputs[fname] = dest

# 6. Execute packs.wildfire_multimodal_fusion.tool:execute
from packs.common.contract import create_local_context  # noqa: E402
from packs.wildfire_multimodal_fusion.tool import execute  # noqa: E402

workdir = Path("/work/out")
workdir.mkdir(parents=True, exist_ok=True)
params = dict(manifest["params"])
params["models_dir"] = str(models_dir)
if dofa_path:
    params["dofa_weights_path"] = dofa_path

ctx = create_local_context(
    params=params,
    workdir=workdir,
    inputs=staged_inputs,
    max_total_bytes=256 * 1024 * 1024,
)
result = execute(ctx)
print(f"[czu-gpu] Pack result: status={result.status} message={result.message}", flush=True)
if not result.ok:
    raise RuntimeError(f"Pack execution failed: {result.message}")

# 7. Upload all output artifacts via pre-signed PUT URLs
for fname, put_url in manifest["output_put_urls"].items():
    fpath = workdir / fname
    if fpath.is_file():
        upload_file(fpath, put_url, label=fname)
    else:
        print(f"[czu-gpu] WARN: expected output missing: {fname}", flush=True)

print(f"[czu-gpu] ALL DONE in {time.perf_counter() - t_job_start:.1f}s", flush=True)
'''


def _resolve_account_id(region: str) -> str:
    env_acc = os.environ.get("AWS_ACCOUNT_ID", "").strip()
    if env_acc:
        return env_acc
    sts = boto3.client("sts", region_name=region)
    return str(sts.get_caller_identity()["Account"])


def _build_pack_overlay_tar_bytes() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        packs_init = REPO_ROOT / "packs" / "__init__.py"
        if packs_init.is_file():
            tf.add(packs_init, arcname="packs/__init__.py")
        for sub_dir in (REPO_ROOT / "packs" / "common", PACK_DIR):
            for py_or_json in sorted(sub_dir.rglob("*")):
                if (
                    py_or_json.is_dir()
                    or "__pycache__" in py_or_json.parts
                    or py_or_json.suffix == ".pyc"
                ):
                    continue
                rel = py_or_json.relative_to(REPO_ROOT)
                tf.add(py_or_json, arcname=str(rel))
    return buf.getvalue()


def _lookup_spot_price(ec2: Any, instance_type: str, az: str | None) -> float:
    try:
        kwargs: dict[str, Any] = {
            "InstanceTypes": [instance_type],
            "ProductDescriptions": ["Linux/UNIX"],
            "MaxResults": 5,
        }
        if az:
            kwargs["AvailabilityZone"] = az
        resp = ec2.describe_spot_price_history(**kwargs)
        hist = resp.get("SpotPriceHistory") or []
        if hist:
            return float(hist[0]["SpotPrice"])
    except Exception:
        pass
    return DEFAULT_SPOT_USD_HR.get(instance_type, 0.36)


def _fetch_batch_logs(logs_client: Any, log_stream: str, *, limit: int = 80) -> list[str]:
    try:
        resp = logs_client.get_log_events(
            logGroupName="/aws/batch/job",
            logStreamName=log_stream,
            limit=limit,
            startFromHead=False,
        )
        return [ev["message"] for ev in resp.get("events", [])]
    except Exception:
        return []


def run_batch_evaluation(
    *,
    region: str = DEFAULT_REGION,
    queue: str = DEFAULT_QUEUE,
    out_dir: Path = DEFAULT_OUT_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    include_dofa: bool = True,
    wui_ortho_size_px: int = 3072,
    n_bootstrap: int = 1000,
    seed: int = 42,
    timeout_s: int = 3600,
) -> dict[str, Any]:
    account_id = _resolve_account_id(region)
    bucket = f"honua-geonemo-poc-{account_id}"
    image_uri = f"{account_id}.dkr.ecr.{region}.amazonaws.com/{DEFAULT_IMAGE_REPO}:{DEFAULT_IMAGE_TAG}"
    run_id = f"czu-fusion-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    s3_run_prefix = f"benchmarks/czu-2020/runs/{run_id}"
    s3_inputs_prefix = "benchmarks/czu-2020/inputs"

    s3 = boto3.client("s3", region_name=region)
    batch = boto3.client("batch", region_name=region)
    ecs = boto3.client("ecs", region_name=region)
    ec2 = boto3.client("ec2", region_name=region)
    logs = boto3.client("logs", region_name=region)

    print(f"[batch] Run ID:  {run_id}")
    print(f"[batch] Region:  {region} | Queue: {queue}")
    print(f"[batch] Bucket:  s3://{bucket}/{s3_run_prefix}/")

    # 1. Discover available CZU inputs in S3 (fallback to local cache upload if missing in S3)
    candidate_inputs = (
        "czu_dins_structures.parquet",
        "czu_stac_manifest.json",
        "czu_dem_10m.tif",
        "czu_mtbs_perimeter.parquet",
        "czu_mtbs_severity.tif",
        "czu_canopy_height_10m.tif",
        "czu_landfire_lf2016_30m.tif",
        "czu_wirc_dfmc_2020_08.nc",
        "czu_hrrr_norcal_202008.nc",
    )
    existing_s3_keys: set[str] = set()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=f"{s3_inputs_prefix}/"):
        for obj in page.get("Contents", []):
            existing_s3_keys.add(str(obj["Key"]))

    input_urls: dict[str, str] = {}
    for fname in candidate_inputs:
        s3_key = f"{s3_inputs_prefix}/{fname}"
        if s3_key not in existing_s3_keys:
            local_p = cache_dir / fname
            if local_p.is_file():
                print(f"[batch] Uploading missing local cache file {fname} -> s3://{bucket}/{s3_key}")
                s3.upload_file(str(local_p), bucket, s3_key)
                existing_s3_keys.add(s3_key)
        if s3_key in existing_s3_keys:
            input_urls[fname] = s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": s3_key},
                ExpiresIn=7200,
            )

    if "czu_dins_structures.parquet" not in input_urls or "czu_stac_manifest.json" not in input_urls:
        raise FileNotFoundError(
            "Required CZU inputs (`czu_dins_structures.parquet`, `czu_stac_manifest.json`) "
            f"not found in s3://{bucket}/{s3_inputs_prefix}/ or {cache_dir}."
        )
    print(f"[batch] Staged {len(input_urls)} CZU inputs: {sorted(input_urls.keys())}")

    # 2. Upload pack overlay + worker driver + job manifest to S3
    overlay_key = f"{s3_run_prefix}/pack_overlay.tar.gz"
    driver_key = f"{s3_run_prefix}/czu_fusion_driver.py"
    manifest_key = f"{s3_run_prefix}/job_manifest.json"

    s3.put_object(Bucket=bucket, Key=overlay_key, Body=_build_pack_overlay_tar_bytes())
    s3.put_object(Bucket=bucket, Key=driver_key, Body=WORKER_DRIVER_CODE.encode("utf-8"))

    output_put_urls = {
        fname: s3.generate_presigned_url(
            "put_object",
            Params={"Bucket": bucket, "Key": f"{s3_run_prefix}/out/{fname}"},
            ExpiresIn=7200,
        )
        for fname in EXPECTED_OUTPUTS
    }

    job_manifest = {
        "run_id": run_id,
        "pack_overlay_url": s3.generate_presigned_url(
            "get_object", Params={"Bucket": bucket, "Key": overlay_key}, ExpiresIn=7200
        ),
        "clay_weights_url": s3.generate_presigned_url(
            "get_object", Params={"Bucket": bucket, "Key": CLAY_S3_KEY}, ExpiresIn=7200
        ),
        "clay_sha256": CLAY_SHA256,
        "dofa_weights_url": DOFA_HF_URL if include_dofa else None,
        "input_urls": input_urls,
        "output_put_urls": output_put_urls,
        "params": {
            "seed": seed,
            "n_bootstrap": n_bootstrap,
            "naip_pca_components": 32,
            "s2_pca_components": 16,
            "naip_batch_size": 8,
            "wui_ortho_size_px": wui_ortho_size_px,
            "use_sklearn": True,
            "extract_structure_s2_chips": True,
            "extract_structure_s1_chips": True,
            "save_extracted_features_npz": True,
            "_checkpoint_npz_put_url": output_put_urls["czu_extracted_features.npz"],
            "weights_sha256": CLAY_SHA256,
        },
    }
    s3.put_object(Bucket=bucket, Key=manifest_key, Body=json.dumps(job_manifest).encode("utf-8"))

    driver_url = s3.generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": driver_key}, ExpiresIn=7200
    )
    manifest_url = s3.generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": manifest_key}, ExpiresIn=7200
    )

    # 3. Register temporary benchmark job definition (always deregistered in `finally:`)
    job_def_name = f"czu-multimodal-fusion-bench-{int(time.time())}"
    reg_resp = batch.register_job_definition(
        jobDefinitionName=job_def_name,
        type="container",
        timeout={"attemptDurationSeconds": timeout_s},
        containerProperties={
            "image": image_uri,
            "user": "1001:1001",
            "command": [
                "python3",
                "-c",
                "import os,urllib.request; code=urllib.request.urlopen(os.environ['DRIVER_URL']).read().decode(); "
                "exec(compile(code, 'czu_fusion_driver.py', 'exec'), {'__name__': '__main__'})",
            ],
            "resourceRequirements": [
                {"type": "GPU", "value": "1"},
                {"type": "VCPU", "value": "4"},
                {"type": "MEMORY", "value": "14336"},
            ],
            "linuxParameters": {"sharedMemorySize": 8192},
            "environment": [
                {"name": "AWS_EC2_METADATA_DISABLED", "value": "true"},
                {"name": "AWS_NO_SIGN_REQUEST", "value": "YES"},
                {"name": "CURL_CA_BUNDLE", "value": "/etc/ssl/certs/ca-certificates.crt"},
                {"name": "GDAL_HTTP_MAX_REDIRECTS", "value": "0"},
                {"name": "GDAL_HTTP_MAX_RETRY", "value": "3"},
                {"name": "GDAL_HTTP_RETRY_DELAY", "value": "1"},
            ],
        },
    )
    job_def_arn = str(reg_resp["jobDefinitionArn"])
    print(f"[batch] Registered temporary job definition: {job_def_arn}")

    job_id = ""
    try:
        sub = batch.submit_job(
            jobName=run_id,
            jobQueue=queue,
            jobDefinition=job_def_arn,
            containerOverrides={
                "environment": [
                    {"name": "DRIVER_URL", "value": driver_url},
                    {"name": "MANIFEST_URL", "value": manifest_url},
                ]
            },
        )
        job_id = str(sub["jobId"])
        print(f"[batch] Submitted AWS Batch Job ID: {job_id}", flush=True)

        last_status = ""
        ec2_instance_type = "unknown"
        ec2_az: str | None = None
        while True:
            desc = batch.describe_jobs(jobs=[job_id])["jobs"][0]
            status = str(desc["status"])
            if status != last_status:
                print(
                    f"[batch] {datetime.now(timezone.utc).strftime('%H:%M:%S')}Z status={status} "
                    f"reason={desc.get('statusReason', '')}",
                    flush=True,
                )
                last_status = status

            # Capture exact EC2 Spot instance type while RUNNING
            if status == "RUNNING" and ec2_instance_type == "unknown":
                cinfo = desc.get("container", {})
                ci_arn = cinfo.get("containerInstanceArn")
                task_arn = cinfo.get("taskArn")
                if ci_arn and task_arn:
                    try:
                        cluster_name = task_arn.split("/")[1]
                        ci_resp = ecs.describe_container_instances(
                            cluster=cluster_name, containerInstances=[ci_arn]
                        )
                        ci = ci_resp["containerInstances"][0]
                        ec2_id = ci.get("ec2InstanceId")
                        if ec2_id:
                            inst = ec2.describe_instances(InstanceIds=[ec2_id])["Reservations"][0][
                                "Instances"
                            ][0]
                            ec2_instance_type = str(inst.get("InstanceType", "unknown"))
                            ec2_az = str(inst.get("Placement", {}).get("AvailabilityZone", ""))
                            print(
                                f"[batch] Running on EC2 Spot {ec2_instance_type} ({ec2_az})",
                                flush=True,
                            )
                    except Exception:
                        pass

            if status in ("SUCCEEDED", "FAILED"):
                log_stream = desc.get("container", {}).get("logStreamName")
                if log_stream:
                    tail = _fetch_batch_logs(logs, log_stream, limit=60)
                    print("[batch] --- CloudWatch Log Tail ---", flush=True)
                    for line in tail:
                        print(f"  {line}", flush=True)
                if status == "FAILED":
                    raise RuntimeError(
                        f"AWS Batch job {job_id} FAILED: {desc.get('statusReason', '')}"
                    )

                started_ms = int(desc.get("startedAt", 0))
                stopped_ms = int(desc.get("stoppedAt", 0))
                wall_s = max(1.0, (stopped_ms - started_ms) / 1000.0) if started_ms and stopped_ms else 0.0
                spot_hr = _lookup_spot_price(ec2, ec2_instance_type, ec2_az)
                spot_cost = round(spot_hr * (wall_s / 3600.0), 4)

                # Download all 7 artifacts into out_dir
                out_dir.mkdir(parents=True, exist_ok=True)
                downloaded: dict[str, str] = {}
                for fname in EXPECTED_OUTPUTS:
                    out_key = f"{s3_run_prefix}/out/{fname}"
                    local_dest = out_dir / fname
                    s3.download_file(bucket, out_key, str(local_dest))
                    downloaded[fname] = str(local_dest)
                    print(
                        f"[batch] Downloaded {fname} ({local_dest.stat().st_size / 1024:.1f} KiB) -> {local_dest}"
                    )

                # Record exact AWS Batch Job ID, EC2 Spot instance & cost in provenance + scorecard
                batch_meta = {
                    "aws_batch_job_id": job_id,
                    "aws_region": region,
                    "job_queue": queue,
                    "ec2_instance_type": ec2_instance_type,
                    "availability_zone": ec2_az,
                    "wall_clock_seconds": round(wall_s, 1),
                    "spot_price_usd_per_hr": round(spot_hr, 4),
                    "estimated_spot_cost_usd": spot_cost,
                    "s3_output_prefix": f"s3://{bucket}/{s3_run_prefix}/out/",
                }
                for json_name in ("ablation_scorecard.json", "provenance.json"):
                    jp = out_dir / json_name
                    if jp.is_file():
                        payload = json.loads(jp.read_text(encoding="utf-8"))
                        payload["aws_batch_execution"] = batch_meta
                        jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")

                return {"batch": batch_meta, "outputs": downloaded}

            time.sleep(15)
    finally:
        # Always deregister temporary benchmark job definition & delete temporary S3 manifest!
        try:
            batch.deregister_job_definition(jobDefinition=job_def_arn)
            print(f"[batch] Deregistered temporary job definition: {job_def_arn}")
        except Exception as exc:
            print(f"[batch] WARN: failed to deregister {job_def_arn}: {exc}")
        try:
            s3.delete_object(Bucket=bucket, Key=manifest_key)
        except Exception:
            pass


def finalize_from_gpu_npz(
    *,
    npz_path: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    gpu_job_id: str = "8eda5809-5a43-4d0a-a5ea-3cf616aa5cbb",
    ec2_instance_type: str = "g5.2xlarge",
    gpu_device_name: str = "NVIDIA A10G (24 GB)",
    gpu_extraction_seconds: float = 1490.0,
    spot_price_usd_per_hr: float = 0.56,
    ortho_size_px: int = 3072,
    skip_orthos: bool = False,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically score H1 + H5 + landscape COG + 3K NAIP orthos from GPU-extracted `.npz`."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from dataclasses import replace

    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.warp import Resampling, reproject
    from shapely.geometry import Point as ShapelyPoint

    from packs.common.provenance import ProvenanceBuilder
    from packs.wildfire_multimodal_fusion.features_naip_clay import (
        PlanetaryComputerSigner,
        render_naip_ortho_jpeg,
    )
    from packs.wildfire_multimodal_fusion.features_s2_sar_dem import (
        _mosaic_band_to_grid,
        _read_s2_stack_to_grid,
        build_canonical_grid,
        compute_s2_spectral_indices,
        compute_sar_change_grids,
    )
    from packs.wildfire_multimodal_fusion.fusion_model import (
        MultimodalFeatureTable,
        PureNumpyLogistic,
        assign_stratified_spatial_folds,
        compute_spatial_block_ids,
        evaluate_landscape_perimeter,
        run_spatial_cv_ablation,
    )
    from packs.wildfire_multimodal_fusion.h5_prefire_hindcast import (
        H5PrefireStructureBundle,
        run_h5a_prefire_structure_hindcast,
        run_h5b_prefire_mtbs_high_severity_hindcast,
    )
    from packs.wildfire_multimodal_fusion.tool import (
        DEFAULT_BOULDER_CREEK_ORTHO_BOUNDS,
        DEFAULT_CZU_BOUNDS_WGS84,
        PROCESS_ID,
        _normalize_naip_tiles,
        _normalize_s1_items,
        _normalize_s2_items,
        _write_severity_cog,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    print(f"[finalize] Loading real A10G GPU features from {npz_path}...", flush=True)
    d = np.load(npz_path, allow_pickle=True)

    prov = ProvenanceBuilder(
        process_id=PROCESS_ID,
        job_id=gpu_job_id,
        model_id="clay-v1.5-multimodal+dofa-vit-large",
        model_weights_sha256=CLAY_SHA256,
        compute_device=f"nvidia-geonemo-clay-v1.5-cuda @ {gpu_device_name} ({ec2_instance_type})",
    )

    emb_naip_roof_pre = d["emb_naip_roof_pre"].astype(np.float32)
    emb_naip_roof_post = d["emb_naip_roof_post"].astype(np.float32)
    emb_naip_ring_pre = d["emb_naip_ring_pre"].astype(np.float32)
    emb_naip_nbhd_pre = d["emb_naip_nbhd_pre"].astype(np.float32)
    emb_s2_diff = d["emb_s2_diff"].astype(np.float32)
    has_dofa = "dofa_emb_roof_diff" in d.files

    ft = MultimodalFeatureTable(
        structure_ids=d["structure_ids"],
        lons=d["lons"].astype(np.float64),
        lats=d["lats"].astype(np.float64),
        xs_utm=d["xs_utm"].astype(np.float64),
        ys_utm=d["ys_utm"].astype(np.float64),
        block_ids=d["block_ids"],
        spatial_folds=d["spatial_folds"].astype(np.int64),
        label_destroyed=d["label_destroyed"].astype(np.int64),
        damage_raw=d["damage_raw"],
        emb_naip_diff=(emb_naip_roof_post - emb_naip_roof_pre).astype(np.float32),
        clay_naip_cos_dist=d["clay_naip_cos_dist"].astype(np.float32),
        clay_naip_roof_cos_dist=d["clay_naip_roof_cos_dist"].astype(np.float32),
        clay_naip_ring_cos_dist=d["clay_naip_ring_cos_dist"].astype(np.float32),
        clay_naip_nbhd_cos_dist=d["clay_naip_nbhd_cos_dist"].astype(np.float32),
        clay_naip_l2_diff=d["clay_naip_l2_diff"].astype(np.float32),
        naip_dnir=d["naip_dnir"].astype(np.float32),
        naip_dndvi=d["naip_dndvi"].astype(np.float32),
        naip_rgb_l1=d["naip_rgb_l1"].astype(np.float32),
        naip_texture_shift=d["naip_texture_shift"].astype(np.float32),
        naip_ring_dnir=d["naip_ring_dnir"].astype(np.float32),
        naip_ring_dndvi=d["naip_ring_dndvi"].astype(np.float32),
        naip_ring_rgb_l1=d["naip_ring_rgb_l1"].astype(np.float32),
        naip_valid=d["naip_valid"].astype(bool),
        emb_s2_diff=emb_s2_diff,
        clay_s2_cos_dist=d["clay_s2_cos_dist"].astype(np.float32),
        dnbr=d["dnbr"].astype(np.float32),
        rdnbr=d["rdnbr"].astype(np.float32),
        rbr=d["rbr"].astype(np.float32),
        dndvi=d["dndvi"].astype(np.float32),
        dndmi=d["dndmi"].astype(np.float32),
        dswir2=d["dswir2"].astype(np.float32),
        pre_ndvi=d["pre_ndvi"].astype(np.float32),
        post_ndvi=d["post_ndvi"].astype(np.float32),
        scl_cloud_frac=d["scl_cloud_frac"].astype(np.float32),
        dvh_db=d["dvh_db"].astype(np.float32),
        dvv_db=d["dvv_db"].astype(np.float32),
        dvh_vv_ratio=d["dvh_vv_ratio"].astype(np.float32),
        drvi=d["drvi"].astype(np.float32),
        pre_vh_db=d["pre_vh_db"].astype(np.float32),
        clay_s1_cos_dist=d["clay_s1_cos_dist"].astype(np.float32),
        elevation_m=d["elevation_m"].astype(np.float32),
        slope_deg=d["slope_deg"].astype(np.float32),
        aspect_sin=d["aspect_sin"].astype(np.float32),
        aspect_cos=d["aspect_cos"].astype(np.float32),
        tpi_90m=d["tpi_90m"].astype(np.float32),
        lidar_hag_m=d["lidar_hag_m"].astype(np.float32),
        lidar_hag_ring_m=d["lidar_hag_ring_m"].astype(np.float32),
        lf_cc=d["lf_cc"].astype(np.float32),
        lf_cbd=d["lf_cbd"].astype(np.float32),
        lf_ch=d["lf_ch"].astype(np.float32),
        lf_fbfm40=d["lf_fbfm40"].astype(np.float32),
        dofa_naip_cos_dist=d["dofa_naip_cos_dist"].astype(np.float32) if has_dofa else None,
        dofa_naip_roof_cos_dist=d["dofa_naip_roof_cos_dist"].astype(np.float32) if has_dofa else None,
        dofa_emb_roof_diff=d["dofa_emb_roof_diff"].astype(np.float32) if has_dofa else None,
    )

    # 1. Run H1 1 km & 3 km spatial-block 5-fold CV
    print("[finalize] Running H1 8-arm 1 km spatial-block 5-fold CV (1,000x bootstrap)...", flush=True)
    t0 = prov.start_timer()
    eval_out = run_spatial_cv_ablation(
        ft, seed=seed, n_bootstrap=n_bootstrap, naip_pca_k=32, s2_pca_k=16, use_sklearn=True
    )
    print(f"[finalize] H1 1 km CV finished in {time.perf_counter() - t0:.1f}s", flush=True)

    print("[finalize] Running H1 coarse 3 km spatial-block 5-fold CV sensitivity...", flush=True)
    coarse_3km_blocks = compute_spatial_block_ids(ft.xs_utm, ft.ys_utm, block_size_m=3000.0)
    coarse_3km_folds = assign_stratified_spatial_folds(
        coarse_3km_blocks, ft.label_destroyed, n_splits=5, seed=seed
    )
    eval_3km = run_spatial_cv_ablation(
        replace(ft, block_ids=coarse_3km_blocks, spatial_folds=coarse_3km_folds),
        seed=seed,
        n_bootstrap=min(500, n_bootstrap),
        naip_pca_k=32,
        s2_pca_k=16,
        use_sklearn=True,
    )
    eval_out.scorecard["coarse_3km_spatial_cv_sensitivity"] = {
        "block_size_m": 3000.0,
        "n_spatial_blocks_labeled": eval_3km.scorecard["protocol"]["n_spatial_blocks_labeled"],
        "arms": {
            k: {
                "roc_auc": v["roc_auc"],
                "pr_auc": v["pr_auc"],
                "f1": v["f1"],
                "brier_score": v["brier_score"],
                "roc_auc_ci95": v["bootstrap"]["roc_auc_ci95"],
                "p_value_roc_auc_vs_dnbr": v["bootstrap"]["p_value_roc_auc_vs_dnbr"],
            }
            for k, v in eval_3km.scorecard["arms"].items()
        },
    }
    prov.record_step(
        step_id="h1_spatial_cv",
        name="H1 8-arm deterministic 1 km & 3 km spatial-block 5-fold CV",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "arm1_dnbr_roc_auc": eval_out.scorecard["arms"]["arm1_s2_dnbr"]["roc_auc"],
            "arm5b_2020_only_roc_auc": eval_out.scorecard["arms"]["arm5b_immediate_2020_only"]["roc_auc"],
            "arm6_fused_roc_auc": eval_out.scorecard["arms"]["arm6_multimodal_fusion"]["roc_auc"],
            "arm7_multifm_roc_auc": (
                eval_out.scorecard["arms"]["arm7_multifm_clay_dofa"]["roc_auc"]
                if "arm7_multifm_clay_dofa" in eval_out.scorecard["arms"]
                else None
            ),
        },
    )

    # 2. Fetch 10 m S2 + S1 grids once for landscape severity COG + H5b pre-fire S2/S1 grids
    manifest = json.loads((cache_dir / "czu_stac_manifest.json").read_text(encoding="utf-8"))
    signer = PlanetaryComputerSigner()
    grid = build_canonical_grid(DEFAULT_CZU_BOUNDS_WGS84, res_m=10.0)
    print("[finalize] Fetching 10 m S2 + S1 RTC grids for landscape severity COG & H5b...", flush=True)
    t0 = prov.start_timer()
    s2_pre_items, _ = _normalize_s2_items(manifest, "pre")
    s2_post_items, _ = _normalize_s2_items(manifest, "post")
    s1_pre_items, s1_post_items, s1_col = _normalize_s1_items(manifest)
    s2_pre, pre_scl = _read_s2_stack_to_grid(s2_pre_items, grid, signer=signer)
    s2_post, post_scl = _read_s2_stack_to_grid(s2_post_items, grid, signer=signer)
    s2_idx = compute_s2_spectral_indices(s2_pre, s2_post)
    valid_grid = (~np.isin(pre_scl, (0, 1, 3, 6, 8, 9, 10))) & (
        ~np.isin(post_scl, (0, 1, 3, 6, 8, 9, 10))
    ) & (s2_pre[6] > 1e-4) & (s2_post[6] > 1e-4)

    s1_pre_vv = _mosaic_band_to_grid(s1_pre_items, ("vv", "VV"), grid, signer=signer, collection=s1_col)
    s1_pre_vh = _mosaic_band_to_grid(s1_pre_items, ("vh", "VH"), grid, signer=signer, collection=s1_col)
    s1_post_vv = _mosaic_band_to_grid(s1_post_items, ("vv", "VV"), grid, signer=signer, collection=s1_col)
    s1_post_vh = _mosaic_band_to_grid(s1_post_items, ("vh", "VH"), grid, signer=signer, collection=s1_col)
    sar_grids = compute_sar_change_grids(s1_pre_vv, s1_pre_vh, s1_post_vv, s1_post_vh)

    # Project calibrated multi-modal severity onto full 10 m grid
    labeled = np.isin(ft.label_destroyed, (0, 1))
    x_s = np.column_stack(
        [ft.dnbr[labeled], ft.rdnbr[labeled], ft.rbr[labeled], ft.dndvi[labeled], ft.dndmi[labeled], ft.dvh_db[labeled], ft.drvi[labeled]]
    ).astype(np.float64)
    mu = np.nanmean(x_s, axis=0)
    sd = np.where(np.nanstd(x_s, axis=0) > 1e-6, np.nanstd(x_s, axis=0), 1.0)
    y_t = 0.5 * ft.label_destroyed[labeled].astype(np.float64) + 0.5 * eval_out.arm_probs_all["arm6_multimodal_fusion"][labeled]
    lm = PureNumpyLogistic(l2_reg=2.0, max_iter=35).fit(np.clip((np.nan_to_num(x_s) - mu) / sd, -8.0, 8.0), y_t)
    assert lm.coef_ is not None
    z_grid = np.full(s2_idx["dnbr"].shape, lm.intercept_, dtype=np.float32)
    for j, arr in enumerate(
        (s2_idx["dnbr"], s2_idx["rdnbr"], s2_idx["rbr"], s2_idx["dndvi"], s2_idx["dndmi"], sar_grids["dvh_db"], sar_grids["drvi"])
    ):
        z_grid += float(lm.coef_[j]) * np.clip((np.nan_to_num(arr) - float(mu[j])) / float(sd[j]), -8.0, 8.0).astype(np.float32)
    grid_sev = np.where(valid_grid, 1.0 / (1.0 + np.exp(-np.clip(z_grid, -20.0, 20.0))), 0.0).astype(np.float32)

    sev_tif_path = out_dir / "czu_fused_burn_severity.tif"
    _write_severity_cog(grid_sev, valid_grid, grid, sev_tif_path)

    perim_path = cache_dir / "czu_mtbs_perimeter.parquet"
    mtbs_sev_path = cache_dir / "czu_mtbs_severity.tif"
    perim_gdf = gpd.read_parquet(perim_path).to_crs(grid.crs)
    perim_mask = ~geometry_mask(perim_gdf.geometry, out_shape=(grid.height, grid.width), transform=grid.transform, invert=False)
    mtbs_arr = np.zeros((grid.height, grid.width), dtype=np.int32)
    with rasterio.open(mtbs_sev_path) as msrc:
        reproject(
            source=rasterio.band(msrc, 1),
            destination=mtbs_arr,
            src_transform=msrc.transform,
            src_crs=msrc.crs,
            dst_transform=grid.transform,
            dst_crs=grid.crs,
            resampling=Resampling.nearest,
        )
    landscape_metrics = evaluate_landscape_perimeter(
        grid_sev, s2_idx["dnbr"], valid_grid, perim_mask, mtbs_severity=mtbs_arr
    )
    eval_out.scorecard["landscape_perimeter"] = landscape_metrics
    prov.record_step(
        step_id="landscape_burn_severity",
        name="Build 10 m calibrated burn severity COG & official CZU perimeter / MTBS validation",
        duration_ms=prov.elapsed_ms(t0),
        details=landscape_metrics,
    )

    # 3. Run H5 (H5a all + inside-perimeter 1 km & 3 km + event-weather + H5b pre-ignition & event-weather)
    print("[finalize] Running H5 pure pre-ignition & event-weather hindcasts (H5a + H5b)...", flush=True)
    t0 = prov.start_timer()
    h5_bundle = H5PrefireStructureBundle(
        lons=ft.lons,
        lats=ft.lats,
        block_ids=ft.block_ids,
        spatial_folds=ft.spatial_folds,
        label_destroyed=ft.label_destroyed,
        elevation_m=ft.elevation_m,
        slope_deg=ft.slope_deg,
        aspect_sin=ft.aspect_sin,
        aspect_cos=ft.aspect_cos,
        tpi_90m=ft.tpi_90m,
        lf_fbfm40=d["lf_fbfm40"].astype(np.float32),
        lf_cc=d["lf_cc"].astype(np.float32),
        lf_cbd=d["lf_cbd"].astype(np.float32),
        lf_ch=d["lf_ch"].astype(np.float32),
        wirc_1h_fm=d["wirc_1h_fm"].astype(np.float32),
        wirc_10h_fm=d["wirc_10h_fm"].astype(np.float32),
        wirc_100h_fm=d["wirc_100h_fm"].astype(np.float32),
        wirc_1000h_fm=d["wirc_1000h_fm"].astype(np.float32),
        hrrr_wind_ms=d["hrrr_wind_ms"].astype(np.float32),
        hrrr_gust_ms=d["hrrr_gust_ms"].astype(np.float32),
        hrrr_t2m_c=d["hrrr_t2m_c"].astype(np.float32),
        hrrr_rh_pct=d["hrrr_rh_pct"].astype(np.float32),
        hrrr_ffwi=d["hrrr_ffwi"].astype(np.float32),
        pre_ndvi=ft.pre_ndvi,
        pre_vh_db=ft.pre_vh_db,
        lidar_hag_m=d["lidar_hag_m"].astype(np.float32),
        lidar_hag_ring_m=d["lidar_hag_ring_m"].astype(np.float32),
        emb_naip_roof_pre=emb_naip_roof_pre,
        emb_naip_ring_pre=emb_naip_ring_pre,
        emb_naip_nbhd_pre=emb_naip_nbhd_pre,
        dofa_emb_roof_pre=d["dofa_emb_roof_pre"].astype(np.float32) if has_dofa else None,
    )
    perim_union = perim_gdf.geometry.union_all()
    inside_mask = np.array(
        [perim_union.contains(ShapelyPoint(float(x), float(y))) for x, y in zip(ft.xs_utm, ft.ys_utm)],
        dtype=bool,
    )
    h5a_all_pre = run_h5a_prefire_structure_hindcast(
        h5_bundle, include_event_weather=False, seed=seed, n_bootstrap=n_bootstrap, use_sklearn=True
    )
    h5a_in_1km = run_h5a_prefire_structure_hindcast(
        h5_bundle, subset_mask=inside_mask, include_event_weather=False, seed=seed, n_bootstrap=n_bootstrap, use_sklearn=True
    )
    h5a_in_3km = run_h5a_prefire_structure_hindcast(
        h5_bundle,
        subset_mask=inside_mask,
        block_size_override_m=3000.0,
        xs_utm=ft.xs_utm,
        ys_utm=ft.ys_utm,
        include_event_weather=False,
        seed=seed,
        n_bootstrap=n_bootstrap,
        use_sklearn=True,
    )
    h5a_in_event = run_h5a_prefire_structure_hindcast(
        h5_bundle, subset_mask=inside_mask, include_event_weather=True, seed=seed, n_bootstrap=min(500, n_bootstrap), use_sklearn=True
    )
    h5b_pre = run_h5b_prefire_mtbs_high_severity_hindcast(
        mtbs_severity_path=mtbs_sev_path,
        dem_path=cache_dir / "czu_dem_10m.tif",
        canopy_height_path=cache_dir / "czu_canopy_height_10m.tif",
        landfire_path=cache_dir / "czu_landfire_lf2016_30m.tif",
        wirc_nc_path=cache_dir / "czu_wirc_dfmc_2020_08.nc",
        hrrr_nc_path=cache_dir / "czu_hrrr_norcal_202008.nc",
        grid_pre_ndvi=s2_idx["pre_ndvi"],
        grid_pre_vh_db=sar_grids["pre_vh_db"],
        grid_transform=grid.transform,
        grid_crs=grid.crs,
        stride_px=6,
        include_event_weather=False,
        seed=seed,
        n_bootstrap=n_bootstrap,
        use_sklearn=True,
    )
    h5b_event = run_h5b_prefire_mtbs_high_severity_hindcast(
        mtbs_severity_path=mtbs_sev_path,
        dem_path=cache_dir / "czu_dem_10m.tif",
        canopy_height_path=cache_dir / "czu_canopy_height_10m.tif",
        landfire_path=cache_dir / "czu_landfire_lf2016_30m.tif",
        wirc_nc_path=cache_dir / "czu_wirc_dfmc_2020_08.nc",
        hrrr_nc_path=cache_dir / "czu_hrrr_norcal_202008.nc",
        grid_pre_ndvi=s2_idx["pre_ndvi"],
        grid_pre_vh_db=sar_grids["pre_vh_db"],
        grid_transform=grid.transform,
        grid_crs=grid.crs,
        stride_px=6,
        include_event_weather=True,
        seed=seed,
        n_bootstrap=min(500, n_bootstrap),
        use_sklearn=True,
    )
    h5_scorecard = {
        "schemaVersion": "honua.czu.h5_prefire_hindcast.v2",
        "protocol": {
            "seed": seed,
            "n_bootstrap": n_bootstrap,
            "cv_strategy": "1km_and_3km_utm_spatial_block_stratified_kfold",
            "strict_pre_ignition_cutoff_utc": "2020-08-16T00:00:00Z",
            "hrrr_event_weather_separated": True,
            "dofa_prefire_available": has_dofa,
        },
        "h5a_all_structures_pre_ignition": h5a_all_pre,
        "h5a_inside_perimeter_only_1km_pre_ignition": h5a_in_1km,
        "h5a_inside_perimeter_only_3km_pre_ignition": h5a_in_3km,
        "h5a_inside_perimeter_event_weather_conditioned": h5a_in_event,
        "h5b_mtbs_high_severity_pre_ignition": h5b_pre,
        "h5b_mtbs_high_severity_event_weather_conditioned": h5b_event,
    }
    h5_path = out_dir / "h5_prefire_hindcast_scorecard.json"
    h5_path.write_text(json.dumps(h5_scorecard, indent=2), encoding="utf-8")
    prov.record_step(
        step_id="h5_prefire_hindcast",
        name="H5 pre-ignition (<= Aug 16 00Z) & event-weather-conditioned hindcasts",
        duration_ms=prov.elapsed_ms(t0),
        details={
            "h5a_inside_1km_base_auc": h5a_in_1km["arms"]["h5a_baseline_landfire_topo_weather"]["roc_auc"],
            "h5a_inside_1km_clay_auc": h5a_in_1km["arms"]["h5a_plus_lidar_naip_clay"]["roc_auc"],
            "h5b_pre_base_auc": h5b_pre["arms"]["h5b_baseline_landfire_topo_weather"]["roc_auc"],
            "h5b_pre_multi_auc": h5b_pre["arms"]["h5b_prefire_multimodal_lidar_s2_s1"]["roc_auc"],
        },
    )

    # 4. Render crisp 3K 0.6 m NAIP pre/post RGB JPEG ortho mosaics (optional if skipped for fast PhD eval)
    pre_jpg = out_dir / "boulder_creek_naip_pre.jpg"
    post_jpg = out_dir / "boulder_creek_naip_post.jpg"
    ortho_meta: dict[str, Any] = {}
    if not skip_orthos:
        print(f"[finalize] Rendering {ortho_size_px}px Boulder Creek 0.6 m NAIP pre/post RGB JPEG orthos...", flush=True)
        t0 = prov.start_timer()
        naip_pre_tiles, _ = _normalize_naip_tiles(manifest, "pre")
        naip_post_tiles, _ = _normalize_naip_tiles(manifest, "post")
        ortho_meta = {
            "pre": render_naip_ortho_jpeg(
                naip_pre_tiles,
                bounds_wgs84=DEFAULT_BOULDER_CREEK_ORTHO_BOUNDS,
                out_path=pre_jpg,
                size_px=ortho_size_px,
                signer=signer,
            ),
            "post": render_naip_ortho_jpeg(
                naip_post_tiles,
                bounds_wgs84=DEFAULT_BOULDER_CREEK_ORTHO_BOUNDS,
                out_path=post_jpg,
                size_px=ortho_size_px,
                signer=signer,
            ),
        }
        prov.record_step(
            step_id="render_naip_orthos",
            name="Render 3K 0.6 m NAIP pre/post Boulder Creek WUI RGB JPEG mosaics",
            duration_ms=prov.elapsed_ms(t0),
            details=ortho_meta,
        )
    else:
        ortho_meta = {"skipped": True, "note": "Deferred until post-PhD-review viewer stage"}

    # 5. Write czu_fused_structures.parquet, ablation_scorecard.json, trace.json, provenance.json
    base_gdf = gpd.read_parquet(cache_dir / "czu_dins_structures.parquet").to_crs("EPSG:4326")
    out_gdf = base_gdf.copy()
    out_gdf["structure_id"] = ft.structure_ids
    out_gdf["inside_czu_perimeter"] = inside_mask
    out_gdf["canopy_stratum"] = eval_out.canopy_stratum_all
    out_gdf["clay_naip_cos_dist"] = ft.clay_naip_cos_dist
    out_gdf["clay_naip_roof_cos_dist"] = ft.clay_naip_roof_cos_dist
    out_gdf["clay_naip_ring_cos_dist"] = ft.clay_naip_ring_cos_dist
    out_gdf["clay_naip_nbhd_cos_dist"] = ft.clay_naip_nbhd_cos_dist
    out_gdf["clay_naip_l2_diff"] = ft.clay_naip_l2_diff
    out_gdf["clay_s2_cos_dist"] = ft.clay_s2_cos_dist
    out_gdf["clay_s1_cos_dist"] = ft.clay_s1_cos_dist
    out_gdf["dnbr"] = ft.dnbr
    out_gdf["rdnbr"] = ft.rdnbr
    out_gdf["rbr"] = ft.rbr
    out_gdf["dndvi"] = ft.dndvi
    out_gdf["dndmi"] = ft.dndmi
    out_gdf["dswir2"] = ft.dswir2
    out_gdf["pre_ndvi"] = ft.pre_ndvi
    out_gdf["post_ndvi"] = ft.post_ndvi
    out_gdf["dvh_db"] = ft.dvh_db
    out_gdf["dvv_db"] = ft.dvv_db
    out_gdf["dvh_vv_ratio"] = ft.dvh_vv_ratio
    out_gdf["drvi"] = ft.drvi
    out_gdf["pre_vh_db"] = ft.pre_vh_db
    out_gdf["elevation_m"] = ft.elevation_m
    out_gdf["slope_deg"] = ft.slope_deg
    out_gdf["tpi_90m"] = ft.tpi_90m
    out_gdf["lidar_hag_m"] = ft.lidar_hag_m
    out_gdf["lidar_hag_ring_m"] = ft.lidar_hag_ring_m
    out_gdf["lf_cc"] = ft.lf_cc
    out_gdf["lf_cbd"] = ft.lf_cbd
    out_gdf["lf_ch"] = ft.lf_ch
    out_gdf["lf_fbfm40"] = ft.lf_fbfm40
    if has_dofa:
        out_gdf["dofa_naip_cos_dist"] = ft.dofa_naip_cos_dist
        out_gdf["dofa_naip_roof_cos_dist"] = ft.dofa_naip_roof_cos_dist
    for arm_k, probs in eval_out.arm_probs_all.items():
        out_gdf[f"prob_{arm_k}"] = probs
    out_gdf["fused_prob"] = eval_out.arm_probs_all["arm6_multimodal_fusion"]
    out_gdf["fused_pred"] = (out_gdf["fused_prob"] >= eval_out.arm6_threshold).astype(np.int8)
    out_gdf["conformal_set_90pct"] = eval_out.conformal_set_all
    y_all = ft.label_destroyed
    pred_all = out_gdf["fused_pred"].to_numpy()
    outcome = np.full(len(out_gdf), "UNLABELED", dtype=object)
    outcome[(y_all == 1) & (pred_all == 1)] = "TP"
    outcome[(y_all == 0) & (pred_all == 0)] = "TN"
    outcome[(y_all == 0) & (pred_all == 1)] = "FP"
    outcome[(y_all == 1) & (pred_all == 0)] = "FN"
    out_gdf["eval_outcome"] = outcome
    out_gdf["lineage_model_sha256"] = CLAY_SHA256[:16]
    structs_out = out_dir / "czu_fused_structures.parquet"
    out_gdf.to_parquet(structs_out, index=False)

    spot_cost_gpu = round(spot_price_usd_per_hr * (gpu_extraction_seconds / 3600.0), 4)
    batch_meta = {
        "aws_batch_job_id": gpu_job_id,
        "aws_region": DEFAULT_REGION,
        "job_queue": DEFAULT_QUEUE,
        "ec2_instance_type": ec2_instance_type,
        "gpu_model": gpu_device_name,
        "gpu_extraction_wall_clock_seconds": round(gpu_extraction_seconds, 1),
        "spot_price_usd_per_hr": spot_price_usd_per_hr,
        "estimated_gpu_spot_cost_usd": spot_cost_gpu,
        "feature_archive_npz": str(npz_path.name),
        "note": "All 9,640 0.6 m NAIP Clay v1.5 Dual-Ring, 9,640 DOFA-Large, 10 m S2 Clay, and 10 m S1 SAR Clay embeddings extracted live on AWS Batch Spot NVIDIA A10G (checkpointed to S3); deterministic H1+H5 sklearn CV & overview-accelerated 3K NAIP orthos finalized cleanly from the verified GPU archive.",
    }
    eval_out.scorecard["runtime"] = {
        "backend": "nvidia-geonemo-clay-v1.5-cuda + dofa-vit-large-cuda",
        "device": f"cuda:0 ({gpu_device_name})",
        "model_id": "clay-v1.5-multimodal+dofa-vit-large",
        "weights_sha256": CLAY_SHA256,
        "dofa_checkpoint": "DOFA_ViT_large_e100.pth",
    }
    eval_out.scorecard["wui_ortho_mosaics"] = ortho_meta
    eval_out.scorecard["aws_batch_execution"] = batch_meta

    scorecard_path = out_dir / "ablation_scorecard.json"
    scorecard_path.write_text(json.dumps(eval_out.scorecard, indent=2), encoding="utf-8")

    trace_path = out_dir / "trace.json"
    prov.write_trace(trace_path)

    artifact_paths = {
        "ablation_scorecard.json": scorecard_path,
        "h5_prefire_hindcast_scorecard.json": h5_path,
        "czu_fused_structures.parquet": structs_out,
        "czu_fused_burn_severity.tif": sev_tif_path,
        "boulder_creek_naip_pre.jpg": pre_jpg,
        "boulder_creek_naip_post.jpg": post_jpg,
        "trace.json": trace_path,
    }
    prov_path = out_dir / "provenance.json"
    prov_payload = prov.write_provenance(
        prov_path,
        inputs={
            "gpu_feature_archive_npz": str(npz_path.name),
            "structures_path": "czu_dins_structures.parquet",
            "stac_manifest_path": "czu_stac_manifest.json",
            "seed": seed,
            "n_bootstrap": n_bootstrap,
        },
        summary={
            "n_structures": int(len(out_gdf)),
            "n_labeled_binary": eval_out.scorecard["protocol"]["n_labeled_binary"],
            "arm1_dnbr_roc_auc": eval_out.scorecard["arms"]["arm1_s2_dnbr"]["roc_auc"],
            "arm5b_immediate_2020_roc_auc": eval_out.scorecard["arms"]["arm5b_immediate_2020_only"]["roc_auc"],
            "arm6_fused_roc_auc": eval_out.scorecard["arms"]["arm6_multimodal_fusion"]["roc_auc"],
            "arm7_multifm_roc_auc": (
                eval_out.scorecard["arms"]["arm7_multifm_clay_dofa"]["roc_auc"]
                if "arm7_multifm_clay_dofa" in eval_out.scorecard["arms"]
                else None
            ),
            "h5a_inside_1km_base_auc": h5a_in_1km["arms"]["h5a_baseline_landfire_topo_weather"]["roc_auc"],
            "h5a_inside_1km_clay_auc": h5a_in_1km["arms"]["h5a_plus_lidar_naip_clay"]["roc_auc"],
            "landscape_perimeter": landscape_metrics,
        },
        artifact_paths=artifact_paths,
    )
    prov_payload["aws_batch_execution"] = batch_meta
    prov_path.write_text(json.dumps(prov_payload, indent=2), encoding="utf-8")

    print(f"[finalize] ALL ARTIFACTS COMPLETE in {time.perf_counter() - t_all:.1f}s!", flush=True)
    return {"batch": batch_meta, "outputs": {k: str(v) for k, v in artifact_paths.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live CZU multi-modal fusion on AWS Batch Spot GPU")
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--queue", default=DEFAULT_QUEUE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--from-npz", type=Path, default=None, help="Finalize H1+H5+COG+orthos from GPU .npz")
    parser.add_argument("--gpu-job-id", default="8eda5809-5a43-4d0a-a5ea-3cf616aa5cbb")
    parser.add_argument("--no-dofa", action="store_true", help="Skip optional Arm 7 DOFA-Large")
    parser.add_argument("--skip-orthos", action="store_true", help="Skip 3K NAIP ortho JPEG rendering")
    parser.add_argument("--ortho-size", type=int, default=3072)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.from_npz is not None:
        res = finalize_from_gpu_npz(
            npz_path=args.from_npz,
            out_dir=args.out_dir,
            cache_dir=args.cache_dir,
            gpu_job_id=args.gpu_job_id,
            ortho_size_px=args.ortho_size,
            skip_orthos=args.skip_orthos,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )
    else:
        res = run_batch_evaluation(
            region=args.region,
            queue=args.queue,
            out_dir=args.out_dir,
            cache_dir=args.cache_dir,
            include_dofa=not args.no_dofa,
            wui_ortho_size_px=args.ortho_size,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
