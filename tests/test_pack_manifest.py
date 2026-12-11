"""Validate declarative `pack.json` manifests against Honua's GP catalog schema."""

from __future__ import annotations

import json
from pathlib import Path

PACKS_DIR = Path(__file__).resolve().parents[1] / "packs"


def test_wildfire_pack_manifest_schema() -> None:
    manifest_path = PACKS_DIR / "wildfire_burn_impact" / "pack.json"
    assert manifest_path.is_file()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert data["schemaVersion"] == "honua.gp.pack.v1"
    assert data["processId"] == "nvidia.geonemo.wildfire_burn_impact"
    assert data["ogcProcessId"] == "nvidia.geonemo.wildfire_burn_impact"
    assert data["gpServerTaskName"] == "WildfireBurnImpact"
    assert data["skillName"] == "honua-wildfire-burn-impact"
    assert data["runtimeProfile"] == "gpu-nvidia"
    assert data["executionKind"] == "Job"
    assert "Async" in data["supportedExecutionModes"]
    assert "Protocol" in data["supportedEntryPoints"]
    assert data["configurationDependency"] == "batch.gpu_queue_arn"
    assert data["entrypoint"] == "packs.wildfire_burn_impact.tool:execute"
    assert data["resources"]["gpuCount"] >= 1
    assert data["resources"]["shmMib"] >= 8192

    limits = data["admissionLimits"]
    assert limits["maxAoiAreaKm2"] == 500
    assert limits["maxEstimatedTiles"] == 256
    assert limits["fixedGpuCount"] == 1
    assert limits["maxTimeoutSeconds"] == 1800
    assert limits["maxRetryAttempts"] == 2
    assert limits["requiredStacItemCount"] == 2

    assert data["weights"]["strategy"] == "broker-fetch"
    assert data["weights"]["artifactId"] == "clay-v1.5.ckpt"
    assert data["weights"]["sha256"].startswith("sha256:")
    assert len(data["weights"]["sha256"]) == len("sha256:") + 64

    param_names = {p["name"] for p in data["parameters"]}
    assert {
        "pre_stac_item_url",
        "post_stac_item_url",
        "aoi_geojson",
        "target_parcels_layer",
        "target_buildings_layer",
        "confidence_threshold",
    }.issubset(param_names)

    output_names = {o["name"] for o in data["outputs"]}
    assert output_names == {
        "burn_scars.parquet",
        "impacted_parcels.parquet",
        "impacted_buildings.parquet",
        "burn_severity_preview.tif",
        "provenance.json",
        "trace.json",
    }
    output_kinds = {o["kind"] for o in data["outputs"]}
    assert output_kinds.issubset({"FeatureLayer", "Raster", "Report", "File", "Table", "Scalar"})
