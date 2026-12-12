"""Validate ALL declarative `packs/*/pack.json` manifests and repo hygiene invariants."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKS_DIR = REPO_ROOT / "packs"
VALID_OUTPUT_KINDS = {"FeatureLayer", "Raster", "Report", "File", "Table", "Scalar"}
VALID_RUNTIME_PROFILES = {"gpu-nvidia", "cpu"}
FORBIDDEN_VENDOR_TOKENS = ("es" + "ri", "arc" + "gis pro")


def _all_manifest_paths() -> list[Path]:
    return sorted(PACKS_DIR.glob("*/pack.json"))


def test_all_packs_have_manifests() -> None:
    manifests = _all_manifest_paths()
    pack_names = {p.parent.name for p in manifests}
    assert {
        "wildfire_burn_impact",
        "gpu_raster_ops",
        "hookipa_wave_twin",
        "maui_psps_risk",
    }.issubset(pack_names)


@pytest.mark.parametrize("manifest_path", _all_manifest_paths(), ids=lambda p: p.parent.name)
def test_pack_manifest_schema_all_packs(manifest_path: Path) -> None:
    raw = manifest_path.read_text(encoding="utf-8")
    low = raw.lower()
    for token in FORBIDDEN_VENDOR_TOKENS:
        assert token not in low, f"Forbidden vendor token found in {manifest_path}"
    assert "tiles.maps.eox.at" not in low, f"Non-commercial EOX WMS host found in {manifest_path}"

    data = json.loads(raw)
    assert data["schemaVersion"] == "honua.gp.pack.v1"
    assert isinstance(data["processId"], str) and data["processId"]
    assert data["ogcProcessId"] == data["processId"]
    assert isinstance(data["gpServerTaskName"], str) and data["gpServerTaskName"]
    assert isinstance(data["skillName"], str) and data["skillName"]
    assert data["runtimeProfile"] in VALID_RUNTIME_PROFILES
    assert data["executionKind"] == "Job"
    assert "Async" in data["supportedExecutionModes"]
    assert "Protocol" in data["supportedEntryPoints"]

    # Verify entrypoint module:function is importable and callable
    entrypoint = data["entrypoint"]
    assert ":" in entrypoint
    mod_name, fn_name = entrypoint.split(":", 1)
    mod = importlib.import_module(mod_name)
    assert callable(getattr(mod, fn_name))

    resources = data["resources"]
    limits = data["admissionLimits"]
    assert isinstance(resources["gpuCount"], int) and resources["gpuCount"] >= 0
    assert resources["vcpus"] >= 1
    assert resources["memoryMib"] >= 512
    assert resources["timeoutSeconds"] > 0
    assert limits["maxTimeoutSeconds"] >= resources["timeoutSeconds"]
    assert limits["fixedGpuCount"] == resources["gpuCount"]

    if data["runtimeProfile"] == "gpu-nvidia":
        assert resources["gpuCount"] >= 1
        assert resources["shmMib"] >= 8192
    else:
        assert resources["gpuCount"] == 0

    assert isinstance(data["parameters"], list) and len(data["parameters"]) >= 1
    assert isinstance(data["outputs"], list) and len(data["outputs"]) >= 2
    output_names = {o["name"] for o in data["outputs"]}
    assert {"provenance.json", "trace.json"}.issubset(output_names)
    for out in data["outputs"]:
        assert out["kind"] in VALID_OUTPUT_KINDS


def test_wildfire_pack_manifest_specifics() -> None:
    data = json.loads((PACKS_DIR / "wildfire_burn_impact" / "pack.json").read_text(encoding="utf-8"))
    assert data["processId"] == "nvidia.geonemo.wildfire_burn_impact"
    assert data["weights"]["strategy"] == "broker-fetch"
    assert data["weights"]["artifactId"] == "clay-v1.5.ckpt"
    assert data["weights"]["sha256"].startswith("sha256:")
    assert len(data["weights"]["sha256"]) == len("sha256:") + 64
    assert data["admissionLimits"]["requiredStacItemCount"] == 2


def test_gpu_raster_ops_scale_default_is_null() -> None:
    from packs.gpu_raster_ops.tool import SUPPORTED_OPERATIONS

    data = json.loads((PACKS_DIR / "gpu_raster_ops" / "pack.json").read_text(encoding="utf-8"))
    scale_params = [p for p in data["parameters"] if p["name"] == "scale"]
    assert len(scale_params) == 1
    assert scale_params[0]["default"] is None

    expected_ops = {
        "surface.hillshade",
        "surface.viewshed",
        "raster.zonal-statistics",
        "surface.slope",
        "surface.aspect",
        "surface.rugosity-tri",
        "surface.rugosity-tpi",
        "surface.roughness",
        "raster.spectral-index",
        "raster.reclassify",
        "raster.map-algebra",
    }
    assert set(data["supportedOperations"]) == expected_ops
    assert SUPPORTED_OPERATIONS == expected_ops
    op_param = next(p for p in data["parameters"] if p["name"] == "operation")
    assert set(op_param["allowedValues"]) == expected_ops


def test_maui_psps_pack_manifest_cpu_runtime() -> None:
    data = json.loads((PACKS_DIR / "maui_psps_risk" / "pack.json").read_text(encoding="utf-8"))
    assert data["runtimeProfile"] == "cpu"
    assert data["resources"]["gpuCount"] == 0
    assert data["admissionLimits"]["fixedGpuCount"] == 0


def test_repo_notice_and_hygiene() -> None:
    notice_path = REPO_ROOT / "NOTICE"
    assert notice_path.is_file(), "NOTICE file is required at repository root"
    notice_text = notice_path.read_text(encoding="utf-8")
    for required in ("OpenStreetMap", "ODbL", "Copernicus", "USGS", "NOAA", "State of Hawai", "Clay"):
        assert required in notice_text, f"Missing {required!r} attribution in NOTICE"

    # Verify real AWS account ID and proprietary desktop product names are scrubbed
    scrub_targets = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "poc" / "aws_batch" / "README.md",
        REPO_ROOT / "poc" / "aws_batch" / "bootstrap_batch_poc.sh",
        REPO_ROOT / "poc" / "aws_batch" / "submit_lahaina_job.sh",
        PACKS_DIR / "wildfire_burn_impact" / "tool.py",
        PACKS_DIR / "maui_psps_risk" / "grid_ingest.py",
    ]
    scrubbed_account_id = "5851" + "92672263"
    for path in scrub_targets:
        text = path.read_text(encoding="utf-8")
        assert scrubbed_account_id not in text, f"Real AWS account ID found in {path}"
        assert "tiles.maps.eox.at" not in text, f"Non-commercial EOX WMS URL found in {path}"
        assert ("arc" + "gis pro") not in text.lower(), f"Proprietary vendor name found in {path}"
