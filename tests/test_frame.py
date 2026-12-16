"""Seam tests verifying package metadata and the honua-fire dependency boundary."""

import importlib.metadata

import honua_fire

import honua_nvidia


def test_honua_fire_imports_and_package_version_matches() -> None:
    """SEAM: honua_fire imports cleanly and honua_nvidia exposes version 0.3.0."""
    assert hasattr(honua_fire, "__file__")
    assert honua_nvidia.__version__ == "0.3.0"


def test_distribution_declares_honua_fire_as_only_runtime_dependency() -> None:
    """SEAM: Installed package metadata names honua-fire as its only runtime dependency."""
    dist = importlib.metadata.distribution("honua-nvidia-packs")
    requirements = dist.requires or []
    runtime = [req for req in requirements if "extra ==" not in req]
    assert dist.version == "0.3.0"
    assert runtime == ["honua-fire"]
