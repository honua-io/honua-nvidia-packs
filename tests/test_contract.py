"""Unit tests for the job contract in honua_nvidia.contract."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from honua_nvidia.contract import (
    Artifact,
    CancellationToken,
    GpContext,
    GpResult,
    GpStatus,
    JobCancelled,
    OutputSink,
    OutputSizeExceeded,
    local_context,
)


def test_gp_status_labels() -> None:
    """JOB: GpStatus exposes canonical succeeded and failed string labels."""
    assert GpStatus.SUCCEEDED == "succeeded"
    assert GpStatus.FAILED == "failed"


def test_gp_result_succeeded_cases() -> None:
    """JOB: GpResult.succeeded sets succeeded status, message, ok flag, and immutability."""
    plain = GpResult.succeeded()
    assert plain.status == "succeeded"
    assert plain.message is None
    assert plain.ok is True

    with_msg = GpResult.succeeded("finished")
    assert with_msg.status == "succeeded"
    assert with_msg.message == "finished"
    assert with_msg.ok is True

    with pytest.raises(FrozenInstanceError):
        plain.status = "failed"  # type: ignore[misc]


def test_gp_result_failed_accepts_non_empty_and_refuses_empty() -> None:
    """JOB: GpResult.failed sets failed status for messages and refuses empty text."""
    failed = GpResult.failed("missing weights")
    assert failed.status == "failed"
    assert failed.message == "missing weights"
    assert failed.ok is False

    with pytest.raises(ValueError):
        GpResult.failed("")


def test_gp_result_ok_is_true_only_for_succeeded() -> None:
    """JOB: GpResult.ok returns False for any status other than succeeded."""
    assert GpResult(status="succeeded").ok is True
    assert GpResult(status="failed", message="err").ok is False
    assert GpResult(status="unknown").ok is False


@pytest.mark.parametrize("bad_cap", [0, -1, -1024])
def test_output_sink_refuses_non_positive_cap(bad_cap: int) -> None:
    """JOB: OutputSink refuses zero and negative max_total_bytes with ValueError."""
    with pytest.raises(ValueError):
        OutputSink(max_total_bytes=bad_cap)


def test_output_sink_accepts_files_up_to_exact_cap(tmp_path: Path) -> None:
    """JOB: OutputSink registers Path and str files up to the exact byte cap."""
    first = tmp_path / "a.bin"
    second = tmp_path / "b.bin"
    empty = tmp_path / "empty.bin"
    first.write_bytes(b"1234")
    second.write_bytes(b"567890")
    empty.write_bytes(b"")

    sink = OutputSink(max_total_bytes=10)
    assert sink.max_total_bytes == 10
    assert sink.total_bytes == 0
    assert sink.artifacts == ()

    art1 = sink.add_artifact("a.bin", first)
    art2 = sink.add_artifact("b.bin", str(second))
    art3 = sink.add_artifact("empty.bin", empty)

    assert art1 == Artifact(name="a.bin", path=first, size_bytes=4)
    assert art2 == Artifact(name="b.bin", path=second, size_bytes=6)
    assert art3 == Artifact(name="empty.bin", path=empty, size_bytes=0)
    assert sink.total_bytes == 10
    assert sink.artifacts == (art1, art2, art3)


@pytest.mark.parametrize("bad_name", ["", ".", "..", "a/b", "a\\b", "a:b", "/abs", "dir/"])
def test_output_sink_refuses_invalid_artifact_names(tmp_path: Path, bad_name: str) -> None:
    """JOB: OutputSink.add_artifact refuses invalid names and leaves the sink unchanged."""
    existing = tmp_path / "ok.txt"
    existing.write_bytes(b"abc")
    sink = OutputSink(max_total_bytes=100)
    kept = sink.add_artifact("ok.txt", existing)

    with pytest.raises(ValueError):
        sink.add_artifact(bad_name, existing)

    assert sink.artifacts == (kept,)
    assert sink.total_bytes == 3


@pytest.mark.parametrize("dup_name", ["report.json", "REPORT.JSON", "Report.Json"])
def test_output_sink_refuses_duplicate_names_case_insensitively(
    tmp_path: Path, dup_name: str
) -> None:
    """JOB: OutputSink.add_artifact refuses duplicate names regardless of case without mutation."""
    file_a = tmp_path / "a.json"
    file_b = tmp_path / "b.json"
    file_a.write_bytes(b"{}")
    file_b.write_bytes(b"[]")

    sink = OutputSink(max_total_bytes=100)
    first = sink.add_artifact("report.json", file_a)

    with pytest.raises(ValueError):
        sink.add_artifact(dup_name, file_b)

    assert sink.artifacts == (first,)
    assert sink.total_bytes == 2


def test_output_sink_refuses_missing_path_and_directory(tmp_path: Path) -> None:
    """JOB: OutputSink.add_artifact raises FileNotFoundError for missing or directory paths."""
    existing = tmp_path / "kept.dat"
    existing.write_bytes(b"12345")
    subdir = tmp_path / "folder"
    subdir.mkdir()

    sink = OutputSink(max_total_bytes=100)
    kept = sink.add_artifact("kept.dat", existing)

    with pytest.raises(FileNotFoundError):
        sink.add_artifact("missing.dat", tmp_path / "nope.dat")
    with pytest.raises(FileNotFoundError):
        sink.add_artifact("folder.dat", subdir)

    assert sink.artifacts == (kept,)
    assert sink.total_bytes == 5


def test_output_sink_refuses_over_cap_and_remains_unchanged(tmp_path: Path) -> None:
    """JOB: OutputSink.add_artifact raises OutputSizeExceeded and leaves sink unchanged."""
    small = tmp_path / "small.bin"
    too_big = tmp_path / "big.bin"
    fits = tmp_path / "fits.bin"
    small.write_bytes(b"1234")
    too_big.write_bytes(b"1234567")
    fits.write_bytes(b"123456")

    sink = OutputSink(max_total_bytes=10)
    first = sink.add_artifact("small.bin", small)

    with pytest.raises(OutputSizeExceeded):
        sink.add_artifact("big.bin", too_big)

    assert issubclass(OutputSizeExceeded, RuntimeError)
    assert sink.artifacts == (first,)
    assert sink.total_bytes == 4

    second = sink.add_artifact("fits.bin", fits)
    assert sink.artifacts == (first, second)
    assert sink.total_bytes == 10


def test_cancellation_token_transitions_and_raises() -> None:
    """JOB: CancellationToken starts active and raises JobCancelled only after cancel."""
    token = CancellationToken()
    assert token.is_cancelled is False
    token.raise_if_cancelled()

    token.cancel()
    assert token.is_cancelled is True
    assert issubclass(JobCancelled, RuntimeError)
    with pytest.raises(JobCancelled):
        token.raise_if_cancelled()


def test_gp_context_default_workdir_and_immutability(tmp_path: Path) -> None:
    """JOB: GpContext defaults workdir to /work/out and rejects attribute mutation."""
    ctx_local = local_context({}, {}, tmp_path, max_total_bytes=16)
    ctx = GpContext(
        params={},
        inputs={},
        client=None,
        output=OutputSink(max_total_bytes=16),
        progress=ctx_local.progress,
        log=ctx_local.log,
        cancellation=CancellationToken(),
    )
    assert ctx.workdir == Path("/work/out")
    with pytest.raises(FrozenInstanceError):
        ctx.client = None  # type: ignore[misc]


def test_local_context_builds_isolated_context(tmp_path: Path) -> None:
    """JOB: local_context populates fields and copies caller params and inputs mappings."""
    workdir = tmp_path / "work"
    workdir.mkdir()
    dem = tmp_path / "dem.tif"
    dem.write_bytes(b"dem-bytes")

    params: dict[str, Any] = {"lead_hours": 6}
    inputs: dict[str, Path] = {"dem": dem}

    ctx = local_context(params, inputs, workdir, max_total_bytes=64)

    params["lead_hours"] = 99
    params["extra"] = True
    inputs["other"] = dem

    assert ctx.client is None
    assert ctx.workdir == workdir
    assert ctx.output.max_total_bytes == 64
    assert ctx.output.total_bytes == 0
    assert ctx.cancellation.is_cancelled is False
    assert dict(ctx.params) == {"lead_hours": 6}
    assert dict(ctx.inputs) == {"dem": dem}


def test_local_context_logger_and_progress_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """JOB: local_context logger and clamped progress reporter write server-format stderr lines."""
    ctx = local_context({}, {}, tmp_path, max_total_bytes=64)

    ctx.log.info("starting run")
    ctx.log.warn("thin fuel layer")
    ctx.progress.report(-25.0, "clamped low")
    ctx.progress.report(42.5, "running model")
    ctx.progress.report(180.0, "clamped high")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "[tool] INFO  starting run\n"
        "[tool] WARN  thin fuel layer\n"
        "[tool] INFO  progress   0.0% — clamped low\n"
        "[tool] INFO  progress  42.5% — running model\n"
        "[tool] INFO  progress 100.0% — clamped high\n"
    )


def test_local_context_refuses_invalid_workdir(tmp_path: Path) -> None:
    """JOB: local_context refuses missing or file workdir with ValueError."""
    regular_file = tmp_path / "not_a_dir.txt"
    regular_file.write_bytes(b"x")

    with pytest.raises(ValueError):
        local_context({}, {}, tmp_path / "missing", max_total_bytes=64)
    with pytest.raises(ValueError):
        local_context({}, {}, regular_file, max_total_bytes=64)


def test_local_context_refuses_invalid_inputs(tmp_path: Path) -> None:
    """JOB: local_context refuses missing input files and directory input paths with ValueError."""
    subdir = tmp_path / "sub"
    subdir.mkdir()

    with pytest.raises(ValueError):
        local_context({}, {"missing": tmp_path / "absent.nc"}, tmp_path, max_total_bytes=64)
    with pytest.raises(ValueError):
        local_context({}, {"folder": subdir}, tmp_path, max_total_bytes=64)


@pytest.mark.parametrize("bad_mapping", [[("a", 1)], "not-a-mapping", None, 42])
def test_local_context_refuses_non_mapping_params_and_inputs(
    tmp_path: Path, bad_mapping: Any
) -> None:
    """JOB: local_context refuses non-mapping params and inputs with ValueError."""
    with pytest.raises(ValueError):
        local_context(bad_mapping, {}, tmp_path, max_total_bytes=64)
    with pytest.raises(ValueError):
        local_context({}, bad_mapping, tmp_path, max_total_bytes=64)


@pytest.mark.parametrize("bad_cap", [0, -10, True, False, 10.5, "64", None])
def test_local_context_refuses_invalid_max_total_bytes(tmp_path: Path, bad_cap: Any) -> None:
    """JOB: local_context refuses bool, non-int, zero, and negative max_total_bytes values."""
    with pytest.raises(ValueError):
        local_context({}, {}, tmp_path, max_total_bytes=bad_cap)


def test_local_context_has_no_default_output_cap(tmp_path: Path) -> None:
    """JOB: local_context requires max_total_bytes as a keyword argument without a default."""
    with pytest.raises(TypeError):
        local_context({}, {}, tmp_path)  # type: ignore[call-arg]


def test_one_byte_cap_is_accepted_by_output_sink_and_local_context(tmp_path: Path) -> None:
    """JOB: OutputSink and local_context accept a cap of exactly one byte."""
    one_byte = tmp_path / "one.bin"
    one_byte.write_bytes(b"x")
    two_bytes = tmp_path / "two.bin"
    two_bytes.write_bytes(b"xy")

    sink = OutputSink(max_total_bytes=1)
    assert sink.max_total_bytes == 1
    art = sink.add_artifact("one.bin", one_byte)
    assert art.size_bytes == 1
    assert sink.total_bytes == 1

    ctx = local_context({}, {}, tmp_path, max_total_bytes=1)
    assert ctx.output.max_total_bytes == 1
    ctx_art = ctx.output.add_artifact("one.bin", one_byte)
    assert ctx_art.size_bytes == 1
    assert ctx.output.total_bytes == 1
    with pytest.raises(OutputSizeExceeded):
        ctx.output.add_artifact("two.bin", two_bytes)


@pytest.mark.parametrize("bad_workdir", [None, 123, 4.5, ["dir"], {"path": "/tmp"}])
def test_local_context_refuses_non_pathlike_workdir(bad_workdir: Any) -> None:
    """JOB: local_context refuses workdir values that are not str or os.PathLike."""
    with pytest.raises(ValueError):
        local_context({}, {}, bad_workdir, max_total_bytes=64)


@pytest.mark.parametrize("bad_input", [None, 123, 4.5, ["a.nc"], {"path": "a.nc"}])
def test_local_context_refuses_non_pathlike_input_values(tmp_path: Path, bad_input: Any) -> None:
    """JOB: local_context refuses input values that are not str or os.PathLike."""
    with pytest.raises(ValueError):
        local_context({}, {"dem": bad_input}, tmp_path, max_total_bytes=64)
