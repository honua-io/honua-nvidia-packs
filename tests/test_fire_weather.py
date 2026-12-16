"""PACK tests for honua_nvidia.fire_weather."""

import hashlib
import json
import sys
import tarfile
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
from honua_fire.claims import CheckStatus
from honua_fire.contract import (
    SCHEMA_VERSION,
    Arms,
    Contract,
    Decision,
    Entity,
    Inference,
    Metric,
    MetricSpec,
    Rule,
    Shape,
    Split,
    SplitKind,
    Timing,
    TimingMode,
    cluster_digest,
)
from honua_fire.fit import check_fit
from honua_fire.modelcards import load_model_cards
from honua_fire.policy import default_policy, file_sha256
from honua_fire.predictions import read_predictions
from honua_fire.run import load_run_plan, load_run_record
from honua_fire.sources import load_source_cards

import honua_nvidia
from honua_nvidia.contract import GpStatus, JobCancelled, local_context
from honua_nvidia.fire_weather import (
    ARTIFACTS,
    MODEL_CARD,
    REQUEST_SCHEMA,
    SOURCE,
    STEP_HOURS,
    UNITS,
    WEIGHTS_INPUT,
    Forecast,
    execute,
    parse_request,
    run,
)

VALID_WEIGHTS_SHA = "a" * 64
VALID_INPUT_DIGEST = "b" * 64
FIXED_NOW = datetime(2026, 7, 1, 12, 0, 0, tzinfo=UTC)


def _request_doc(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema": REQUEST_SCHEMA,
        "run_id": "run-2026-07-01",
        "arm": "fcn3",
        "namespace": "wx",
        "variable": "t2m",
        "init_at": "2026-07-01T00:00:00Z",
        "lead_hours": [24, 12],
        "stations": [
            {"id": "stn_a", "lat": 37.25, "lon": -122.25},
            {"id": "stn_b", "lat": 37.5, "lon": 238.0},
        ],
        "clusters": {
            "2026-07-01": "day:2026-07-01",
            "2026-07-02": "day:2026-07-02",
        },
        "delay_hours": 6,
        "seed": 7,
    }
    base.update(overrides)
    return base


def _params(**overrides: Any) -> dict[str, Any]:
    return {"request": json.dumps(_request_doc(**overrides)), "aoi_geojson": '{"type":"Point"}'}


def _grid_dataset(
    init_at: datetime,
    lead_hours: list[int],
    *,
    include_t2m: bool = True,
    include_wind: bool = True,
    nan_t2m: bool = False,
) -> xr.Dataset:
    lats = np.array([37.0, 37.25, 37.5, 37.75], dtype=np.float64)
    lons = np.array([237.5, 237.75, 238.0, 238.25], dtype=np.float64)
    t_coord = np.array([init_at.astimezone(UTC).replace(tzinfo=None)], dtype="datetime64[ns]")
    leads = np.array([np.timedelta64(h, "h") for h in lead_hours], dtype="timedelta64[ns]")
    shape = (1, len(lead_hours), len(lats), len(lons))
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray[Any, Any]]] = {}
    if include_t2m:
        arr = np.full(shape, 295.5, dtype=np.float64)
        for idx, h in enumerate(lead_hours):
            arr[0, idx, :, :] = 290.0 + float(h)
        if nan_t2m:
            arr[0, 0, 1, 1] = np.nan
        data_vars["t2m"] = (("time", "lead_time", "lat", "lon"), arr)
    if include_wind:
        u = np.full(shape, 3.0, dtype=np.float64)
        v = np.full(shape, 4.0, dtype=np.float64)
        data_vars["u10m"] = (("time", "lead_time", "lat", "lon"), u)
        data_vars["v10m"] = (("time", "lead_time", "lat", "lon"), v)
    return xr.Dataset(
        data_vars=data_vars,
        coords={"time": t_coord, "lead_time": leads, "lat": lats, "lon": lons},
    )


class _FakeEngine:
    def __init__(
        self,
        *,
        leads: list[int] | None = None,
        include_t2m: bool = True,
        include_wind: bool = True,
        nan_t2m: bool = False,
        input_digest: str = VALID_INPUT_DIGEST,
        device: str = "cuda",
        override_init: datetime | None = None,
        error: Exception | None = None,
    ) -> None:
        self.calls: list[tuple[datetime, int, int]] = []
        self._leads = leads
        self._include_t2m = include_t2m
        self._include_wind = include_wind
        self._nan_t2m = nan_t2m
        self._input_digest = input_digest
        self._device = device
        self._override_init = override_init
        self._error = error

    def forecast(self, init_at: datetime, nsteps: int, seed: int) -> Forecast:
        self.calls.append((init_at, nsteps, seed))
        if self._error is not None:
            raise self._error
        all_leads = (
            self._leads if self._leads is not None else [s * STEP_HOURS for s in range(nsteps + 1)]
        )
        ds = _grid_dataset(
            self._override_init or init_at,
            all_leads,
            include_t2m=self._include_t2m,
            include_wind=self._include_wind,
            nan_t2m=self._nan_t2m,
        )
        return Forecast(data=ds, input_digest=self._input_digest, device=self._device)


def _sample_contract(cluster_ids: tuple[str, ...]) -> Contract:
    cd = cluster_digest(cluster_ids)
    return Contract(
        schema_version=SCHEMA_VERSION,
        contract_id="fcn3-t2m-study",
        study_id="fire-weather-check",
        question="Does FCN3 improve 2m temperature RMSE over baseline?",
        unit=Entity(namespace="wx", description="Station valid time and lead"),
        cluster=Entity(namespace="day", description="UTC calendar day"),
        arms=Arms(candidate="fcn3", baseline="clim"),
        metric=MetricSpec(name=Metric.RMSE, units=UNITS["t2m"]),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.1),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(kind=SplitKind.HOLDOUT, scored_clusters_digest=cd, enrolment_digest=cd),
    )


def test_parse_request_valid_and_sorts_leads() -> None:
    """PACK: parse_request accepts valid JSON, ignores extra params, and sorts lead_hours."""
    req = parse_request(_params(lead_hours=[24, 6, 12], init_at="2026-07-01T06:00:00+00:00"))
    assert req.run_id == "run-2026-07-01"
    assert req.arm == "fcn3"
    assert req.namespace == "wx"
    assert req.variable == "t2m"
    assert req.init_at == datetime(2026, 7, 1, 6, 0, tzinfo=UTC)
    assert req.lead_hours == (6, 12, 24)
    assert [st.id for st in req.stations] == ["stn_a", "stn_b"]
    assert req.delay_hours == 6
    assert req.seed == 7


@pytest.mark.parametrize(
    "bad_params",
    [
        "not-a-mapping",
        {},
        {"request": 123},
        {"request": "{not json"},
        {"request": "[]"},
        {"request": '{"schema":"a","schema":"b"}'},
    ],
)
def test_parse_request_refuses_malformed_input(bad_params: Any) -> None:
    """PACK: parse_request refuses non-mappings, missing request, non-string, and bad JSON."""
    with pytest.raises(ValueError):
        parse_request(bad_params)


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema": "wrong.schema/v1"},
        {"extra_key": 1},
        {"run_id": ""},
        {"run_id": "   "},
        {"run_id": 123},
        {"arm": ""},
        {"arm": 456},
        {"namespace": "BAD"},
        {"variable": "rh2m"},
        {"init_at": "2026-07-01T00:00:00"},
        {"init_at": "2026-07-01T00:00:00+02:00"},
        {"init_at": "2026-07-01T03:00:00Z"},
        {"init_at": "2026-07-01T06:30:00Z"},
        {"init_at": "2026-07-01T06:00:01Z"},
        {"init_at": "not-a-date"},
        {"init_at": 123},
        {"lead_hours": []},
        {"lead_hours": [6, 6]},
        {"lead_hours": [0]},
        {"lead_hours": [-6]},
        {"lead_hours": [5]},
        {"lead_hours": [True]},
        {"lead_hours": [6.0]},
        {"stations": []},
        {"stations": [{"id": "s1", "lat": 37.0}]},
        {"stations": [{"id": "s1", "lat": 37.0, "lon": -122.0, "elev": 10}]},
        {"stations": [{"id": "BAD!", "lat": 37.0, "lon": -122.0}]},
        {"stations": [{"id": "s1", "lat": 95.0, "lon": -122.0}]},
        {
            "stations": [
                {"id": "s1", "lat": 37.0, "lon": -122.0},
                {"id": "s1", "lat": 37.5, "lon": -122.0},
            ]
        },
        {"clusters": ["not-an-object"]},
        {"clusters": {"2026-07-01": 123}},
        {"delay_hours": -1},
        {"delay_hours": True},
        {"delay_hours": 1.5},
        {"seed": -1},
        {"seed": False},
    ],
)
def test_parse_request_refuses_bad_fields(overrides: dict[str, Any]) -> None:
    """PACK: parse_request refuses every invalid field value named in docs/API.md."""
    with pytest.raises(ValueError):
        parse_request(_params(**overrides))


def test_parse_request_refuses_missing_key() -> None:
    """PACK: parse_request refuses a request JSON object missing a required key."""
    doc = _request_doc()
    del doc["seed"]
    with pytest.raises(ValueError):
        parse_request({"request": json.dumps(doc)})


def test_run_t2m_writes_valid_honua_fire_artifacts_and_passes_fit(tmp_path: Path) -> None:
    """PACK: run writes predictions, plan, and record that honua-fire loads and fit passes."""
    ctx = local_context(_params(), {}, tmp_path, max_total_bytes=10_000_000)
    engine = _FakeEngine()
    ticks = iter([FIXED_NOW, FIXED_NOW + timedelta(seconds=5)])

    result = run(ctx, engine, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: next(ticks))

    assert result.ok
    assert result.status == GpStatus.SUCCEEDED
    assert result.message is not None and "4" in result.message
    assert engine.calls == [(datetime(2026, 7, 1, 0, 0, tzinfo=UTC), 4, 7)]
    assert [a.name for a in ctx.output.artifacts] == list(ARTIFACTS)

    preds = read_predictions(tmp_path / "predictions.parquet")
    plan = load_run_plan(tmp_path / "plan.json")
    record = load_run_record(tmp_path / "record.json")

    assert preds.units == "K"
    assert preds.synthetic is False
    assert preds.run_id == "run-2026-07-01"
    assert preds.table.num_rows == 4

    assert plan.model_card == MODEL_CARD
    assert plan.model_inputs == (SOURCE,)
    assert plan.input_sources == (SOURCE,)
    assert plan.variables == ("t2m",)
    assert plan.lead_hours == (12, 24)
    assert plan.area is not None
    assert plan.area.west == pytest.approx(-122.25)
    assert plan.area.east == pytest.approx(-122.0)
    assert plan.area.south == pytest.approx(37.25)
    assert plan.area.north == pytest.approx(37.5)
    assert plan.valid_from == datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
    assert plan.valid_to == datetime(2026, 7, 2, 0, 0, tzinfo=UTC)

    assert record.plan == plan
    assert record.code_version == honua_nvidia.__version__
    fw_path = Path(honua_nvidia.__file__).parent / "fire_weather.py"
    assert record.code_digest == file_sha256(fw_path)
    assert record.weights_sha256 == VALID_WEIGHTS_SHA
    assert record.weights_licence == "apache-2.0"
    assert record.fitted is False
    assert record.label_version is None
    assert record.folds[0].scored == ("day:2026-07-01", "day:2026-07-02")
    assert record.inputs[0].latest_offset_hours == -6.0
    assert record.inputs[0].digest == VALID_INPUT_DIGEST
    assert record.seed == 7
    assert record.device == "cuda"
    assert record.synthetic is False
    assert record.cost is None

    contract = _sample_contract(record.folds[0].scored)
    model_res, lic_res = check_fit(
        contract, plan, load_model_cards(), load_source_cards(), default_policy().licences_allowed
    )
    assert model_res.status == CheckStatus.PASS
    assert lic_res.status == CheckStatus.PASS


def test_run_ws10m_computes_wind_speed_and_handles_zero_delay(tmp_path: Path) -> None:
    """PACK: run computes ws10m via hypot of u10m and v10m and records zero delay cleanly."""
    ctx = local_context(
        _params(variable="ws10m", delay_hours=0, lead_hours=[6]),
        {},
        tmp_path,
        max_total_bytes=10_000_000,
    )
    engine = _FakeEngine(include_t2m=False, include_wind=True)

    result = run(ctx, engine, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW)

    assert result.ok
    preds = read_predictions(tmp_path / "predictions.parquet")
    assert preds.units == "m s-1"
    assert preds.table.column("prediction").to_pylist() == [5.0, 5.0]
    plan = load_run_plan(tmp_path / "plan.json")
    assert plan.variables == ("u10m", "v10m")
    record = load_run_record(tmp_path / "record.json")
    assert record.inputs[0].latest_offset_hours == 0.0
    assert '"latest_offset_hours":0.0' in (tmp_path / "record.json").read_text(encoding="utf-8")


def test_run_is_byte_deterministic_under_fixed_clock(tmp_path: Path) -> None:
    """PACK: repeated runs with the same request, engine, and fixed clock match byte for byte."""
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    ctx_a = local_context(_params(), {}, dir_a, max_total_bytes=10_000_000)
    ctx_b = local_context(_params(), {}, dir_b, max_total_bytes=10_000_000)

    res_a = run(ctx_a, _FakeEngine(), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW)
    res_b = run(ctx_b, _FakeEngine(), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW)

    assert res_a.ok and res_b.ok
    for name in ARTIFACTS:
        bytes_a = (dir_a / name).read_bytes()
        bytes_b = (dir_b / name).read_bytes()
        assert hashlib.sha256(bytes_a).hexdigest() == hashlib.sha256(bytes_b).hexdigest()
        assert bytes_a == bytes_b


def test_run_refuses_bad_weights_hash_before_calling_engine(tmp_path: Path) -> None:
    """PACK: run fails on invalid weights_sha256 before calling engine and writes no files."""
    ctx = local_context(_params(), {}, tmp_path, max_total_bytes=10_000_000)
    engine = _FakeEngine()

    result = run(ctx, engine, weights_sha256="A" * 64, clock=lambda: FIXED_NOW)

    assert not result.ok
    assert engine.calls == []
    assert list(tmp_path.iterdir()) == []
    assert ctx.output.artifacts == ()


def test_run_cancelled_token_raises_before_engine_is_called(tmp_path: Path) -> None:
    """PACK: run lets JobCancelled pass through before calling engine and writes no files."""
    ctx = local_context(_params(), {}, tmp_path, max_total_bytes=10_000_000)
    ctx.cancellation.cancel()
    engine = _FakeEngine()

    with pytest.raises(JobCancelled):
        run(ctx, engine, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW)

    assert engine.calls == []
    assert list(tmp_path.iterdir()) == []
    assert ctx.output.artifacts == ()


def test_run_passes_through_non_value_errors(tmp_path: Path) -> None:
    """PACK: run lets non-ValueError exceptions from engine pass through to the harness."""
    ctx = local_context(_params(), {}, tmp_path, max_total_bytes=10_000_000)
    engine = _FakeEngine(error=RuntimeError("GPU unavailable"))

    with pytest.raises(RuntimeError, match="GPU unavailable"):
        run(ctx, engine, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW)

    assert list(tmp_path.iterdir()) == []
    assert ctx.output.artifacts == ()


@pytest.mark.parametrize(
    ("params_override", "engine_kwargs"),
    [
        ({"variable": "t2m"}, {"include_t2m": False}),
        ({"variable": "ws10m"}, {"include_wind": False}),
        ({}, {"input_digest": "not-hex"}),
        ({}, {"leads": [0, 6, 12]}),
        ({}, {"nan_t2m": True}),
        ({}, {"device": "   "}),
        ({}, {"override_init": datetime(2026, 7, 1, 6, 0, tzinfo=UTC)}),
        ({"delay_hours": 18, "lead_hours": [12]}, {}),
        ({"clusters": {"2026-07-01": "day:2026-07-01"}}, {}),
        ({"stations": [{"id": "far", "lat": 10.0, "lon": -122.0}]}, {}),
    ],
)
def test_run_returns_failed_and_writes_nothing_on_value_errors(
    tmp_path: Path, params_override: dict[str, Any], engine_kwargs: dict[str, Any]
) -> None:
    """PACK: run turns ValueError in steps 1 to 6 into GpResult.failed without writing files."""
    ctx = local_context(_params(**params_override), {}, tmp_path, max_total_bytes=10_000_000)
    engine = _FakeEngine(**engine_kwargs)

    result = run(ctx, engine, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW)

    assert not result.ok
    assert result.status == GpStatus.FAILED
    assert result.message
    assert list(tmp_path.iterdir()) == []
    assert ctx.output.artifacts == ()


def test_run_refuses_non_utc_or_backwards_clock(tmp_path: Path) -> None:
    """PACK: run refuses clocks with non-zero UTC offset or finished_at before started_at."""
    ctx_a = local_context(_params(), {}, tmp_path, max_total_bytes=10_000_000)
    plus_one = datetime(2026, 7, 1, 12, 0, tzinfo=timezone(timedelta(hours=1)))
    res_offset = run(ctx_a, _FakeEngine(), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: plus_one)
    assert not res_offset.ok
    assert list(tmp_path.iterdir()) == []

    ticks = iter([FIXED_NOW, FIXED_NOW - timedelta(seconds=1)])
    res_back = run(
        ctx_a, _FakeEngine(), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: next(ticks)
    )
    assert not res_back.ok
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"run_id": 123},
        {"arm": 456},
    ],
)
def test_run_refuses_non_string_run_id_or_arm(tmp_path: Path, overrides: dict[str, Any]) -> None:
    """PACK: run returns GpResult.failed and writes nothing when run_id or arm is a number."""
    ctx = local_context(_params(**overrides), {}, tmp_path, max_total_bytes=10_000_000)
    engine = _FakeEngine()

    result = run(ctx, engine, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW)

    assert not result.ok
    assert result.status == GpStatus.FAILED
    assert result.message
    assert engine.calls == []
    assert list(tmp_path.iterdir()) == []
    assert ctx.output.artifacts == ()


def test_execute_fails_cleanly_without_weights_input(tmp_path: Path) -> None:
    """PACK: execute returns GpResult.failed cleanly when model_weights input is absent."""
    ctx = local_context(_params(), {}, tmp_path, max_total_bytes=10_000_000)
    result = execute(ctx)
    assert not result.ok
    assert result.status == GpStatus.FAILED
    assert result.message and "model_weights" in result.message
    assert list(tmp_path.iterdir()) == []


def test_execute_fails_cleanly_on_non_tar_weights_file(tmp_path: Path) -> None:
    """PACK: execute fails cleanly on a non-tar model_weights file without importing torch."""
    weights = tmp_path / "not_a_tar.bin"
    weights.write_bytes(b"not a tar archive")
    workdir = tmp_path / "work"
    workdir.mkdir()
    ctx = local_context(_params(), {WEIGHTS_INPUT: weights}, workdir, max_total_bytes=10_000_000)

    with pytest.raises(tarfile.ReadError):
        execute(ctx)

    assert "torch" not in sys.modules
    assert "earth2studio" not in sys.modules
    assert ctx.output.artifacts == ()
    assert list(workdir.iterdir()) == []
