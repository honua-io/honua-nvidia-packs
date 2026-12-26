"""PACK tests for honua_nvidia.fire_weather."""

import hashlib
import io
import json
import sys
import tarfile
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import xarray as xr
from honua_fire.asof import check_asof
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
    canonical_json,
    cluster_digest,
)
from honua_fire.fit import check_fit, check_fit_record
from honua_fire.modelcards import load_model_cards
from honua_fire.policy import default_policy, file_sha256
from honua_fire.predictions import make_predictions, read_predictions, write_predictions
from honua_fire.priorwork import (
    PriorPart,
    PriorWork,
    SearchRecord,
    check_prior_work,
    register_digest,
)
from honua_fire.run import load_run_plan, load_run_record
from honua_fire.sources import load_source_cards

import honua_nvidia
from honua_nvidia import engine as engine_mod
from honua_nvidia import fire_weather as fw_mod
from honua_nvidia.contract import (
    CancellationToken,
    GpContext,
    GpStatus,
    JobCancelled,
    OutputSink,
    local_context,
)
from honua_nvidia.fire_weather import (
    ARTIFACTS,
    MODELS,
    REQUEST_SCHEMA,
    STEP_HOURS,
    UNITS,
    WEIGHTS_INPUT,
    Forecast,
    Model,
    execute,
    parse_request,
    run,
    verify_rerun,
)

VALID_WEIGHTS_SHA = "a" * 64
VALID_INPUT_DIGEST = "b" * 64
FIXED_NOW = datetime(2026, 7, 1, 12, 0, 0, tzinfo=UTC)
_REGISTER_DIR = Path(__file__).resolve().parent / "fixtures" / "register_example"


def _request_doc(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema": REQUEST_SCHEMA,
        "model": "fourcastnet3",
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
    include_d2m: bool = True,
    include_tp06: bool = True,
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
    if include_d2m:
        d2m = np.full(shape, 282.5, dtype=np.float64)
        data_vars["d2m"] = (("time", "lead_time", "lat", "lon"), d2m)
    if include_tp06:
        tp06 = np.full(shape, 0.0025, dtype=np.float64)
        data_vars["tp06"] = (("time", "lead_time", "lat", "lon"), tp06)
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
        include_d2m: bool = True,
        include_tp06: bool = True,
        include_wind: bool = True,
        nan_t2m: bool = False,
        input_digest: str = VALID_INPUT_DIGEST,
        device: str = "cuda",
        override_init: datetime | None = None,
        error: Exception | None = None,
        t2m_offset: dict[tuple[int, int, int], float] | None = None,
        data_from: datetime | None = None,
        data_to: datetime | None = None,
    ) -> None:
        self.calls: list[tuple[datetime, int, int]] = []
        self._leads = leads
        self._include_t2m = include_t2m
        self._include_d2m = include_d2m
        self._include_tp06 = include_tp06
        self._include_wind = include_wind
        self._nan_t2m = nan_t2m
        self._input_digest = input_digest
        self._device = device
        self._override_init = override_init
        self._error = error
        self._t2m_offset = t2m_offset or {}
        self._data_from = data_from
        self._data_to = data_to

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
            include_d2m=self._include_d2m,
            include_tp06=self._include_tp06,
            include_wind=self._include_wind,
            nan_t2m=self._nan_t2m,
        )
        for (lead_idx, lat_idx, lon_idx), delta in self._t2m_offset.items():
            ds["t2m"].values[0, lead_idx, lat_idx, lon_idx] += delta
        d_from = init_at if self._data_from is None else self._data_from
        d_to = init_at if self._data_to is None else self._data_to
        return Forecast(
            data=ds,
            input_digest=self._input_digest,
            device=self._device,
            data_from=d_from,
            data_to=d_to,
        )


def _sample_contract(cluster_ids: tuple[str, ...]) -> Contract:
    cd = cluster_digest(cluster_ids)
    prior = PriorWork(
        register_digest=register_digest(_REGISTER_DIR),
        register_version=2,
        parts=(PriorPart(part="temperature forecast improvement", verdict="not_found"),),
        search=SearchRecord(
            searched_at="2026-12-18",
            queries=("fourcastnet3", "t2m"),
            searched_by="test-fixture",
        ),
    )
    assert check_prior_work(prior, _REGISTER_DIR) == ()
    return Contract(
        schema_version=SCHEMA_VERSION,
        prior_work=prior,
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
    assert req.model == "fourcastnet3"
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
        {"schema": "honua.nvidia.fire-weather-request/v1"},
        {"schema": "wrong.schema/v2"},
        {"model": "unknown_model"},
        {"model": 123},
        {"model": ["gfs"]},
        {"model": "fourcastnet3", "variable": "d2m"},
        {"model": "fourcastnet3", "variable": "tp06"},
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
    assert ARTIFACTS == ("predictions.parquet", "plan.json", "record.json", "request.json")
    assert [a.name for a in ctx.output.artifacts] == list(ARTIFACTS)

    preds = read_predictions(tmp_path / "predictions.parquet")
    plan = load_run_plan(tmp_path / "plan.json")
    record = load_run_record(tmp_path / "record.json")
    req_raw = (tmp_path / "request.json").read_text(encoding="utf-8")
    assert req_raw == canonical_json(_request_doc()) + "\n"
    assert parse_request({"request": req_raw}) == parse_request(_params())

    assert preds.units == "K"
    assert preds.synthetic is False
    assert preds.run_id == "run-2026-07-01"
    assert preds.table.num_rows == 4

    assert plan.model_card == "fourcastnet3"
    assert plan.model_inputs == ("era5",)
    assert plan.input_sources == ("era5",)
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
    pkg_dir = Path(honua_nvidia.__file__).parent
    expected_code_text = "".join(
        f"{name} {file_sha256(pkg_dir / name)}\n"
        for name in ("earth2.py", "engine.py", "fire_weather.py")
    )
    assert record.code_digest == hashlib.sha256(expected_code_text.encode("utf-8")).hexdigest()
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
    """PACK: execute fails cleanly when model_weights is absent or card has no weights hash."""
    aifs_dir, fcn_dir = tmp_path / "aifs", tmp_path / "fcn"
    aifs_dir.mkdir()
    fcn_dir.mkdir()
    ctx_aifs = local_context(_params(model="aifs_single_1_1"), {}, aifs_dir, max_total_bytes=10**7)
    res_aifs = execute(ctx_aifs)
    assert not res_aifs.ok
    assert res_aifs.status == GpStatus.FAILED
    assert res_aifs.message and WEIGHTS_INPUT in res_aifs.message
    assert list(aifs_dir.iterdir()) == []

    ctx_fcn = local_context(_params(model="fourcastnet3"), {}, fcn_dir, max_total_bytes=10**7)
    res_fcn = execute(ctx_fcn)
    assert not res_fcn.ok
    assert res_fcn.status == GpStatus.FAILED
    assert (
        res_fcn.message == "Model card fourcastnet3 gives no weights hash; the model cannot be run."
    )
    assert list(fcn_dir.iterdir()) == []


def test_execute_fails_cleanly_on_non_tar_weights_file(tmp_path: Path) -> None:
    """PACK: execute returns GpResult.failed on a non-tar weights file without importing torch."""
    weights = tmp_path / "not_a_tar.bin"
    weights.write_bytes(b"not a tar archive")
    workdir = tmp_path / "work"
    workdir.mkdir()
    ctx = local_context(
        _params(model="aifs_single_1_1"),
        {WEIGHTS_INPUT: weights},
        workdir,
        max_total_bytes=10_000_000,
    )

    result = execute(ctx)

    assert not result.ok
    assert result.status == GpStatus.FAILED
    assert result.message
    assert "torch" not in sys.modules
    assert "earth2studio" not in sys.modules
    assert ctx.output.artifacts == ()
    assert list(workdir.iterdir()) == []


def test_execute_fails_cleanly_on_symlink_weights_archive(tmp_path: Path) -> None:
    """PACK: execute fails cleanly via checkpoint_sha256 when weights tar holds a symlink."""
    weights = tmp_path / "sym.tar"
    with tarfile.open(weights, "w") as archive:
        info = tarfile.TarInfo(name="weights.bin")
        info.size = 4
        archive.addfile(info, io.BytesIO(b"data"))
        link = tarfile.TarInfo(name="evil")
        link.type = tarfile.SYMTYPE
        link.linkname = "weights.bin"
        archive.addfile(link)
    workdir = tmp_path / "work"
    workdir.mkdir()
    ctx = local_context(
        _params(model="aifs_single_1_1"),
        {WEIGHTS_INPUT: weights},
        workdir,
        max_total_bytes=10_000_000,
    )

    result = execute(ctx)

    assert not result.ok
    assert result.status == GpStatus.FAILED
    assert result.message
    assert "torch" not in sys.modules
    assert "earth2studio" not in sys.modules
    assert list(workdir.iterdir()) == []


def test_run_refuses_non_forecast_engine_result(tmp_path: Path) -> None:
    """PACK: run refuses an engine return value that is not a Forecast or lacks an xr.Dataset."""
    ds = _grid_dataset(datetime(2026, 7, 1, 0, 0, tzinfo=UTC), [0, 6, 12, 18, 24])

    class _DuckEngine:
        def __init__(self, payload: Any) -> None:
            self._payload = payload

        def forecast(self, init_at: datetime, nsteps: int, seed: int) -> Any:
            return self._payload

    duck = SimpleNamespace(data=ds, input_digest=VALID_INPUT_DIGEST, device="cuda")
    ctx_a = local_context(_params(), {}, tmp_path, max_total_bytes=10_000_000)
    res_a = run(ctx_a, _DuckEngine(duck), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW)
    assert not res_a.ok
    assert res_a.status == GpStatus.FAILED
    assert res_a.message
    assert list(tmp_path.iterdir()) == []
    assert ctx_a.output.artifacts == ()

    bad_data: Any = "not-a-dataset"
    now = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    bad_fc = Forecast(
        data=bad_data, input_digest=VALID_INPUT_DIGEST, device="cuda", data_from=now, data_to=now
    )
    ctx_b = local_context(_params(), {}, tmp_path, max_total_bytes=10_000_000)
    res_b = run(
        ctx_b, _DuckEngine(bad_fc), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
    )
    assert not res_b.ok
    assert res_b.status == GpStatus.FAILED
    assert res_b.message
    assert list(tmp_path.iterdir()) == []


def test_run_uses_exception_name_when_value_error_has_empty_message(tmp_path: Path) -> None:
    """PACK: run returns a non-empty GpResult.failed message when a ValueError has empty text."""
    ctx = local_context(_params(), {}, tmp_path, max_total_bytes=10_000_000)
    engine = _FakeEngine(error=ValueError())

    result = run(ctx, engine, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW)

    assert not result.ok
    assert result.status == GpStatus.FAILED
    assert result.message == "ValueError"
    assert list(tmp_path.iterdir()) == []
    assert ctx.output.artifacts == ()


def _seed_original_run(orig_dir: Path, **param_overrides: Any) -> None:
    orig_dir.mkdir(exist_ok=True)
    ctx = local_context(_params(**param_overrides), {}, orig_dir, max_total_bytes=10_000_000)
    res = run(ctx, _FakeEngine(), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW)
    assert res.ok


def test_verify_rerun_reproduces_original_run(tmp_path: Path) -> None:
    """PACK: verify_rerun reproduces predictions from stored request under a later clock."""
    orig_dir, rerun_dir = tmp_path / "orig", tmp_path / "rerun"
    _seed_original_run(orig_dir)
    rerun_dir.mkdir()
    ctx = local_context({"request": "ignored"}, {}, rerun_dir, max_total_bytes=10_000_000)
    later = FIXED_NOW + timedelta(hours=3)
    engine = _FakeEngine()

    result = verify_rerun(
        orig_dir, ctx, engine, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: later
    )

    assert result.ok
    assert result.status == GpStatus.SUCCEEDED
    assert result.message is not None
    assert "reproduced" in result.message
    assert "4" in result.message
    assert len(engine.calls) == 1
    assert [a.name for a in ctx.output.artifacts] == list(ARTIFACTS)


def test_verify_rerun_reports_changed_predictions_with_zero_tolerance(tmp_path: Path) -> None:
    """PACK: verify_rerun reports differing unit count and max abs diff with zero tolerance."""
    orig_dir = tmp_path / "orig"
    _seed_original_run(orig_dir)

    rerun_a = tmp_path / "rerun_a"
    rerun_a.mkdir()
    ctx_a = local_context({}, {}, rerun_a, max_total_bytes=10_000_000)
    # stn_a is (lat=37.25 -> idx 1, lon=237.75 -> idx 1); leads idx 2 (12h) and idx 4 (24h).
    eng_a = _FakeEngine(t2m_offset={(2, 1, 1): 0.125, (4, 1, 1): -0.5})
    res_a = verify_rerun(
        orig_dir, ctx_a, eng_a, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
    )
    assert not res_a.ok
    assert res_a.status == GpStatus.FAILED
    assert res_a.message is not None
    assert "predictions differ" in res_a.message
    assert "2" in res_a.message
    assert format(0.5, ".6g") in res_a.message

    rerun_b = tmp_path / "rerun_b"
    rerun_b.mkdir()
    ctx_b = local_context({}, {}, rerun_b, max_total_bytes=10_000_000)
    tiny = 1e-12
    eng_b = _FakeEngine(t2m_offset={(2, 1, 1): tiny})
    res_b = verify_rerun(
        orig_dir, ctx_b, eng_b, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
    )
    expected_diff = abs((290.0 + 12.0 + tiny) - (290.0 + 12.0))
    assert not res_b.ok
    assert res_b.message is not None
    assert "predictions differ" in res_b.message
    assert "1" in res_b.message
    assert format(expected_diff, ".6g") in res_b.message


def test_verify_rerun_reports_different_unit_set(tmp_path: Path) -> None:
    """PACK: verify_rerun fails and states when original and rerun unit sets differ."""
    orig_dir, rerun_dir = tmp_path / "orig", tmp_path / "rerun"
    _seed_original_run(orig_dir)
    orig_preds = read_predictions(orig_dir / "predictions.parquet")
    data = orig_preds.table.to_pydict()
    trimmed = {k: v[:-1] for k, v in data.items()}
    shorter = make_predictions(
        trimmed, units=orig_preds.units, synthetic=orig_preds.synthetic, run_id=orig_preds.run_id
    )
    write_predictions(shorter, orig_dir / "predictions.parquet")

    rerun_dir.mkdir()
    ctx = local_context({"request": "ignored"}, {}, rerun_dir, max_total_bytes=10_000_000)
    result = verify_rerun(
        orig_dir, ctx, _FakeEngine(), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
    )
    assert not result.ok
    assert result.message is not None
    assert "predictions differ" in result.message
    assert "unit" in result.message and "set" in result.message


def test_verify_rerun_refuses_different_weights_and_code_without_calling_engine(
    tmp_path: Path,
) -> None:
    """PACK: verify_rerun refuses mismatched weights or code_digest before calling the engine."""
    orig_dir, rerun_a, rerun_b = tmp_path / "orig", tmp_path / "rerun_a", tmp_path / "rerun_b"
    _seed_original_run(orig_dir)
    rerun_a.mkdir()
    rerun_b.mkdir()

    eng_w = _FakeEngine()
    ctx_w = local_context({}, {}, rerun_a, max_total_bytes=10_000_000)
    res_w = verify_rerun(orig_dir, ctx_w, eng_w, weights_sha256="c" * 64, clock=lambda: FIXED_NOW)
    assert not res_w.ok
    assert res_w.message is not None and "weights differ" in res_w.message
    assert eng_w.calls == []
    assert list(rerun_a.iterdir()) == []

    rec_path = orig_dir / "record.json"
    rec_doc = json.loads(rec_path.read_text(encoding="utf-8"))
    rec_doc["code_digest"] = "d" * 64
    rec_path.write_text(canonical_json(rec_doc) + "\n", encoding="utf-8")

    eng_c = _FakeEngine()
    ctx_c = local_context({}, {}, rerun_b, max_total_bytes=10_000_000)
    res_c = verify_rerun(
        orig_dir, ctx_c, eng_c, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
    )
    assert not res_c.ok
    assert res_c.message is not None and "code differs" in res_c.message
    assert eng_c.calls == []
    assert list(rerun_b.iterdir()) == []


def test_verify_rerun_refuses_same_workdir_as_original(tmp_path: Path) -> None:
    """PACK: verify_rerun raises ValueError when context.workdir is original or links to it."""
    orig_dir = tmp_path / "orig"
    _seed_original_run(orig_dir)
    ctx_same = local_context({}, {}, orig_dir, max_total_bytes=10_000_000)
    eng = _FakeEngine()

    with pytest.raises(ValueError):
        verify_rerun(
            orig_dir, ctx_same, eng, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
        )
    assert eng.calls == []

    alias = tmp_path / "orig_link"
    alias.symlink_to(orig_dir)
    ctx_link = local_context({}, {}, alias, max_total_bytes=10_000_000)
    with pytest.raises(ValueError):
        verify_rerun(
            orig_dir, ctx_link, eng, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
        )
    assert eng.calls == []


@pytest.mark.parametrize("missing_file", ["request.json", "record.json", "predictions.parquet"])
def test_verify_rerun_fails_on_missing_or_corrupt_original_files(
    tmp_path: Path, missing_file: str
) -> None:
    """PACK: verify_rerun returns GpResult.failed when original artifacts are missing or bad."""
    orig_dir, rerun_dir = tmp_path / "orig", tmp_path / "rerun"
    _seed_original_run(orig_dir)
    (orig_dir / missing_file).unlink()
    rerun_dir.mkdir()
    ctx = local_context({"request": "ignored"}, {}, rerun_dir, max_total_bytes=10_000_000)
    eng = _FakeEngine()

    res = verify_rerun(
        orig_dir, ctx, eng, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
    )
    assert not res.ok
    assert res.status == GpStatus.FAILED
    assert res.message
    if missing_file in {"request.json", "record.json"}:
        assert eng.calls == []

    orig_bad, rerun_bad = tmp_path / "orig_bad", tmp_path / "rerun_bad"
    _seed_original_run(orig_bad)
    (orig_bad / "record.json").write_text("{not valid json", encoding="utf-8")
    rerun_bad.mkdir()
    ctx_bad = local_context({}, {}, rerun_bad, max_total_bytes=10_000_000)
    eng_bad = _FakeEngine()
    res_bad = verify_rerun(
        orig_bad, ctx_bad, eng_bad, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
    )
    assert not res_bad.ok
    assert eng_bad.calls == []

    orig_corrupt, rerun_corrupt = tmp_path / "orig_corrupt", tmp_path / "rerun_corrupt"
    _seed_original_run(orig_corrupt)
    (orig_corrupt / "predictions.parquet").write_bytes(b"not parquet")
    rerun_corrupt.mkdir()
    ctx_corrupt = local_context({}, {}, rerun_corrupt, max_total_bytes=10_000_000)
    res_corrupt = verify_rerun(
        orig_corrupt,
        ctx_corrupt,
        _FakeEngine(),
        weights_sha256=VALID_WEIGHTS_SHA,
        clock=lambda: FIXED_NOW,
    )
    assert not res_corrupt.ok
    assert res_corrupt.message


def test_verify_rerun_returns_run_failure_and_propagates_cancellation(tmp_path: Path) -> None:
    """PACK: verify_rerun returns a failed run result as is and lets JobCancelled pass through."""
    orig_dir, rerun_a, rerun_b = tmp_path / "orig", tmp_path / "rerun_a", tmp_path / "rerun_b"
    _seed_original_run(orig_dir)
    rerun_a.mkdir()
    rerun_b.mkdir()

    ctx_a = local_context({}, {}, rerun_a, max_total_bytes=10_000_000)
    res_a = verify_rerun(
        orig_dir,
        ctx_a,
        _FakeEngine(error=ValueError("rerun boom")),
        weights_sha256=VALID_WEIGHTS_SHA,
        clock=lambda: FIXED_NOW,
    )
    assert not res_a.ok
    assert res_a.message == "rerun boom"

    ctx_b = local_context({}, {}, rerun_b, max_total_bytes=10_000_000)
    ctx_b.cancellation.cancel()
    eng_b = _FakeEngine()
    with pytest.raises(JobCancelled):
        verify_rerun(
            orig_dir, ctx_b, eng_b, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
        )
    assert eng_b.calls == []


def test_models_registry_matches_standard() -> None:
    """PACK: MODELS and UNITS define the three models, licences, checkpoints, and variables."""
    assert set(MODELS) == {"fourcastnet3", "aifs_single_1_1", "gfs"}
    assert MODELS["fourcastnet3"] == Model(
        "fourcastnet3",
        "era5",
        "apache-2.0",
        None,
        {"t2m": ("t2m",), "ws10m": ("u10m", "v10m")},
    )
    assert MODELS["aifs_single_1_1"] == Model(
        "aifs_single_1_1",
        "era5",
        "cc-by-4.0",
        "aifs-single-mse-1.1.ckpt",
        {"t2m": ("t2m",), "d2m": ("d2m",), "tp06": ("tp06",), "ws10m": ("u10m", "v10m")},
    )
    assert MODELS["gfs"] == Model(
        None,
        "gfs",
        None,
        None,
        {"t2m": ("t2m",), "d2m": ("d2m",), "tp06": ("tp06",), "ws10m": ("u10m", "v10m")},
    )
    assert UNITS == {"t2m": "K", "d2m": "K", "tp06": "m", "ws10m": "m s-1"}


def test_parse_request_refuses_missing_model() -> None:
    """PACK: parse_request refuses a request omitting model because model has no default."""
    doc = _request_doc()
    del doc["model"]
    with pytest.raises(ValueError):
        parse_request({"request": json.dumps(doc)})


@pytest.mark.parametrize(
    ("model", "variable"),
    [
        ("fourcastnet3", "t2m"),
        ("fourcastnet3", "ws10m"),
        ("aifs_single_1_1", "t2m"),
        ("aifs_single_1_1", "d2m"),
        ("aifs_single_1_1", "tp06"),
        ("aifs_single_1_1", "ws10m"),
        ("gfs", "t2m"),
        ("gfs", "d2m"),
        ("gfs", "tp06"),
        ("gfs", "ws10m"),
    ],
)
def test_run_every_model_and_variable_loads_with_honua_fire(
    tmp_path: Path, model: str, variable: str
) -> None:
    """PACK: run produces four honua-fire artifacts for every model and supported variable."""
    spec = MODELS[model]
    weights = None if spec.card is None else VALID_WEIGHTS_SHA
    device = "cpu" if spec.card is None else "cuda"
    ctx = local_context(
        _params(model=model, variable=variable, arm=model),
        {},
        tmp_path,
        max_total_bytes=10_000_000,
    )
    result = run(ctx, _FakeEngine(device=device), weights_sha256=weights, clock=lambda: FIXED_NOW)

    assert result.ok
    assert [a.name for a in ctx.output.artifacts] == list(ARTIFACTS)
    preds = read_predictions(tmp_path / "predictions.parquet")
    plan = load_run_plan(tmp_path / "plan.json")
    record = load_run_record(tmp_path / "record.json")
    req_raw = (tmp_path / "request.json").read_text(encoding="utf-8")

    assert parse_request({"request": req_raw}).model == model
    assert preds.units == UNITS[variable]
    assert preds.table.num_rows == 4
    assert plan.model_card == spec.card
    assert plan.input_sources == (spec.source,)
    assert record.weights_sha256 == weights
    assert record.weights_licence == spec.licence
    assert record.inputs[0].source == spec.source
    assert record.device == device


def test_aifs_plan_fit_passes_after_training_and_fails_inside_training(tmp_path: Path) -> None:
    """PACK: honua_fire.fit passes AIFS plan after training years and fails inside them."""
    after_dir, inside_dir = tmp_path / "after", tmp_path / "inside"
    after_dir.mkdir()
    inside_dir.mkdir()

    ctx_after = local_context(
        _params(model="aifs_single_1_1", arm="aifs", variable="tp06"),
        {},
        after_dir,
        max_total_bytes=10_000_000,
    )
    res_after = run(
        ctx_after, _FakeEngine(), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
    )
    assert res_after.ok
    plan_after = load_run_plan(after_dir / "plan.json")
    rec_after = load_run_record(after_dir / "record.json")
    c_after = _sample_contract(rec_after.folds[0].scored)
    m_after, l_after = check_fit(
        c_after,
        plan_after,
        load_model_cards(),
        load_source_cards(),
        default_policy().licences_allowed,
    )
    assert m_after.status == CheckStatus.PASS
    assert l_after.status == CheckStatus.PASS

    ctx_in = local_context(
        _params(
            model="aifs_single_1_1",
            arm="aifs",
            variable="d2m",
            init_at="2022-07-01T00:00:00Z",
            clusters={"2022-07-01": "day:2022-07-01", "2022-07-02": "day:2022-07-02"},
        ),
        {},
        inside_dir,
        max_total_bytes=10_000_000,
    )
    res_in = run(ctx_in, _FakeEngine(), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW)
    assert res_in.ok
    plan_in = load_run_plan(inside_dir / "plan.json")
    rec_in = load_run_record(inside_dir / "record.json")
    c_in = _sample_contract(rec_in.folds[0].scored)
    m_in, l_in = check_fit(
        c_in, plan_in, load_model_cards(), load_source_cards(), default_policy().licences_allowed
    )
    assert m_in.status == CheckStatus.FAIL
    assert l_in.status == CheckStatus.PASS


def test_gfs_plan_names_no_card_no_weights_and_source_gfs(tmp_path: Path) -> None:
    """PACK: gfs run writes a card-free plan, None weights and licence, and gfs source."""
    ctx = local_context(
        _params(model="gfs", arm="gfs", variable="d2m"),
        {},
        tmp_path,
        max_total_bytes=10_000_000,
    )
    result = run(ctx, _FakeEngine(device="cpu"), weights_sha256=None, clock=lambda: FIXED_NOW)

    assert result.ok
    plan = load_run_plan(tmp_path / "plan.json")
    record = load_run_record(tmp_path / "record.json")
    assert plan.model_card is None
    assert plan.model_inputs == ()
    assert plan.input_sources == ("gfs",)
    assert plan.variables == ()
    assert plan.lead_hours == ()
    assert plan.area is not None
    assert record.weights_sha256 is None
    assert record.weights_licence is None
    assert record.inputs[0].source == "gfs"
    assert record.device == "cpu"

    c = _sample_contract(record.folds[0].scored)
    m_res, l_res = check_fit(
        c, plan, load_model_cards(), load_source_cards(), default_policy().licences_allowed
    )
    assert m_res.status == CheckStatus.NOT_APPLICABLE
    assert l_res.status == CheckStatus.PASS


@pytest.mark.parametrize(
    ("model", "weights"),
    [
        ("gfs", VALID_WEIGHTS_SHA),
        ("fourcastnet3", None),
        ("aifs_single_1_1", None),
    ],
)
def test_run_refuses_weights_mismatch_before_calling_engine(
    tmp_path: Path, model: str, weights: str | None
) -> None:
    """PACK: run refuses weights for gfs and None weights for card models before engine runs."""
    ctx = local_context(_params(model=model), {}, tmp_path, max_total_bytes=10_000_000)
    eng = _FakeEngine()

    result = run(ctx, eng, weights_sha256=weights, clock=lambda: FIXED_NOW)

    assert not result.ok
    assert result.status == GpStatus.FAILED
    assert eng.calls == []
    assert list(tmp_path.iterdir()) == []
    assert ctx.output.artifacts == ()


@pytest.mark.parametrize(
    ("variable", "engine_kwargs"),
    [
        ("d2m", {"include_d2m": False}),
        ("tp06", {"include_tp06": False}),
    ],
)
def test_run_refuses_missing_d2m_or_tp06_from_engine(
    tmp_path: Path, variable: str, engine_kwargs: dict[str, Any]
) -> None:
    """PACK: run refuses an AIFS forecast missing requested d2m or tp06 variable."""
    ctx = local_context(
        _params(model="aifs_single_1_1", variable=variable),
        {},
        tmp_path,
        max_total_bytes=10_000_000,
    )
    res = run(
        ctx, _FakeEngine(**engine_kwargs), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
    )
    assert not res.ok
    assert list(tmp_path.iterdir()) == []


def test_execute_refuses_bad_request_and_gfs_weights_without_heavy_imports(tmp_path: Path) -> None:
    """PACK: execute fails cleanly on bad request or gfs with weights without heavy imports."""
    work_a, work_b, work_c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    work_a.mkdir()
    work_b.mkdir()
    work_c.mkdir()

    ctx_bad = local_context(
        _params(schema="honua.nvidia.fire-weather-request/v1"),
        {},
        work_a,
        max_total_bytes=10_000_000,
    )
    res_bad = execute(ctx_bad)
    assert not res_bad.ok
    assert res_bad.status == GpStatus.FAILED

    weights = tmp_path / "dummy.tar"
    weights.write_bytes(b"unused")
    ctx_gfs = local_context(
        _params(model="gfs"), {WEIGHTS_INPUT: weights}, work_b, max_total_bytes=10_000_000
    )
    res_gfs = execute(ctx_gfs)
    assert not res_gfs.ok
    assert res_gfs.message is not None and "no weights" in res_gfs.message

    ctx_aifs = local_context(
        _params(model="aifs_single_1_1"), {}, work_c, max_total_bytes=10_000_000
    )
    res_aifs = execute(ctx_aifs)
    assert not res_aifs.ok
    assert res_aifs.message is not None and WEIGHTS_INPUT in res_aifs.message

    assert "torch" not in sys.modules
    assert "earth2studio" not in sys.modules


@pytest.mark.parametrize("model", ["fourcastnet3", "aifs_single_1_1"])
def test_execute_refuses_weights_path_that_is_not_a_file(tmp_path: Path, model: str) -> None:
    """PACK: execute returns GpResult.failed when model_weights is invalid or card lacks hash."""
    workdir = tmp_path / f"work_{model}"
    workdir.mkdir()
    not_a_file_dir = tmp_path / f"dir_{model}"
    not_a_file_dir.mkdir()
    missing_file = tmp_path / f"missing_{model}.tar"
    base_ctx = local_context(_params(model=model), {}, workdir, max_total_bytes=10_000_000)

    for bad_weights in (not_a_file_dir, missing_file, str(missing_file)):
        bad_inputs: Any = {WEIGHTS_INPUT: bad_weights}
        ctx = GpContext(
            params=base_ctx.params,
            inputs=bad_inputs,
            client=None,
            output=OutputSink(max_total_bytes=10_000_000),
            progress=base_ctx.progress,
            log=base_ctx.log,
            cancellation=CancellationToken(),
            workdir=workdir,
        )
        res = execute(ctx)
        assert not res.ok
        assert res.status == GpStatus.FAILED
        if model == "aifs_single_1_1":
            assert res.message and WEIGHTS_INPUT in res.message
        else:
            assert res.message == (
                "Model card fourcastnet3 gives no weights hash; the model cannot be run."
            )
        assert list(workdir.iterdir()) == []
    assert "torch" not in sys.modules
    assert "earth2studio" not in sys.modules


def test_verify_rerun_gfs_none_weights_and_mismatch_refusals(tmp_path: Path) -> None:
    """PACK: verify_rerun treats two None weights as equal and refuses None vs hash mismatches."""
    gfs_orig, gfs_ok, gfs_bad = tmp_path / "gfs_orig", tmp_path / "gfs_ok", tmp_path / "gfs_bad"
    gfs_orig.mkdir()
    gfs_ok.mkdir()
    gfs_bad.mkdir()
    ctx_orig = local_context(
        _params(model="gfs", arm="gfs", variable="tp06"), {}, gfs_orig, max_total_bytes=10_000_000
    )
    assert run(ctx_orig, _FakeEngine(device="cpu"), weights_sha256=None, clock=lambda: FIXED_NOW).ok

    ctx_ok = local_context({}, {}, gfs_ok, max_total_bytes=10_000_000)
    res_ok = verify_rerun(
        gfs_orig, ctx_ok, _FakeEngine(device="cpu"), weights_sha256=None, clock=lambda: FIXED_NOW
    )
    assert res_ok.ok
    assert res_ok.message is not None and "reproduced" in res_ok.message

    eng_bad = _FakeEngine(device="cpu")
    ctx_bad = local_context({}, {}, gfs_bad, max_total_bytes=10_000_000)
    res_bad = verify_rerun(
        gfs_orig, ctx_bad, eng_bad, weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
    )
    assert not res_bad.ok
    assert res_bad.message is not None and "weights differ" in res_bad.message
    assert eng_bad.calls == []

    card_orig, card_bad = tmp_path / "card_orig", tmp_path / "card_bad"
    _seed_original_run(card_orig, model="aifs_single_1_1")
    card_bad.mkdir()
    eng_card = _FakeEngine()
    ctx_card = local_context({}, {}, card_bad, max_total_bytes=10_000_000)
    res_card = verify_rerun(
        card_orig, ctx_card, eng_card, weights_sha256=None, clock=lambda: FIXED_NOW
    )
    assert not res_card.ok
    assert res_card.message is not None and "weights differ" in res_card.message
    assert eng_card.calls == []


def test_aifs_record_passes_check_fit_record_and_asof_and_wrong_hash_fails(tmp_path: Path) -> None:
    """PACK: AIFS run record passes check_fit_record and check_asof; wrong hash fails fit.model."""
    card = load_model_cards()["aifs_single_1_1"]
    assert card.weights.sha256 is not None
    init_at = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    ok_dir, bad_dir = tmp_path / "ok", tmp_path / "bad"
    ok_dir.mkdir()
    bad_dir.mkdir()
    params = _params(
        model="aifs_single_1_1",
        arm="aifs_single_1_1",
        variable="t2m",
        delay_hours=120,
        lead_hours=[120, 126],
        clusters={"2026-07-06": "day:2026-07-06"},
    )
    eng = _FakeEngine(data_from=init_at - timedelta(hours=6), data_to=init_at)

    res_ok = run(
        local_context(params, {}, ok_dir, max_total_bytes=10_000_000),
        eng,
        weights_sha256=card.weights.sha256,
        clock=lambda: FIXED_NOW,
    )
    assert res_ok.ok
    preds_ok = read_predictions(ok_dir / "predictions.parquet")
    rec_ok = load_run_record(ok_dir / "record.json")
    assert rec_ok.inputs[0].data_from == init_at - timedelta(hours=6)
    assert rec_ok.inputs[0].data_to == init_at

    c_ok = _sample_contract(rec_ok.folds[0].scored)
    cards, sources = load_model_cards(), load_source_cards()
    licences = default_policy().licences_allowed
    m_ok, l_ok = check_fit_record(c_ok, rec_ok, preds_ok, cards, sources, licences)
    assert m_ok.status == CheckStatus.PASS
    assert l_ok.status == CheckStatus.PASS
    assert check_asof(c_ok, preds_ok, rec_ok, sources).status == CheckStatus.PASS

    res_bad = run(
        local_context(params, {}, bad_dir, max_total_bytes=10_000_000),
        eng,
        weights_sha256="0" * 64,
        clock=lambda: FIXED_NOW,
    )
    assert res_bad.ok
    preds_bad = read_predictions(bad_dir / "predictions.parquet")
    rec_bad = load_run_record(bad_dir / "record.json")
    m_bad, _ = check_fit_record(c_ok, rec_bad, preds_bad, cards, sources, licences)
    assert m_bad.status == CheckStatus.FAIL


def test_execute_refuses_unmatched_checkpoint_and_file_exists_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PACK: execute fails cleanly on wrong checkpoint, missing card hash, and FileExistsError."""
    tar_path = tmp_path / "wrong.tar"
    with tarfile.open(tar_path, "w") as archive:
        info = tarfile.TarInfo(name="wrong.ckpt")
        info.size = 5
        archive.addfile(info, io.BytesIO(b"wrong"))

    work_a = tmp_path / "aifs_wrong"
    work_a.mkdir()
    res_a = execute(
        local_context(
            _params(model="aifs_single_1_1"),
            {WEIGHTS_INPUT: tar_path},
            work_a,
            max_total_bytes=10_000_000,
        )
    )
    assert not res_a.ok
    assert res_a.message == (
        "the weights archive's aifs-single-mse-1.1.ckpt does not have the SHA-256 the "
        "model card gives"
    )
    assert not (work_a / "model").exists()

    work_b = tmp_path / "fcn_nohash"
    work_b.mkdir()
    res_b = execute(
        local_context(
            _params(model="fourcastnet3"),
            {WEIGHTS_INPUT: tar_path},
            work_b,
            max_total_bytes=10_000_000,
        )
    )
    assert not res_b.ok
    assert (
        res_b.message == "Model card fourcastnet3 gives no weights hash; the model cannot be run."
    )
    assert not (work_b / "model").exists()

    fake_hash = hashlib.sha256(b"wrong").hexdigest()
    monkeypatch.setattr(engine_mod, "checkpoint_sha256", lambda _p, _n, _e: fake_hash)

    def _exists(_model: str, _weights: Path | None, _workdir: Path) -> Any:
        raise FileExistsError("model folder already exists")

    monkeypatch.setattr(engine_mod, "load_engine", _exists)
    work_c = tmp_path / "exists"
    work_c.mkdir()
    res_c = execute(
        local_context(
            _params(model="aifs_single_1_1"),
            {WEIGHTS_INPUT: tar_path},
            work_c,
            max_total_bytes=10_000_000,
        )
    )
    assert not res_c.ok
    assert res_c.message == "model folder already exists"


def test_run_refuses_bad_forecast_data_times(tmp_path: Path) -> None:
    """PACK: run refuses Forecast data_from or data_to lacking timezone or out of order."""
    init_at = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    naive = datetime(2026, 7, 1, 0, 0)
    bad_cases = [
        (naive, init_at),
        (init_at, naive),
        (init_at + timedelta(hours=6), init_at),
    ]
    for idx, (d_from, d_to) in enumerate(bad_cases):
        wd = tmp_path / f"bad_{idx}"
        wd.mkdir()
        ctx = local_context(_params(), {}, wd, max_total_bytes=10_000_000)
        res = run(
            ctx,
            _FakeEngine(data_from=d_from, data_to=d_to),
            weights_sha256=VALID_WEIGHTS_SHA,
            clock=lambda: FIXED_NOW,
        )
        assert not res.ok
        assert list(wd.iterdir()) == []


def test_code_digest_covers_three_files_and_changes_on_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PACK: _code_digest matches hand-computed SHA-256 and changes when any of 3 files changes."""
    names = ("earth2.py", "engine.py", "fire_weather.py")
    for name in names:
        (tmp_path / name).write_text(f"# {name}\n", encoding="utf-8")
    monkeypatch.setattr(fw_mod, "_CODE_DIR", tmp_path)

    def _expected() -> str:
        text = "".join(f"{n} {file_sha256(tmp_path / n)}\n" for n in names)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    base = fw_mod._code_digest()
    assert base == _expected()
    for name in names:
        orig = (tmp_path / name).read_text(encoding="utf-8")
        (tmp_path / name).write_text(orig + "# changed\n", encoding="utf-8")
        changed = fw_mod._code_digest()
        assert changed != base
        assert changed == _expected()
        (tmp_path / name).write_text(orig, encoding="utf-8")


def test_parse_request_turns_recursion_error_into_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PACK: parse_request treats JSON RecursionError as ValueError."""

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(json, "loads", _boom)
    with pytest.raises(ValueError, match="nested"):
        parse_request(_params())


def test_run_refuses_longitude_span_over_180_degrees(tmp_path: Path) -> None:
    """PACK: run refuses stations spanning over 180 degrees longitude and names the span."""
    bad_stations = [
        {"id": "west", "lat": 37.25, "lon": -179.0},
        {"id": "east", "lat": 37.25, "lon": 179.0},
    ]
    ctx = local_context(_params(stations=bad_stations), {}, tmp_path, max_total_bytes=10_000_000)
    res = run(ctx, _FakeEngine(), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW)
    assert not res.ok
    assert res.message is not None and "358" in res.message
    assert list(tmp_path.iterdir()) == []

    edge_dir = tmp_path / "edge"
    edge_dir.mkdir()
    edge_stations = [
        {"id": "west", "lat": 37.25, "lon": 0.0},
        {"id": "east", "lat": 37.25, "lon": 180.0},
    ]
    # Use _FakeEngine with grid covering lon 0 and 180: test via direct error message check.
    # Grid in _FakeEngine only covers 237.5..238.25, so station check fails inside earth2.sample
    # rather than the longitude span check!
    ctx_edge = local_context(
        _params(stations=edge_stations), {}, edge_dir, max_total_bytes=10_000_000
    )
    res_edge = run(
        ctx_edge, _FakeEngine(), weights_sha256=VALID_WEIGHTS_SHA, clock=lambda: FIXED_NOW
    )
    assert not res_edge.ok
    assert res_edge.message is not None and "span" not in res_edge.message


def _write_tar(path: Path, files: list[tuple[str, bytes]]) -> None:
    with tarfile.open(path, "w") as archive:
        for name, data in files:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def test_execute_enforces_checkpoint_name_and_extra_loadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PACK: v16 execute rejects swapped name, extra .ckpt, and None checkpoint with no unpack."""
    name = "aifs-single-mse-1.1.ckpt"
    good = b"good-checkpoint"
    good_sha = hashlib.sha256(good).hexdigest()
    cards = load_model_cards()
    aifs_card = cards["aifs_single_1_1"]
    patched = dict(cards)
    patched["aifs_single_1_1"] = aifs_card.model_copy(
        update={"weights": aifs_card.weights.model_copy(update={"sha256": good_sha})}
    )
    monkeypatch.setattr(fw_mod.modelcards, "load_model_cards", lambda: patched)

    swapped = tmp_path / "swapped.tar"
    _write_tar(swapped, [(name, b"bad-checkpoint"), ("other.ckpt", good)])
    work_swapped = tmp_path / "work_swapped"
    work_swapped.mkdir()
    res_swapped = execute(
        local_context(
            _params(model="aifs_single_1_1"),
            {WEIGHTS_INPUT: swapped},
            work_swapped,
            max_total_bytes=10_000_000,
        )
    )
    assert not res_swapped.ok
    assert res_swapped.message == (
        f"the weights archive's {name} does not have the SHA-256 the model card gives"
    )
    assert list(work_swapped.iterdir()) == []

    extra = tmp_path / "extra.tar"
    _write_tar(extra, [(name, good), ("second.ckpt", b"extra")])
    work_extra = tmp_path / "work_extra"
    work_extra.mkdir()
    res_extra = execute(
        local_context(
            _params(model="aifs_single_1_1"),
            {WEIGHTS_INPUT: extra},
            work_extra,
            max_total_bytes=10_000_000,
        )
    )
    assert not res_extra.ok
    assert res_extra.message == "the weights archive holds another loadable file: second.ckpt"
    assert list(work_extra.iterdir()) == []

    no_ckpt_models = dict(MODELS)
    no_ckpt_models["aifs_single_1_1"] = Model(
        "aifs_single_1_1",
        "era5",
        "cc-by-4.0",
        None,
        MODELS["aifs_single_1_1"].variables,
    )
    monkeypatch.setattr(fw_mod, "MODELS", no_ckpt_models)
    work_no_ckpt = tmp_path / "work_no_ckpt"
    work_no_ckpt.mkdir()
    res_no_ckpt = execute(
        local_context(
            _params(model="aifs_single_1_1"),
            {WEIGHTS_INPUT: extra},
            work_no_ckpt,
            max_total_bytes=10_000_000,
        )
    )
    assert not res_no_ckpt.ok
    assert (
        res_no_ckpt.message
        == "Model card aifs_single_1_1 gives no weights hash; the model cannot be run."
    )
    assert list(work_no_ckpt.iterdir()) == []


def test_execute_raises_job_cancelled_before_hashing_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PACK: execute raises JobCancelled before hashing weights or loading any engine."""
    weights = tmp_path / "unused.tar"
    weights.write_bytes(b"unused")
    workdir = tmp_path / "work"
    workdir.mkdir()
    ctx = local_context(
        _params(model="aifs_single_1_1"),
        {WEIGHTS_INPUT: weights},
        workdir,
        max_total_bytes=10_000_000,
    )
    ctx.cancellation.cancel()
    calls: list[str] = []

    def _no_hash(*_args: Any, **_kwargs: Any) -> str:
        calls.append("checkpoint_sha256")
        raise AssertionError("checkpoint_sha256 should not be called when cancelled")

    def _no_load(*_args: Any, **_kwargs: Any) -> Any:
        calls.append("load_engine")
        raise AssertionError("load_engine should not be called when cancelled")

    monkeypatch.setattr(engine_mod, "checkpoint_sha256", _no_hash)
    monkeypatch.setattr(engine_mod, "load_engine", _no_load)
    with pytest.raises(JobCancelled):
        execute(ctx)
    assert calls == []
    assert list(workdir.iterdir()) == []
