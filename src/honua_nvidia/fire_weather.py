"""Fire-weather pack turning model forecasts into honua-fire artifacts."""

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

import xarray as xr
from honua_fire import contract, modelcards, policy, predictions
from honua_fire.run import RUN_SCHEMA, Area, Fold, InputUse, RunPlan, RunRecord, load_run_record

from honua_nvidia import __version__, earth2
from honua_nvidia.contract import GpContext, GpResult

__all__ = [
    "REQUEST_SCHEMA",
    "STEP_HOURS",
    "MODELS",
    "UNITS",
    "ARTIFACTS",
    "WEIGHTS_INPUT",
    "Model",
    "Request",
    "Forecast",
    "Engine",
    "parse_request",
    "run",
    "execute",
    "verify_rerun",
]

REQUEST_SCHEMA = "honua.nvidia.fire-weather-request/v2"
STEP_HOURS = 6
UNITS: dict[str, str] = {"t2m": "K", "d2m": "K", "tp06": "m", "ws10m": "m s-1"}
ARTIFACTS = ("predictions.parquet", "plan.json", "record.json", "request.json")
WEIGHTS_INPUT = "model_weights"


@dataclass(frozen=True)
class Model:
    card: str | None
    source: str
    licence: str | None
    checkpoint: str | None
    variables: Mapping[str, tuple[str, ...]]


_FULL_VARS = {"t2m": ("t2m",), "d2m": ("d2m",), "tp06": ("tp06",), "ws10m": ("u10m", "v10m")}
MODELS: dict[str, Model] = {
    "fourcastnet3": Model(
        "fourcastnet3", "era5", "apache-2.0", None, {"t2m": ("t2m",), "ws10m": ("u10m", "v10m")}
    ),
    "aifs_single_1_1": Model(
        "aifs_single_1_1", "era5", "cc-by-4.0", "aifs-single-mse-1.1.ckpt", dict(_FULL_VARS)
    ),
    "gfs": Model(None, "gfs", None, None, dict(_FULL_VARS)),
}

_REQ_HEAD = "schema model run_id arm namespace variable init_at lead_hours stations clusters"
_REQUEST_KEYS = frozenset(f"{_REQ_HEAD} delay_hours seed".split())
_STATION_KEYS = frozenset({"id", "lat", "lon"})
_NAMESPACE_RE = re.compile(r"[a-z][a-z0-9_]*", re.ASCII)
_HEX64_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
_CODE_DIR = Path(__file__).resolve().parent
_CODE_FILES = ("earth2.py", "engine.py", "fire_weather.py")


@dataclass(frozen=True)
class Request:
    run_id: str
    arm: str
    namespace: str
    variable: str
    init_at: datetime
    lead_hours: tuple[int, ...]
    stations: tuple[earth2.Station, ...]
    clusters: dict[str, str]
    delay_hours: int
    seed: int
    model: str


@dataclass(frozen=True)
class Forecast:
    data: xr.Dataset
    input_digest: str
    device: str
    data_from: datetime
    data_to: datetime


class Engine(Protocol):
    def forecast(self, init_at: datetime, nsteps: int, seed: int) -> Forecast: ...


def _check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _fail(exc: BaseException) -> GpResult:
    return GpResult.failed(str(exc) or type(exc).__name__)


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out = dict(pairs)
    _check(len(out) == len(pairs), "duplicate key in request JSON.")
    return out


def _req_hex64(value: object, name: str) -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be 64 lower-case hex characters.")
    return value


def _req_int0(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int.")
    return value


def _parse_init_at(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("init_at must be an ISO-8601 timestamp string.")
    dt = datetime.fromisoformat(value)
    _check(dt.tzinfo is not None and dt.utcoffset() == timedelta(0), "init_at must be UTC.")
    utc = dt.astimezone(UTC)
    _check(not (utc.minute or utc.second or utc.microsecond or utc.hour % STEP_HOURS), "bad init.")
    return utc


def _parse_lead_hours(value: object) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("lead_hours must be a non-empty list.")
    bad = [x for x in value if isinstance(x, bool) or not isinstance(x, int) or x <= 0]
    _check(not bad and all(int(x) % STEP_HOURS == 0 for x in value), "bad lead_hours.")
    leads = tuple(sorted(int(x) for x in value))
    _check(len(set(leads)) == len(leads), "duplicate lead hour.")
    return leads


def _parse_stations(value: object) -> tuple[earth2.Station, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("stations must be a non-empty list.")
    _check(all(isinstance(x, dict) and set(x) == _STATION_KEYS for x in value), "bad station.")
    out = tuple(earth2.Station(id=x["id"], lat=x["lat"], lon=x["lon"]) for x in value)
    _check(len({st.id for st in out}) == len(out), "duplicate station id.")
    return out


def _code_digest() -> str:
    text = "".join(f"{name} {policy.file_sha256(_CODE_DIR / name)}\n" for name in _CODE_FILES)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_fc_times(fc: Forecast) -> tuple[datetime, datetime]:
    for val in (fc.data_from, fc.data_to):
        _check(isinstance(val, datetime) and val.utcoffset() is not None, "naive forecast time.")
    data_from, data_to = fc.data_from.astimezone(UTC), fc.data_to.astimezone(UTC)
    _check(data_from <= data_to, "forecast data_from must not be after data_to.")
    return data_from, data_to


def _parse_request_doc(params: Mapping[str, object]) -> tuple[Request, dict[str, object]]:
    raw = params.get("request") if isinstance(params, Mapping) else None
    if not isinstance(raw, str):
        raise ValueError("params must be a mapping holding a JSON string under 'request'.")
    try:
        doc = json.loads(raw, object_pairs_hook=_unique_pairs)
    except RecursionError as exc:
        raise ValueError(f"request JSON is too deeply nested: {exc}") from exc
    if not isinstance(doc, dict) or set(doc.keys()) != _REQUEST_KEYS:
        raise ValueError("request JSON must be an object with the exact required keys.")
    _check(doc["schema"] == REQUEST_SCHEMA, f"schema must equal {REQUEST_SCHEMA!r}.")
    model = doc["model"]
    if not isinstance(model, str) or model not in MODELS:
        raise ValueError(f"unknown model: {model!r}.")
    run_id, arm, ns, var = doc["run_id"], doc["arm"], doc["namespace"], doc["variable"]
    if not all(isinstance(v, str) for v in (run_id, arm, ns, var)):
        raise ValueError("run_id, arm, namespace, and variable must be strings.")
    assert isinstance(run_id, str) and isinstance(arm, str)
    assert isinstance(ns, str) and isinstance(var, str)
    _check(bool(run_id.strip() and arm.strip()), "run_id and arm must be non-empty.")
    _check(_NAMESPACE_RE.fullmatch(ns) is not None, "bad namespace.")
    _check(var in UNITS and var in MODELS[model].variables, "unsupported variable for model.")
    clusters = doc["clusters"]
    if not isinstance(clusters, dict):
        raise ValueError("clusters must be an object of text to text.")
    _check(all(isinstance(k, str) and isinstance(v, str) for k, v in clusters.items()), "bad map.")
    init, leads = _parse_init_at(doc["init_at"]), _parse_lead_hours(doc["lead_hours"])
    st = _parse_stations(doc["stations"])
    delay, seed = _req_int0(doc["delay_hours"], "delay_hours"), _req_int0(doc["seed"], "seed")
    return Request(run_id, arm, ns, var, init, leads, st, dict(clusters), delay, seed, model), doc


def parse_request(params: Mapping[str, object]) -> Request:
    """Parse and check the JSON request string in params['request']."""
    return _parse_request_doc(params)[0]


def _call_clock(clock: Callable[[], datetime]) -> datetime:
    ts = clock()
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() != timedelta(0):
        raise ValueError("clock must return a datetime with UTC offset zero.")
    return ts.astimezone(UTC)


def _station_lons(stations: tuple[earth2.Station, ...]) -> list[float]:
    lons = [st.lon - 360.0 if st.lon > 180.0 else st.lon for st in stations]
    _check((span := max(lons) - min(lons)) <= 180.0, f"station longitudes span {span:g} degrees.")
    return lons


def _make_plan(
    spec: Model,
    needed: tuple[str, ...],
    req: Request,
    lons: list[float],
    kept: tuple[earth2.Sample, ...],
) -> RunPlan:
    lats, valid = [st.lat for st in req.stations], [s.valid_at for s in kept]
    area = Area(west=min(lons), south=min(lats), east=max(lons), north=max(lats))
    has_card = spec.card is not None
    return RunPlan(
        model_card=spec.card,
        model_inputs=(spec.source,) if has_card else (),
        input_sources=(spec.source,),
        variables=needed if has_card else (),
        area=area,
        lead_hours=req.lead_hours if has_card else (),
        valid_from=min(valid),
        valid_to=max(valid),
    )


def _build_outputs(
    context: GpContext, engine: Engine, weights_sha256: str | None, clock: Callable[[], datetime]
) -> tuple[predictions.PredictionSet, RunPlan, RunRecord, str]:
    req, raw_doc = _parse_request_doc(context.params)
    req_text = contract.canonical_json(raw_doc) + "\n"
    context.cancellation.raise_if_cancelled()
    spec = MODELS[req.model]
    lons = _station_lons(req.stations)
    if spec.card is None:
        _check(weights_sha256 is None, "model takes no weights; weights_sha256 must be None.")
        clean_weights: str | None = None
    else:
        clean_weights = _req_hex64(weights_sha256, "weights_sha256")
    started = _call_clock(clock)
    fc = engine.forecast(req.init_at, max(req.lead_hours) // STEP_HOURS, req.seed)
    if not isinstance(fc, Forecast) or not isinstance(fc.data, xr.Dataset):
        raise ValueError("engine must return a Forecast holding an xarray.Dataset.")
    data_from, data_to = _check_fc_times(fc)
    needed = spec.variables[req.variable]
    _check(all(n in fc.data.data_vars for n in needed), f"forecast missing variables {needed}.")
    input_digest = _req_hex64(fc.input_digest, "input_digest")
    data = earth2.wind_speed(fc.data) if req.variable == "ws10m" else fc.data
    all_samples = earth2.sample(data, req.stations, req.variable)
    _check(all(s.init_at == req.init_at for s in all_samples), "forecast time != init_at.")
    kept = tuple(s for s in all_samples if s.lead_hours in req.lead_hours)
    _check({s.lead_hours for s in kept} == set(req.lead_hours), "missing requested lead hours.")
    preds = earth2.to_predictions(
        kept,
        arm=req.arm,
        units=UNITS[req.variable],
        run_id=req.run_id,
        namespace=req.namespace,
        delay_hours=req.delay_hours,
        clusters=req.clusters,
        synthetic=False,
    )
    plan, finished = _make_plan(spec, needed, req, lons, kept), _call_clock(clock)
    scored = tuple(sorted({str(c) for c in preds.table.column("cluster_id").to_pylist()}))
    inp = InputUse(
        source=spec.source,
        data_from=data_from,
        data_to=data_to,
        latest_offset_hours=float(-req.delay_hours),
        digest=input_digest,
    )
    record = RunRecord(
        schema_version=RUN_SCHEMA,
        run_id=req.run_id,
        plan=plan,
        started_at=started,
        finished_at=finished,
        code_version=__version__,
        code_digest=_code_digest(),
        weights_sha256=clean_weights,
        weights_licence=spec.licence,
        fitted=False,
        label_version=None,
        folds=(Fold(scored=scored, fitted_on=(), labels_until=None),),
        inputs=(inp,),
        seed=req.seed,
        device=fc.device,
        synthetic=False,
        cost=None,
    )
    return preds, plan, record, req_text


def run(
    context: GpContext, engine: Engine, *, weights_sha256: str | None, clock: Callable[[], datetime]
) -> GpResult:
    """Run the fire-weather pack against engine and write and register its four artifacts."""
    try:
        preds, plan, record, req_text = _build_outputs(context, engine, weights_sha256, clock)
    except ValueError as exc:
        return _fail(exc)
    predictions.write_predictions(preds, context.workdir / ARTIFACTS[0])
    for name, obj in ((ARTIFACTS[1], plan), (ARTIFACTS[2], record)):
        txt = contract.canonical_json(obj.model_dump(mode="json")) + "\n"
        (context.workdir / name).write_text(txt, encoding="utf-8")
    (context.workdir / ARTIFACTS[3]).write_text(req_text, encoding="utf-8")
    for name in ARTIFACTS:
        context.output.add_artifact(name, context.workdir / name)
    context.progress.report(100, "complete")
    return GpResult.succeeded(f"Wrote {int(preds.table.num_rows)} predictions.")


def execute(context: GpContext) -> GpResult:
    """Honua Server GPU worker entry point for the fire-weather pack."""
    try:
        req = parse_request(context.params)
    except ValueError as exc:
        return _fail(exc)
    context.cancellation.raise_if_cancelled()
    spec = MODELS[req.model]
    from honua_nvidia.engine import checkpoint_sha256, load_engine

    if spec.card is None:
        if WEIGHTS_INPUT in context.inputs:
            return GpResult.failed(f"Model {req.model!r} takes no weights.")
        weights: Path | None = None
        sha: str | None = None
    else:
        card = modelcards.load_model_cards().get(spec.card)
        if card is None or card.weights.sha256 is None or spec.checkpoint is None:
            return GpResult.failed(
                f"Model card {spec.card} gives no weights hash; the model cannot be run."
            )
        weights = context.inputs.get(WEIGHTS_INPUT)
        if not isinstance(weights, Path) or not weights.is_file():
            return GpResult.failed(f"Missing or invalid input {WEIGHTS_INPUT!r}.")
        try:
            sha = checkpoint_sha256(weights, spec.checkpoint, card.weights.sha256)
        except ValueError as exc:
            return _fail(exc)
    try:
        eng = load_engine(req.model, weights, context.workdir)
    except (ValueError, FileExistsError) as exc:
        return _fail(exc)
    return run(context, eng, weights_sha256=sha, clock=lambda: datetime.now(UTC))


def _compare_predictions(original: Path, rerun: Path) -> GpResult:
    try:
        orig = predictions.read_predictions(original / ARTIFACTS[0])
        new = predictions.read_predictions(rerun / ARTIFACTS[0])
    except (OSError, ValueError) as exc:
        return _fail(exc)
    orig_u = orig.table.column("unit_id").to_pylist()
    new_u = new.table.column("unit_id").to_pylist()
    if orig_u != new_u:
        kind = "set" if set(orig_u) != set(new_u) or len(orig_u) != len(new_u) else "order"
        return GpResult.failed(
            f"predictions differ: unit {kind} differs ({len(orig_u)} vs {len(new_u)})."
        )
    pairs = zip(
        orig.table.column("prediction").to_pylist(),
        new.table.column("prediction").to_pylist(),
        strict=True,
    )
    diffs = [abs(float(a) - float(b)) for a, b in pairs if float(a) != float(b)]
    if not diffs:
        return GpResult.succeeded(f"reproduced {len(new_u)} predictions.")
    max_diff = format(max(diffs), ".6g")
    unit_word = "unit" if len(diffs) == 1 else "units"
    return GpResult.failed(
        f"predictions differ on {len(diffs)} {unit_word} (max abs diff {max_diff})."
    )


def verify_rerun(
    original: Path,
    context: GpContext,
    engine: Engine,
    *,
    weights_sha256: str | None,
    clock: Callable[[], datetime],
) -> GpResult:
    """Re-run a stored request and check whether predictions match the original run."""
    if not isinstance(original, Path) or original.resolve() == context.workdir.resolve():
        raise ValueError("original must be a Path distinct from context.workdir.")
    try:
        req_text = (original / ARTIFACTS[3]).read_text(encoding="utf-8")
        record = load_run_record(original / ARTIFACTS[2])
    except (OSError, ValueError) as exc:
        return _fail(exc)
    if weights_sha256 != record.weights_sha256:
        return GpResult.failed("weights differ from original run record.")
    if record.code_digest != _code_digest():
        return GpResult.failed("code differs from original run record.")
    params = dict(context.params) if isinstance(context.params, Mapping) else {}
    params["request"] = req_text
    res = run(replace(context, params=params), engine, weights_sha256=weights_sha256, clock=clock)
    return res if not res.ok else _compare_predictions(original, context.workdir)
