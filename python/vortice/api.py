# SPDX-License-Identifier: AGPL-3.0-or-later
"""The public API (plan 14): load a processing config with its station, check it,
plan it, run it with progress events and cancellation, compute a fit on its own, and
look at the resolved settings per period or at one period in detail.

    import vortice
    cfg = vortice.load("processing.toml")
    report = vortice.check(cfg)
    result = vortice.run(cfg, workers=8, on_event=print, output="out/")
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from . import events as ev
from .config.loader import Config, load
from .config.schema import schema
from .engine.checkpoint import CheckpointProbe
from .engine.settings import PeriodSettings, for_system, resolve, systems
from .station.check import Finding

__all__ = [
    "CheckReport",
    "DeploymentPlan",
    "Explanation",
    "PeriodError",
    "Periods",
    "RunResult",
    "check",
    "explain",
    "fit",
    "footprint_climatology",
    "load",
    "plan",
    "run",
    "schema",
    "timeline",
]


@dataclass(frozen=True)
class Periods:
    """Which periods to process: a window, or an explicit list of period starts."""

    start: datetime | None = None
    end: datetime | None = None
    keys: tuple[datetime, ...] | None = None


@dataclass(frozen=True)
class Deployment:
    name: str
    start: datetime
    end: datetime | None


@dataclass(frozen=True)
class CheckReport:
    """What a run would do, before it reads any sample."""

    files: dict[str, int]  # stream id -> files matched
    systems: tuple[str, ...]
    periods: dict[str, int]  # system -> periods within the configured inclusive window
    deployments: tuple[Deployment, ...]
    fits: tuple[str, ...]  # fits the run computes
    findings: tuple[Finding, ...]  # station rules and missing columns

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)


def _averaging(cfg: Config) -> timedelta:
    from .io.timing import interval_us

    return timedelta(microseconds=interval_us(cfg.processing.processing.averaging))


def _source(cfg: Config):
    from .engine.settings import ec_stream
    from .io.clock import clock_for
    from .io.stream import StreamSource, discover

    stream = ec_stream(cfg)
    return StreamSource(
        stream,
        discover(stream, cfg.resolve),
        _averaging(cfg),
        zone=cfg.station.site.timezone,
        clock=clock_for(cfg, stream.id),
    )


def _systems(cfg: Config) -> list[str]:
    return [cfg.system] if cfg.system else systems(cfg)


def _deployments(cfg: Config) -> tuple[Deployment, ...]:
    from .station.state import replay

    tl = replay(cfg.station)
    out: list[Deployment] = []
    for t, st in zip(tl.times, tl.states, strict=True):
        if not out or out[-1].name != st.deployment:
            if out:
                out[-1] = replace(out[-1], end=t)
            out.append(Deployment(st.deployment, t, None))
    return tuple(out)


def check(cfg: Config, *, data: bool = True) -> CheckReport:
    """Files per stream, systems and their periods, deployments, the fits the run will
    compute, and every station rule (with `data`, the column checks on the files)."""
    from .engine.executor import _fits_needed
    from .io.stream import discover
    from .station.check import check as station_check

    files = {s.id: len(discover(s, cfg.resolve)) for s in cfg.station.streams}
    names = _systems(cfg)
    periods = {}
    for name in names:
        try:
            window = cfg.processing.periods
            periods[name] = sum(
                (window.start is None or key >= window.start)
                and (window.end is None or key <= window.end)
                for key in _source(for_system(cfg, name)).period_keys()
            )
        except (ValueError, OSError):
            periods[name] = 0
    return CheckReport(
        files,
        tuple(names),
        periods,
        _deployments(cfg),
        tuple(_fits_needed(cfg)),
        tuple(station_check(cfg, data=data)),
    )


@dataclass(frozen=True)
class DeploymentPlan:
    system: str
    deployment: str
    start: datetime
    settings: PeriodSettings
    stages: tuple[str, ...]


def plan(cfg: Config) -> list[DeploymentPlan]:
    """Per system and deployment, the settings resolved at its start and the stages a
    period goes through."""
    from .engine.run import stages
    from .engine.settings import NotDeployed

    out = []
    avg = _averaging(cfg)
    for name in _systems(cfg):
        c = for_system(cfg, name)
        names = tuple(n for n, _ in stages(c))
        for dep in _deployments(cfg):
            from .station.state import replay

            state = replay(cfg.station).at(dep.start)
            try:
                s = resolve(c, state, avg, dep.start)
            except NotDeployed:
                continue
            out.append(DeploymentPlan(name, dep.name, dep.start, s, names))
    return out


@dataclass
class RunResult:
    summary: ev.RunSummary
    tables: dict[str, pl.DataFrame] = field(default_factory=dict)
    output: Path | None = None


def run(
    cfg: Config,
    *,
    periods: Periods | None = None,
    workers: int = 1,
    on_event: Callable[[Any], None] | None = None,
    cancel: ev.CancelToken | None = None,
    output: str | Path | None = None,
    block: int = 48,
    resume: bool = False,
    reuse: str | Path | None = None,
    fail_fast: bool = False,
) -> RunResult:
    """Process the periods (all by default) and write the output folder, or return the
    `fluxes` and `periods` tables in memory when `output` is None. A cancelled run
    keeps the blocks that finished. ``reuse`` retains pre-finalization blocks whose
    settings and source dependencies match; output finalization always covers the
    complete current period set. Source changes are identified by size/mtime_ns.
    """
    from . import __version__
    from .engine.executor import run_parallel

    t0 = time.perf_counter()
    p = periods or Periods(cfg.processing.periods.start, cfg.processing.periods.end)
    first_error: list[ev.PeriodFinished] = []
    if fail_fast:
        # The first period error cancels the run (the block running then finishes).
        cancel = cancel or ev.CancelToken()
        outer, token = on_event, cancel

        def on_event(e) -> None:
            if isinstance(e, ev.PeriodFinished) and e.status == "error" and not first_error:
                first_error.append(e)
                token.cancel()
            if outer is not None:
                outer(e)

    writer = run_parallel(
        cfg.processing_path,
        list(p.keys) if p.keys is not None else None,
        workers,
        block,
        system=cfg.system,
        start=p.start,
        end=p.end,
        on_event=on_event,
        cancel=cancel,
        spill_dir=Path(output) / ".parts" if output is not None else None,
        resume=resume,
        reuse=Path(reuse) if reuse is not None else None,
    )
    rows = writer.periods
    counts = writer.status_counts()
    summary = ev.RunSummary(
        periods=sum(counts.values()),
        ok=counts.get("ok", 0),
        skipped=counts.get("skipped", 0),
        errors=counts.get("error", 0),
        cancelled=bool(cancel is not None and cancel.cancelled),
        seconds=round(time.perf_counter() - t0, 3),
    )
    result = RunResult(summary)
    if output is not None:
        writer.out = Path(output)
        writer.config = cfg
        writer.close(
            {
                "vortice_version": __version__,
                "config": str(cfg.processing_path),
                "periods": summary.periods,
                "ok": summary.ok,
                "errors": summary.errors,
                "cancelled": summary.cancelled,
                "workers": workers,
                "seconds": summary.seconds,
                "finished": datetime.now().isoformat(timespec="seconds"),
            }
        )
        result.output = Path(output)
    else:
        result.tables = {
            "fluxes": pl.DataFrame(writer.fluxes, infer_schema_length=None),
            "periods": pl.DataFrame(
                [{k: v for k, v in r.items() if k != "_ids"} for r in rows],
                infer_schema_length=None,
            ),
        }
    ev.emit(on_event, ev.RunFinished(summary))
    if first_error:
        e = first_error[0]
        raise PeriodError(f"period {e.period:%Y-%m-%d %H:%M} ({e.system}): {e.reason}")
    return result


class PeriodError(RuntimeError):
    """A period failed in a `fail_fast` run (the output keeps the finished blocks)."""


_FIT_SECTIONS = {
    "planar_fit": ("rotation", "planar_fit"),
    "timelag_optimization": ("timelag", "optimization"),
    "spectral_assessment": None,
}


def fit(
    cfg: Config,
    kind: str,
    *,
    window: tuple[datetime, datetime] | None = None,
    workers: int = 1,
    on_event: Callable[[Any], None] | None = None,
) -> Any:
    """One pass on its own (plan 06, ENG-6): `planar_fit`, `timelag_optimization` or
    `spectral_assessment`, over `window` (else the config's). Returns the fit, which
    `to_doc()` turns into its payload (`vortice fit` writes it in the fit envelope)."""
    from concurrent.futures import ThreadPoolExecutor

    from .engine import passes

    if kind not in _FIT_SECTIONS:
        raise ValueError(f"unknown fit {kind!r}")
    pp = cfg.processing.processing
    proc = cfg.processing
    if kind == "planar_fit":
        pf = pp.rotation.planar_fit.model_copy(
            update={"file": None, **({"start": window[0], "end": window[1]} if window else {})}
        )
        method = pp.rotation.method
        rot = pp.rotation.model_copy(
            update={
                "planar_fit": pf,
                "method": method if method.startswith("planar_fit") else "planar_fit",
            }
        )
        proc = proc.model_copy(update={"processing": pp.model_copy(update={"rotation": rot})})
    elif kind == "timelag_optimization":
        opt = pp.timelag.optimization.model_copy(
            update={"file": None, **({"start": window[0], "end": window[1]} if window else {})}
        )
        tl = pp.timelag.model_copy(update={"optimization": opt, "method": "optimization"})
        proc = proc.model_copy(update={"processing": pp.model_copy(update={"timelag": tl})})
    else:
        ins = proc.spectral.in_situ.model_copy(
            update={"file": None, **({"start": window[0], "end": window[1]} if window else {})}
        )
        spec = proc.spectral.model_copy(update={"in_situ": ins})
        proc = proc.model_copy(update={"spectral": spec})
    c = replace(cfg, processing=proc)
    label = cfg.system or ""
    ev.emit(on_event, ev.FitStarted(label, kind))
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        fits = passes.compute(c, mapper=lambda fn, blocks: list(pool.map(fn, blocks)))
    out = {
        "planar_fit": fits.planar_fit,
        "timelag_optimization": fits.lag_optimization,
        "spectral_assessment": fits.spectral_assessment,
    }[kind]
    ev.emit(on_event, ev.FitFinished(label, kind))
    return out


def timeline(cfg: Config, start: datetime | None = None, end: datetime | None = None):
    """Per period, the settings resolved from the station without reading samples:
    system, deployment, station-state digest, sonic height, canopy height, d and z0
    with their origins, north offset, declination, the crops standing and the logbook
    entries over it (Flux Suite U16)."""
    from .engine import geometry
    from .engine.settings import NotDeployed
    from .station.state import replay

    tl = replay(cfg.station)
    avg = _averaging(cfg)
    rows = []
    for name in _systems(cfg):
        c = for_system(cfg, name)
        geo = geometry.build(c, [], {})
        for k in _source(c).period_keys():
            if (start is not None and k < start) or (end is not None and k > end):
                continue
            t = k + avg
            if t <= tl.times[0]:
                continue
            st = tl.during(t)
            try:
                s = resolve(c, st, avg, t)
            except NotDeployed:
                continue
            try:
                g: dict[str, Any] = geo.at(t)
            except ValueError:
                g = {}
            origins: dict[str, Any] = g.get("origins") or {}
            sonic = next(p for p in st.positions.values() if st.is_sonic_position(p.name))
            flags = tl.flags_overlapping(k, t)
            rows.append(
                {
                    "period_start": k,
                    "system": name,
                    "deployment": s.deployment,
                    "station_state": st.digest,
                    "sonic_height_m": sonic.height_m,
                    "canopy_height_m": g.get("canopy_height"),
                    "canopy_height_origin": origins.get("canopy_height"),
                    "displacement_height_m": g.get("displacement_height"),
                    "roughness_length_m": g.get("roughness_length"),
                    "north_offset_deg": s.north_offset_deg,
                    "declination_deg": s.declination[0],
                    "declination_origin": s.declination[1],
                    "crop": "+".join(st.crops) or None,
                    "logbook": ";".join(f"{f.severity}:{f.reason}" for f in flags) or None,
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None)


@dataclass
class Explanation:
    period: datetime
    status: str
    reason: str | None
    settings: PeriodSettings | None
    stages: list[str]
    products: dict[str, Any]


class _Recorder(CheckpointProbe):
    def __init__(self) -> None:
        super().__init__(Path())
        self.stages: list[str] = []
        self.status = ("missing", None)
        self.state = None

    def fit(self, name: str, data: object) -> None:
        pass

    def stage(self, start: datetime, name: str, state) -> None:
        self.stages.append(name)
        self.state = state

    def period(
        self,
        start: datetime,
        status: str,
        *,
        error: str | None = None,
        n_raw: int | None = None,
        used: int | None = None,
    ) -> None:
        self.status = (status, error)


def explain(cfg: Config, period: datetime) -> Explanation:
    """One period: its resolved settings, the stages it went through, its status and
    the main products (fluxes, flags, lags)."""
    from .engine.run import run as run_engine

    rec = _Recorder()
    final: dict[str, Any] = {}

    def sink(k, status, reason, state):
        if k == period and state is not None:
            final["state"] = state

    run_engine(cfg, probe=rec, start=period, end=period, sink=sink)
    state = final.get("state") or rec.state
    products: dict[str, Any] = {}
    if state is not None:
        p = state.products
        for key in ("flux_l3", "qc", "lags", "removed", "storage", "footprint", "ambient"):
            if key in p:
                products[key] = p[key]
    status, reason = rec.status
    return Explanation(
        period, status, reason, state.settings if state is not None else None, rec.stages, products
    )


def footprint_climatology(
    output: str | Path,
    selection: Any = None,
    levels: tuple[float, ...] = (0.5, 0.8, 0.9),
    *,
    extent_m: float = 1000.0,
    resolution_m: float = 5.0,
    boundary_layer_height: float | str | None = None,
    latitude_deg: float | None = None,
):
    """The footprint climatology of a run's periods (plan 11, QC-6b; API-6).

    `selection`: None (every period), a Polars expression over the `fluxes` table, a
    callable on a row, or an iterable of period starts. `boundary_layer_height`: a
    number (origin `given`), the name of a column of the `fluxes` or `biomet` table
    (`data`), or None: Nieuwstadt's (1981) estimate in stable conditions
    (`estimate`), unstable periods then rejected for the missing height. Returns the
    grid, the normalised density, the contour polygons per level, the periods used
    and those rejected with their reason."""
    import tomllib

    from .physics.ffp2d import Grid, climatology
    from .physics.footprint import boundary_layer_height as nieuwstadt

    out = Path(output)
    fl = pl.read_parquet(out / "fluxes.parquet")
    if isinstance(boundary_layer_height, str) and boundary_layer_height not in fl.columns:
        bio = out / "biomet.parquet"
        if bio.exists():
            b = pl.read_parquet(bio).select("period_start", boundary_layer_height)
            fl = fl.join(b, on="period_start", how="left")
    if selection is None:
        rows = fl
    elif isinstance(selection, pl.Expr):
        rows = fl.filter(selection)
    elif callable(selection):
        rows = fl.filter(pl.Series([bool(selection(r)) for r in fl.iter_rows(named=True)]))
    else:
        rows = fl.filter(pl.col("period_start").is_in(list(selection)))
    if latitude_deg is None:
        try:
            resolved = tomllib.loads((out / "resolved.toml").read_text())
            latitude_deg = load(resolved["station"]).station.site.latitude_deg
        except (OSError, KeyError, ValueError):
            latitude_deg = 0.0
    periods = []
    origin = "estimate"
    for r in rows.iter_rows(named=True):
        zm = (r.get("measurement_height") or math.nan) - (r.get("displacement_height") or 0.0)
        mo, us = r.get("monin_obukhov_length"), r.get("ustar")
        h, reason = None, "missing_boundary_layer_height"
        if isinstance(boundary_layer_height, (int, float)):
            h, origin = float(boundary_layer_height), "given"
        elif isinstance(boundary_layer_height, str):
            h, origin = r.get(boundary_layer_height), "data"
        elif mo is not None and us is not None and mo > 0.0:
            h = nieuwstadt(mo, us, latitude_deg)
        periods.append(
            {
                "period_start": r["period_start"],
                "zm": zm,
                "ustar": us,
                "mo_length": mo,
                "ws": r.get("wind_speed"),
                "sigma_v": r.get("v_sigma"),
                "wind_dir": r.get("wind_dir"),
                "h": h,
                "h_reason": reason,
            }
        )
    clim = climatology(periods, Grid(extent_m, resolution_m), levels)
    clim.boundary_layer_height_origin = origin
    return clim
