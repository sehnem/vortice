# SPDX-License-Identifier: AGPL-3.0-or-later
"""Running periods through the stages (plan 06): the passes before the run (the
planar fit), then every period in order, the storage term carried from one to the
next. Blocks across workers: `executor`."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from itertools import pairwise

import numpy as np
import polars as pl

from .. import numerics
from ..config.loader import Config
from ..data.roles import ROLES, Role
from ..data.units import conversion
from ..io.clock import clock_for
from ..io.grid import assemble
from ..io.stream import FileSpan, StreamSource, discover
from ..io.timing import interval_us
from ..stages import (
    detection,
    drift,
    fluxes,
    logbook,
    mixing_ratio,
    ogive,
    parameters,
    raw,
    rotation,
    screening,
    sonic,
    timelag,
)
from ..stages.profile import ProfileReader
from ..station.state import StationState, Timeline, replay
from . import biomet, geometry
from .checkpoint import CheckpointProbe
from .frame import Frame
from .geometry import Geometry, SeriesError
from .passes import Fits, compute
from .settings import (
    NotDeployed,
    PeriodSettings,
    aux_variable,
    ec_stream,
    fast_channel,
    for_system,
    grid_key,
    resolve,
    systems,
)
from .state import PeriodState, Skip

type Stage = Callable[[PeriodState], PeriodState | Skip]
type Sink = Callable[[datetime, str, str | None, "PeriodState | None"], None]


def _between_min(prev: PeriodState | None, state: PeriodState) -> float:
    """Minutes between the centres of two periods (the averaging length for whole
    adjacent periods)."""
    if prev is None:
        return math.nan
    f, g = state.frame, prev.frame
    return ((f.start - g.start) + (f.end - g.end)) / timedelta(minutes=2)


def stages(
    config: Config, fits: Fits | None = None, length: timedelta | None = None
) -> tuple[tuple[str, Stage], ...]:
    """The stage plan for a run (plan 06, ENG-2): canonical order, options pruned.
    `length` is a split period part's (else the averaging period)."""
    fits = fits or Fits()
    qc = config.processing.qc
    minutes = (
        round(length / timedelta(minutes=1))
        if length is not None
        else screening.averaging_minutes(config.processing.processing.averaging)
    )
    plan: list[tuple[str, Stage]] = [
        ("admit", raw.admit),
        ("user_variables", screening.user_variables),
    ]
    bindings = [
        k for e in config.station.log for p in e.positions.values() for k in (p.from_data or {})
    ]
    if bindings:
        for k in bindings:
            parameters.parameter_path(k)  # an unknown name fails before any period
        averaging = timedelta(microseconds=interval_us(config.processing.processing.averaging))
        plan.append(("parameters_from_data", parameters.bound(config, averaging)))
    plan += [
        ("diagnostics", lambda st: raw.diagnostic_counts(raw.diagnostics(st))),
        ("prepare", raw.prepare),
    ]
    flagged = any(e.flag is not None for e in config.station.log)
    if flagged:
        book = config.processing.processing.logbook
        plan.append(("logbook", lambda st: logbook.logbook(st, book)))
    plan.append(("raw_stats", raw.raw_stats))
    if (
        any(
            v.role is Role.FAST_TEMPERATURE
            for e in config.station.log
            for v in e.variables.values()
        )
        and fast_channel(config) is None
    ):
        plan.append(("fast_temperature_substitution", sonic.fast_temperature_substitution))
    if qc.tests.absolute_limits.enabled:
        plan.append(("absolute_limits", lambda st: screening.absolute_limits(st, qc)))
    seconds = minutes * 60.0
    if qc.tests.spikes.enabled:
        plan.append(("despiking", lambda st: screening.despike(st, qc, minutes)))
    plan.append(("screening", lambda st: screening.statistical_tests(st, qc, seconds)))
    tt = qc.tests
    if tt.kurtosis_index.enabled or tt.longest_gap.enabled or tt.repeated_values.enabled:
        plan.append(("sample_tests", lambda st: screening.sample_tests(st, qc)))
    proc = config.processing
    plan += [
        ("eliminate", rotation.eliminate),
        *(
            [("reference_gas", raw.reference_gas)]
            if any(v.reference_gas for e in config.station.log for v in e.variables.values())
            else []
        ),
        # A thermocouple's channel: the sonic's cross-wind correction isn't its.
        *([] if fast_channel(config) else [("cross_wind", sonic.cross_wind)]),
        ("angle_of_attack", sonic.angle_of_attack),
        ("pre_rotation_stats", rotation.pre_rotation_stats),
        (
            "drift",
            lambda st: drift.drift(
                st.evolve(products={**st.products, "drift_signal": fits.drift_signal}), proc
            ),
        ),
        ("mixing_ratio", lambda st: mixing_ratio.mixing_ratio(st, proc)),
        ("rotation", lambda st: rotation.rotate(st, proc, fits.planar_fit)),
        ("rotated_stats", rotation.rotated_stats),
        ("timelag", lambda st: timelag.timelag(st, proc, fits.lag_optimization)),
        ("ambient_state", lambda st: timelag.ambient(st, proc)),
        ("post_lag_limits", lambda st: timelag.post_lag_limits(st, proc)),
        ("aligned_stats", timelag.aligned_stats),
        ("detrend", lambda st: fluxes.detrend(st, proc)),
    ]
    hf = proc.spectral.high_frequency
    if hf in fluxes.IN_SITU:
        keep = hf == "fratini_12" and fits.spectral_assessment is not None
        plan.append(("spectra", lambda st: fluxes.spectra(st, proc, keep)))
    if "spectra" in proc.output.tables:
        plan.append(("spectral_output", fluxes.spectral_output))
    plan += [
        ("random_uncertainty_raw", lambda st: fluxes.random_uncertainty(st, proc)),
        ("fluctuation_stats", fluxes.fluctuation_stats),
        ("flux_l0", fluxes.flux_l0),
        ("random_uncertainty", fluxes.scaled_uncertainty),
        *(
            [("ogive", lambda st: ogive.ogive_check(st, proc))]
            if proc.spectral.ogive.enabled
            else []
        ),
        *(
            [("detection_limit", lambda st: detection.detection_limit(st, proc))]
            if proc.qc.detection_limit.enabled
            else []
        ),
        (
            "spectral_factors",
            lambda st: fluxes.spectral_factors(st, proc, fits.spectral_assessment),
        ),
        ("flux_levels", lambda st: fluxes.flux_levels(st, proc)),
        ("max_wind_speed", fluxes.max_wind_speed),
        ("footprint", lambda st: fluxes.footprint(st, proc)),
        ("qc", lambda st: fluxes.quality(st, proc)),
    ]
    if flagged:
        plan.append(("logbook_flags", logbook.raise_flags))
    if any(
        x.enabled and x.feed_flags for x in (tt.kurtosis_index, tt.longest_gap, tt.repeated_values)
    ):
        plan.append(("sample_test_flags", lambda st: screening.feed_sample_flags(st, qc)))
    if any(c.water == "biomet" for c in config.processing.systems.values()):
        plan.append(("water_from_biomet", fluxes.water_from_biomet))
    return tuple(plan)


@dataclass
class RunSummary:
    periods: int = 0
    ok: int = 0
    skipped: int = 0
    errors: int = 0


def _frame(
    settings: PeriodSettings,
    grid_cols: dict[str, np.ndarray],
    padding: np.ndarray,
    start: datetime,
    end: datetime,
) -> Frame:
    ids = list(settings.sample_ids) + [
        i for i in settings.variables if i not in settings.sample_ids
    ]
    recorded: dict[str, np.ndarray] = {}
    for i in ids:
        info = settings.variables[i]
        if not info.column:  # derived in a stage (a cell temperature from thermistors)
            recorded[i] = np.full(len(padding), np.nan)
            continue
        x = grid_cols[grid_key(info.stream, info.column, settings.ec_stream)]
        if info.scale is not None:
            x = x * info.scale[0] + info.scale[1]
        recorded[i] = x
    # A record a filter trips loses every value (plan 07, SCR-7); filters compare the
    # recorded (scaled) values, and a missing value never trips one.
    tripped = np.zeros(len(padding), dtype=bool)
    for var, threshold, above in settings.record_filters:
        x = recorded[var]
        with np.errstate(invalid="ignore"):
            tripped |= (x > threshold) if above else (x < threshold)
    rows = []
    for i in ids:
        info = settings.variables[i]
        x = recorded[i]
        if tripped.any():
            x = np.where(tripped, np.nan, x)
        dim = ROLES[info.role].dimension
        if info.column and info.units and dim is not None:
            x = conversion(dim, info.units, info.species)(x)
        rows.append(np.asarray(x, dtype=np.float64))
    return Frame(tuple(ids), np.ascontiguousarray(np.vstack(rows)), padding, start, end)


def _geometry(
    settings: PeriodSettings,
    station: StationState,
    geo: Geometry,
    t: datetime,
    bio: biomet.BiometValues,
) -> dict[str, object]:
    """The period's heights: the sonic's, d, the canopy's, z0 and LAI with origins. A
    series without a value for the period is reported as the period's error."""
    sonic = next(
        p
        for p in station.positions.values()
        if station.is_sonic_position(p.name) and p.system == settings.system
    )
    try:
        g = geo.at(t, station.crop, bio)
    except ValueError as e:  # SeriesError, or a series method that cannot apply
        return {"geometry_error": str(e), "heights": (float(sonic.height_m or 0.0), math.nan)}
    return {**g, "heights": (float(sonic.height_m or 0.0), g["displacement_height"])}


@dataclass
class _Context:
    """What every period of a run needs: the stream, the station's history, the
    canopy series."""

    config: Config
    src: StreamSource
    averaging: timedelta
    timeline: Timeline
    geometry: Geometry
    biomet_vars: list = field(default_factory=list)
    biomet_series: dict = field(default_factory=dict)
    clocks: dict = field(default_factory=dict)  # stream id → Clock, streams read only
    profiles: ProfileReader | None = None
    deployment_changes: list = field(default_factory=list)  # times a deployment starts
    # Other streams of the system's fast variables (plan 15, S3): source, columns.
    aux: dict = field(default_factory=dict)


def _context(config: Config, spans: list[FileSpan] | None) -> _Context:
    proc = config.processing.processing
    numerics.set_mode(proc.numerics)
    averaging = timedelta(microseconds=interval_us(proc.averaging))
    stream = ec_stream(config)
    files = [] if spans is not None else discover(stream, config.resolve)
    timeline = replay(config.station)
    bvars = biomet.variables(config, timeline, stream.id)
    slow = {v.stream for v in bvars if v.stream != stream.id}
    series = {sid: biomet.load(config, sid, [v for v in bvars if v.stream == sid]) for sid in slow}
    return _Context(
        config,
        StreamSource(
            stream,
            files,
            averaging,
            spans,
            zone=config.station.site.timezone,
            clock=clock_for(config, stream.id),
        ),
        averaging,
        timeline,
        geometry.build(config, bvars, series),
        bvars,
        series,
        {sid: c for sid in (stream.id, *slow) if (c := clock_for(config, sid)) is not None},
        ProfileReader(config, timeline, averaging)
        if any(st.profiles for st in timeline.states)
        else None,
        [
            t
            for t, (a, b) in zip(timeline.times[1:], pairwise(timeline.states), strict=True)
            if a.deployment != b.deployment
        ],
        _aux_sources(config, timeline, stream.id, averaging),
    )


def _aux_sources(config: Config, timeline: Timeline, fast: str, averaging: timedelta) -> dict:
    cols: dict[str, set[str]] = {}
    for st in timeline.states:
        for v in st.variables.values():
            if aux_variable(st, v, fast) and v.stream and v.column:
                cols.setdefault(v.stream, set()).add(v.column)
    out = {}
    for sid, c in cols.items():
        stream = next(s for s in config.station.streams if s.id == sid)
        src = StreamSource(
            stream,
            discover(stream, config.resolve),
            averaging,
            zone=config.station.site.timezone,
            clock=clock_for(config, sid),
        )
        out[sid] = (src, sorted(c))
    return out


def _initial(
    ctx: _Context,
    s: PeriodSettings,
    station: StationState,
    rows,
    start: datetime,
    end: datetime,
    columns: list[str],
    extra: dict,
    aux_rows: dict | None = None,
) -> PeriodState | None:
    """The initial state of the window [start, end] from its rows, None without any;
    other streams' rows (`aux_rows`) go on the same grid."""
    if rows.is_empty():
        return None
    src = ctx.src
    dup = ctx.config.processing.processing.duplicates
    grid = assemble(
        rows, src.ts, start, s.interval_us, s.expected_samples, src.end_stamped, columns, dup
    )
    cols = dict(grid.columns)
    for sid, part in (aux_rows or {}).items():
        asrc, acols = ctx.aux[sid]
        g = assemble(
            part, asrc.ts, start, s.interval_us, s.expected_samples, asrc.end_stamped, acols, dup
        )
        cols |= {grid_key(sid, c, s.ec_stream): x for c, x in g.columns.items()}
    frame = _frame(s, cols, grid.padding, start, end)
    embedded = {v.id: frame.col(v.id) for v in ctx.biomet_vars if frame.has(v.id)}
    bio = biomet.period(
        ctx.biomet_series, ctx.biomet_vars, start, end, embedded, s.expected_samples
    )
    return PeriodState(
        settings=s,
        frame=frame,
        station=station,
        n_records=s.expected_samples,
        products={
            "timeline": ctx.timeline,
            "biomet": bio,
            "clock_offsets": {sid: c.offset_s(end) for sid, c in ctx.clocks.items()},
            **_geometry(s, station, ctx.geometry, end, bio),
            **extra,
        },
    )


_ONE_US = timedelta(microseconds=1)


def _window_rows(rows, src: StreamSource, w: tuple[datetime, datetime]):
    """A stream's rows inside a split period's part."""
    if rows.is_empty():
        return rows
    t = pl.col(src.ts)
    inside = (t > w[0]) & (t <= w[1]) if src.end_stamped else (t >= w[0]) & (t < w[1])
    return rows.filter(inside)


def _windows(ctx: _Context, k: datetime) -> list[tuple[datetime, datetime]]:
    """The period's windows: itself, or its parts at the deployment changes inside it
    (plan 04, STN-4)."""
    end = k + ctx.averaging
    inner = [c for c in ctx.deployment_changes if k < c < end]
    if not inner:
        return [(k, end)]
    edges = [k, *inner, end]
    return list(pairwise(edges))


def _periods(
    ctx: _Context, keys: list[datetime], block: int
) -> Iterator[tuple[datetime, PeriodState | Skip | Exception | None]]:
    """Each period's initial state, None for a period without data, Skip for one a
    deployment change falls inside (`boundary_periods = "skip"`); with `"split"`, one
    state per part, keyed by the part's start. Files are read a block of periods at a
    time."""
    split = ctx.config.processing.processing.boundary_periods == "split"
    for b in range(0, len(keys), block):
        chunk = keys[b : b + block]
        windows = {k: _windows(ctx, k) for k in chunk}
        station_of: dict = {}
        settings_of: dict = {}
        absent: set[datetime] = set()
        failed: dict[datetime, Exception] = {}
        for kw in ((k, w) for k in chunk for w in windows[k]):
            if kw[1][1] <= ctx.timeline.times[0]:  # before the log starts
                absent.add(kw[0])
                continue
            st = station_of[kw] = ctx.timeline.during(kw[1][1])
            try:
                settings_of[kw] = resolve(ctx.config, st, kw[1][1] - kw[1][0], kw[1][1])
            except NotDeployed:
                absent.add(kw[0])
            except (ValueError, KeyError) as e:  # the period's settings: its error
                failed.setdefault(kw[0], e)
        columns = sorted(
            {
                v.column
                for s in settings_of.values()
                for v in s.variables.values()
                if v.column and v.stream == s.ec_stream
            }
        )
        parts = ctx.src.read_block(chunk, columns)
        aux_parts = {sid: src.read_block(chunk, c) for sid, (src, c) in ctx.aux.items()}
        profile_data = ctx.profiles.block(chunk) if ctx.profiles is not None else {}
        for k in chunk:
            ws = windows[k]
            if k in absent:
                yield k, (Skip("not_deployed") if not parts[k].is_empty() else None)
                continue
            if k in failed:
                yield k, failed[k]
                continue
            if len(ws) > 1 and not split:
                yield k, (Skip("deployment_boundary") if not parts[k].is_empty() else None)
                continue
            for i, w in enumerate(ws):
                st = station_of[(k, w)]
                extra: dict = {}
                rows = parts[k]
                aux_rows = {sid: p[k] for sid, p in aux_parts.items()}
                if len(ws) == 1:
                    extra["profiles"] = (
                        ctx.profiles.means(profile_data, k, st) if ctx.profiles is not None else {}
                    )
                else:
                    extra["profiles"] = {}
                    extra["split"] = f"{i + 1}/{len(ws)}"
                    t = pl.col(ctx.src.ts)
                    inside = (
                        (t > w[0]) & (t <= w[1])
                        if ctx.src.end_stamped
                        else (t >= w[0]) & (t < w[1])
                    )
                    rows = rows.filter(inside) if not rows.is_empty() else rows
                    aux_rows = {
                        sid: _window_rows(p, ctx.aux[sid][0], w) for sid, p in aux_rows.items()
                    }
                try:
                    state = _initial(
                        ctx, settings_of[(k, w)], st, rows, w[0], w[1], columns, extra, aux_rows
                    )
                except Exception as e:  # this period's error, not the run's
                    yield w[0], e
                    continue
                yield w[0], state


def channels(config: Config) -> list:
    """The secondary channels of the run's system over its history (plan 15, S2),
    one per analyzer position set, with every gas they report at any time."""
    from .settings import Channel, channel_plan

    names = systems(config)
    system = config.system or (names[0] if names else None)
    if system is None:
        return []
    found: dict[tuple[str, ...], Channel] = {}
    for st in replay(config.station).states:
        if system not in st.systems():
            continue
        for ch in channel_plan(config, st, system)[1]:
            old = found.get(ch.positions)
            reported = tuple(dict.fromkeys((*(old.reported if old else ()), *ch.reported)))
            found[ch.positions] = Channel(ch.positions, reported, ch.water)
    return list(found.values())


def _slim(state: PeriodState) -> PeriodState:
    """A secondary channel's final state without its samples (kept until the
    primary channel's period is reported)."""
    f = state.frame
    empty = np.empty((len(f.ids), 0))
    return state.evolve(
        frame=Frame(f.ids, empty, f.padding, f.start, f.end),
        products={k: v for k, v in state.products.items() if k != "primes"},
    )


def _system_sink(sink: Sink | None, system: str) -> Sink | None:
    """A sink that also takes the system (a TableWriter's `add`) gets it, so periods
    without a state are reported under their system."""
    import inspect

    if sink is None or "system" not in inspect.signature(sink).parameters:
        return sink
    full: Callable[..., None] = sink
    return lambda k, status, reason, state: full(k, status, reason, state, system=system)


def run(
    config: Config,
    *,
    probe: CheckpointProbe | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    block: int = 48,
    sink: Sink | None = None,
    spans: list[FileSpan] | None = None,
    fits: Fits | None = None,
    channel_fits: dict | None = None,
) -> RunSummary:
    """Process every period of the station's data in [start, end].

    `sink(period_start, status, reason, state)` receives every reported period:
    status "ok" (with its final state), "skipped" or "error" (state None). The passes
    before the run (plan 06, ENG-6) are computed first unless given (`fits`).

    A station with several EC systems is processed one system after the other, each
    with its own stream, fits and seed period (plan 15, S4); `spans` and `fits` then
    can't be given.
    """
    if config.system is None and len(names := systems(config)) > 1:
        if spans is not None or fits is not None:
            raise ValueError("spans and fits belong to one system: run each system alone")
        total = RunSummary()
        for name in names:
            one = run(
                for_system(config, name),
                probe=probe,
                start=start,
                end=end,
                block=block,
                sink=_system_sink(sink, name),
            )
            total.periods += one.periods
            total.ok += one.ok
            total.skipped += one.skipped
            total.errors += one.errors
        return total
    chans = channels(config) if config.channel is None else []
    if chans:
        # Secondary channels first (plan 15, S2): each a run of its own against the
        # same sonic; their final states ride on the primary channel's.
        collected: dict[datetime, list] = {}

        def keep(k, status, reason, state):
            if state is not None:
                collected.setdefault(k, []).append((current.reported, _slim(state)))

        for current in chans:
            run(
                replace(config, channel=current.positions),
                start=start,
                end=end,
                block=block,
                sink=keep,
                spans=spans,
                fits=(channel_fits or {}).get(current.positions),
            )
        outer = sink

        def attach(k, status, reason, state):
            if state is not None and k in collected:
                state = state.evolve(
                    products={**state.products, "channels": tuple(collected.pop(k))}
                )
            if outer is not None:
                outer(k, status, reason, state)

        sink = attach
    proc = config.processing.processing
    ctx = _context(config, spans)
    if proc.storage.method == "profile" and ctx.profiles is None:
        raise ValueError("storage method 'profile' needs a profiles entry in the station")
    if fits is None:
        fits = compute(config, spans, block=block)
    if probe is not None:
        if fits.planar_fit is not None:
            probe.fit("planar_fit", fits.planar_fit)
        if fits.lag_optimization is not None:
            probe.fit("timelag_optimization", fits.lag_optimization)
        if fits.spectral_assessment is not None:
            probe.fit("spectral_assessment", fits.spectral_assessment)
    all_keys = ctx.src.period_keys()
    keys = [k for k in all_keys if (start is None or k >= start) and (end is None or k <= end)]
    # The period before the first one is processed for its storage state only and
    # not reported (plan 06, ENG-7): storage then matches a run over a wider window.
    seed = next((k for k in reversed(all_keys) if keys and k < keys[0]), None)
    if seed is not None:
        keys = [seed, *keys]
    summary = RunSummary()
    plans = {ctx.averaging: stages(config, fits)}
    prev: PeriodState | None = None
    for k, initial in _periods(ctx, keys, block):
        report = probe if k != seed else None
        summary.periods += k != seed
        if isinstance(initial, Exception):
            summary.errors += k != seed
            msg = f"{type(initial).__name__}: {initial}"
            if report:
                report.period(k, "error", error=msg)
            if sink and k != seed:
                sink(k, "error", msg, None)
            continue
        if isinstance(initial, Skip):
            summary.skipped += k != seed
            if report:
                report.period(k, "skipped", error=initial.reason)
            if sink and k != seed:
                sink(k, "skipped", initial.reason, None)
            continue
        if initial is None:
            summary.skipped += k != seed
            if report:
                report.period(k, "skipped")
            if sink and k != seed:
                sink(k, "skipped", "no_data", None)
            continue
        state: PeriodState | Skip = initial
        length = initial.frame.end - initial.frame.start
        if length not in plans:  # a split period's part
            plans[length] = stages(config, fits, length)
        plan = plans[length]
        try:
            if err := initial.products.get("geometry_error"):
                raise SeriesError(err)
            for name, stage in plan:
                assert isinstance(state, PeriodState)
                state = stage(state)
                if isinstance(state, Skip):
                    break
                if report:
                    report.stage(k, name, state)
        except Exception as e:
            summary.errors += k != seed
            if report:
                report.period(k, "error", error=f"{type(e).__name__}: {e}")
            if sink and k != seed:
                sink(k, "error", f"{type(e).__name__}: {e}", None)
            continue
        if isinstance(state, PeriodState):
            stor, how = fluxes.storage(state, prev, _between_min(prev, state), proc.storage.method)
            state = state.evolve(
                products={**state.products, "storage": stor, "storage_method": how}
            )
            if report:
                report.stage(k, "storage", state)
                report.stage(k, "ambient", state)
                report.stage(k, "biomet", state)
            prev = state
        if isinstance(state, Skip):
            summary.skipped += k != seed
            if report:
                report.period(k, "skipped", error=state.reason)
            if sink and k != seed:
                sink(k, "skipped", state.reason, None)
        else:
            summary.ok += k != seed
            if report:
                report.period(k, "ok", n_raw=state.n_records, used=state.used_records)
            if sink and k != seed:
                sink(k, "ok", None, state)
    return summary
