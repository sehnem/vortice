# SPDX-License-Identifier: AGPL-3.0-or-later
"""The passes before the run (plan 06, ENG-6): the planar fit, the time-lag
optimization and the spectral assessment (which runs the whole pipeline with the first
two's results). Each goes over its own stretch of periods (its start and end, else every
period of the stream), one block at a time, so the executor can spread the blocks
across workers; results never depend on how they are split."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from ..config.loader import Config
from ..io.stream import FileSpan
from ..physics.in_situ import AssessmentParams, SpectralAssessment, SpectralSample, assess
from ..stages import lag_optimization, planar_fit
from ..stages.lag_optimization import LagOptimizationData, LagSample
from ..stages.planar_fit import PlanarFitData
from . import fit_file
from .settings import ec_stream
from .state import PeriodState, Skip

type Mapper = Callable[[Callable, list], list]


@dataclass(frozen=True)
class Fits:
    """What the passes found, handed to every period of the run."""

    planar_fit: PlanarFitData | None = None
    lag_optimization: LagOptimizationData | None = None
    spectral_assessment: SpectralAssessment | None = None
    # unit → check time → species → (signal strength before, after)
    drift_signal: dict = field(default_factory=dict)


def _sequential(fn: Callable, items: list) -> list:
    return [fn(i) for i in items]


def _keys(config: Config, start: datetime | None, end: datetime | None, spans) -> list[datetime]:
    from .run import _context

    return [
        k
        for k in _context(config, spans).src.period_keys()
        if (start is None or k >= start) and (end is None or k <= end)
    ]


# ── planar fit ──────────────────────────────────────────────────────────────


def planar_fit_winds(
    config: Config, keys: list[datetime], spans: list[FileSpan] | None = None, block: int = 48
) -> list[tuple[float, float, float, float]]:
    """`(u, v, w, north offset)` of each period in `keys` the fit can use."""
    from .run import _context, _periods

    out = []
    for _, state in _periods(_context(config, spans), keys, block):
        if not isinstance(state, PeriodState) or "split" in state.products:
            continue
        try:
            wind = planar_fit.mean_wind(state, config.processing)
        except Exception:  # a period that fails is left out of the pass
            continue
        if wind is not None:
            out.append((*wind, state.settings.north_offset_deg))
    return out


def shared_samples(
    config: Config, keys: list[datetime], spans: list[FileSpan] | None = None, block: int = 48
) -> list[list]:
    """`[winds, samples]`: the planar fit's winds and the lag optimization's samples
    from one read of the periods (master plan D9): each period's initial state feeds
    both."""
    from .run import _context, _periods

    winds, samples = [], []
    for _, state in _periods(_context(config, spans), keys, block):
        if not isinstance(state, PeriodState) or "split" in state.products:
            continue
        try:
            wind = planar_fit.mean_wind(state, config.processing)
        except Exception:  # a period that fails is left out of the pass
            wind = None
        if wind is not None:
            winds.append((*wind, state.settings.north_offset_deg))
        try:
            s = lag_optimization.sample(state, config.processing)
        except Exception:
            s = None
        if s is not None:
            samples.append(s)
    return [winds, samples]


def _shared(config: Config) -> bool:
    """Whether both fits come from one shared pass: compensated numerics, both fits
    computed (not read from files) over the same window."""
    pp = config.processing.processing
    rot, tl = pp.rotation, pp.timelag
    return (
        pp.numerics == "compensated"
        and rot.method in ("planar_fit", "planar_fit_no_bias")
        and rot.planar_fit.file is None
        and tl.method == "optimization"
        and tl.optimization.file is None
        and (rot.planar_fit.start, rot.planar_fit.end)
        == (tl.optimization.start, tl.optimization.end)
    )


def _planar_fit(
    config: Config, spans, blocks: Callable, mapper: Mapper, given: list | None = None
) -> PlanarFitData | None:
    rot = config.processing.processing.rotation
    if rot.method not in ("planar_fit", "planar_fit_no_bias"):
        return None
    if rot.planar_fit.file is not None:
        path = config.resolve(rot.planar_fit.file, from_station=False)
        doc = fit_file.read(path, "planar_fit", config)
        return PlanarFitData.from_doc(doc, rot.planar_fit.subtract_b0)
    pf = rot.planar_fit
    winds = (
        given
        if given is not None
        else [
            w
            for part in mapper(blocks("planar_fit"), _keys(config, pf.start, pf.end, spans))
            for w in part
        ]
    )
    # Directions use the north offset of the last period (the sonic as the data leaves it).
    offset = winds[-1][3] if winds else 0.0
    return planar_fit.fit([w[:3] for w in winds], offset, pf, rot.method)


# ── time-lag optimization ───────────────────────────────────────────────────


def lag_samples(
    config: Config, keys: list[datetime], spans: list[FileSpan] | None = None, block: int = 48
) -> list[LagSample]:
    """The optimization's sample of each period in `keys` that offers one."""
    from .run import _context, _periods

    out = []
    for _, state in _periods(_context(config, spans), keys, block):
        if not isinstance(state, PeriodState) or "split" in state.products:
            continue
        try:
            s = lag_optimization.sample(state, config.processing)
        except Exception:  # a period that fails is left out of the pass
            continue
        if s is not None:
            out.append(s)
    return out


def _lag_optimization(
    config: Config, spans, blocks: Callable, mapper: Mapper, given: list | None = None
) -> LagOptimizationData | None:
    tl = config.processing.processing.timelag
    if tl.method != "optimization":
        return None
    opt = tl.optimization
    if opt.file is not None:
        path = config.resolve(opt.file, from_station=False)
        return LagOptimizationData.from_doc(fit_file.read(path, "timelag_optimization", config))
    if given is not None:
        samples = given
    else:
        keys = _keys(config, opt.start, opt.end, spans)
        samples = [s for part in mapper(blocks("lag_optimization"), keys) for s in part]
    return lag_optimization.optimize(samples, opt, _h2o_closed(config))


def _h2o_closed(config: Config) -> bool:
    """Whether H2O is ever measured by a closed-path analyzer (its lags are classed by
    relative humidity)."""
    from ..data.roles import Role
    from ..instruments import model_info
    from ..station.state import replay

    for st in replay(config.station).states:
        for v in st.variables.values():
            if v.role is Role.GAS and v.species == "h2o" and v.position:
                unit = st.unit_at(v.position)
                if unit is not None and model_info(unit.model).path_type == "closed":
                    return True
    return False


# ── spectral assessment ─────────────────────────────────────────────────────


def spectral_samples(
    config: Config,
    keys: list[datetime],
    spans: list[FileSpan] | None = None,
    block: int = 48,
    fits: Fits | None = None,
) -> list[SpectralSample]:
    """Each period's spectra with what decides whether they count: the whole pipeline
    runs, with the other passes' results and without in-situ factors yet."""
    from .run import _context, _periods, stages

    plan = stages(config, fits)
    out = []
    for _, state in _periods(_context(config, spans), keys, block):
        if not isinstance(state, PeriodState) or "split" in state.products:
            continue
        st: PeriodState | Skip = state
        try:
            for _, stage in plan:
                assert isinstance(st, PeriodState)
                st = stage(st)
                if isinstance(st, Skip):
                    break
        except Exception:  # a period that fails is left out of the pass
            continue
        if isinstance(st, Skip) or st.products.get("spectra") is None:
            continue
        p = st.products
        a = p["air"]
        l0 = p["flux_l0"]
        flags = p["qc"]["qc_flag"]
        s = st.settings
        by_species = {
            s.variables[v].species or "": v
            for v in s.sample_ids
            if s.variables[v].species in ("co2", "h2o", "ch4", "n2o")
        }
        flux = {"ts": l0["H"], "h2o": l0["LE"]} | {
            g: l0.get(v, float("nan")) for g, v in by_species.items() if g != "h2o"
        }
        qc = {"ts": flags.get("H")} | {g: flags.get(v) for g, v in by_species.items()}
        out.append(
            SpectralSample(
                month=st.frame.end.month,
                rh=p.get("rh", float("nan")),
                wind_speed=a.WS,
                zl=a.zL,
                ustar=a.us,
                flux=flux,
                qc={g: 2 if f is None else int(f) for g, f in qc.items()},
                spectra=p["spectra"],
            )
        )
    return out


def assessment_params(config: Config, h2o_closed: bool) -> AssessmentParams:
    from ..io.timing import interval_us

    o = config.processing.spectral.in_situ
    classes = [0] * 12
    for cls, group in reversed(list(enumerate(o.month_groups))):
        for month in group:
            classes[month - 1] = cls
    fs = 1e6 / interval_us(ec_stream(config).sampling)
    return AssessmentParams(
        flux_range={
            "ts": (o.min_h_w_m2, o.max_h_w_m2),
            "h2o": (o.min_le_w_m2, o.max_le_w_m2),
            "co2": (o.min_co2_flux_umol_m2_s, o.max_co2_flux_umol_m2_s),
            "ch4": (o.min_ch4_flux_umol_m2_s, o.max_ch4_flux_umol_m2_s),
            "n2o": (o.min_n2o_flux_umol_m2_s, o.max_n2o_flux_umol_m2_s),
        },
        ustar_range=(o.min_ustar_m_s, o.max_ustar_m_s),
        max_qc_flag=o.max_qc_flag,
        min_periods=o.min_periods,
        fit_band=(o.fit_min_hz, o.fit_max_hz),
        noise_from_hz=o.noise_from_hz,
        month_classes=tuple(classes),
        h2o_rh_classes=o.h2o_rh_classes if h2o_closed else 0,
        nyquist_hz=fs / 2.0,
    )


def _spectral_assessment(
    config: Config, spans, blocks: Callable, mapper: Mapper, fits: Fits
) -> SpectralAssessment | None:
    spc = config.processing.spectral
    if spc.high_frequency not in ("horst_97", "ibrom_07", "fratini_12"):
        return None
    o = spc.in_situ
    if o.file is not None:
        path = config.resolve(o.file, from_station=False)
        return SpectralAssessment.from_doc(fit_file.read(path, "spectral_assessment", config))
    keys = _keys(config, o.start, o.end, spans)
    samples = [s for part in mapper(blocks("spectral_assessment", fits), keys) for s in part]
    return assess(samples, assessment_params(config, _h2o_closed(config)))


# ── drift: signal strength around the checks ──────────────────────────────


def drift_signals(config: Config, spans: list[FileSpan] | None = None) -> dict:
    """For the signal-strength drift method: each unit's mean signal strength in the
    period just before each check (dirty) and the one just after it (clean), and
    after its installation."""
    from ..data.roles import Role
    from ..stages.drift import _installed, _signal_mean
    from .run import _context, _periods

    ctx = _context(config, spans)
    keys = ctx.src.period_keys()
    if not keys:
        return {}
    tl = ctx.timeline
    wanted: dict[datetime, list[tuple[str, str, datetime, int]]] = {}
    pairs = {(n, p.unit) for st in tl.states for n, p in st.positions.items() if p.unit}
    for name, uid in sorted(pairs):
        installed = _installed(tl, name, uid)
        times = [installed] + [t for (t, u, _) in tl.checks if u == uid and t >= installed]
        for t in times:
            before = next((k for k in reversed(keys) if k + ctx.averaging <= t), None)
            after = next((k for k in keys if k >= t), None)
            for k, side in ((before, 0), (after, 1)):
                if k is not None:
                    wanted.setdefault(k, []).append((uid, name, t, side))
    out: dict = {}
    for k, state in _periods(ctx, sorted(wanted), 48):
        if not isinstance(state, PeriodState) or "split" in state.products:
            continue
        for uid, name, t, side in wanted.get(k, []):
            has = any(
                i.role is Role.SIGNAL_STRENGTH and i.position == name
                for i in state.settings.variables.values()
            )
            if not has:
                continue
            for sp in ("co2", "h2o"):
                pair = list(out.setdefault(uid, {}).setdefault(t, {}).get(sp, (float("nan"),) * 2))
                pair[side] = _signal_mean(state, name, sp)
                out[uid][t][sp] = (pair[0], pair[1])
    return out


# ── all passes ──────────────────────────────────────────────────────────────


def compute(
    config: Config,
    spans: list[FileSpan] | None = None,
    *,
    block: int = 48,
    blocks: Callable[[str, Fits], Callable[[list[datetime]], list]] | None = None,
    mapper: Mapper = _sequential,
) -> Fits:
    """Every pass the config needs, in order. `blocks(name, fits)` returns the
    function that runs pass `name` over a list of keys given the passes before it (by
    default in this process); `mapper` applies it to the blocks of keys."""

    def local(name: str, fits: Fits) -> Callable[[list[datetime]], list]:
        if name == "shared":
            return lambda keys: shared_samples(config, keys, spans, block)
        if name == "planar_fit":
            return lambda keys: planar_fit_winds(config, keys, spans, block)
        if name == "lag_optimization":
            return lambda keys: lag_samples(config, keys, spans, block)
        return lambda keys: spectral_samples(config, keys, spans, block, fits)

    make = blocks or local
    none = Fits()

    def split(fn: Callable, keys: list[datetime]) -> list:
        return mapper(fn, [keys[i : i + block] for i in range(0, len(keys), block)])

    if _shared(config):
        pf = config.processing.processing.rotation.planar_fit
        parts = split(make("shared", none), _keys(config, pf.start, pf.end, spans))
        winds = [w for ws, _ in parts for w in ws]
        samples = [s for _, ss in parts for s in ss]
        fits = Fits(
            planar_fit=_planar_fit(config, spans, lambda n: lambda keys: [], split, winds),
            lag_optimization=_lag_optimization(
                config, spans, lambda n: lambda keys: [], split, samples
            ),
        )
    else:
        fits = Fits(
            planar_fit=_planar_fit(config, spans, lambda n: make(n, none), split),
            lag_optimization=_lag_optimization(config, spans, lambda n: make(n, none), split),
        )
    signal = (
        drift_signals(config, spans)
        if config.processing.processing.drift.method == "signal_strength"
        else {}
    )
    return Fits(
        fits.planar_fit,
        fits.lag_optimization,
        _spectral_assessment(config, spans, make, split, fits),
        signal,
    )
