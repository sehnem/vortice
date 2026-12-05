# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time-lag optimization (plan 08, COR-11): each gas's lag window from the lags that
covariance maximization finds over a stretch of data, in a pass before the run.

Each period of the pass offers, per gas, the lag at which its covariance with w peaks
inside a wide search window. The lag is kept when the flux is large enough for the
peak to mean something and the peak is not on the edge of the window. A gas's window
is the median of the kept lags, widened on each side by a robust spread of the lags on
that side, so a skewed distribution gets an asymmetric window. Closed-path H2O lags
grow with relative humidity, as water sorbs on the tube walls (Ibrom et al. 2007;
Mammarella et al. 2009), so its windows are found per RH class; classes without enough
lags are filled from their neighbours.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise

import numpy as np

from ..config.processing import LagOptimization, Processing
from ..data.roles import Role
from ..engine.state import PeriodState, Skip
from . import fluxes, mixing_ratio, raw, rotation, screening, sonic, timelag
from .planar_fit import _cleanup

SPECIES = ("co2", "h2o", "ch4", "n2o")
_MAD_FLOOR_S = 0.1  # a lag spread below this is taken as this (one or two samples)
_MAD_TO_SD = 0.6745  # MAD of a normal distribution in standard deviations
_SAFETY_S = 0.3


@dataclass(frozen=True)
class LagWindow:
    """A gas's window, s; `n` lags it came from, 0 when filled from RH neighbours."""

    nominal: float
    min: float
    max: float
    n: int = 0


@dataclass(frozen=True)
class LagOptimizationData:
    """The windows: per species with enough lags and, for closed-path H2O, per RH class
    of `rh_class_size` % from 0 (empty when not classed)."""

    gases: dict[str, LagWindow] = field(default_factory=dict)
    h2o_classes: tuple[LagWindow | None, ...] = ()
    rh_class_size: float = 0.0
    periods: int = 0

    def window(self, species: str, rh: float) -> LagWindow | None:
        """The window a period uses: H2O's of its RH class when there is one."""
        if species == "h2o" and self.h2o_classes and not math.isnan(rh):
            cls = rh_class(rh, len(self.h2o_classes), self.rh_class_size)
            if cls is not None and self.h2o_classes[cls] is not None:
                return self.h2o_classes[cls]
        return self.gases.get(species)

    def to_doc(self) -> dict:
        doc: dict[str, object] = {"periods": self.periods}
        for sp in SPECIES:
            if sp in self.gases:
                doc[sp] = _doc(self.gases[sp])
        if self.h2o_classes:
            doc["rh_class_size_pct"] = self.rh_class_size
            doc["h2o_rh_class"] = [
                {"rh_min_pct": i * self.rh_class_size, **({} if w is None else _doc(w))}
                for i, w in enumerate(self.h2o_classes)
            ]
        return doc

    @classmethod
    def from_doc(cls, doc: dict) -> LagOptimizationData:
        return cls(
            gases={sp: _from(doc[sp]) for sp in SPECIES if sp in doc},
            h2o_classes=tuple(
                _from(c) if "nominal_s" in c else None for c in doc.get("h2o_rh_class", [])
            ),
            rh_class_size=float(doc.get("rh_class_size_pct", 0.0)),
            periods=int(doc.get("periods", 0)),
        )


def _doc(w: LagWindow) -> dict[str, float | int]:
    return {"nominal_s": w.nominal, "min_s": w.min, "max_s": w.max, "lags": w.n}


def _from(d: dict) -> LagWindow:
    return LagWindow(float(d["nominal_s"]), float(d["min_s"]), float(d["max_s"]), int(d["lags"]))


@dataclass(frozen=True)
class LagSample:
    """One period's contribution per present gas: the lag (s), whether it is on an
    edge of the search window, the flux (µmol m-2 s-1; LE in W m-2 for H2O), and the
    RH (%) that classes closed-path H2O."""

    lag: dict[str, float]
    on_edge: dict[str, bool]
    flux: dict[str, float]
    rh: float = math.nan


def rh_class(rh: float, n_classes: int, class_size: float) -> int | None:
    """The RH class (0-based): classes of `class_size` from 0, each closed above."""
    if not 0.0 <= rh <= n_classes * class_size:
        return None
    return min(int(rh / class_size), n_classes - 1)


def robust_window(lags: Sequence[float], plausibility: float, min_lags: int) -> LagWindow | None:
    """Median of the lags, widened on each side by `plausibility` robust standard
    deviations of the lags on that side (median absolute deviation below and above the
    median separately); None with fewer than `min_lags`."""
    if len(lags) < max(min_lags, 1):
        return None
    x = np.asarray(lags, dtype=np.float64)
    med = float(np.median(x))
    dev = x - med
    mad_lo = max(float(np.median(-dev[dev <= 0.0])), _MAD_FLOOR_S)
    mad_hi = max(float(np.median(dev[dev >= 0.0])), _MAD_FLOOR_S)
    k = plausibility / _MAD_TO_SD
    return LagWindow(med, med - k * mad_lo, med + k * mad_hi, len(lags))


def fill_rh_classes(classes: Sequence[LagWindow | None]) -> tuple[LagWindow | None, ...]:
    """Classes without a window of their own: linear between two that have one; the
    first's below it; above the last, the last carried up along the slope of the last
    two when it rises (the lag grows with RH), else unchanged."""
    good = [i for i, w in enumerate(classes) if w is not None]
    out = list(classes)
    if not good:
        return tuple(out)
    first, last = good[0], good[-1]
    w_first = classes[first]
    assert w_first is not None
    for i in range(first):
        out[i] = replace(w_first, n=0)
    for a, b in pairwise(good):
        wa, wb = classes[a], classes[b]
        assert wa is not None and wb is not None
        for i in range(a + 1, b):
            t = (i - a) / (b - a)
            out[i] = LagWindow(
                wa.nominal + t * (wb.nominal - wa.nominal),
                wa.min + t * (wb.min - wa.min),
                wa.max + t * (wb.max - wa.max),
            )
    w_last = classes[last]
    assert w_last is not None
    slope = 0.0
    if len(good) >= 2:
        w_prev = classes[good[-2]]
        assert w_prev is not None
        slope = max(0.0, (w_last.nominal - w_prev.nominal) / (last - good[-2]))
    for i in range(last + 1, len(classes)):
        shift = slope * (i - last)
        out[i] = LagWindow(w_last.nominal + shift, w_last.min + shift, w_last.max + shift)
    return tuple(out)


def optimize(
    samples: Sequence[LagSample], opt: LagOptimization, h2o_closed: bool
) -> LagOptimizationData:
    """The windows from the pass's samples."""
    min_flux = {
        "co2": opt.min_co2_flux_umol_m2_s,
        "h2o": opt.min_le_w_m2,
        "ch4": opt.min_ch4_flux_umol_m2_s,
        "n2o": opt.min_n2o_flux_umol_m2_s,
    }
    kept: dict[str, list[float]] = {sp: [] for sp in SPECIES}
    h2o_by_rh: list[tuple[float, float]] = []
    for s in samples:
        for sp, lag in s.lag.items():
            if s.on_edge[sp] or math.isnan(lag) or not abs(s.flux[sp]) > min_flux[sp]:
                continue
            kept[sp].append(lag)
            if sp == "h2o":
                h2o_by_rh.append((lag, s.rh))
    gases = {}
    for sp in SPECIES:
        w = robust_window(kept[sp], opt.plausibility_range, opt.min_lags)
        if w is not None:
            gases[sp] = w
    classes: tuple[LagWindow | None, ...] = ()
    size = 0.0
    n = opt.h2o_rh_classes if h2o_closed else 1
    if n > 1:
        size = 100.0 / n
        per_class: list[list[float]] = [[] for _ in range(n)]
        for lag, rh in h2o_by_rh:
            cls = rh_class(rh, n, size)
            if cls is not None:
                per_class[cls].append(lag)
        classes = fill_rh_classes(
            [robust_window(v, opt.plausibility_range, opt.min_lags) for v in per_class]
        )
    return LagOptimizationData(gases, classes, size, len(samples))


# ── one period of the pass ─────────────────────────────────────────────────────


def _pass_config(config: Processing) -> Processing:
    """The pass rotates by double rotation and keeps the lag of the covariance
    maximum wherever it lands; spikes and absolute limits are always screened."""
    proc = config.processing
    tests = config.qc.tests
    return config.model_copy(
        update={
            "processing": proc.model_copy(
                update={
                    "rotation": proc.rotation.model_copy(update={"method": "double"}),
                    "timelag": proc.timelag.model_copy(
                        update={"method": "covariance_max", "fallback": "none"}
                    ),
                }
            ),
            "qc": config.qc.model_copy(
                update={
                    "tests": tests.model_copy(
                        update={
                            "absolute_limits": tests.absolute_limits.model_copy(
                                update={"enabled": True}
                            ),
                            "spikes": tests.spikes.model_copy(update={"enabled": True}),
                        }
                    )
                }
            ),
        }
    )


def search_windows(
    state: PeriodState, opt: LagOptimization
) -> dict[str, tuple[float, float, float]]:
    """The pass's windows: the configured search range of a species, else a wide one
    from the geometry (an open path: two seconds per metre of separation either way)."""
    s = state.settings
    out = {}
    for v in s.sample_ids:
        info = s.variables[v]
        if info.role is not Role.GAS:
            continue
        sp = info.species or ""
        if sp in opt.search:
            out[v] = (0.0, opt.search[sp].min_s, opt.search[sp].max_s)
        elif s.path_type.get(v) == "open":
            sep = state.station.positions[info.position or ""].separation_m
            d = math.sqrt(math.sqrt(sep.north**2 + sep.east**2) ** 2 + sep.vertical**2)
            out[v] = (0.0, -d * 2.0 - _SAFETY_S, d * 2.0 + _SAFETY_S)
        else:
            # A closed path's: the tube and cell transit time, ten times over for H2O
            # (its lag grows with humidity) and twice for the other gases, at most the
            # averaging period.
            nominal = 0.0
            flow = timelag.tube_flow_m3_s(state, v)
            if flow > 0.0:
                tube_v, cell_v = timelag.closed_path_volumes(state, v)
                nominal = (tube_v + cell_v) / flow
            mult = 10.0 if sp == "h2o" else 2.0
            averaging = s.expected_samples * s.interval_us / 1e6
            out[v] = (
                0.0,
                max(0.0, nominal - 2.0),
                min(nominal + mult * nominal, averaging) + _SAFETY_S,
            )
    return out


def sample(state: PeriodState, config: Processing) -> LagSample | None:
    """One period's contribution; None when the period is left out."""
    cfg = _pass_config(config)
    qc = cfg.qc
    minutes = screening.averaging_minutes(cfg.processing.averaging)
    opt = config.processing.timelag.optimization

    def gases_present(st: PeriodState) -> PeriodState | Skip:
        removed = st.products.get("removed", {})
        s = st.settings
        if not any(s.variables[v].role is Role.GAS and v not in removed for v in s.sample_ids):
            return Skip("no_gas")
        return st

    def windows(st: PeriodState) -> PeriodState:
        return st.evolve(products={**st.products, "lag_window_override": search_windows(st, opt)})

    steps: list[Callable[[PeriodState], PeriodState | Skip]] = [
        raw.admit,
        _cleanup,
        rotation.eliminate,
        gases_present,
        raw.diagnostics,
        raw.prepare,
        lambda st: screening.absolute_limits(st, qc),
        lambda st: screening.despike(st, qc, minutes),
        rotation.eliminate,
        sonic.cross_wind,
        sonic.angle_of_attack,
        rotation.pre_rotation_stats,
        lambda st: mixing_ratio.mixing_ratio(st, cfg),
        lambda st: rotation.rotate(st, cfg),
        rotation.rotated_stats,
        windows,
        lambda st: timelag.timelag(st, cfg),
        lambda st: timelag.ambient(st, cfg),
        lambda st: timelag.post_lag_limits(st, cfg, force=True),
        timelag.aligned_stats,
        lambda st: fluxes.detrend(st, cfg),
        fluxes.fluctuation_stats,
        fluxes.flux_l0,
    ]
    st: PeriodState | Skip = state
    for step in steps:
        assert isinstance(st, PeriodState)
        st = step(st)
        if isinstance(st, Skip):
            return None
    assert isinstance(st, PeriodState)
    s = st.settings
    freq = 1e6 / s.interval_us
    removed = st.products.get("removed", {})
    l0 = st.products["flux_l0"]
    win = st.products["lag_window_override"]
    lag: dict[str, float] = {}
    edge: dict[str, bool] = {}
    flux: dict[str, float] = {}
    for v in s.sample_ids:
        info = s.variables[v]
        if info.role is not Role.GAS or v in removed:
            continue
        sp = info.species or ""
        found = st.products["lags"][v]
        lag[sp] = found.found_s
        _, lo, hi = win[v]
        edge[sp] = found.samples in (timelag._nint(lo * freq), timelag._nint(hi * freq))
        flux[sp] = l0["LE"] if sp == "h2o" else l0[v]
    return LagSample(lag, edge, flux, timelag.period_rh(st))
