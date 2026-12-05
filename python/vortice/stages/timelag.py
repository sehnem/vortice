# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time lag, ambient air state, the post-lag gas limits and the aligned statistics
(plans 08, 09)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .. import _core
from ..config.processing import Processing
from ..data.roles import Role
from ..engine.state import PeriodState, Skip
from ..numerics import compensated
from ..physics.daytime import is_daytime
from .raw import statistics
from .rotation import _mask
from .screening import _GAS

if TYPE_CHECKING:
    from .lag_optimization import LagOptimizationData

_RU = 8.314  # J mol-1 K-1, the reference's gas constant
_T_RANGE = (220.0, 340.0)  # K, plausible air temperature
_P_RANGE = (40000.0, 110000.0)  # Pa, plausible air pressure


def _nint(x: float) -> int:
    return int(np.floor(x + 0.5)) if x >= 0.0 else int(np.ceil(x - 0.5))


@dataclass(frozen=True)
class Lag:
    found_s: float
    used_s: float
    default_used: bool
    samples: int
    # none, nominal, covariance_max, edge (nominal on a window edge), low_snr
    source: str = "none"
    snr: float = math.nan  # with the low-SNR rule: peak over the noise SD


_PI = 3.14159265358979323846
_SAFETY_S = 0.3


def tube_flow_m3_s(state: PeriodState, var: str) -> float:
    """The analyzer's tube flow, m3 s-1 (a bound variable's period mean is already in
    the position, stages/parameters.py)."""
    pos = state.station.positions[state.settings.variables[var].position or ""]
    return pos.tube.flow_rate_lpm / 6e4


def closed_path_volumes(state: PeriodState, var: str) -> tuple[float, float]:
    """Volumes of the analyzer's tube and cell, m3."""
    from ..instruments import model_info

    pos = state.station.positions[state.settings.variables[var].position or ""]
    info = model_info(state.settings.variables[var].model or "")
    tube = _PI * (pos.tube.diameter_m / 2.0) ** 2 * pos.tube.length_m
    cell = _PI * (info.path_length_horizontal_m / 2.0) ** 2 * info.path_length_vertical_m
    return tube, cell


def closed_path_nominal_s(state: PeriodState, var: str) -> float:
    """Transit time through the tube and the cell: their volumes over the flow."""
    flow = tube_flow_m3_s(state, var)
    tube, cell = closed_path_volumes(state, var)
    return tube / flow + cell / flow


def _window(state: PeriodState, var: str) -> tuple[float, float, float]:
    """(nominal, min, max) lag window in seconds for one gas: a pass's or the
    optimization's window, else the position's declared window with each field left
    at zero taken from the geometry (plan 08, COR-9): a closed path's from the tube
    and cell transit time (ten times over for H2O, twice for other gases), an open
    path's from the separation from the sonic (two seconds per metre either way)."""
    override = state.products.get("lag_window_override", {}).get(var)
    if override is not None:
        return override
    s = state.settings
    opt = state.products.get("lag_optimization")
    if opt is not None:
        w = opt.window(s.variables[var].species or "", period_rh(state))
        if w is not None:
            return w.nominal, w.min, w.max
    pos = state.station.positions[s.variables[var].position or ""]
    nominal, lo, hi = (
        (pos.lag_window.nominal_s, pos.lag_window.min_s, pos.lag_window.max_s)
        if pos.lag_window is not None
        else (0.0, 0.0, 0.0)
    )
    path = s.path_type.get(var)
    if path == "closed":
        mult = 10.0 if s.variables[var].species == "h2o" else 2.0
        if nominal == 0.0:
            nominal = closed_path_nominal_s(state, var)
        if lo == 0.0:
            lo = max(0.0, nominal - 2.0)
        if hi == 0.0:
            hi = nominal + mult * nominal + _SAFETY_S
    elif path == "open":
        sep = pos.separation_m
        d = math.sqrt(math.sqrt(sep.north**2 + sep.east**2) ** 2 + sep.vertical**2)
        if lo == 0.0:
            lo = -d * 2.0 - _SAFETY_S
        if hi == 0.0:
            hi = d * 2.0 + _SAFETY_S
    return nominal, lo, hi


_WINDS = (Role.WIND_U, Role.WIND_V, Role.WIND_W)


def timelag(
    state: PeriodState, config: Processing, optimization: LagOptimizationData | None = None
) -> PeriodState:
    """Lag of each scalar against the reference variable (the vertical wind), then the
    shift (plan 08, COR-10): none, the nominal lag of the position's window, or the
    covariance maximum within the window, falling back to the nominal lag on an edge
    when configured."""
    if optimization is not None:
        state = state.evolve(products={**state.products, "lag_optimization": optimization})
    tl = config.processing.timelag
    method = tl.method
    # Optimized windows search like covariance maximization, back to the nominal lag
    # of the window on an edge.
    fallback = "nominal" if method == "optimization" else tl.fallback
    if method == "optimization":
        method = "covariance_max"
    s, f = state.settings, state.frame
    freq = 1e6 / s.interval_us
    ref_id = tl.reference_variable or next(
        i for i in s.sample_ids if s.variables[i].role is Role.WIND_W
    )
    ref = np.ascontiguousarray(f.col(ref_id))
    lags: dict[str, Lag] = {}
    data = np.full_like(f.data, np.nan)
    data[len(s.sample_ids) :] = f.data[len(s.sample_ids) :]
    n = f.n
    removed = state.products.get("removed", {})
    for k, v in enumerate(s.sample_ids):
        role = s.variables[v].role
        scalar = role not in _WINDS
        gas = role is Role.GAS and v not in removed
        nominal, lo_s, hi_s = _window(state, v) if gas else (0.0, 0.0, 0.0)
        d_rl, lo, hi = _nint(nominal * freq), _nint(lo_s * freq), _nint(hi_s * freq)
        rl = 0
        if method == "nominal" and scalar:
            # Every scalar takes its nominal lag (0 for those without a window).
            lags[v] = Lag(nominal, nominal, True, d_rl, "nominal")
            rl = d_rl
        elif method == "covariance_max" and gas and (lo != 0 or hi != 0):
            col = np.ascontiguousarray(f.col(v))
            snr = math.nan
            if tl.low_snr.enabled:
                rl, snr = significant_lag(ref, col, lo, hi, freq, tl.low_snr)
                if tl.low_snr.smooth_lags == 0:
                    rl = _core.max_covariance_lag(ref, col, lo, hi, tl.stochastic_detrend)
            else:
                rl = _core.max_covariance_lag(ref, col, lo, hi, tl.stochastic_detrend)
            found = rl / freq
            if tl.low_snr.enabled and not snr >= tl.low_snr.threshold_sd:
                lags[v] = Lag(found, float(d_rl) / freq, True, d_rl, "low_snr", snr)
                rl = d_rl
            elif fallback == "nominal" and rl in (lo, hi):
                lags[v] = Lag(found, float(d_rl) / freq, True, d_rl, "edge", snr)
                rl = d_rl
            else:
                lags[v] = Lag(found, found, False, rl, "covariance_max", snr)
        else:
            lags[v] = Lag(0.0, 0.0, False, 0)
        if v in removed:
            # A removed variable has no samples from here on.
            continue
        x = f.data[k]
        if rl >= 0:
            data[k, : n - rl] = x[rl:]
        else:
            data[k, -rl:] = x[: n + rl]
    w_id = next(i for i in s.sample_ids if s.variables[i].role is Role.WIND_W)
    side = _side_covariances(state, lags, f.col(w_id))
    return state.evolve(
        frame=f.with_data(data), products={**state.products, "lags": lags, "side_cov": side}
    )


def cross_covariance(x: np.ndarray, y: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """cov(x[t], y[t + lag]) for each lag, by FFT, over the pairs where both are
    valid (each series about its own valid mean)."""
    n = len(x)
    vx, vy = ~np.isnan(x), ~np.isnan(y)
    a = np.where(vx, x - (x[vx].mean() if vx.any() else 0.0), 0.0)
    b = np.where(vy, y - (y[vy].mean() if vy.any() else 0.0), 0.0)
    size = 1 << (2 * n - 1).bit_length()
    fa, fb = np.fft.rfft(a, size), np.fft.rfft(b, size)
    s = np.fft.irfft(np.conj(fa) * fb, size)
    m = np.fft.irfft(
        np.conj(np.fft.rfft(vx.astype(float), size)) * np.fft.rfft(vy.astype(float), size), size
    )
    idx = np.where(lags >= 0, lags, size + lags)
    counts = np.rint(m[idx])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, s[idx] / counts, np.nan)


def significant_lag(
    ref: np.ndarray, col: np.ndarray, lo: int, hi: int, freq: float, opt
) -> tuple[int, float]:
    """The covariance maximum within [lo, hi] samples (of the smoothed
    cross-covariance when asked) and its significance: |peak| over the standard
    deviation of the cross-covariance in the noise band (Langford et al. 2015)."""
    m = opt.smooth_lags
    window = np.arange(lo - m, hi + m + 1)
    c = cross_covariance(ref, col, window)
    if m > 0:
        c = np.convolve(c, np.ones(2 * m + 1) / (2 * m + 1), mode="valid")
    k = int(np.nanargmax(np.abs(c))) if np.isfinite(c).any() else 0
    rl = lo + k
    a, b = (round(t * freq) for t in opt.noise_lags_s)
    band = np.concatenate([np.arange(-b, -a + 1), np.arange(a, b + 1)])
    band = band[np.abs(band) < len(ref) // 2]
    noise = cross_covariance(ref, col, band)
    sd = float(np.nanstd(noise)) if np.isfinite(noise).any() else math.nan
    snr = abs(float(c[k])) / sd if sd > 0.0 else math.nan
    return rl, snr


def lagged_covariance(x: np.ndarray, y: np.ndarray, lag: int) -> float:
    """cov(x, y) with y delayed by `lag` samples, Σxy/n − x̄ȳ over the rows where both
    are valid, summed left to right (the reference sums with BLAS and NumPy's
    pairwise sums, whose order depends on the build: ~1e-12 apart)."""
    n = x.shape[0] - lag
    pair = np.ascontiguousarray(np.stack([x[:n], y[lag : lag + n]]), dtype=np.float64)
    cov, _ = _core.covariances(pair, [(0, 1)], compensated=compensated())
    return float(cov[0])


def _side_covariances(
    state: PeriodState, lags: dict[str, Lag], w: np.ndarray | None
) -> dict[str, dict[str, float]]:
    """Covariances a closed path's density terms need at each gas's own lag (Ibrom et
    al. 2007): w with the analyzer's H2O (for the other gases it measures) and with its
    cell temperature, from the samples before the shift."""
    s, f = state.settings, state.frame
    removed = state.products.get("removed", {})
    out: dict[str, dict[str, float]] = {"h2o": {}, "tc": {}}
    if w is None:
        return out
    w = np.ascontiguousarray(w)
    gases = [v for v in s.sample_ids if s.variables[v].role is Role.GAS and v not in removed]
    h2o = next((v for v in gases if s.variables[v].species == "h2o"), None)
    if h2o is not None and s.path_type.get(h2o) == "closed":
        col = np.ascontiguousarray(f.col(h2o))
        for v in gases:
            same = s.variables[v].position == s.variables[h2o].position
            if v != h2o and same and lags[v].samples > 0:
                out["h2o"][v] = lagged_covariance(w, col, lags[v].samples)
    for tc in s.sample_ids:
        if s.variables[tc].role is not Role.CELL_TEMPERATURE:
            continue
        col = np.ascontiguousarray(f.col(tc))
        for v in gases:
            if s.variables[v].position == s.variables[tc].position and lags[v].samples > 0:
                out["tc"][v] = lagged_covariance(w, col, lags[v].samples)
    return out


def ambient(state: PeriodState, config: Processing) -> PeriodState:
    """Ambient temperature and pressure from the first plausible source, and the air
    molar volume (plan 09, FLX-2)."""
    st = state.products["rotated_stats"]
    amb = ambient_from(state, config, dict(zip(st.ids, st.mean, strict=True)))
    return state.evolve(products={**state.products, "ambient": amb})


def ambient_from(state: PeriodState, config: Processing, mean: dict[str, float]) -> dict:
    """The ambient and cell state from a snapshot's means."""
    s = state.settings
    by_role = {s.variables[i].role: i for i in s.sample_ids}
    removed = state.products.get("removed", {})

    def present(role: Role) -> float | None:
        v = by_role.get(role)
        return None if v is None or v in removed else float(mean[v])

    bio = state.products.get("biomet")
    pa_bio = bio.get("pa") if bio is not None else math.nan
    ta_bio = bio.get("ta") if bio is not None else math.nan
    p_air = present(Role.AIR_PRESSURE)
    pressure = {
        "biomet": pa_bio if _P_RANGE[0] < pa_bio < _P_RANGE[1] else None,
        "air_pressure": p_air if p_air is not None and _P_RANGE[0] < p_air < _P_RANGE[1] else None,
        "altitude": 1000.0 * 101.3 * math.exp(-state.station.site.altitude_m / 8200.0),
    }
    p_src = next(k for k in config.processing.ambient.pressure if pressure[k] is not None)
    pr = pressure[p_src]
    assert pr is not None
    sonic = float(mean[by_role[Role.SONIC_TEMPERATURE]])
    h2o = next(
        (
            i
            for i in s.sample_ids
            if s.variables[i].role is Role.GAS
            and s.variables[i].species == "h2o"
            and i not in removed
        ),
        None,
    )
    if h2o is not None:
        sonic = _air_temperature_from_sonic(sonic, float(mean[h2o]), state.quantity(h2o), pr)
    t_air = present(Role.AIR_TEMPERATURE)
    temperature = {
        "biomet": ta_bio if _T_RANGE[0] < ta_bio < _T_RANGE[1] else None,
        "air_temperature": t_air
        if t_air is not None and _T_RANGE[0] < t_air < _T_RANGE[1]
        else None,
        "sonic": sonic,
    }
    t_src = next(k for k in config.processing.ambient.temperature if temperature[k] is not None)
    t = temperature[t_src]
    assert t is not None
    va = _RU * t / pr if pr > 0.0 and not math.isnan(t) else math.nan
    return {
        "T": t,
        "Pr": pr,
        "Va": va,
        "T_source": t_src,
        "Pr_source": p_src,
        **_cells(state, mean, t, pr, pressure["altitude"]),
    }


def _cells(
    state: PeriodState, mean: dict[str, float], t: float, pr: float, bar: float
) -> dict[str, object]:
    """Each closed-path analyzer's cell: its mean cell temperature (else the air's)
    and pressure (else the air's), and the molar volume there, keyed by gas variable;
    `Tcell`/`Pcell` of the first analyzer for the reports."""
    s = state.settings
    removed = state.products.get("removed", {})

    def at(position: str | None, role: Role) -> float | None:
        v = next(
            (
                i
                for i in s.sample_ids
                if s.variables[i].role is role and s.variables[i].position == position
            ),
            None,
        )
        if v is None or (v in removed and role is not Role.CELL_TEMPERATURE):
            return None
        m = float(mean[v])
        return None if math.isnan(m) else m

    cell_va: dict[str, float] = {}
    cell_tp: dict[str, tuple[float, float]] = {}
    first: tuple[float, float] | None = None
    for v in s.sample_ids:
        if s.variables[v].role is not Role.GAS or s.path_type.get(v) != "closed":
            continue
        pos = s.variables[v].position
        tc = at(pos, Role.CELL_TEMPERATURE)
        pc = at(pos, Role.CELL_PRESSURE)
        tc = t if tc is None else tc
        pc = pr if pc is None else pc
        if math.isnan(pc):
            pc = bar
        cell_va[v] = _RU * tc / pc if pc > 0.0 and not math.isnan(tc) else math.nan
        cell_tp[v] = (tc, pc)
        first = first or (tc, pc)
    tcell, pcell = first if first is not None else (t, pr if not math.isnan(pr) else bar)
    return {"cell_va": cell_va, "cell_tp": cell_tp, "Tcell": tcell, "Pcell": pcell}


def _air_temperature_from_sonic(ts: float, h2o: float, quantity: str | None, p: float) -> float:
    """Air temperature from the sonic (virtual) temperature, Ts = T (1 + 0.32 e/p)
    (Kaimal & Gaynor 1991), e from the period-mean H2O."""
    if not (math.isfinite(h2o) and h2o >= 0.0 and p > 0.0 and math.isfinite(ts)):
        return ts
    if quantity == "molar_density":
        k = 0.32 * h2o * 1e-3 * _RU / p
        return (math.sqrt(1.0 + 4.0 * k * ts) - 1.0) / (2.0 * k) if k > 0.0 else ts
    chi = h2o * 1e-3
    if quantity == "mixing_ratio":
        chi = chi / (1.0 + chi)
    elif quantity != "mole_fraction":
        return ts
    return ts / (1.0 + 0.32 * chi)


def post_lag_limits(
    state: PeriodState, config: Processing, *, force: bool = False
) -> PeriodState | Skip:
    """Gas samples outside the absolute limits once converted with the ambient molar
    volume, then the elimination and admission again with lag-shifted padding. The
    lag-optimization pass `force`s it."""
    t = config.qc.tests.absolute_limits
    if not (force or (t.enabled and t.filter)):
        return state
    s, f = state.settings, state.frame
    va = state.products["ambient"]["Va"]
    data = f.data.copy()
    removed = dict(state.products.get("removed", {}))
    if not math.isnan(va):
        for v in s.sample_ids:
            info = s.variables[v]
            if info.role is not Role.GAS or v in removed or (info.species or "") not in _GAS:
                continue
            _rough, scale = _GAS[info.species or ""]
            lim = getattr(t, info.species or "")
            r = f.row(v)
            ok = ~np.isnan(data[r])
            x = data[r] * va * scale if state.quantity(v) == "molar_density" else data[r]
            data[r] = np.where(ok & ((x < lim.min) | (x > lim.max)), np.nan, data[r])
    lags = state.products["lags"]
    threshold = s.expected_samples * s.max_missing_pct / 100.0
    n = f.n
    for k, v in enumerate(s.sample_ids):
        if v in removed:
            continue
        real = np.ones(n, dtype=bool) if s.count_absent else ~f.padding
        rl = lags[v].samples
        if rl != 0:
            shifted = np.ones(n, dtype=bool)
            if rl > 0:
                shifted[: n - rl] = real[rl:]
            else:
                shifted[-rl:] = real[: n + rl]
            real = shifted
        if int(np.count_nonzero(np.isnan(data[k]) & real)) > threshold:
            removed[v] = "too_many_missing"
    winds = [
        v for v in s.sample_ids if s.variables[v].role in (Role.WIND_U, Role.WIND_V, Role.WIND_W)
    ]
    if any(w in removed for w in winds):
        return Skip("wind_incomplete")
    return state.evolve(frame=f.with_data(data), products={**state.products, "removed": removed})


def aligned_stats(state: PeriodState) -> PeriodState:
    s = state.settings
    st = _mask(state, statistics(state, s.sample_ids, center=True, wind=False))
    pre = state.products["pre_rotation_stats"]
    q = _core.quantiles(
        np.ascontiguousarray(state.frame.select(s.sample_ids).data), [0.5, 0.25, 0.75]
    )
    amb = state.products["ambient"]
    extra = {
        "median": q[:, 0],
        "q1": q[:, 1],
        "q3": q[:, 2],
        "T": amb["T"],
        "Pr": amb["Pr"],
        "daytime": float(
            is_daytime(
                state.frame.end,
                state.station.site.latitude_deg,
                bio.get("rg") if (bio := state.products.get("biomet")) is not None else math.nan,
                bio.get("ppfd") if bio is not None else math.nan,
            )
        ),
    }
    st = type(st)(
        st.ids,
        st.n,
        st.mean,
        st.stdev,
        st.skewness,
        st.kurtosis,
        st.cov,
        pre.wind_dir,
        pre.wind_dir_stdev,
    )
    return state.evolve(products={**state.products, "aligned_stats": st, "aligned_extra": extra})


_MW_H2O_KG = 0.01802
_RW = 461.5


def period_rh(state: PeriodState) -> float:
    """Relative humidity (%) that picks a closed-path H2O lag window: estimated from
    the period's means (air or sonic temperature, air or altitude pressure, H2O in
    whatever it is now measured as)."""
    bio = state.products.get("biomet")
    rh_bio = bio.get("rh") if bio is not None else math.nan
    if not math.isnan(rh_bio) and 0.0 < rh_bio < 130.0:
        return rh_bio
    s = state.settings
    st = state.products["rotated_stats"]
    mean = dict(zip(st.ids, st.mean, strict=True))

    def of(role: Role) -> float:
        v = next((i for i in s.sample_ids if s.variables[i].role is role), None)
        return float(mean[v]) if v is not None else math.nan

    t = of(Role.SONIC_TEMPERATURE)
    t_air = of(Role.AIR_TEMPERATURE)
    if _T_RANGE[0] < t_air < _T_RANGE[1]:
        t = t_air
    ta_bio = bio.get("ta") if bio is not None else math.nan
    if _T_RANGE[0] < ta_bio < _T_RANGE[1]:
        t = ta_bio
    p = 1000.0 * 101.3 * math.exp(-state.station.site.altitude_m / 8200.0)
    p_air = of(Role.AIR_PRESSURE)
    if _P_RANGE[0] < p_air < _P_RANGE[1]:
        p = p_air
    pa_bio = bio.get("pa") if bio is not None else math.nan
    if _P_RANGE[0] < pa_bio < _P_RANGE[1]:
        p = pa_bio
    va = _RU * t / p if p > 0.0 and not math.isnan(t) else math.nan
    h2o = next(
        (
            i
            for i in s.sample_ids
            if s.variables[i].role is Role.GAS and s.variables[i].species == "h2o"
        ),
        None,
    )
    if h2o is None:
        return math.nan
    x, q = float(mean[h2o]), state.quantity(h2o)
    if q == "mixing_ratio":
        chi = x / (1.0 + x / 1000.0) if not math.isnan(x) else math.nan
    elif q == "mole_fraction":
        chi = x
    elif q == "molar_density":
        chi = x * va if not math.isnan(va) and va > 0.0 else math.nan
    else:
        chi = math.nan
    rho_w = (
        (chi / va) * _MW_H2O_KG * 1e-3
        if not math.isnan(chi) and chi > 0.0 and not math.isnan(va) and va > 0.0
        else math.nan
    )
    es = math.exp(77.345 + 0.0057 * t - 7235.0 / t) / (t**8.2) if t > 0.0 else math.nan
    if t > 0.0 and not math.isnan(rho_w) and rho_w >= 0.0 and not math.isnan(es) and es > 0.0:
        return (rho_w * _RW * t) * 100.0 / es
    return math.nan
