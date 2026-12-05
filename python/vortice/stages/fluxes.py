# SPDX-License-Identifier: AGPL-3.0-or-later
"""Detrending, random uncertainty, fluctuation statistics, flux parameters and the
level-0 fluxes (plans 09, 11)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .. import _core
from ..config.processing import Processing
from ..data.roles import Role
from ..engine.state import PeriodState, Statistics
from ..numerics import compensated
from ..physics import correlation, li7700
from ..physics.thermo import Ambient, Densities, flux_parameters, gas_means, mw_h2o

if TYPE_CHECKING:
    from ..physics.in_situ import SpectralAssessment

_GHG = ("wind_u", "wind_v", "wind_w", "sonic_temperature", "co2", "h2o", "ch4", "n2o")
_K = 0.41  # von Kármán constant
_G = 9.81
_H2O_TO_ET = 0.0648  # mmol m-2 s-1 of H2O to mm h-1


def slot(state: PeriodState, var: str) -> str:
    info = state.settings.variables[var]
    return (info.species or "") if info.role is Role.GAS else info.role.value


def ghg_vars(state: PeriodState) -> dict[str, str]:
    """Slot name -> variable id for the flux variables present."""
    removed = state.products.get("removed", {})
    return {
        slot(state, v): v
        for v in state.settings.sample_ids
        if slot(state, v) in _GHG and v not in removed
    }


def detrend_time_constant(config: Processing, averaging_s: float) -> float:
    """The detrending time constant in seconds; the linear detrend's window is the
    whole period when absent or longer than it."""
    det = config.processing.detrending
    tc = det.time_constant_s or 0.0
    if det.method == "linear" and (tc <= 0.0 or tc > averaging_s):
        return averaging_s
    return tc


def detrend(state: PeriodState, config: Processing) -> PeriodState:
    """Fluctuations about the block average, a linear trend, a running mean or an
    exponentially weighted average (plan 09, FLX-1)."""
    method = config.processing.detrending.method
    s, f = state.settings, state.frame
    removed = state.products.get("removed", {})
    rows = [k for k, v in enumerate(s.sample_ids) if v not in removed]
    primes = np.full((len(s.sample_ids), f.n), np.nan)
    if method == "block_average":
        st = state.products["aligned_stats"]
        mean = dict(zip(st.ids, st.mean, strict=True))
        for k in rows:
            v = s.sample_ids[k]
            if not math.isnan(mean[v]):
                primes[k] = f.data[k] - mean[v]
        return state.evolve(products={**state.products, "primes": primes})
    freq = 1e6 / s.interval_us
    averaging = s.expected_samples * s.interval_us / 1e6
    tc = detrend_time_constant(config, averaging)
    # Integral time constants and frequencies give the same window as the
    # reference's int(τ)·int(f); fractional ones round instead of truncating.
    window = max(1, round(tc * freq))
    data = np.ascontiguousarray(f.data[rows])
    if method == "linear":
        out = _core.linear_detrend(data, window)
    elif method == "running_mean":
        out = _core.running_mean_detrend(data, window)
    else:
        out = _core.exponential_detrend(data, window, math.exp(-1.0 / freq / tc))
    primes[rows] = out
    return state.evolve(products={**state.products, "primes": primes})


def _round_half_even(x: float) -> int:
    return round(x)


def random_uncertainty(state: PeriodState, config: Processing) -> PeriodState:
    """Mahrt (1998) always (for the non-stationarity ratio); Finkelstein & Sims
    (2001) replaces it for every variable but v and w when selected (plan 11, QC-4)."""
    ru = config.processing.random_uncertainty
    s = state.settings
    primes = state.products["primes"]
    row = {v: k for k, v in enumerate(s.sample_ids)}
    ghg = ghg_vars(state)
    present = [sl for sl in _GHG if sl in ghg]
    cols = np.full((len(_GHG), primes.shape[1]), np.nan)
    for j, sl in enumerate(_GHG):
        if sl in ghg:
            cols[j] = primes[row[ghg[sl]]]
    raw, nr = _mahrt_98(cols, [sl in ghg for sl in _GHG])
    freq = 1e6 / s.interval_us
    if ru.method == "mann_lenschow_94":
        its = _integral_scale(state, cols, freq, ru.max_lag_s, ru.integral_time_scale)
        raw = _mann_lenschow_94(state, ghg, its, cols.shape[1] / freq)
    elif ru.method == "finkelstein_sims_01":
        w = np.ascontiguousarray(cols[2])
        its = _integral_scale(state, cols, freq, ru.max_lag_s, ru.integral_time_scale)
        n = cols.shape[1]
        todo: list[tuple[int, int]] = []
        for j, sl in enumerate(_GHG):
            if sl in ("wind_v", "wind_w"):
                continue
            raw[j] = math.nan
            if sl not in ghg or math.isnan(its[j]):
                continue
            lm = _round_half_even(its[j] * freq)
            if lm >= 0:
                todo.append((j, lm))
        if compensated():
            sums = [correlation.finkelstein_sims(w, cols[j], lm) for j, lm in todo]
        elif todo:
            rows = np.ascontiguousarray(cols[[j for j, _ in todo]])
            sums = _core.finkelstein_sims_many(w, rows, [lm for _, lm in todo])
        else:
            sums = []
        for (j, _), (var, skipped) in zip(todo, sums, strict=True):
            denom = float(n - skipped)
            if denom != 0.0:
                var /= denom
            if var != 0.0:
                raw[j] = math.sqrt(abs(var))
    elif ru.method == "none":
        raw[:] = math.nan
    del present
    out = {sl: (float(raw[j]), float(nr[j])) for j, sl in enumerate(_GHG)}
    return state.evolve(products={**state.products, "ru_raw": out})


def _mann_lenschow_94(
    state: PeriodState, ghg: dict[str, str], its: np.ndarray, duration_s: float
) -> np.ndarray:
    """Mann & Lenschow (1994), as Finkelstein & Sims (2001, eq. 5) give it:
    |cov(w,x)| √((1 + r²)/r²) √(2 τ / T), with r the correlation coefficient, τ the
    integral time scale and T the period length."""
    cov = state.products["aligned_stats"].cov
    out = np.full(len(_GHG), np.nan)

    def c(a: str, b: str) -> float:
        return float(cov.get((a, b), cov.get((b, a), math.nan)))

    w = ghg["wind_w"]
    cww = c(w, w)
    if math.isnan(cww) or cww <= 0.0:
        return out
    for j, sl in enumerate(_GHG):
        if sl == "wind_w" or sl not in ghg or math.isnan(its[j]):
            continue
        cwx, cxx = c(w, ghg[sl]), c(ghg[sl], ghg[sl])
        if math.isnan(cwx) or math.isnan(cxx) or cxx <= 0.0:
            continue
        r = abs(cwx) / (math.sqrt(cww) * math.sqrt(cxx))
        if r == 0.0:
            continue
        out[j] = abs(cwx) * math.sqrt((1.0 + r**2) / r**2) * math.sqrt(2.0 * its[j] / duration_s)
    return out


def _mahrt_98(cols: np.ndarray, present: list[bool]) -> tuple[np.ndarray, np.ndarray]:
    nvar, nrow = cols.shape
    nrec = nsub = 6
    ni = nrow // nrec
    nj = ni // nsub
    w = 2
    fijs = np.full((nrec * nsub, nvar), np.nan)
    fi_bars = np.full((nrec, nvar), np.nan)
    sigma = np.zeros((nrec, nvar))
    for i in range(nrec):
        fij = np.full((nsub, nvar), np.nan)
        for j in range(nsub):
            block = np.ascontiguousarray(cols[:, ni * i + nj * j : ni * i + nj * (j + 1)])
            cov, _ = _core.covariances(
                block, [(min(w, k), max(w, k)) for k in range(nvar)], compensated=compensated()
            )
            fij[j] = cov
        fi_bar = _core.means(np.ascontiguousarray(fij.T))
        fijs[nsub * i : nsub * (i + 1)] = fij
        fi_bars[i] = fi_bar
        ss = np.zeros(nvar)
        for j in range(nsub):
            ok = ~np.isnan(fij[j]) & ~np.isnan(fi_bar)
            ss += np.where(ok, (fij[j] - fi_bar) ** 2, 0.0)
        sigma[i] = np.sqrt(ss / float(nsub - 1))
    f_bar = _core.means(np.ascontiguousarray(fijs.T))
    rand = np.full(nvar, np.nan)
    for k in range(nvar):
        if present[k]:
            rand[k] = float(np.sum(sigma[:, k])) / float(nrec) / math.sqrt(float(nsub))
    ss = np.zeros(nvar)
    for i in range(nrec):
        ok = ~np.isnan(fi_bars[i]) & ~np.isnan(f_bar)
        ss += np.where(ok, (fi_bars[i] - f_bar) ** 2, 0.0)
    sigma_btw = np.sqrt(ss / float(nrec - 1))
    nr = np.full(nvar, np.nan)
    for k in range(nvar):
        if present[k] and not np.isnan(rand[k]) and rand[k] != 0.0:
            nr[k] = sigma_btw[k] / rand[k]
    return rand, nr


def _integral_scale(
    state: PeriodState, cols: np.ndarray, freq: float, max_lag_s: float, method: str
) -> np.ndarray:
    """Integral time scale per variable: the integral of its cross-correlation with w
    up to the first crossing of 1/e (`cross_e`) or 0 (`cross_0`), or over every lag
    (`full_integral`); the Billesbach estimate (z − d)/ū when missing or beyond twice
    the maximum lag."""
    cut = {"cross_e": 1.0 / math.e, "cross_0": 0.0, "full_integral": None}[method]
    lag_max = round(max_lag_s * freq)
    dt = 1.0 / freq
    its = np.full(cols.shape[0], np.nan)
    w = np.ascontiguousarray(cols[2])
    for j in range(cols.shape[0]):
        if j == 2 or np.isnan(cols[j]).all():
            continue
        cc = (
            correlation.cross_correlation(w, cols[j], lag_max)
            if compensated()
            else _core.cross_correlation(w, np.ascontiguousarray(cols[j]), lag_max, cut)
        )
        if np.isnan(cc[0]):
            continue
        val = 0.0
        for lag in range(lag_max + 1):
            if cut is None:
                if not np.isnan(cc[lag]):
                    val += dt * abs(cc[lag])
                continue
            if np.isnan(cc[lag]) or cc[lag] < cut:
                break
            val += dt * abs(cc[lag])
        its[j] = val
    st = state.products["aligned_stats"]
    mean_u = float(dict(zip(st.ids, st.mean, strict=True))[ghg_vars(state)["wind_u"]])
    height, d = state.products["heights"]
    bill = (height - d) / mean_u if not math.isnan(mean_u) and mean_u != 0.0 else math.nan
    for j in range(cols.shape[0]):
        if np.isnan(its[j]) or its[j] > 2.0 * max_lag_s:
            its[j] = bill
    return its


@dataclass(frozen=True)
class FluxLevel:
    values: dict[str, float]


def fluctuation_stats(state: PeriodState) -> PeriodState:
    """Statistics of the fluctuations, gas mean quantities and the flux parameters."""
    s = state.settings
    primes = state.products["primes"]
    ids = s.sample_ids
    n, _mean, var, skw, kur = _core.moments(
        np.ascontiguousarray(primes), False, compensated=compensated()
    )
    pairs = [(i, j) for i in range(len(ids)) for j in range(i, len(ids))]
    cov, _ = _core.covariances(np.ascontiguousarray(primes), pairs, compensated=compensated())
    covd = {(ids[i], ids[j]): float(c) for (i, j), c in zip(pairs, cov, strict=True)}
    aligned = state.products["aligned_stats"]
    removed = state.products.get("removed", {})
    keep = np.array([i not in removed for i in ids])
    sd = np.where(keep, np.sqrt(np.maximum(0.0, var)), np.nan)
    pre = state.products["pre_rotation_stats"]
    st = Statistics(
        ids,
        n,
        aligned.mean,
        sd,
        np.where(keep, skw, np.nan),
        np.where(keep, kur, np.nan),
        covd,
        pre.wind_dir,
        pre.wind_dir_stdev,
    )
    ghg = ghg_vars(state)
    row = {v: k for k, v in enumerate(ids)}
    # Each wind component's sum of squares is a pairwise (NumPy) sum over its
    # contiguous samples, as the reference's column-major copy sums them.
    rows = [primes[row[ghg[x]]] for x in ("wind_u", "wind_v", "wind_w")]
    cnt = np.array([np.count_nonzero(~np.isnan(r)) for r in rows])
    sumsq = np.array([np.nansum(r**2) for r in rows])
    tke = 0.5 * float(np.sum(sumsq / cnt)) if np.all(cnt > 0) else math.nan
    amb = state.products["ambient"]
    mean = dict(zip(ids, aligned.mean, strict=True))
    gases = {
        v: s.variables[v].species or ""
        for v in ids
        if s.variables[v].role is Role.GAS and v not in removed
    }
    va = {v: amb["cell_va"].get(v, amb["Va"]) for v in gases}
    gm = gas_means(mean, {v: state.quantity(v) for v in gases}, gases, va)
    h2o = next((v for v, sp in gases.items() if sp == "h2o"), None)
    chi_w = gm.chi[h2o] if h2o else math.nan
    air_t = next((v for v in ids if s.variables[v].role is Role.AIR_TEMPERATURE), None)
    air_t_measured = air_t is not None and air_t not in removed and mean[air_t] > 0.0
    fp = flux_parameters(
        amb["T"], amb["Pr"], amb["Va"], chi_w, mean[ghg["sonic_temperature"]], air_t_measured
    )
    a = fp.ambient
    a.Tcell = amb["Tcell"]
    a.Pcell = amb["Pcell"]
    mul = li7700.multipliers(amb["Pr"], a.Ta, chi_w)
    return state.evolve(
        products={
            **state.products,
            "fluctuation_stats": st,
            "tke": tke,
            "gas_means": gm,
            "rh": fp.rh,
            "air": a,
            "rho": fp.rho,
            "li7700": mul,
        }
    )


def _scale_wcov(wcov: float, quantity: str | None, a: Ambient, scale: float) -> float:
    if math.isnan(wcov):
        return math.nan
    if quantity == "molar_density":
        return wcov * scale
    if quantity == "mixing_ratio" and a.Vd > 0.0:
        return wcov / a.Vd
    if quantity == "mole_fraction" and a.Va > 0.0:
        return wcov / a.Va
    return math.nan


def _cov(st: Statistics, a: str, b: str) -> float:
    return st.cov.get((a, b), st.cov.get((b, a), math.nan))


def flux_l0(state: PeriodState) -> PeriodState:
    """Level-0 fluxes: covariances in flux units, u*, τ, L, z/L, T*, Bowen (FLX-5)."""
    s = state.settings
    st = state.products["fluctuation_stats"]
    a: Ambient = state.products["air"]
    rho: Densities = state.products["rho"]
    ghg = ghg_vars(state)
    u, v, w, ts = (ghg[x] for x in ("wind_u", "wind_v", "wind_w", "sonic_temperature"))
    out: dict[str, float] = {}
    wts = _cov(st, w, ts)
    out["H"] = a.RhoCp * wts if a.RhoCp > 0.0 and not math.isnan(wts) else math.nan
    for sp, scale in (("co2", 1000.0), ("h2o", 1.0), ("ch4", 1000.0), ("n2o", 1000.0)):
        var = next((i for i in s.sample_ids if s.variables[i].species == sp), None)
        if var is None:
            continue
        out[var] = (
            _scale_wcov(_cov(st, w, var), state.quantity(var), a, scale)
            if var in ghg.values()
            else math.nan
        )
    h2o_flux = next(
        (out[i] for i in out if s.variables.get(i) and s.variables[i].species == "h2o"), math.nan
    )
    out["h2o_flux"] = h2o_flux
    if not math.isnan(h2o_flux) and a.lambda_ > 0.0:
        out["LE"] = h2o_flux * a.lambda_ * mw_h2o() * 1e-3
        out["E"] = h2o_flux * mw_h2o() * 1e-3
        out["ET"] = h2o_flux * _H2O_TO_ET
    else:
        out["LE"] = out["E"] = out["ET"] = math.nan
    out.update(_closed_path_l0(state, a))
    uw, vw = _cov(st, u, w), _cov(st, v, w)
    a.us = (uw**2 + vw**2) ** 0.25 if not math.isnan(uw) and not math.isnan(vw) else math.nan
    out["ustar"] = a.us
    out["tau"] = (
        math.copysign(abs(rho.a * a.us**2), uw)
        if rho.a > 0.0 and not math.isnan(a.us) and a.us >= 0.0
        else math.nan
    )
    amb = state.products["ambient"]
    t, pr = amb["T"], amb["Pr"]
    tp = t * (100000.0 / pr) ** 0.286 if pr > 0.0 and t > 0.0 else math.nan
    if not math.isnan(wts) and wts != 0.0 and a.us > 0.0 and tp > 0.0:
        a.L = -tp * (a.us**3) / (_K * _G * wts)
    height, d = state.products["heights"]
    a.zL = (height - d) / a.L if not math.isnan(a.L) and a.L != 0.0 else math.nan
    a.Ts = -wts / a.us if a.us > 0.0 and not math.isnan(wts) else math.nan
    del out["h2o_flux"]
    a.Bowen = (
        out["H"] / out["LE"]
        if not math.isnan(out["LE"]) and out["LE"] != 0.0 and not math.isnan(out["H"])
        else math.nan
    )
    return state.evolve(products={**state.products, "flux_l0": out})


def _closed_path_l0(state: PeriodState, a: Ambient) -> dict[str, float]:
    """E_<gas>: the water vapour flux at each other gas's lag in a closed-path
    analyzer, and Hi_<gas>: the sensible heat in its cell at each gas's lag (the
    density terms of Ibrom et al. 2007)."""
    s = state.settings
    side = state.products.get("side_cov", {"h2o": {}, "tc": {}})
    out: dict[str, float] = {}
    h2o = next((v for v in s.sample_ids if s.variables[v].species == "h2o"), None)
    if h2o is not None and s.path_type.get(h2o) == "closed":
        q = state.quantity(h2o)
        divisor = {"molar_density": 1.0, "mole_fraction": a.Va, "mixing_ratio": a.Vd}.get(
            q or "", math.nan
        )
        ok = q == "molar_density" or divisor > 0.0
        for v, c in side["h2o"].items():
            out[f"E_{v}"] = c * mw_h2o() * 1e-3 / divisor if ok and not math.isnan(c) else math.nan
    for v, c in side["tc"].items():
        out[f"Hi_{v}"] = a.RhoCp * c if a.RhoCp > 0.0 and not math.isnan(c) else math.nan
    return out


def scaled_uncertainty(state: PeriodState) -> PeriodState:
    """Random uncertainty in flux units, scaled like the level-0 fluxes."""
    raw = state.products["ru_raw"]
    a: Ambient = state.products["air"]
    rho: Densities = state.products["rho"]
    ghg = ghg_vars(state)
    sc = {sl: r for sl, (r, _nr) in raw.items()}
    sc["wind_u"] = (
        sc["wind_u"] * rho.a
        if not math.isnan(sc["wind_u"]) and rho.a > 0.0 and a.us >= 0.0
        else math.nan
    )
    sc["sonic_temperature"] = (
        sc["sonic_temperature"] * a.RhoCp
        if not math.isnan(sc["sonic_temperature"]) and a.RhoCp > 0.0
        else math.nan
    )
    for sp, scale in (("co2", 1000.0), ("h2o", 1.0), ("ch4", 1000.0), ("n2o", 1000.0)):
        var = ghg.get(sp)
        sc[sp] = (
            _scale_wcov(sc[sp], state.quantity(var), a, scale)
            if var and not math.isnan(sc[sp])
            else math.nan
        )
    if not math.isnan(sc["h2o"]) and a.lambda_ > 0.0:
        sc["LE"] = sc["h2o"] * a.lambda_ * mw_h2o() * 1e-3
        sc["ET"] = sc["h2o"] * _H2O_TO_ET
    else:
        sc["LE"] = sc["ET"] = math.nan
    return state.evolve(products={**state.products, "ru_scaled": sc})


_MU = 0.02897 / 18.02e-3  # molar mass of dry air over that of water


IN_SITU = ("horst_97", "ibrom_07", "fratini_12")


def spectra(state: PeriodState, config: Processing, keep_cospectrum: bool) -> PeriodState:
    """The period's spectra for the in-situ methods (plan 10): binned spectra of the
    sonic temperature and the gases, and the w'T' cospectrum."""
    from ..physics.in_situ import period_spectra

    s = state.settings
    ghg = ghg_vars(state)
    names = ["ts", *(g for g in ("co2", "h2o", "ch4", "n2o") if g in ghg)]
    row = {v: k for k, v in enumerate(s.sample_ids)}
    keys = ["wind_w", "sonic_temperature", *names[1:]]
    primes = state.products["primes"]
    cols = np.ascontiguousarray(np.stack([primes[row[ghg[k]]] for k in keys], axis=1))
    sp = period_spectra(
        cols,
        names,
        1e6 / s.interval_us,
        s.expected_samples * s.interval_us / 1e6,
        config.spectral.in_situ.bins,
        keep_cospectrum=keep_cospectrum,
    )
    return state.evolve(products={**state.products, "spectra": sp})


def reference_cospectrum(
    cospectrum: tuple[np.ndarray, np.ndarray], restore: bool, tau: float, path: float, ws: float
) -> tuple[np.ndarray, np.ndarray]:
    """The w'T' cospectrum Fratini et al. (2012) degrade as the unattenuated reference:
    as measured, or with the sonic's own losses (time response and line averaging)
    restored, its transfer floored at 0.1."""
    from ..physics import spectral as sp

    f, co = cospectrum
    if restore:
        dyn, line = sp.sonic_response(f, tau, path, ws)
        lp = dyn * dyn * line * line
        co = co / np.maximum(lp, 0.1)
    return f, co


def spectral_output(state: PeriodState) -> PeriodState:
    """The binned spectra of the wind components, the sonic temperature and the gases,
    and their cospectra with w, for the `spectra` table (plan 10, SPC-9)."""
    from ..physics.spectral import binned_spectra

    ghg = ghg_vars(state)
    if "wind_w" not in ghg:
        return state
    ids = [ghg[sl] for sl in _GHG if sl in ghg]
    row = {v: k for k, v in enumerate(state.settings.sample_ids)}
    x = state.products["primes"][[row[v] for v in ids]]
    sp = binned_spectra(x, ids.index(ghg["wind_w"]), 1e6 / state.settings.interval_us)
    return state.evolve(products={**state.products, "spectral_output": (tuple(ids), sp)})


def spectral_factors(
    state: PeriodState, config: Processing, assessment: SpectralAssessment | None = None
) -> PeriodState:
    """Spectral correction factors (plan 10). The anemometric factors for u
    (momentum) and ts (heat) from model cospectra and the sonic's transfer functions;
    for the gases Moncrieff et al. (1997), Massman (2000, 2001; which replaces the
    anemometric factors too) or, without a high-frequency method, the low-frequency
    loss alone. The low-frequency (high-pass) functions are those of the detrending
    when `low_frequency = "analytic"`, else none. The in-situ methods take the
    low-frequency loss times their high-frequency factor from the spectral assessment
    (Horst 1997; Ibrom et al. 2007; Fratini et al. 2012), and the Horst & Lenschow
    (2009) displacement factor; a gas without a cut-off gets Moncrieff's."""
    from ..instruments import model_info
    from ..physics import spectral as sp

    spc = config.spectral
    hf, analytic = spc.high_frequency, spc.low_frequency == "analytic"
    s = state.settings
    a: Ambient = state.products["air"]
    ghg = ghg_vars(state)
    height, d = state.products["heights"]
    st = state.products["aligned_stats"]
    mean = dict(zip(st.ids, st.mean, strict=True))
    ws = math.sqrt(mean[ghg["wind_u"]] ** 2 + mean[ghg["wind_v"]] ** 2 + mean[ghg["wind_w"]] ** 2)
    a.WS = ws
    nf = sp.frequencies()
    kf = nf * abs((height - d) / ws)
    averaging = float(round(s.expected_samples * s.interval_us / 60e6)) * 60.0
    scalar, momentum = sp.model_cospectra(nf, kf, a.zL)
    freq = 1e6 / s.interval_us
    det = config.processing.detrending.method
    tc = detrend_time_constant(config, averaging)

    def high_pass(f: np.ndarray = nf) -> np.ndarray:
        return sp.high_pass(det, f, averaging, tc, freq)

    sonic = model_info(s.sonic_model)
    tf: dict[str, sp.Transfer] = {}
    for sl in ("wind_u", "wind_w", "sonic_temperature"):
        t = sp.Transfer.ones()
        if analytic:
            t.hp = high_pass()
        if hf != "none" and sl in ghg:
            sp.sonic_low_pass(t, nf, sonic.tau, sonic.path_length_vertical_m, ws)
        tf[sl] = t
    out: dict[str, float] = {}
    out["u"] = sp.correction_factor(momentum, nf, sp.band_pass(tf["wind_w"], tf["wind_u"]))
    out["ts"] = sp.correction_factor(
        scalar, nf, sp.band_pass(tf["wind_w"], tf["sonic_temperature"])
    )
    for name in ("u", "ts"):
        if math.isnan(out[name]):
            out[name] = 1.0
    gases = {g: ghg[g] for g in ("co2", "h2o", "ch4", "n2o") if g in ghg}
    info = {g: model_info(s.variables[v].model or "") for g, v in gases.items()}

    def tube(var: str) -> sp.TubeFlow | None:
        if s.path_type.get(var) != "closed":
            return None
        from .timelag import tube_flow_m3_s

        t = state.station.positions[s.variables[var].position or ""].tube
        return sp.TubeFlow(t.length_m, t.diameter_m, tube_flow_m3_s(state, var))

    def lateral(var: str) -> float:
        sep = state.station.positions[s.variables[var].position or ""].separation_m
        return math.sqrt(sep.north**2 + sep.east**2)

    if hf == "massman_00":
        analyzers = {
            g: sp.MassmanAnalyzer(
                info[g].path_length_vertical_m,
                info[g].path_length_horizontal_m,
                lateral(v),
                (s.variables[v].model or "") in sp.LI7500_FAMILY,
                tube(v),
                g,
            )
            for g, v in gases.items()
        }
        out = sp.massman_factors(
            ws,
            a.zL,
            height - d,
            averaging,
            det,
            tc,
            sonic.path_length_vertical_m,
            sonic.path_length_horizontal_m,
            analyzers,
            a.Ta,
        )
    elif hf == "none" or hf in IN_SITU:
        lf_nf = sp.low_frequency_grid()
        lf_scalar, _ = sp.model_cospectra(lf_nf, lf_nf * abs((height - d) / ws), a.zL)
        hp = high_pass(lf_nf)
        for g in gases:
            f = sp.correction_factor(lf_scalar, lf_nf, hp * hp) if analytic else math.nan
            out[g] = 1.0 if math.isnan(f) else f

    def moncrieff() -> dict[str, float]:
        w_tf = sp.Transfer.ones()
        if analytic:
            w_tf.hp = high_pass()
        sp.sonic_low_pass(w_tf, nf, sonic.tau, sonic.path_length_vertical_m, ws)
        res = {}
        for g, var in gases.items():
            sep = state.station.positions[s.variables[var].position or ""].separation_m
            t = sp.Transfer.ones()
            if analytic:
                t.hp = high_pass()
            sp.analyzer_low_pass(
                t,
                nf,
                info[g].tau,
                info[g].path_length_vertical_m,
                sep.vertical,
                lateral(var),
                ws,
                tube(var),
                a.Ta,
                sp.DIFFUSIVITY.get(g, 0.0),
            )
            f = sp.correction_factor(scalar, nf, sp.band_pass(w_tf, t))
            res[g] = 1.0 if math.isnan(f) else f
        return res

    if hf == "moncrieff_97":
        out.update(moncrieff())
    _li7550(state, config, out, gases, nf, scalar, momentum, freq)
    if hf in IN_SITU and assessment is not None:
        _in_situ(state, config, assessment, out, gases, height - d, sonic, moncrieff)
    factors = {"factors": out, "z_d": height - d}
    return state.evolve(products={**state.products, "spectral": factors})


def _li7550(
    state: PeriodState,
    config: Processing,
    out: dict[str, float],
    gases: dict[str, str],
    nf: np.ndarray,
    scalar: np.ndarray,
    momentum: np.ndarray,
    freq: float,
) -> None:
    """The LI-7550 interface's block averaging and zero-order hold, for closed-path
    analyzers it serves, in place: off from its firmware 7.7.0 (it removes them
    itself), and the block averaging above 10 Hz."""
    from ..physics import spectral as sp

    spc = config.spectral
    ba, zoh = spc.correct_ghg_block_average, spc.correct_ghg_zero_order_hold
    s = state.settings
    co2 = gases.get("co2")
    unit = state.station.unit_at(s.variables[co2].position or "") if co2 else None
    if sp.logger_corrects_li7550(unit.firmware if unit else None):
        ba = zoh = False
    if freq > 10.0:
        ba = False
    if not any(s.path_type.get(v) == "closed" for v in gases.values()):
        ba = zoh = False
    if not (ba or zoh):
        return
    sonic_pos = next(
        p for p in state.station.positions.values() if state.station.is_sonic_position(p.name)
    )
    sonic_unit = state.station.equipment[sonic_pos.unit or ""]
    # A sonic's output rate as set on the unit; unknown, the rate it is logged at.
    rate = (sonic_unit.sonic.output_rate_hz if sonic_unit.sonic else None) or int(freq)
    li = sp.li7550_factors(nf, scalar, momentum, freq, rate, ba, zoh, dict.fromkeys(gases, True))
    for k in out:
        out[k] = li.get(k, 1.0) * out[k]


def _in_situ(
    state: PeriodState,
    config: Processing,
    assessment: SpectralAssessment,
    out: dict[str, float],
    gases: dict[str, str],
    z_d: float,
    sonic,
    moncrieff,
) -> None:
    """Multiply each gas's low-frequency factor by its in-situ high-frequency factor
    and the displacement factor, in place."""
    from ..physics import in_situ as ins

    settings = config.spectral.in_situ
    hf = config.spectral.high_frequency
    a: Ambient = state.products["air"]
    ws, zl = a.WS, a.zL
    l0 = state.products["flux_l0"]
    flux = {"ts": l0["H"], "h2o": l0["LE"]} | {
        g: l0.get(v, math.nan) for g, v in gases.items() if g != "h2o"
    }
    ranges = {
        "ts": settings.min_h_w_m2,
        "h2o": settings.min_le_w_m2,
        "co2": settings.min_co2_flux_umol_m2_s,
        "ch4": settings.min_ch4_flux_umol_m2_s,
        "n2o": settings.min_n2o_flux_umol_m2_s,
    }
    model = None
    spec = state.products.get("spectra")
    if hf == "fratini_12" and spec is not None and spec.cospectrum is not None:
        model = reference_cospectrum(
            spec.cospectrum, settings.restore_sonic_cospectrum, sonic.tau,
            sonic.path_length_vertical_m, ws,
        )  # fmt: skip
    ibrom = assessment.ibrom(zl)
    month = state.frame.end.month
    rh = state.products.get("rh", math.nan)
    wind_dir = state.products["pre_rotation_stats"].wind_dir
    analytic: dict[str, float] | None = None
    for g, var in gases.items():
        if not math.isfinite(out[g]):
            continue
        fc = assessment.cutoff(g, month, rh)
        if fc is None:
            analytic = analytic or moncrieff()
            out[g] = analytic[g]
            continue
        if hf == "horst_97":
            factor = ins.horst97_factor(fc, ws, zl, z_d)
        elif hf == "ibrom_07":
            factor = ins.ibrom_or_horst(fc, ws, zl, z_d, ibrom)
        else:
            factor = math.nan
            if model is not None and all(abs(flux[k]) > ranges[k] for k in ("ts", g)):
                factor = ins.fratini12_factor(model[0], model[1], fc)
            top = settings.max_factor_h2o if g == "h2o" else settings.max_factor
            if not 1.0 <= factor <= top:
                factor = ins.ibrom_or_horst(fc, ws, zl, z_d, ibrom)
        if settings.separation == "cross_and_vertical":
            sep = state.station.positions[state.settings.variables[var].position or ""].separation_m
            factor *= ins.separation_factor(
                sep.north, sep.east, sep.vertical, wind_dir, zl, z_d, a.L
            )
        out[g] *= factor


def _oxygen_factor(state: PeriodState, h2o: str) -> float | None:
    """Oxygen absorption of a krypton or Lyman-alpha hygrometer (Tanner et al. 1993;
    van Dijk et al. 2003): E + 0.23 (ko/kw) H / T with E in g m-2 s-1, that is the
    water vapour flux times 1 + 0.23 (ko/kw) beta lambda / T with lambda in J g-1
    (0.23 is in g K J-1), the unit's absorption coefficients from its calibration
    certificate."""
    from ..instruments import model_info

    info = state.settings.variables[h2o]
    if not info.model or not model_info(info.model).krypton_lyman:
        return None
    pos = state.station.positions.get(info.position or "")
    unit = state.station.unit_at(pos.name) if pos is not None else None
    cal = state.station.calibrations.get(unit.id) if unit is not None else None
    if cal is None or cal.ko is None or not cal.kw:
        return None
    a: Ambient = state.products["air"]
    if not (a.Ta > 0.0 and a.lambda_ > 0.0) or math.isnan(a.Bowen):
        return None
    return 1.0 + 0.23 * cal.ko / cal.kw * a.Bowen * (a.lambda_ * 1e-3) / a.Ta


def flux_levels(state: PeriodState, config: Processing) -> PeriodState:
    """Levels 1-3 (plan 09, FLX-6, FLX-7): spectral factors (open path at level 1,
    closed path at level 3), the sonic-temperature heat-flux conversion, the density
    terms of Webb et al. (1980) for an open path and of Ibrom et al. (2007) for a
    closed path measuring densities or mole fractions, the LI-7700 multipliers
    (McDermitt et al. 2011)."""
    s = state.settings
    f0 = state.products["flux_l0"]
    fac = state.products["spectral"]["factors"]
    a: Ambient = state.products["air"]
    rho: Densities = state.products["rho"]
    st = state.products["fluctuation_stats"]
    gm = state.products["gas_means"]
    amb = state.products["ambient"]
    ghg = ghg_vars(state)
    wpl = config.processing.wpl != "none"
    species = {s.variables[v].species: v for v in s.sample_ids if s.variables[v].role is Role.GAS}
    h2o = species.get("h2o")
    closed = {v: s.path_type.get(v) == "closed" for v in species.values()}
    h2o_closed = h2o is not None and closed[h2o]
    side = {k: v for k, v in f0.items() if k.startswith(("E_", "Hi_"))}
    f1: dict[str, float] = {"H": f0["H"], **side}
    sc = 1.0 if h2o_closed else fac.get("h2o", 1.0)
    for k in ("LE", "E", "ET"):
        f1[k] = f0[k] * sc
    if h2o:
        f1[h2o] = f0[h2o] * sc
    if h2o is None or math.isnan(f0.get(h2o, math.nan)):
        for k in ("LE", "E", "ET"):
            f1[k] = math.nan
    elif (cox := _oxygen_factor(state, h2o)) is not None:
        for k in (h2o, "LE", "E", "ET"):
            f1[k] = f1[k] * cox
    for spn in ("co2", "ch4", "n2o"):
        v = species.get(spn)
        if v is None:
            continue
        cf = fac.get(spn, math.nan)
        v0 = f0[v]
        if math.isnan(v0):
            f1[v] = math.nan
        elif closed[v]:
            f1[v] = v0
        else:
            f1[v] = v0 * cf if not math.isnan(cf) else v0
    bu = fac["u"]
    f1["tau"] = f0["tau"] * bu if not math.isnan(bu) else f0["tau"]
    if not math.isnan(bu) and not math.isnan(a.us):
        a.us = a.us * math.sqrt(bu)
    if math.isnan(f0["tau"]):
        f1["tau"] = math.nan
    f1["ustar"] = a.us
    ts = ghg["sonic_temperature"]
    w = ghg["wind_w"]
    wts = _cov(st, w, ts)
    mean = dict(zip(st.ids, st.mean, strict=True))
    mean_ts = float(mean[ts])

    def cell_pressure_cov(v: str) -> float:
        """cov(w, the analyzer's cell pressure)."""
        pos = s.variables[v].position
        pi = next(
            (
                i
                for i in s.sample_ids
                if s.variables[i].role is Role.CELL_PRESSURE and s.variables[i].position == pos
            ),
            None,
        )
        return _cov(st, w, pi) if pi is not None and pi in mean else math.nan

    f2: dict[str, float] = dict(side)
    f3: dict[str, float] = dict(side)
    open_wpl_ok = (
        a.RhoCp > 0.0
        and a.Ta > 0.0
        and not math.isnan(f1["E"])
        and not math.isnan(f1["H"])
        and not math.isnan(a.sigma)
    )
    if not wpl:
        f2["E"] = f1["E"]
    elif not h2o_closed:
        if open_wpl_ok:
            factor = 1.0 + _MU * a.sigma
            f2["E"] = factor * f1["E"] + factor * f1["H"] * rho.w / (a.RhoCp * a.Ta)
        else:
            f2["E"] = math.nan
    else:
        assert h2o is not None
        q = state.quantity(h2o)
        if q in ("molar_density", "mole_fraction"):
            va_h2o = amb["cell_va"][h2o]
            tcell, pcell = amb["cell_tp"][h2o]
            if not math.isnan(f1["E"]) and not math.isnan(a.sigma) and va_h2o > 0.0 and a.Va > 0.0:
                factor = 1.0 + _MU * a.sigma
                wpi = cell_pressure_cov(h2o)
                va_scale = factor * f1["E"] * va_h2o / a.Va
                hi = f1.get(f"Hi_{h2o}", math.nan)
                if not math.isnan(hi) and not math.isnan(wpi):
                    f2["E"] = (
                        va_scale
                        + factor * hi * rho.w / (a.RhoCp * tcell)
                        - factor * wpi * rho.w / pcell
                    )
                elif not math.isnan(hi):
                    f2["E"] = va_scale + factor * hi * rho.w / (a.RhoCp * tcell)
                elif not math.isnan(wpi):
                    f2["E"] = va_scale - factor * wpi * rho.w / pcell
                else:
                    f2["E"] = f1["E"] * va_h2o / a.Va
            else:
                f2["E"] = math.nan
        elif q == "mixing_ratio":
            f2["E"] = f1["E"]
        else:
            f2["E"] = math.nan
    if math.isnan(f1["E"]):
        f2["E"] = math.nan
    _water(f2, h2o, a)
    if not math.isnan(f1["H"]):
        if (
            not math.isnan(f0["E"])
            and not math.isnan(wts)
            and rho.a > 0.0
            and a.Q >= 0.0
            and a.RhoCp > 0.0
            and not math.isnan(a.alpha)
        ):
            # The humidity in the sonic temperature (plan 09, FLX-10).
            f2["H"] = f1["H"] - a.RhoCp * a.alpha * mean_ts * f0["E"] / rho.a
            if config.processing.sonic.humidity == "van_dijk_04":
                f2["H"] = f2["H"] - a.RhoCp * a.alpha * a.Q * wts
        else:
            f2["H"] = f1["H"]
    else:
        f2["H"] = math.nan
    f3["H"] = (
        f2["H"] * fac["ts"] if not math.isnan(f2["H"]) and not math.isnan(fac["ts"]) else math.nan
    )
    if wpl and not h2o_closed and open_wpl_ok:
        factor = 1.0 + _MU * a.sigma
        f3["E"] = factor * f1["E"] + factor * f3["H"] * rho.w / (a.RhoCp * a.Ta)
    else:
        f3["E"] = f2["E"]
    _water(f3, h2o, a)
    if h2o_closed:
        assert h2o is not None
        b_h2o = fac.get("h2o", math.nan)
        e_nowpl = f1["E"] * b_h2o if not math.isnan(b_h2o) else f1["E"]
        if not math.isnan(f3["E"]):
            for k in (h2o, "E", "LE", "ET"):
                f3[k] = f3[k] * b_h2o
    else:
        e_nowpl = f1["E"]
    mul_a, mul_b, mul_c = state.products["li7700"]
    for spn in ("co2", "ch4", "n2o"):
        v = species.get(spn)
        if v is None:
            continue
        if v not in gm.d:
            f2[v] = math.nan  # removed for this period
        elif not wpl:
            f2[v] = f1[v]
        elif closed[v]:
            f2[v] = _closed_wpl(
                f1[v],
                f3,
                v,
                state.quantity(v),
                gm.chi[v],
                cell_pressure_cov(v),
                amb,
                a,
                rho,
                spn == "n2o",
            )
        elif s.variables[v].model == "li7700":
            f2[v] = _li7700_wpl(f1[v], f3, gm.d[v], a, rho, e_nowpl, mul_a, mul_b, mul_c)
        else:
            f2[v] = _open_wpl(f1[v], f3, gm.d[v], a, rho)
        cf = fac.get(spn, math.nan)
        f3[v] = f2[v] * cf if closed.get(v) and not math.isnan(f2[v]) else f2[v]
    for f in (f2, f3):
        f["tau"] = f1["tau"]
        f["ustar"] = f1["ustar"]
    pr = amb["Pr"]
    tp = a.Ta * (1e5 / pr) ** 0.286 if pr > 0.0 else math.nan
    if (
        not math.isnan(f3["H"])
        and f3["H"] != 0.0
        and a.RhoCp > 0.0
        and not math.isnan(a.us)
        and a.us >= 0.0
        and not math.isnan(tp)
    ):
        a.L = -tp * (a.us**3) / (_K * _G * f3["H"] / a.RhoCp)
    else:
        a.L = math.nan
    height, d = state.products["heights"]
    if not math.isnan(a.L) and a.L != 0.0:
        a.zL = (height - d) / a.L
    if not math.isnan(a.us) and a.us > 0.0 and not math.isnan(f3["H"]) and a.RhoCp > 0.0:
        a.Ts = -f3["H"] / (a.RhoCp * a.us)
    a.Bowen = (
        f3["H"] / f3["LE"]
        if not math.isnan(f3["LE"]) and f3["LE"] != 0.0 and not math.isnan(f3["H"])
        else math.nan
    )
    return state.evolve(products={**state.products, "flux_l1": f1, "flux_l2": f2, "flux_l3": f3})


def _closed_wpl(
    f1: float,
    f3: dict[str, float],
    v: str,
    quantity: str | None,
    chi: float,
    wpi: float,
    amb: dict,
    a: Ambient,
    rho: Densities,
    strict_pressure: bool,
) -> float:
    """Ibrom et al. (2007) density terms of a closed-path gas: the cell's molar volume
    over the air's, the water vapour, the cell's sensible heat and its pressure
    fluctuations, at the gas's own lag. Mixing ratios need none."""
    if quantity == "mixing_ratio":
        return f1
    if quantity not in ("molar_density", "mole_fraction") or math.isnan(f1):
        return math.nan
    scale = quantity == "molar_density"
    va_gas = amb["cell_va"][v] if scale else a.Va
    tcell, pcell = amb["cell_tp"][v]
    e_gas, hi_gas = f3.get(f"E_{v}", math.nan), f3.get(f"Hi_{v}", math.nan)
    has_e = not math.isnan(e_gas) and rho.w > 0.0
    has_hi = not math.isnan(hi_gas) and a.RhoCp > 0.0 and tcell > 0.0
    # The N2O slot tests the cell pressure for > 0, the others for a value.
    has_pi = not math.isnan(wpi) and (pcell > 0.0 if strict_pressure else not math.isnan(pcell))
    va_amb = a.Va
    if not (not math.isnan(a.sigma) and va_amb > 0.0 and chi > 0.0):
        if not scale:
            return f1
        return f1 * va_gas / va_amb if va_amb > 0.0 else math.nan
    base = f1 * va_gas / va_amb if scale else f1
    factor = 1.0 + _MU * a.sigma
    k = chi / va_amb
    result = base
    if has_e:
        result += e_gas * _MU * a.sigma / rho.w * k
    if has_hi:
        result += factor * hi_gas / (a.RhoCp * tcell) * k
    if has_pi:
        result -= factor * wpi / pcell * k
    return result


def _water(f: dict[str, float], h2o: str | None, a: Ambient) -> None:
    e = f["E"]
    if not math.isnan(e):
        flux = e * 1e3 / mw_h2o()
        f["ET"] = flux * _H2O_TO_ET
        f["LE"] = e * a.lambda_ if not math.isnan(a.lambda_) else math.nan
    else:
        flux = f["LE"] = f["ET"] = math.nan
    if h2o:
        f[h2o] = flux


def _open_wpl(f1: float, f3: dict[str, float], d_gas: float, a: Ambient, rho: Densities) -> float:
    if math.isnan(f1):
        return math.nan
    h3 = f3["H"]
    has_h = not math.isnan(h3) and a.RhoCp > 0.0 and a.Ta > 0.0
    has_e = not math.isnan(f3["E"]) and rho.d > 0.0 and not math.isnan(a.sigma)
    if has_h and has_e:
        return (
            f1
            + _MU * f3["E"] * d_gas * 1e3 / ((1.0 + _MU * a.sigma) * rho.d)
            + h3 * d_gas * 1e3 / (a.RhoCp * a.Ta)
        )
    if has_h:
        return f1 + h3 * d_gas * 1e3 / (a.RhoCp * a.Ta)
    if has_e:
        return f1 + _MU * f3["E"] * d_gas * 1e3 / ((1.0 + _MU * a.sigma) * rho.d)
    return f1


def _li7700_wpl(
    f1: float,
    f3: dict[str, float],
    d: float,
    a: Ambient,
    rho: Densities,
    e_nowpl: float,
    ma: float,
    mb: float,
    mc: float,
) -> float:
    if math.isnan(f1):
        return math.nan
    h3 = f3["H"]
    has_h = not math.isnan(h3) and a.RhoCp > 0.0 and a.Ta > 0.0 and not math.isnan(a.sigma)
    has_e = not math.isnan(e_nowpl) and rho.d > 0.0
    if has_h and has_e:
        return ma * (
            f1
            + mb * _MU * d * 1e3 * e_nowpl / rho.d
            + mc * (1.0 + _MU * a.sigma) * h3 * d * 1e3 / (a.RhoCp * a.Ta)
        )
    if has_h:
        return ma * (f1 + mc * (1.0 + _MU * a.sigma) * h3 * d * 1e3 / (a.RhoCp * a.Ta))
    if has_e:
        return ma * (f1 + mb * _MU * d * 1e3 * e_nowpl / rho.d)
    return ma * f1


def footprint(state: PeriodState, config: Processing) -> PeriodState:
    """One-dimensional footprint distances (plan 11, QC-6a)."""
    from ..physics.footprint import footprint as fp

    fcfg = config.processing.footprint
    a: Ambient = state.products["air"]
    st = state.products["fluctuation_stats"]
    w = ghg_vars(state)["wind_w"]
    height, d = state.products["heights"]
    z0 = state.products["roughness_length"]
    res = fp(
        fcfg.model,
        _cov(st, w, w),
        a.us,
        a.zL,
        a.WS,
        a.L,
        height,
        d,
        z0,
        fcfg.strict,
        fcfg.boundary_layer_height_m,
        state.station.site.latitude_deg,
    )
    return state.evolve(products={**state.products, "footprint": res})


def quality(state: PeriodState, config: Processing) -> PeriodState:
    """Steady state, integral turbulence characteristics and the flag scheme."""
    from ..physics import qc

    s, f = state.settings, state.frame
    ghg = ghg_vars(state)
    allv = {}
    for v in s.sample_ids:
        allv.setdefault(slot(state, v), v)
    rows = {sl: f.col(allv[sl]) for sl in allv if sl in _GHG}
    n = f.n
    sub = n // 6

    def covs(lo: int, hi: int) -> dict[tuple[str, str], float]:
        names = sorted(rows, key=_GHG.index)
        block = np.ascontiguousarray(np.stack([rows[x][lo:hi] for x in names]))
        pairs = [(i, j) for i in range(len(names)) for j in range(i, len(names))]
        c, _ = _core.covariances(block, pairs, compensated=compensated())
        out = {(names[i], names[j]): float(v) for (i, j), v in zip(pairs, c, strict=True)}
        out.update({(b, a_): v for (a_, b), v in list(out.items())})
        return out

    glb = covs(0, n)
    subs = [covs(k * sub, (k + 1) * sub) for k in range(6)]
    avg = {k: 0.0 for k in glb}
    for sc in subs:
        for k in avg:
            avg[k] += sc[k]
    for k in avg:
        avg[k] /= 6.0

    def us(c: dict[tuple[str, str], float]) -> float:
        uw, vw = c.get(("wind_u", "wind_w"), math.nan), c.get(("wind_v", "wind_w"), math.nan)
        return (uw**2 + vw**2) ** 0.25 if not (math.isnan(uw) or math.isnan(vw)) else math.nan

    st_diff: dict[str, int | None] = {"wind_u": qc.percent_difference(us(glb), us(avg))}
    for sl in ("sonic_temperature", "co2", "h2o", "ch4", "n2o"):
        if sl in rows:
            st_diff[sl] = qc.percent_difference(glb[("wind_w", sl)], avg[("wind_w", sl)])
    a: Ambient = state.products["air"]
    fst = state.products["fluctuation_stats"]
    u, w, ts = ghg["wind_u"], ghg["wind_w"], ghg["sonic_temperature"]
    dt_diff = qc.itc_differences(
        a.zL,
        a.us,
        a.Ts,
        _cov(fst, u, u),
        _cov(fst, w, w),
        _cov(fst, ts, ts),
        state.station.site.latitude_deg,
    )
    st_flg = {k: qc.partial_flag(v) for k, v in st_diff.items()}
    dt_flg = {k: qc.partial_flag(v) for k, v in dt_diff.items()}
    dt_flg["u"] = max(dt_flg["u"], dt_flg["w"])
    scheme = config.qc.scheme
    flags: dict[str, int | None] = {}
    f2 = state.products["flux_l2"]
    vitale_out: dict[str, dict[str, str]] = {}
    if scheme == "vitale_20":
        vitale_out = _vitale_statements(state, dt_diff)
        for key, rec in vitale_out.items():
            flags[key] = 2 if rec["statement"] == "SevEr" else 0
        for key in list(flags):
            if math.isnan(f2.get(key, math.nan)):
                flags[key] = None
    elif scheme != "none":
        flags["tau"] = qc.overall_flag(scheme, st_flg["wind_u"], dt_flg["u"])
        flags["H"] = qc.overall_flag(
            scheme, st_flg.get("sonic_temperature", qc.NO_DATA), dt_flg["w"]
        )
        for sp in ("co2", "h2o", "ch4", "n2o"):
            var = next((v for v in s.sample_ids if s.variables[v].species == sp), None)
            if var is None:
                continue
            flags[var] = qc.overall_flag(scheme, st_flg.get(sp, qc.NO_DATA), dt_flg["w"])
            if math.isnan(f2.get(var, math.nan)):
                flags[var] = None
        if math.isnan(f2["H"]):
            flags["H"] = None
    out = {"qc_flag": flags, "st_flg": st_flg, "dt_flg": dt_flg, "dt_diff": dt_diff}
    if vitale_out:
        out["vitale"] = vitale_out
    return state.evolve(products={**state.products, "qc": out})


def _vitale_statements(state: PeriodState, dt_diff: dict) -> dict[str, dict[str, str]]:
    """Stage 1 of the robust cleaning (Vitale et al. 2020; plan 11, QC-11): each
    flux's worst statement over its variables' and its pair's tests, and the tests
    that made it (`test:statement;...`)."""
    from ..physics import vitale as vt

    s, f = state.settings, state.frame
    primes = state.products["primes"]
    interval_s = s.interval_us / 1e6
    row = {v: k for k, v in enumerate(s.sample_ids)}
    removed = state.products.get("removed", {})
    roles = {s.variables[v].role: v for v in s.sample_ids}
    w = roles[Role.WIND_W]

    var_tests: dict[str, dict[str, str]] = {}

    def of_variable(v: str) -> dict[str, str]:
        if v not in var_tests:
            x = f.col(v)
            var_tests[v] = {
                "missing": vt.missing(x, interval_s)[0],
                "extremes": vt.extremes(primes[row[v]], x)[0],
                "kid": vt.kurtosis_of_differences(x)[0],
            }
        return var_tests[v]

    itc_w = vt.itc(dt_diff.get("w"))
    pairs = {"tau": roles[Role.WIND_U], "H": roles[Role.SONIC_TEMPERATURE]}
    for v in s.sample_ids:
        if s.variables[v].role is Role.GAS and v not in removed:
            pairs[v] = v
    out: dict[str, dict[str, str]] = {}
    for key, x in pairs.items():
        tests = {f"w.{t}": st for t, st in of_variable(w).items()}
        tests |= {f"{x}.{t}": st for t, st in of_variable(x).items()}
        tests["lsr"] = vt.low_signal_resolution(f.col(w), f.col(x))[0]
        tests["m98"] = vt.stationarity_m98(primes[row[w]], primes[row[x]])[0]
        tests["itc"] = itc_w
        statement = vt.worst(*tests.values())
        out[key] = {
            "statement": statement,
            "tests": ";".join(f"{t}:{st}" for t, st in tests.items() if st != vt.NO),
        }
    return out


def water_from_biomet(state: PeriodState) -> PeriodState:
    """A system without an H2O analyzer (plan 15, S14): the gas fluxes' density
    terms had no water-vapour flux, only the biomet vapour density, so their quality
    flags are raised to at least 1."""
    if state.settings.water_source != "biomet" or "qc" not in state.products:
        return state
    flags = dict(state.products["qc"]["qc_flag"])
    for v in state.settings.sample_ids:
        if state.settings.variables[v].role is Role.GAS and flags.get(v) is not None:
            flags[v] = max(flags[v], 1)
    qc = {**state.products["qc"], "qc_flag": flags}
    return state.evolve(products={**state.products, "qc": qc})


def max_wind_speed(state: PeriodState) -> PeriodState:
    """Largest instantaneous wind speed of the period (rotated, lag-aligned samples)."""
    f = state.frame
    ghg = ghg_vars(state)
    u, v, w = (f.col(ghg[x]) for x in ("wind_u", "wind_v", "wind_w"))
    ok = ~np.isnan(u) & ~np.isnan(v) & ~np.isnan(w)
    a: Ambient = state.products["air"]
    a.MWS = float(np.max(np.sqrt(u[ok] ** 2 + v[ok] ** 2 + w[ok] ** 2))) if np.any(ok) else 0.0
    return state


def storage(
    state: PeriodState, prev: PeriodState | None, averaging_min: float, method: str = "auto"
) -> tuple[dict[str, float], str]:
    """Storage from the change since the adjacent previous period, and where it came
    from: single point (plan 11, QC-5), or a gas's term from the station's
    concentration profile (QC-5b, `profile:<id>`) with `profile`, or `auto` when the
    station has one."""
    if method == "none":
        return {}, "none"
    out = _single_point(state, prev, averaging_min)
    if out is None or prev is None:
        return {}, "single_point"
    used = _profile_storage(state, prev, averaging_min, out) if method != "single_point" else None
    return out, f"profile:{used}" if used else "single_point"


def _profile_storage(
    state: PeriodState, prev: PeriodState, averaging_min: float, out: dict[str, float]
) -> str | None:
    """Replace each gas's storage with the profile's when both periods have one;
    returns the profile id used."""
    from ..physics.profile import integral

    now, before = state.products.get("profiles") or {}, prev.products.get("profiles") or {}
    pid = next((p for p in sorted(now) if p in before), None)
    if pid is None:
        return None
    a: Ambient = state.products["air"]
    pa: Ambient = prev.products["air"]
    seconds = float(averaging_min) * 60.0
    height, _d = state.products["heights"]
    s = state.settings
    used = False
    for v in state.products["gas_means"].chi:
        sp = s.variables[v].species or ""
        if sp not in now[pid].levels or sp not in before[pid].levels:
            continue
        q = now[pid].quantity.get(sp)
        scale = 1.0 if sp == "h2o" else 1e3

        def chi(c: float, va: float, q=q, scale=scale) -> float:
            return c * va * scale if q == "molar_density" else c

        lv_now, lv_before = now[pid].levels[sp], before[pid].levels[sp]
        changes = [
            chi(c1, a.Va) - chi(c0, pa.Va)
            for (_z, c1), (_z0, c0) in zip(lv_now, lv_before, strict=True)
        ]
        val = integral([z for z, _ in lv_now], changes, height) / a.Va / seconds
        out[v] = val
        used = True
        if sp == "h2o":
            out["LE"] = val * mw_h2o() * a.lambda_ * 1e-3
            out["ET"] = val * _H2O_TO_ET
    return pid if used else None


def _single_point(
    state: PeriodState, prev: PeriodState | None, averaging_min: float
) -> dict[str, float] | None:
    """Single-point storage, None without an adjacent previous period."""
    out: dict[str, float] = {}
    if prev is None or prev.frame.end != state.frame.start:
        return None
    s = state.settings
    seconds = float(averaging_min) * 60.0
    a: Ambient = state.products["air"]
    pa: Ambient = prev.products["air"]
    height, _d = state.products["heights"]
    if not math.isnan(a.RhoCp) and not math.isnan(a.Ta) and not math.isnan(pa.Ta):
        out["H"] = a.RhoCp * (a.Ta - pa.Ta) * height / seconds
    chi_now = _reported_chi(state)
    chi_prev = _reported_chi(prev)
    for v, c in chi_now.items():
        cp = chi_prev.get(v, math.nan)
        if math.isnan(c) or math.isnan(cp):
            continue
        pos = state.station.positions[s.variables[v].position or ""]
        val = (c - cp) / a.Va * float(pos.height_m or math.nan) / seconds
        out[v] = val
        if s.variables[v].species == "h2o":
            out["LE"] = val * mw_h2o() * a.lambda_ * 1e-3
            out["ET"] = val * _H2O_TO_ET
    return out


def _reported_chi(state: PeriodState) -> dict[str, float]:
    gm = state.products["gas_means"]
    mul = state.products["li7700"][0]
    return {
        v: c * (mul if state.settings.variables[v].model == "li7700" else 1.0)
        for v, c in gm.chi.items()
    }
