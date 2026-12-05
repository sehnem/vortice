# SPDX-License-Identifier: AGPL-3.0-or-later
"""Robust data cleaning (Vitale et al. 2020, Biogeosciences 17, 1367; plan 11, QC-11).

Stage 1, per period, tests on the high-frequency data; each states strong evidence of
an error (SevEr), weak evidence (ModEr) or none (NoEr):

- missing records (Sect. 2.2.1): FMR, the share of missing records, and LGD, the
  longest gap: SevEr above 15 % or 180 s, ModEr above 5 % or 90 s;
- low signal resolution, LSR: R² of the regression through the origin of the w-scalar
  cross-correlation with repeated values removed on the original's, lags +-25:
  SevEr below 0.990, ModEr up to 0.995;
- HF_B and HD_B: the share of fluctuations (first differences) beyond +-B sigma, sigma
  the Qn scale (Rousseeuw & Croux 1993): SevEr above 4 % (B = 5) or 1 % (B = 10),
  ModEr above half of those;
- KID, the kurtosis index of the first differences without repeated values: SevEr
  above 50, ModEr above 30;
- ITC, the deviation of sigma_w/u* from its model (the flag scheme's): SevEr above
  100 %, ModEr above 30 %;
- M98 stationarity (Mahrt 1998), sigma_B / (sigma_W / sqrt(J)) over I = 6 intervals
  of J = 6 subintervals: SevEr above 3, ModEr above 2.

A flux inherits the statements of its variables and of its pair (Sect. 2.1); any
SevEr rejects it. Stage 2, across the run's periods: the flux series is decomposed by
STL (Cleveland et al. 1990) into a diurnal cycle (loess span 7 d), a trend (7 d) and
short-run dynamics (7 half-hours); its irregular residuals are grouped into 10
equal-size clusters by the estimated signal, and a residual outside median +- 4.6
Qn (ln 0.01) of its cluster is an outlier. An outlier with a ModEr is rejected.

Where the paper leaves a choice open, this implementation takes: the additive
decomposition (fluxes change sign), sigma_W as the mean over the intervals, the LSR
regressand being the cross-correlation with repeated values removed (pooled over
lags), and Qn on at most 2000 evenly spaced samples of a period.
"""

from __future__ import annotations

import math

import numpy as np

SEV, MOD, NO = "SevEr", "ModEr", "NoEr"
_RANK = {NO: 0, MOD: 1, SEV: 2}
_QN_C = 2.2219
_QN_MAX = 2000


def worst(*statements: str) -> str:
    return max(statements, key=_RANK.__getitem__, default=NO)


def qn(x: np.ndarray) -> float:
    """Rousseeuw & Croux (1993) Qn: 2.2219 times the k-th smallest pairwise distance,
    k = h(h-1)/2, h = n//2 + 1 (on evenly spaced samples beyond _QN_MAX)."""
    x = x[~np.isnan(x)]
    if x.size > _QN_MAX:
        x = x[np.linspace(0, x.size - 1, _QN_MAX).astype(int)]
    n = x.size
    if n < 2:
        return math.nan
    i, j = np.triu_indices(n, 1)
    d = np.abs(x[i] - x[j])
    h = n // 2 + 1
    k = h * (h - 1) // 2
    return _QN_C * float(np.partition(d, k - 1)[k - 1])


def _grade(value: float, mod: float, sev: float, low: bool = False) -> str:
    if math.isnan(value):
        return NO
    if low:  # small is bad
        return SEV if value < sev else MOD if value <= mod else NO
    return SEV if value > sev else MOD if value > mod else NO


def missing(x: np.ndarray, interval_s: float) -> tuple[str, float, float]:
    """(statement, FMR %, LGD s)."""
    miss = np.isnan(x)
    fmr = 100.0 * float(miss.mean()) if x.size else 100.0
    longest = run = 0
    for m in miss:
        run = run + 1 if m else 0
        longest = max(longest, run)
    lgd = longest * interval_s
    return worst(_grade(fmr, 5.0, 15.0), _grade(lgd, 90.0, 180.0)), fmr, lgd


def _ccf(w: np.ndarray, x: np.ndarray, lags: int) -> np.ndarray:
    from ..stages.timelag import cross_covariance

    c = cross_covariance(w, x, np.arange(-lags, lags + 1))
    sw, sx = np.nanstd(w), np.nanstd(x)
    return c / (sw * sx) if sw > 0 and sx > 0 else np.full(2 * lags + 1, np.nan)


def low_signal_resolution(w: np.ndarray, x: np.ndarray, lags: int = 25) -> tuple[str, float]:
    """(statement, R²)."""
    rep = np.zeros(x.size, dtype=bool)
    rep[1:] = x[1:] == x[:-1]
    if not rep.any():
        return NO, 1.0
    a = _ccf(w, x, lags)
    b = _ccf(w, np.where(rep, np.nan, x), lags)
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any() or not (b[ok] ** 2).sum() > 0:
        return NO, math.nan
    beta = float((a[ok] * b[ok]).sum() / (a[ok] ** 2).sum())
    r2 = 1.0 - float(((b[ok] - beta * a[ok]) ** 2).sum() / (b[ok] ** 2).sum())
    return _grade(r2, 0.995, 0.990, low=True), r2


def _beyond(y: np.ndarray, b: float) -> float:
    ok = y[~np.isnan(y)]
    s = qn(ok)
    if not s > 0.0:
        return math.nan
    return 100.0 * float((np.abs(ok - np.median(ok)) > b * s).mean())


def extremes(prime: np.ndarray, x: np.ndarray) -> tuple[str, dict[str, float]]:
    """HF5, HF10 on the fluctuations, HD5, HD10 on the first differences."""
    d = np.diff(x)
    v = {
        "hf5": _beyond(prime, 5.0),
        "hf10": _beyond(prime, 10.0),
        "hd5": _beyond(d, 5.0),
        "hd10": _beyond(d, 10.0),
    }
    s = worst(
        _grade(v["hf5"], 2.0, 4.0),
        _grade(v["hd5"], 2.0, 4.0),
        _grade(v["hf10"], 0.5, 1.0),
        _grade(v["hd10"], 0.5, 1.0),
    )
    return s, v


def kurtosis_of_differences(x: np.ndarray) -> tuple[str, float]:
    d = np.diff(x)
    d = d[~np.isnan(d) & (d != 0.0)]
    if d.size < 10:
        return NO, math.nan
    d = d - d.mean()
    m2 = float((d**2).mean())
    kid = float((d**4).mean()) / (m2 * m2) if m2 > 0 else math.nan
    return _grade(kid, 30.0, 50.0), kid


def itc(deviation_pct: float | None) -> str:
    if deviation_pct is None:
        return NO
    return _grade(abs(float(deviation_pct)), 30.0, 100.0)


def _cov(a: np.ndarray, b: np.ndarray) -> float:
    ok = ~np.isnan(a) & ~np.isnan(b)
    if ok.sum() < 2:
        return math.nan
    return float(np.mean((a[ok] - a[ok].mean()) * (b[ok] - b[ok].mean())))


def stationarity_m98(w: np.ndarray, x: np.ndarray, i: int = 6, j: int = 6) -> tuple[str, float]:
    """Mahrt (1998): sigma_B / (sigma_W / sqrt(J))."""
    n = (w.size // (i * j)) * i * j
    if n == 0:
        return NO, math.nan
    total = _cov(w[:n], x[:n])
    wi, xi = w[:n].reshape(i, -1), x[:n].reshape(i, -1)
    covs = np.array([_cov(wi[k], xi[k]) for k in range(i)])
    sigma_b = math.sqrt(float(np.nansum((covs - total) ** 2)) / (i - 1))
    within = []
    for k in range(i):
        ws, xs = wi[k].reshape(j, -1), xi[k].reshape(j, -1)
        sub = np.array([_cov(ws[m], xs[m]) for m in range(j)])
        within.append(math.sqrt(float(np.nansum((sub - covs[k]) ** 2)) / (j - 1)))
    sigma_w = float(np.mean(within))
    if not sigma_w > 0.0:
        return NO, math.nan
    s = sigma_b / (sigma_w / math.sqrt(j))
    return _grade(s, 2.0, 3.0), s


# --- Stage 2: STL and outliers ---------------------------------------------------


def _loess(y: np.ndarray, rho: np.ndarray, span: int, degree: int) -> np.ndarray:
    """Local fits with tricube weights over `span` points (times robustness
    weights), by convolution: window edges are truncated, not shifted."""
    h = max(span // 2, 1)
    off = np.arange(-h, h + 1, dtype=float)
    k = (1.0 - (np.abs(off) / (h + 1)) ** 3) ** 3
    ok = ~np.isnan(y) & (rho > 0)
    wy = np.where(ok, rho * y, 0.0)
    wr = np.where(ok, rho, 0.0)

    def conv(v, kern):
        return np.convolve(v, kern[::-1], mode="same")

    s0 = conv(wr, k)
    t0 = conv(wy, k)
    if degree == 0:
        with np.errstate(invalid="ignore", divide="ignore"):
            return t0 / s0
    # Sums of weights times (tau - t) = tau - t, through the offsets.
    s1 = conv(wr, k * off)
    s2 = conv(wr, k * off * off)
    t1 = conv(wy, k * off)
    det = s0 * s2 - s1 * s1
    with np.errstate(invalid="ignore", divide="ignore"):
        fit = (s2 * t0 - s1 * t1) / det
        flat = t0 / s0
    return np.where(np.abs(det) > 1e-12 * np.maximum(s0 * s2, 1e-300), fit, flat)


def stl(
    y: np.ndarray, period: int, seasonal_span: int, trend_span: int, iterations: int = 20
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust STL (Cleveland et al. 1990): (seasonal, trend, robustness weights)."""
    n = y.size
    rho = np.ones(n)
    trend = np.zeros(n)
    seasonal = np.zeros(n)
    ma = [np.ones(period) / period, np.ones(period) / period, np.ones(3) / 3.0]
    for _outer in range(iterations):
        for _inner in range(2):
            detr = y - trend
            c = np.full(n, np.nan)
            for p in range(period):
                idx = np.arange(p, n, period)
                c[idx] = _loess(detr[idx], rho[idx], seasonal_span, 1)
            low = np.nan_to_num(c)
            for f in ma:
                low = np.convolve(low, f, mode="same")
            seasonal = c - low
            trend = _loess(y - seasonal, rho, trend_span, 1)
        r = y - seasonal - trend
        h = 6.0 * float(np.nanmedian(np.abs(r)))
        u = np.abs(r) / h if h > 0 else np.zeros(n)
        rho = np.where(np.isnan(u), 0.0, np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0))
    return seasonal, trend, rho


def outliers(
    y: np.ndarray, period: int = 48, clusters: int = 10, alpha: float = 0.01
) -> np.ndarray:
    """Outliers of a half-hourly flux series (True), per Sect. 2.3."""
    out = np.zeros(y.size, dtype=bool)
    if np.isfinite(y).sum() < 4 * period:
        return out
    seasonal, trend, rho = stl(y, period, 7, 7 * period)
    short = _loess(y - seasonal - trend, rho, 7, 0)
    signal = seasonal + trend + short
    resid = y - signal
    ok = np.isfinite(resid) & np.isfinite(signal)
    if ok.sum() < clusters * 3:
        return out
    edges = np.quantile(signal[ok], np.linspace(0.0, 1.0, clusters + 1))
    group = np.clip(np.searchsorted(edges, signal, side="right") - 1, 0, clusters - 1)
    q = -math.log(alpha)
    for g in range(clusters):
        sel = ok & (group == g)
        if sel.sum() < 3:
            continue
        r = resid[sel]
        mu, s = float(np.median(r)), qn(r)
        if s > 0:
            out[sel] = np.abs(r - mu) > q * s
    return out
