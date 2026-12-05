# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lagged covariances by FFT (master plan D7; `compensated` numerics only).

cov(lag) = Σ x[t] y[t+lag] / n − (Σ x / n)(Σ y / n) over the pairs where both are
valid, with each lag's own sums, exactly the definition of the direct lag sums; the
four sums of every lag come from zero-padded real FFTs of the masked series and of
the validity masks. Agrees with the direct sums to rounding (~1e-14 of the variance).
"""

from __future__ import annotations

import math

import numpy as np


def _xcorr(a: np.ndarray, b: np.ndarray, size: int, max_lag: int) -> np.ndarray:
    """Σ_t a[t] b[t + lag] for lag = 0..max_lag."""
    s = np.fft.irfft(np.conj(np.fft.rfft(a, size)) * np.fft.rfft(b, size), size)
    return s[: max_lag + 1]


def lagged_covariances(x: np.ndarray, y: np.ndarray, max_lag: int) -> np.ndarray:
    """cov(x[:n-lag], y[lag:]) for lag = 0..max_lag (NaN where no pair is valid)."""
    n = len(x)
    max_lag = min(max_lag, n - 1)
    mx, my = ~np.isnan(x), ~np.isnan(y)
    xa, ya = np.where(mx, x, 0.0), np.where(my, y, 0.0)
    fx, fy = mx.astype(float), my.astype(float)
    size = 1 << (2 * n - 1).bit_length()
    sxy = _xcorr(xa, ya, size, max_lag)
    sx = _xcorr(xa, fy, size, max_lag)
    sy = _xcorr(fx, ya, size, max_lag)
    cnt = np.rint(_xcorr(fx, fy, size, max_lag))
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy / cnt - (sx / cnt) * (sy / cnt)
    return np.where(cnt > 0, cov, np.nan)


def cross_correlation(w: np.ndarray, x: np.ndarray, max_lag: int) -> np.ndarray:
    """cov(w, x at lag) / cov(w, x) for lag = 0..max_lag, as the direct kernel."""
    out = np.full(max_lag + 1, np.nan)
    c = lagged_covariances(w, x, max_lag)
    if math.isnan(c[0]) or c[0] == 0.0:
        return out
    out[: len(c)] = c / c[0]
    out[0] = 1.0
    return out


def finkelstein_sims(w: np.ndarray, x: np.ndarray, m: int) -> tuple[float, int]:
    """Finkelstein & Sims (2001, eq. 8) summed over lags -m..m before dividing by
    the sample count, and the number of lags skipped, as the direct kernel."""
    n = len(w)
    lim = min(m, n - 1)
    ww = lagged_covariances(w, w, lim)
    xx = lagged_covariances(x, x, lim)
    wx = lagged_covariances(w, x, lim)
    xw = lagged_covariances(x, w, lim)
    var = 0.0
    if not (math.isnan(ww[0]) or math.isnan(xx[0]) or math.isnan(wx[0])):
        var = float(ww[0] * xx[0] + wx[0] * wx[0])
    skipped = max(m - lim, 0)
    for lag in range(1, lim + 1):
        terms = (ww[lag], xx[lag], wx[lag], xw[lag])
        if any(math.isnan(t) for t in terms):
            skipped += 1
            continue
        var += 2.0 * ww[lag] * xx[lag] + 2.0 * wx[lag] * xw[lag]
    return var, skipped
