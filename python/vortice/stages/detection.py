# SPDX-License-Identifier: AGPL-3.0-or-later
"""Limit of detection and analyzer noise (plan 11, QC-10).

Per gas and period, from the period's fluctuations after the lag:

- the random flux error: the standard deviation of the cross-covariance of w and the
  gas at lags far from the true one (`noise_lags_s`, both sides; Langford et al.
  2015), and the limit of detection, `z` times it, in level-0 flux units;
- the analyzer's white noise: its autocovariance at lags 1..`fit_lags` fitted as
  A - C tau^(2/3) (the inertial-range structure function) and extrapolated to zero
  lag; the noise variance is the zero-lag value less A (Lenschow et al. 2000).
"""

from __future__ import annotations

import math

import numpy as np

from ..config.processing import Processing
from ..data.roles import Role
from ..engine.state import PeriodState
from .timelag import cross_covariance


def white_noise_sd(x: np.ndarray, fit_lags: int) -> float:
    """The white-noise SD of a series (Lenschow et al. 2000), NaN when the fit
    leaves no positive noise variance."""
    ok = ~np.isnan(x)
    if ok.sum() < 10 * fit_lags:
        return math.nan
    lags = np.arange(0, fit_lags + 1)
    acov = cross_covariance(x, x, lags)
    t = lags[1:].astype(float) ** (2.0 / 3.0)
    design = np.stack([np.ones_like(t), -t], axis=1)
    (a, _c), *_ = np.linalg.lstsq(design, acov[1:], rcond=None)
    var = float(acov[0] - a)
    return math.sqrt(var) if var > 0.0 else math.nan


def random_error_cov(w: np.ndarray, x: np.ndarray, band_samples: tuple[int, int]) -> float:
    """SD of the cross-covariance at lags in +-[a, b] samples."""
    a, b = band_samples
    band = np.concatenate([np.arange(-b, -a + 1), np.arange(a, b + 1)])
    band = band[np.abs(band) < len(w) // 2]
    if band.size == 0:
        return math.nan
    c = cross_covariance(w, x, band)
    return float(np.nanstd(c)) if np.isfinite(c).any() else math.nan


def detection_limit(state: PeriodState, config: Processing) -> PeriodState:
    from .fluxes import _scale_wcov

    opt = config.qc.detection_limit
    s = state.settings
    primes = state.products["primes"]
    ids = s.sample_ids
    w_row = next(k for k, v in enumerate(ids) if s.variables[v].role is Role.WIND_W)
    freq = 1e6 / s.interval_us
    band = (round(opt.noise_lags_s[0] * freq), round(opt.noise_lags_s[1] * freq))
    a = state.products["air"]
    scale = {"co2": 1000.0, "h2o": 1.0, "ch4": 1000.0, "n2o": 1000.0}
    lod: dict[str, float] = {}
    noise: dict[str, float] = {}
    removed = state.products.get("removed", {})
    for k, v in enumerate(ids):
        info = s.variables[v]
        if info.role is not Role.GAS or v in removed:
            continue
        x = primes[k]
        noise[v] = white_noise_sd(x, opt.fit_lags)
        re = random_error_cov(primes[w_row], x, band)
        lod[v] = abs(
            _scale_wcov(opt.z * re, state.quantity(v), a, scale.get(info.species or "", 1000.0))
        )
    return state.evolve(products={**state.products, "detection": {"lod": lod, "noise_sd": noise}})
