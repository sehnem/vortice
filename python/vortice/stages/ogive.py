# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ogive convergence check (Moncrieff et al. 2004; plan 10, SPC-10).

From the period's fluctuations, each flux's cospectrum and its ogive, the cumulative
cospectrum from the highest frequency down. An ogive that has levelled off at the
averaging period has its low harmonics (time scales from T down to T/(n-1)) carrying
little of the covariance; when they carry more than `tolerance` of it the flux is
flagged (1): the period misses part of it, or carries a low-frequency contribution
that isn't turbulent transport.
"""

from __future__ import annotations

import math

import numpy as np

from ..config.processing import Processing
from ..data.roles import Role
from ..engine.state import PeriodState


def ogive(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The ogive at harmonics 1..n/2 (index k: frequencies >= k/T), whose value at
    k = 1 is the covariance (missing samples as zero fluctuations)."""
    a = np.where(np.isnan(w), 0.0, w)
    b = np.where(np.isnan(x), 0.0, x)
    n = len(a)
    fa, fb = np.fft.rfft(a), np.fft.rfft(b)
    co = (fa.conj() * fb).real / (n * n)
    co[1 : (n + 1) // 2] *= 2.0  # both sides of the spectrum
    return np.cumsum(co[::-1])[::-1][1:]


def low_fraction(w: np.ndarray, x: np.ndarray, harmonics: int) -> float:
    """The share of the covariance in harmonics 1..harmonics-1."""
    og = ogive(w, x)
    total = og[0]
    if not total or not math.isfinite(total):
        return math.nan
    return float((og[0] - og[harmonics - 1]) / total)


def ogive_check(state: PeriodState, config: Processing) -> PeriodState:
    opt = config.spectral.ogive
    s = state.settings
    primes = state.products["primes"]
    ids = s.sample_ids
    rows = {s.variables[v].role: k for k, v in enumerate(ids)}
    w = primes[rows[Role.WIND_W]]
    targets = {"tau": rows[Role.WIND_U], "h": rows[Role.SONIC_TEMPERATURE]}
    removed = state.products.get("removed", {})
    for k, v in enumerate(ids):
        if s.variables[v].role is Role.GAS and v not in removed:
            targets[v] = k
    fractions = {name: low_fraction(w, primes[k], opt.low_harmonics) for name, k in targets.items()}
    flags = {
        name: (None if math.isnan(f) else int(abs(f) > opt.tolerance))
        for name, f in fractions.items()
    }
    return state.evolve(
        products={**state.products, "ogive": {"low_fraction": fractions, "flag": flags}}
    )
