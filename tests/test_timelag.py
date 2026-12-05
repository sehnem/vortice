# SPDX-License-Identifier: AGPL-3.0-or-later
"""The lag of each gas against the vertical wind, and the shift: the prototype's
known answers (plan 18, TST-4).

The covariance maximum is searched within the gas's window; on an edge of the window
the nominal lag is used instead, unless the fallback is `none`. With the nominal
method every scalar takes its nominal lag."""

from __future__ import annotations

import math

import numpy as np
import pytest
from synthetic import period

from vortice.config.processing import Processing
from vortice.engine.state import PeriodState
from vortice.stages.timelag import lagged_covariance, timelag

FREQ = 10.0


def _config(**timelag) -> Processing:
    return Processing.model_validate({"station": "s.toml", "processing": {"timelag": timelag}})


def _periodic(n: int = 500) -> dict[str, np.ndarray]:
    """A wave of 50 samples and the CO2 that follows it 4 samples later: the true lag
    lies just outside a window of [0, 3] samples."""
    t = np.arange(n, dtype=np.float64)
    w = np.sin(2.0 * np.pi * t / 50.0)
    return {"u": np.ones(n), "v": np.zeros(n), "w": w, "co2": np.roll(w, 4), "h2o": w.copy()}


def _state(cols: dict[str, np.ndarray], window=(0.5, 0.0, 0.3), removed=None) -> PeriodState:
    st = period(cols, hz=FREQ)
    gases = [g for g in ("co2", "h2o") if g in cols]
    products = {"lag_window_override": dict.fromkeys(gases, window), "removed": removed or {}}
    return st.evolve(products=products)


def test_on_an_edge_the_nominal_lag_is_used():
    out = timelag(_state(_periodic()), _config(method="covariance_max", fallback="nominal"))
    lag = out.products["lags"]["co2"]
    assert lag.samples == 5  # nint(0.5 s × 10 Hz)
    assert lag.default_used and lag.source == "edge"
    assert lag.used_s == 0.5 and lag.found_s == 3 / FREQ  # the search result is kept


def test_without_fallback_the_edge_is_used():
    out = timelag(_state(_periodic()), _config(method="covariance_max", fallback="none"))
    lag = out.products["lags"]["co2"]
    assert (lag.samples, lag.default_used, lag.source) == (3, False, "covariance_max")
    assert lag.used_s == lag.found_s == 3 / FREQ


def test_the_gas_is_shifted_by_its_lag():
    cols = _periodic()
    out = timelag(_state(cols), _config(method="covariance_max", fallback="none"))
    co2 = out.frame.col("co2")
    assert np.array_equal(co2[:-3], cols["co2"][3:]) and np.isnan(co2[-3:]).all()
    assert np.array_equal(out.frame.col("w"), cols["w"])


def test_the_maximum_inside_the_window_is_found():
    cols = _periodic()
    out = timelag(_state(cols, (0.5, -1.0, 3.0)), _config(method="covariance_max"))
    lag = out.products["lags"]["co2"]
    assert (lag.samples, lag.default_used, lag.used_s) == (4, False, 0.4)


def test_random_series_lag_within_the_window():
    rng = np.random.default_rng(5)
    n = 1800
    cols = {
        "u": np.ones(n),
        "v": np.zeros(n),
        "w": rng.standard_normal(n) * 0.2,
        "co2": rng.standard_normal(n) * 5.0,
    }
    out = timelag(_state(cols, (0.0, -1.0, 3.0)), _config(method="covariance_max"))
    assert -10 <= out.products["lags"]["co2"].samples <= 30


def test_the_nominal_method_uses_the_nominal_lag():
    out = timelag(_state(_periodic()), _config(method="nominal"))
    lag = out.products["lags"]["co2"]
    assert (lag.samples, lag.used_s, lag.default_used, lag.source) == (5, 0.5, True, "nominal")


def test_a_removed_gas_is_marked_nominal_and_has_no_samples():
    """The prototype reports the window's nominal lag for it; here it is 0. The
    outputs carry no lag for a removed gas either way."""
    st = _state(_periodic(), removed={"co2": "diagnostic"})
    out = timelag(st, _config(method="nominal"))
    co2, h2o = out.products["lags"]["co2"], out.products["lags"]["h2o"]
    assert co2.default_used and co2.samples == 0
    assert (h2o.samples, h2o.used_s, h2o.default_used) == (5, 0.5, True)
    assert np.isnan(out.frame.col("co2")).all()


def test_without_lag_nothing_moves():
    cols = _periodic()
    out = timelag(_state(cols), _config(method="none"))
    assert out.products["lags"]["co2"].samples == 0
    assert np.array_equal(out.frame.col("co2"), cols["co2"])


def test_lagged_covariance_known_values():
    assert math.isnan(lagged_covariance(np.full(100, np.nan), np.full(100, np.nan), 0))
    x = np.random.default_rng(9).standard_normal(200)
    assert lagged_covariance(x, x, 0) > 0.0
    # cov(x[t], x[t + 1]) over the pairs where both exist.
    want = np.mean(x[:-1] * x[1:]) - np.mean(x[:-1]) * np.mean(x[1:])
    assert lagged_covariance(x, x, 1) == pytest.approx(want, rel=1e-12)
