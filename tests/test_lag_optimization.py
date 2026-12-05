# SPDX-License-Identifier: AGPL-3.0-or-later
import math
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tomli_w
from synthetic import period

from vortice.config.processing import LagOptimization
from vortice.stages.lag_optimization import (
    LagOptimizationData,
    LagSample,
    LagWindow,
    fill_rh_classes,
    optimize,
    rh_class,
    robust_window,
)
from vortice.stages.timelag import _window


def test_robust_window_is_asymmetric_for_skewed_lags():
    w = robust_window([0.0, 0.1, 0.2, 0.3, 1.0, 2.0, 3.0], 1.5, 5)
    assert w is not None and w.nominal == 0.3
    k = 1.5 / 0.6745
    assert abs((w.nominal - w.min) - k * 0.15) < 1e-12
    assert abs((w.max - w.nominal) - k * 1.2) < 1e-12


def test_too_few_lags_give_no_window():
    assert robust_window([0.1] * 4, 1.5, 5) is None


def test_rh_classes_fill_between_and_beyond():
    a, b = LagWindow(1.0, 0.0, 2.0, 40), LagWindow(3.0, 2.0, 4.0, 40)
    out = fill_rh_classes([None, a, None, b, None])
    assert out[0] == LagWindow(1.0, 0.0, 2.0, 0)
    assert out[2] == LagWindow(2.0, 1.0, 3.0)
    assert out[4] == LagWindow(4.0, 3.0, 5.0)  # carried up along the rising slope


def test_rh_class_edges():
    assert rh_class(0.0, 10, 10.0) == 0
    assert rh_class(100.0, 10, 10.0) == 9
    assert rh_class(101.0, 10, 10.0) is None


def test_edge_lags_and_small_fluxes_are_left_out():
    samples = [LagSample({"co2": 0.2}, {"co2": False}, {"co2": 5.0})] * 30
    samples += [LagSample({"co2": 9.9}, {"co2": True}, {"co2": 5.0})] * 30
    samples += [LagSample({"co2": 9.9}, {"co2": False}, {"co2": 0.5})] * 30
    data = optimize(samples, LagOptimization(), h2o_closed=False)
    assert data.gases["co2"].nominal == 0.2 and data.gases["co2"].n == 30


def test_file_round_trip(tmp_path: Path):
    data = LagOptimizationData(
        {"co2": LagWindow(0.1, -0.2, 0.4, 50)},
        (None, LagWindow(1.0, 0.5, 2.0, 0)),
        50.0,
        100,
    )
    doc = tomllib.loads(tomli_w.dumps(data.to_doc()))
    assert LagOptimizationData.from_doc(doc) == data


# The prototype's known answers (plan 18, TST-4).

K = 1.5 / 0.6745


def test_the_window_is_the_median_and_a_spread_per_side():
    w = robust_window([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.5], 1.5, 1)
    assert w is not None and w.nominal == 0.3 and w.n == 7
    # below: |dev| of 0..0.3 → median 0.15; above: 0, 0.1, 0.2, 1.2 → median 0.15
    assert w.min == pytest.approx(0.3 - K * 0.15)
    assert w.max == pytest.approx(0.3 + K * 0.15)


def test_skewed_lags_widen_the_upper_side():
    w = robust_window([1.0] * 10 + [1.0 + 0.2 * i for i in range(1, 11)] + [0.9] * 5, 1.5, 1)
    assert w is not None and w.max - w.nominal > w.nominal - w.min


def test_the_spread_has_a_floor():
    w = robust_window([2.0] * 40, 1.5, 30)
    assert w is not None
    assert w.max - w.nominal == pytest.approx(K * 0.1)
    assert w.nominal - w.min == pytest.approx(K * 0.1)


def test_a_window_needs_its_minimum_of_lags():
    assert robust_window([0.1] * 29, 1.5, 30) is None
    assert robust_window([], 1.5, 1) is None


@pytest.mark.parametrize(
    ("rh", "cls"),
    [
        (0.0, 0),
        (9.99, 0),
        (10.0, 1),
        (95.0, 9),
        (100.0, 9),
        (100.1, None),
        (-1.0, None),
        (math.nan, None),
    ],
)
def test_rh_class(rh: float, cls: int | None):
    assert rh_class(rh, 10, 10.0) == cls


def _w(nominal: float, half: float = 0.5, n: int = 40) -> LagWindow:
    return LagWindow(nominal, nominal - half, nominal + half, n)


def _nominal(classes) -> list[float]:
    return [w.nominal for w in classes]


def test_classes_between_two_are_interpolated():
    filled = fill_rh_classes([_w(1.0), None, None, _w(4.0)])
    assert _nominal(filled) == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert filled[1].n == 0 and filled[0].n == 40


def test_classes_below_the_first_take_it():
    assert fill_rh_classes([None, None, _w(2.0), _w(3.0)])[0] == LagWindow(2.0, 1.5, 2.5, 0)


def test_a_rising_lag_is_carried_above_the_last_class():
    filled = fill_rh_classes([_w(1.0), _w(1.5), None, None])
    assert _nominal(filled) == pytest.approx([1.0, 1.5, 2.0, 2.5])
    assert filled[3].max - filled[3].nominal == pytest.approx(0.5)


def test_a_falling_lag_is_held_above_the_last_class():
    assert fill_rh_classes([_w(2.0), _w(1.5), None])[2].nominal == pytest.approx(1.5)


def test_without_any_class_nothing_is_filled():
    assert fill_rh_classes([None, None]) == (None, None)


def _sample(gas: str, lag: float, flux: float = 100.0, edge: bool = False, rh: float = 50.0):
    return LagSample({gas: lag}, {gas: edge}, {gas: flux}, rh)


ONE_CLASS = LagOptimization(h2o_rh_classes=1)


def test_lags_need_a_large_flux_and_a_free_peak():
    samples = (
        [_sample("co2", 0.3)] * 30
        + [_sample("co2", 5.0, flux=1.0)] * 50  # flux too small
        + [_sample("co2", -5.0, edge=True)] * 50  # pinned to the edge
        + [_sample("co2", math.nan)] * 50
    )
    data = optimize(samples, ONE_CLASS, h2o_closed=True)
    assert data.gases["co2"].nominal == pytest.approx(0.3)
    assert data.gases["co2"].n == 30 and data.periods == 180


def test_uptake_counts_like_emission():
    assert "ch4" in optimize([_sample("ch4", 0.2, flux=-1.0)] * 30, ONE_CLASS, True).gases


def test_a_gas_without_enough_lags_gets_no_window():
    assert optimize([_sample("co2", 0.3)] * 10, ONE_CLASS, True).gases == {}


def test_closed_path_h2o_is_classed_by_rh():
    rng = np.random.default_rng(0)
    samples = [_sample("h2o", 1.0 + 0.01 * rng.standard_normal(), rh=25.0) for _ in range(40)]
    samples += [_sample("h2o", 3.0 + 0.01 * rng.standard_normal(), rh=75.0) for _ in range(40)]
    data = optimize(samples, LagOptimization(h2o_rh_classes=4), h2o_closed=True)
    assert data.rh_class_size == 25.0
    assert _nominal(w for w in data.h2o_classes if w) == pytest.approx([1, 1, 2, 3], abs=0.05)
    assert data.gases["h2o"].n == 80
    assert data.window("h2o", 80.0) is data.h2o_classes[3]
    assert data.window("h2o", math.nan) is data.gases["h2o"]


def test_one_class_means_no_classes():
    data = optimize([_sample("h2o", 0.1)] * 30, ONE_CLASS, h2o_closed=True)
    assert data.h2o_classes == ()
    assert data.window("h2o", 50.0) is data.gases["h2o"]


def _open_path_state(optimization: LagOptimizationData):
    """An open-path analyzer 0.2 m east of the sonic, without a declared window."""
    st = period(
        {"u": np.ones(4), "co2": np.ones(4), "h2o": np.ones(4)},
        path_type={"co2": "open", "h2o": "open"},
    )
    sep = SimpleNamespace(north=0.0, east=0.2, vertical=0.0)
    irga = SimpleNamespace(lag_window=None, separation_m=sep)
    station = SimpleNamespace(positions={"irga": irga})
    products = {"lag_optimization": optimization, "biomet": {"rh": 50.0}}
    return st.evolve(station=station, products=products)


def test_a_period_uses_the_optimized_window():
    st = _open_path_state(LagOptimizationData({"co2": _w(0.3)}))
    assert _window(st, "co2") == (0.3, -0.2, 0.8)


def test_without_an_optimized_window_the_regular_one_is_used():
    st = _open_path_state(LagOptimizationData({"co2": _w(0.3)}))
    nominal, lo, hi = _window(st, "h2o")
    assert (nominal, lo, hi) == (0.0, -(0.2 * 2.0) - 0.3, 0.2 * 2.0 + 0.3)
