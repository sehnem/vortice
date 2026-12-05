# SPDX-License-Identifier: AGPL-3.0-or-later
"""User variables (plan 07): despiked with one shared limit, then averaged per
period. The prototype's known-answer cases (plan 18, TST-3) on synthetic periods at
1 Hz, each longer than the 5-min despiking window so clean values pass unchanged."""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import period

from vortice.data.roles import Role
from vortice.stages.screening import user_variables

N = 600


def _run(cols: dict[str, np.ndarray]):
    n = len(next(iter(cols.values())))
    st = period({"u": np.ones(n), **cols}, hz=1.0, extra={k: Role.USER for k in cols})
    out = user_variables(st)
    return out.products.get("user_means", {}), {k: out.frame.col(k) for k in cols}


def _cycle(values, n: int = N) -> np.ndarray:
    return np.resize(np.array(values, dtype=np.float64), n)


def test_the_mean_of_a_user_variable():
    means, _ = _run({"air_t": _cycle([20.0, 21.0, 22.0])})
    assert means["air_t"] == pytest.approx(21.0)


def test_missing_values_are_left_out_of_the_mean():
    means, _ = _run({"air_t": _cycle([20.0, np.nan, 22.0])})
    assert means["air_t"] == pytest.approx(21.0)


def test_a_variable_without_values_has_no_mean():
    means, _ = _run({"air_t": np.full(N, np.nan), "rh": _cycle([60.0])})
    assert "air_t" not in means and means["rh"] == pytest.approx(60.0)


def test_each_variable_has_its_own_mean():
    means, _ = _run({"air_t": _cycle([10.0, 20.0]), "co2_ref": _cycle([400.0, 401.0, 402.0])})
    assert means == pytest.approx({"air_t": 15.0, "co2_ref": 401.0})


def test_a_single_valid_value_is_the_mean():
    x = np.full(N, np.nan)
    x[300] = 60.0
    means, _ = _run({"rh": x})
    assert means["rh"] == pytest.approx(60.0)


def test_without_user_variables_nothing_is_added():
    st = period({"u": np.ones(N)}, hz=1.0)
    assert "user_means" not in user_variables(st).products


def test_a_spike_is_corrected_and_a_clean_variable_kept():
    rng = np.random.default_rng(42)
    clean = rng.normal(0.0, 1.0, 3000)
    spiky = clean.copy()
    spiky[1500] = 40.0
    _, out = _run({"cell_t": spiky, "air_t": clean.copy()})
    assert out["cell_t"][1500] < 10.0
    assert np.count_nonzero(~np.isclose(out["air_t"], clean)) <= 1


def test_despiking_is_column_by_column():
    rng = np.random.default_rng(43)
    a = rng.normal(0.0, 1.0, 3000)
    b = rng.normal(5.0, 2.0, 3000)
    a[1000] = 50.0
    _, both = _run({"a": a.copy(), "b": b})
    _, alone = _run({"a": a.copy()})
    np.testing.assert_allclose(both["a"], alone["a"])
