# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sample screening on synthetic periods: absolute limits, the gas limits after the
time lag, excluded wind sectors and record filters. The prototype's known-answer
cases (plan 18, TST-3), same inputs and expectations; gas densities are in this
package's units (mmol m-3)."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
from synthetic import period

from vortice.config.processing import Processing, Qc
from vortice.engine.run import _frame
from vortice.stages.raw import prepare
from vortice.stages.screening import absolute_limits
from vortice.stages.timelag import post_lag_limits

VA = 0.02245  # m3 mol-1


def test_wind_limits_skip_records_with_a_missing_component():
    n = 10
    cols = {"u": np.ones(n), "v": np.ones(n), "w": np.ones(n), "ts": np.full(n, 293.0)}
    cols["u"][5] = np.nan
    sc = absolute_limits(period(cols), Qc()).products["screening"]
    assert sc.limit_flags["u"] == sc.limit_flags["w"] == 0
    assert sc.limit_counts["u"] == 0


# The gas limits once the ambient molar volume is known (after the time lag).


def _gases(seed: int = 77, n: int = 600) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "u": rng.normal(2.0, 1.0, n),
        "v": rng.normal(0.1, 0.3, n),
        "w": rng.normal(0.05, 0.2, n),
        "ts": rng.normal(300.0, 1.0, n),
        "co2": rng.normal(400.0, 5.0, n),
        "h2o": rng.normal(10.0, 0.5, n),
        "ch4": rng.normal(1.9, 0.05, n),
        "n2o": rng.normal(0.3, 0.01, n),
    }


def _post_lag(cols, quantity="mole_fraction", removed=None) -> np.ndarray:
    st = period(cols, quantity=quantity, expected_samples=600)
    lags = {v: SimpleNamespace(samples=0) for v in st.settings.sample_ids}
    st = st.evolve(products={"ambient": {"Va": VA}, "lags": lags, "removed": removed or {}})
    out = post_lag_limits(st, Processing.model_validate({"station": "s.toml"}))
    return out.frame.data


def test_mole_fractions_outside_the_limits_are_removed():
    cols = _gases()
    cols["co2"][10] = 1500.0
    cols["h2o"][20] = 99.0
    cols["co2"][5] = 400.0
    d = _post_lag(cols)
    ids = list(cols)
    assert np.isnan(d[ids.index("co2"), 10]) and np.isnan(d[ids.index("h2o"), 20])
    assert d[ids.index("co2"), 5] == 400.0


def test_densities_are_judged_as_mole_fractions():
    cols = _gases()
    cols["co2"] = np.full(600, 18.0)  # 404 µmol mol-1 at the ambient molar volume
    cols["co2"][15] = 0.001  # 0.02 µmol mol-1
    d = _post_lag(cols, quantity="molar_density")
    row = d[list(cols).index("co2")]
    assert np.isnan(row[15]) and np.count_nonzero(np.isnan(row)) == 1


def test_a_removed_gas_is_not_touched():
    cols = _gases()
    cols["ch4"] = np.full(600, 9999.0)
    d = _post_lag(cols, removed={"ch4": "too_many_missing"})
    assert (d[list(cols).index("ch4")] == 9999.0).all()


def test_missing_values_stay_missing():
    cols = _gases()
    cols["co2"][5] = np.nan
    assert np.isnan(_post_lag(cols)[list(cols).index("co2"), 5])


# Excluded wind-direction sectors: a sample from an excluded direction loses every
# variable; samples without a direction (missing or calm wind) are kept.


def _sectors(cols, sectors) -> np.ndarray:
    return prepare(period(cols, excluded_sectors=tuple(sectors))).frame.data


def _calm(n: int) -> dict[str, np.ndarray]:
    return {"u": np.zeros(n), "v": np.zeros(n), "w": np.zeros(n), "ts": np.full(n, 300.0)}


def test_no_sector_changes_nothing():
    cols = _gases(123)
    data = period(cols).frame.data
    assert np.array_equal(_sectors(cols, []), data)


def test_a_record_with_missing_wind_is_kept():
    cols = _gases(123, 100)
    cols["u"][0] = np.nan
    out = _sectors(cols, [(0.0, 359.0)])
    assert np.isnan(out[0, 0]) and np.array_equal(out[1:, 0], period(cols).frame.data[1:, 0])


def test_calm_records_have_no_direction_and_are_kept():
    cols = _calm(10)
    assert np.array_equal(_sectors(cols, [(0.0, 359.0)]), period(cols).frame.data)


def test_a_record_from_an_excluded_direction_loses_every_variable():
    cols = _calm(5)
    cols["u"][2], cols["v"][2], cols["w"][2] = 0.1, 1.0, 0.1  # from 95.7°
    out = _sectors(cols, [(80.0, 100.0)])
    assert np.isnan(out[:, 2]).all() and not np.isnan(np.delete(out, 2, axis=1)).any()


def test_a_record_outside_the_sector_is_kept():
    cols = _calm(5)
    cols["u"][2], cols["w"][2] = 1.0, 0.1  # from 180°
    assert not np.isnan(_sectors(cols, [(200.0, 300.0)])).any()


# Record filters: a record whose filter variable is beyond its threshold loses every
# value; a missing value never trips a filter.


def _filtered(filters, a=(1.0, 2.0, 3.0, 4.0), b=(10.0, 20.0, 30.0, 40.0)) -> np.ndarray:
    cols = {"u": np.array(a, float), "v": np.array(b, float)}
    s = period(cols, ec_stream="hf", record_filters=tuple(filters)).settings
    t = datetime(2025, 1, 1)
    return _frame(s, cols, np.zeros(len(a), bool), t, t).data


def test_no_filter_changes_nothing():
    assert np.array_equal(_filtered([]), [[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]])


def test_an_upper_filter_removes_records_above():
    out = _filtered([("v", 25.0, True)])
    assert np.array_equal(out, [[1.0, 2.0, np.nan, np.nan], [10.0, 20.0, np.nan, np.nan]], True)


def test_a_lower_filter_removes_records_below():
    out = _filtered([("u", 2.5, False)])
    assert np.array_equal(out[0], [np.nan, np.nan, 3.0, 4.0], True)


def test_filters_combine_with_or():
    out = _filtered([("u", 1.5, False), ("v", 35.0, True)])
    assert np.array_equal(out[0], [np.nan, 2.0, 3.0, np.nan], True)


def test_a_missing_value_never_trips_a_filter():
    out = _filtered([("u", 0.0, False)], a=(np.nan, 2.0), b=(10.0, 20.0))
    assert np.array_equal(out[1], [10.0, 20.0])
