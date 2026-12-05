# SPDX-License-Identifier: AGPL-3.0-or-later
import math
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from vortice.data.roles import Role
from vortice.engine.biomet import BiometSeries, BiometVariable, period, series_of

T0 = datetime(2025, 1, 1)
_EPOCH = datetime(1970, 1, 1)


def _var(key, agg="mean", cov=50.0, gated=False, role=Role.USER):
    return BiometVariable(key, key, "bio", key, None, None, role, agg, cov, gated)


def _series(values: dict[str, list[float]]) -> BiometSeries:
    n = len(next(iter(values.values())))
    ends = np.array(
        [((T0 + timedelta(minutes=i + 1)) - _EPOCH) // timedelta(microseconds=1) for i in range(n)]
    )
    return BiometSeries(60.0, ends, {k: np.array(v, dtype=float) for k, v in values.items()})


def test_records_belong_to_the_period_their_interval_ends_in():
    s = {"bio": _series({"x": [float(i) for i in range(60)]})}
    out = period(s, [_var("x")], T0, T0 + timedelta(minutes=30))
    assert out.get("x") == np.mean(np.arange(30))  # records ending 00:01 … 00:30
    assert out.coverage["x"] == 100.0


def test_sum_needs_every_record():
    s = {"bio": _series({"p": [1.0] * 29 + [math.nan]})}
    out = period(s, [_var("p", "sum", 100.0)], T0, T0 + timedelta(minutes=30))
    assert math.isnan(out.get("p")) and math.isclose(out.coverage["p"], 100.0 * 29 / 30)


def test_implausible_air_temperature_is_missing():
    s = {"bio": _series({"ta": [300.0] * 10 + [400.0] * 20})}
    out = period(s, [_var("ta", cov=20.0, gated=True)], T0, T0 + timedelta(minutes=30))
    assert out.get("ta") == 300.0 and math.isclose(out.coverage["ta"], 100.0 / 3)


# The prototype's cases (plan 18, TST-7): 10-minute records, the period
# (10:00, 10:30].

S0 = datetime(2026, 1, 1, 10, 0)
S1 = S0 + timedelta(minutes=30)


def _ten_minute(minutes, ta, reference="end", **extra) -> dict[str, BiometSeries]:
    df = pl.DataFrame(
        {"TIMESTAMP": [S0 + timedelta(minutes=m) for m in minutes], "ta": ta, **extra}
    )
    bvars = [_var("ta"), *(_var(k) for k in extra)]
    return {"bio": series_of(df, "TIMESTAMP", 600.0, reference, bvars, "bio")}


@pytest.mark.parametrize(
    ("reference", "minutes", "want"),
    [
        ("end", [0, 10, 20, 30, 40], 293.0),  # records stamped 10:10, 10:20, 10:30
        ("start", [0, 10, 20, 30, 40], 292.0),  # 10:00, 10:10, 10:20
        ("middle", [5, 15, 25, 35], 292.0),  # 10:05, 10:15, 10:25
    ],
)
def test_a_record_belongs_to_the_period_its_interval_ends_in(reference, minutes, want):
    ta = [291.0 + k for k in range(len(minutes))]
    out = period(_ten_minute(minutes, ta, reference), [_var("ta")], S0, S1)
    assert out.get("ta") == pytest.approx(want) and out.coverage["ta"] == 100.0


def test_a_duplicated_record_keeps_the_first():
    with pytest.warns(RuntimeWarning, match="1 duplicate"):
        s = _ten_minute([10, 10, 20, 30], [291.0, 299.0, 292.0, 293.0])
    assert period(s, [_var("ta")], S0, S1).get("ta") == pytest.approx(292.0)


def test_a_period_below_its_coverage_is_missing():
    s = _ten_minute([10, 20, 30], [291.0, math.nan, math.nan])
    out = period(s, [_var("ta", cov=50.0)], S0, S1)
    assert math.isnan(out.get("ta")) and out.coverage["ta"] == pytest.approx(100 / 3)


def test_an_implausible_record_counts_as_missing():
    s = _ten_minute([10, 20, 30], [290.0, 400.0, 292.0])
    assert period(s, [_var("ta", gated=True)], S0, S1).get("ta") == pytest.approx(291.0)


def test_a_sum():
    s = _ten_minute([10, 20, 30], [1.0, 2.0, 3.0], p=[0.2, 0.0, 0.4])
    assert period(s, [_var("p", "sum", 100.0)], S0, S1).get("p") == pytest.approx(0.6)


@pytest.mark.parametrize(
    ("agg", "want"), [("mean", 3.6), ("min", 1.0), ("max", 6.0), ("last", 2.0)]
)
def test_min_max_and_last(agg: str, want: float):
    """`last` is the period's last valid record."""
    s = {"bio": _series({"x": [4.0, 5.0, 1.0, 6.0, 2.0, math.nan]})}
    out = period(s, [_var("x", agg, cov=10.0)], T0, T0 + timedelta(minutes=6))
    assert out.get("x") == pytest.approx(want, rel=1e-15)


def test_a_slow_variable_of_the_fast_stream_is_reduced_over_its_samples():
    """A slow role recorded in the fast stream (embedded biomet)."""
    air = np.array([293.15] * 8 + [math.nan] * 2)
    out = period({}, [_var("ta", cov=20.0)], S0, S1, frame_cols={"ta": air}, samples=10)
    assert out.get("ta") == 293.15 and out.coverage["ta"] == 80.0


def test_an_empty_stream_gives_nothing():
    empty = {"bio": BiometSeries(600.0, np.empty(0, np.int64), {"ta": np.empty(0)})}
    out = period(empty, [_var("ta")], S0, S1)
    assert math.isnan(out.get("ta")) and out.coverage["ta"] == 0.0
