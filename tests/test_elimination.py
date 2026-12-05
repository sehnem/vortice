# SPDX-License-Identifier: AGPL-3.0-or-later
"""Elimination of variables with too many missing samples (plan 07, SCR-6) on
synthetic periods: the prototype's known-answer cases (plan 18, TST-3).

100 samples, at most 10 % missing. Eight records are absent (padding) and some CO2
values are missing among the records present. The prototype counted among the
records present only: that is `missing_samples = "records"` here, where its
expectations hold unchanged. By default (`"period"`) an absent record is a missing
sample too."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from synthetic import period

from vortice.config.processing import Processing
from vortice.engine.state import Skip
from vortice.stages.raw import admit, prepare
from vortice.stages.rotation import eliminate
from vortice.stages.timelag import post_lag_limits

N = 100


def _state(n_gap: int, n_bad_co2: int, count_absent: bool):
    cols = {v: np.ones(N) for v in ("u", "v", "w", "ts", "co2", "h2o")}
    padding = np.zeros(N, bool)
    padding[:n_gap] = True
    for x in cols.values():
        x[:n_gap] = np.nan
    cols["co2"][n_gap : n_gap + n_bad_co2] = np.nan
    return period(
        cols,
        padding=padding,
        expected_samples=N,
        max_missing_pct=10.0,
        count_absent=count_absent,
        numerics="sequential",
    )


def _removed(state) -> dict:
    out = eliminate(state)
    assert not isinstance(out, Skip)
    return out.products["removed"]


def test_absent_records_are_not_counted_among_records_present():
    assert "co2" not in _removed(_state(8, 8, count_absent=False))


def test_absent_records_count_as_missing_samples_by_default():
    assert _removed(_state(8, 8, count_absent=True))["co2"] == "too_many_missing"


def test_missing_values_beyond_the_limit_eliminate():
    assert _removed(_state(8, 11, count_absent=False))["co2"] == "too_many_missing"


@pytest.mark.parametrize(("lag", "removed"), [(5, True), (0, False)])
def test_a_lag_shifts_the_padding_and_the_vacated_slots_count(lag, removed):
    """CO2 moved up 5 samples by its lag: its padding moves with it, and the 5 slots
    left empty at the end are missing samples (6 + 5 > 10)."""
    st = _state(8, 6, count_absent=False)
    if lag:
        r = st.frame.row("co2")
        shifted = np.full(N, np.nan)
        shifted[: N - lag] = st.frame.data[r, lag:]
        data = st.frame.data.copy()
        data[r] = shifted
        st = st.evolve(frame=st.frame.with_data(data))
    lags = {v: SimpleNamespace(samples=lag if v == "co2" else 0) for v in st.settings.sample_ids}
    st = st.evolve(products={"ambient": {"Va": float("nan")}, "lags": lags, "removed": {}})
    out = post_lag_limits(st, Processing.model_validate({"station": "s.toml"}), force=True)
    assert ("co2" in out.products["removed"]) is removed


def test_a_missing_wind_component_skips_the_period():
    st = _state(0, 0, count_absent=True)
    data = st.frame.data.copy()
    data[st.frame.row("w"), :20] = np.nan
    assert isinstance(eliminate(st.evolve(frame=st.frame.with_data(data))), Skip)


# The period's admission and its used records: the prototype's pipeline cases
# (plan 18, TST-7). A record counts when any of its values does.


def _blank(rows: slice, max_missing_pct: float = 10.0, n: int = 1800):
    rng = np.random.default_rng(42)
    cols = {v: rng.normal(1.0, 0.1, n) for v in ("u", "v", "w", "ts", "co2", "h2o")}
    for x in cols.values():
        x[rows] = np.nan
    return period(cols, expected_samples=n, max_missing_pct=max_missing_pct)


def test_a_period_with_too_few_records_is_skipped():
    assert admit(_blank(slice(90, None))) == Skip("too_many_missing")  # 95 % missing


def test_a_period_within_the_limit_is_admitted():
    st = _blank(slice(1710, None))  # 5 % missing
    assert admit(st) is st


def test_whole_record_gaps_are_not_used_records():
    assert prepare(_blank(slice(90, 180))).used_records == 1800 - 90


def test_without_a_limit_a_period_without_values_is_admitted_with_no_records():
    """It runs through, every flux missing (checked on cs120_day: status ok, H, LE and
    the gas fluxes NaN), as the prototype's all-missing period did."""
    st = _blank(slice(None), max_missing_pct=100.0)
    assert admit(st) is st and prepare(st).used_records == 0
    out = eliminate(st)
    assert not isinstance(out, Skip) and out.products["removed"] == {}
