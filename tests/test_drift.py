# SPDX-License-Identifier: AGPL-3.0-or-later
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from vortice.stages.drift import DriftEvent, linear_offset, poly_val, signal_offset

T0 = datetime(2025, 1, 1)
STEP = 1.0 / 48.0  # half-hour periods, in days


def _evs(cleaning: bool) -> list[DriftEvent]:
    return [
        DriftEvent(T0, True, {"co2": 0.0}, start=True),
        DriftEvent(T0 + timedelta(days=2), cleaning, {"co2": 4.0}),
        DriftEvent(T0 + timedelta(days=4), False, {"co2": 6.0}),
    ]


def test_drift_grows_from_a_clean_installation():
    assert linear_offset(_evs(False), T0 + timedelta(days=1), "co2", STEP) == 2.0


def test_without_cleaning_the_offset_carries_on():
    assert linear_offset(_evs(False), T0 + timedelta(days=3), "co2", STEP) == 5.0


def test_cleaning_resets_the_offset():
    assert linear_offset(_evs(True), T0 + timedelta(days=3), "co2", STEP) == 3.0


def test_after_the_last_check_nothing_is_corrected():
    assert math.isnan(linear_offset(_evs(False), T0 + timedelta(days=5), "co2", STEP))


def test_signal_strength_scales_the_next_offset():
    evs = _evs(True)
    signal_at = {evs[1].ts: {"co2": (80.0, 100.0)}, evs[2].ts: {"co2": (90.0, 100.0)}}
    # Halfway between clean (100) and the dirty reading (90): half the offset.
    got = signal_offset(evs, T0 + timedelta(days=3), "co2", 95.0, signal_at, 1.0)
    assert math.isclose(got, 3.0)


# The calibration polynomial, Σ cⱼ xʲ (the prototype's known answers; plan 18, TST-4).


def test_the_identity_polynomial_is_the_identity():
    x = np.array([10.0, -5.0, 3.7])
    assert np.array_equal(poly_val([0.0, 1.0], x), x)


def test_a_polynomial_varies_with_its_argument():
    x = np.array([1.0, 2.0, 100.0])
    np.testing.assert_allclose(poly_val([5.0, 2.0], x), 5.0 + 2.0 * x, rtol=1e-15)


def test_a_missing_sample_stays_missing():
    got = poly_val([0.0, 1.0], np.array([1.0, np.nan, 2.0]))
    assert np.isnan(got[1]) and got[0] == 1.0 and got[2] == 2.0


def test_the_signal_strength_is_averaged_before_and_after_a_check(tmp_path: Path):
    """`drift.method = "signal_strength"`: the analyzer's signal-strength variable is
    averaged over the period ending at a check (dirty) and the one starting at it
    (clean), for every species when the variable has none."""
    import shutil

    import polars as pl

    from vortice.config.loader import load
    from vortice.engine.passes import drift_signals

    d = tmp_path / "cfg"
    shutil.copytree(Path(__file__).parent / "data/ci_cs120", d)
    st = d / "station.toml"
    text = st.read_text().replace(
        '[log.variables.rssi_77]\nstream = "hf"\ncolumn = "RSSI"\nrole = "user"\nposition = "ch4"',
        '[log.variables.rssi_77]\nstream = "hf"\ncolumn = "RSSI"\nrole = "signal_strength"\n'
        'position = "irga"',
    )
    assert "signal_strength" in text
    check = datetime(2025, 1, 15, 13, 0)
    st.write_text(
        text + f"\n[[log]]\nat = {check.isoformat()}\n\n[log.checks.irga-unit]\ncleaning = true\n"
    )
    proc = d / "processing.toml"
    proc.write_text(proc.read_text() + '\n[processing.drift]\nmethod = "signal_strength"\n')
    got = drift_signals(load(proc))["irga-unit"][check]
    df = pl.read_parquet(next((d / "hf").glob("*.parquet")))

    def mean(a: datetime, b: datetime) -> float:  # end-stamped records (a, b]
        t = pl.col("TIMESTAMP")
        return df.filter((t > a) & (t <= b))["RSSI"].cast(pl.Float64).drop_nans().mean()  # type: ignore[return-value]

    half = timedelta(minutes=30)
    want = (mean(check - half, check), mean(check, check + half))
    assert got["co2"] == pytest.approx(want, rel=1e-12)
    assert got["h2o"] == got["co2"]
