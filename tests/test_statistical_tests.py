# SPDX-License-Identifier: AGPL-3.0-or-later
"""The statistical tests of Vickers & Mahrt (1997) on synthetic periods: the
prototype's known-answer cases (plan 18, TST-3), same inputs and expectations.

Each test flags a variable 0 (pass) or 1; a variable that is absent gets no flag.
Bug-reproduction cases of the prototype are left out (plan 18, rule 3): only the
corrected expectations are here."""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import FLUX, period

from vortice.config.processing import Qc
from vortice.physics.vitale import kurtosis_of_differences
from vortice.stages.screening import sample_tests, statistical_tests


def _flags(state, tests: dict, averaging_s: float) -> dict[str, dict[str, int]]:
    qc = Qc.model_validate({"tests": tests})
    return statistical_tests(state, qc, averaging_s).products["screening"].test_flags


def _columns(arr: np.ndarray, absent: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    return {v: arr[:, k] for k, v in enumerate(FLUX) if v not in absent}


# Amplitude resolution and dropouts: 15-min averaging at 10 Hz, 10 bins, so one
# window of 600 samples.

_AR_DO = {"amplitude_resolution": {"enabled": True, "bins": 10}, "dropouts": {"enabled": True}}


def _uniform_columns(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = np.zeros((600, len(FLUX)))
    for j in range(len(FLUX)):
        arr[:, j] = rng.uniform(-5.0, 5.0, 600)
    return arr


def test_well_resolved_continuous_data_passes():
    f = _flags(period(_columns(_uniform_columns(0))), _AR_DO, 900.0)
    assert set(f["ar"].values()) == {0} and set(f["do"].values()) == {0}
    assert list(f["ar"]) == list(FLUX)


def test_poor_amplitude_resolution_flags():
    rng = np.random.default_rng(1)
    arr = _uniform_columns(1)
    arr[:, 4] = np.where(rng.random(600) < 0.5, 0.0, 1.0)  # co2 takes two values
    assert _flags(period(_columns(arr)), _AR_DO, 900.0)["ar"]["co2"] == 1


def test_a_stuck_reading_flags_dropouts():
    arr = _uniform_columns(2)
    stuck = np.full(600, -5.0)
    stuck[-1] = 10.0
    arr[:, 5] = stuck  # h2o
    assert _flags(period(_columns(arr)), _AR_DO, 900.0)["do"]["h2o"] == 1


def test_amplitude_and_dropouts_skip_absent_variables():
    f = _flags(period(_columns(_uniform_columns(3), absent=("n2o",))), _AR_DO, 900.0)
    assert "n2o" not in f["ar"] and "n2o" not in f["do"] and len(f["ar"]) == 7


# Skewness and kurtosis: 1 Hz, the whole period one chunk (linear detrending).

_SK = {"skewness_kurtosis": {"enabled": True}}


def _trend_noise(seed: int, n: int) -> tuple[np.random.Generator, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    arr = np.zeros((n, len(FLUX)))
    for j in range(len(FLUX)):
        arr[:, j] = 10.0 + 0.001 * t + rng.normal(0.0, 1.0, n)
    return rng, arr


def test_gaussian_data_passes_the_moment_bounds():
    _, arr = _trend_noise(0, 4000)
    f = _flags(period(_columns(arr), hz=1.0), _SK, 4000.0)
    assert set(f["sk"].values()) == {0} and set(f["sk_sf"].values()) == {0}


def test_a_skewed_variable_flags_hard_and_soft():
    rng, arr = _trend_noise(1, 4000)
    spikes = rng.normal(0.0, 1.0, 4000)
    spikes[rng.random(4000) < 0.02] += 50.0
    arr[:, 6] = 10.0 + spikes  # ch4
    f = _flags(period(_columns(arr), hz=1.0), _SK, 4000.0)
    assert f["sk"] == {v: int(v == "ch4") for v in FLUX}
    assert f["sk_sf"]["ch4"] == 1


@pytest.mark.parametrize("absent", [("n2o",), FLUX])
def test_moments_skip_absent_variables(absent):
    _, arr = _trend_noise(2, 2000)
    cols = _columns(arr, absent=absent) or {"u": arr[:, 0]}
    f = _flags(period(cols, hz=1.0), _SK, 2000.0)
    assert set(f["sk"]) == set(cols) and "n2o" not in f["sk"]


# Discontinuities (Haar transform): 1 Hz, 1-hour averaging, so 10-min windows.

_N = 1200


def _ds(hard: dict | None = None, soft: dict | None = None) -> dict:
    h = {"uv": 4.0, "w": 2.0, "ts": 4.0, "co2": 40.0, "h2o": 3.26, "ch4": 40.0, "n2o": 40.0}
    s = {"uv": 2.7, "w": 1.3, "ts": 2.7, "co2": 27.0, "h2o": 2.2, "ch4": 30.0, "n2o": 30.0}
    return {
        "discontinuities": {
            "enabled": True,
            "hard": {**h, "variance": 3.0, **(hard or {})},
            "soft": {**s, "variance": 2.0, **(soft or {})},
        }
    }


def _noise(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 0.01, (_N, len(FLUX)))


def test_stationary_noise_has_no_discontinuity():
    f = _flags(period(_columns(_noise(0)), hz=1.0), _ds(), 3600.0)
    assert set(f["ds"].values()) == {0} and set(f["ds_sf"].values()) == {0}


def test_a_mean_shift_in_w_flags_w_only():
    arr = _noise(1)
    arr[:600, 2] += 20.0
    f = _flags(period(_columns(arr), hz=1.0), _ds(), 3600.0)
    assert f["ds"] == {v: int(v == "w") for v in FLUX}
    assert f["ds_sf"] == {v: int(v == "w") for v in FLUX}


def test_discontinuities_skip_absent_variables():
    f = _flags(period(_columns(_noise(2), absent=("n2o",)), hz=1.0), _ds(), 3600.0)
    assert "n2o" not in f["ds"] and len(f["ds"]) == 7


def test_a_water_density_step_is_judged_in_its_own_units():
    """A step of 150 mmol m-3 in an h2o density is 3.4 mmol mol-1 as a mole
    fraction: under a limit of 10 it passes."""
    arr = np.zeros((_N, len(FLUX)))
    arr[:600, 5] += 150.0
    big = {"variance": 1e9}
    st = period(_columns(arr), hz=1.0, quantities={"h2o": "molar_density"})
    f = _flags(st, _ds({"h2o": 10.0, **big}, {"h2o": 8.0, **big}), 3600.0)
    assert f["ds"]["h2o"] == 0


def test_a_variance_jump_next_to_missing_samples_flags():
    """Missing samples are left out of the window statistics, so the change of
    variance between halves is seen."""
    arr = np.zeros((_N, len(FLUX)))
    arr[:, 6] = 0.08
    arr[:600, 6] += np.tile([0.002, -0.002], 300)
    arr[600:, 6] += np.tile([0.0005, -0.0005], 300)
    arr[600:605, 6] = np.nan
    off = {"ch4": 1e9, "variance": 1.0}
    st = period(_columns(arr), hz=1.0, quantities={"ch4": "molar_density"})
    assert _flags(st, _ds(off, off), 3600.0)["ds"]["ch4"] == 1


def test_the_variance_ratio_is_of_variances():
    """Spread falling from 0.02 to 0.002 within the first window, every mean limit
    off: under a variance limit of 3 the corrected test passes it (the prototype
    flagged it only when reproducing the unsquared variance ratio)."""
    arr = np.zeros((_N, len(FLUX)))
    arr[:300, 2] = np.tile([0.02, -0.02], 150)
    arr[300:600, 2] = np.tile([0.002, -0.002], 150)
    off = {k: 1e9 for k in ("uv", "w", "ts", "co2", "h2o", "ch4", "n2o")}
    f = _flags(period(_columns(arr), hz=1.0), _ds(off, off), 3600.0)
    assert f["ds"]["w"] == 0


# Angle of attack: the share of samples beyond ±30°.


def _aoa(u, v, w, limit: float = 10.0) -> int:
    tests = {"attack_angle": {"enabled": True, "hard_flag_pct": limit}}
    st = period({"u": np.asarray(u, float), "v": np.asarray(v, float), "w": np.asarray(w, float)})
    return _flags(st, tests, 1800.0)["aa"]["period"]


def test_angles_within_range_pass():
    assert _aoa(np.full(20, 5.0), np.zeros(20), np.full(20, 1.0)) == 0


@pytest.mark.parametrize(("limit", "flag"), [(10.0, 1), (25.0, 0)])
def test_the_share_out_of_range_is_judged_against_the_limit(limit, flag):
    # 8 samples at atan(1/5) = 11.3°, 2 at 45°: 20 % out of range.
    assert _aoa([5.0] * 8 + [1.0] * 2, np.zeros(10), np.ones(10), limit) == flag


def test_calm_is_not_flagged():
    assert _aoa(np.zeros(5), np.zeros(5), np.zeros(5)) == 0


def test_vertical_wind_without_horizontal_wind_is_out_of_range():
    assert _aoa(np.zeros(4), np.zeros(4), [1.0, -1.0, 0.0, 0.0]) == 1


def test_no_valid_sample_gives_9():
    nan = np.full(5, np.nan)
    assert _aoa(nan, nan, nan) == 9


@pytest.mark.parametrize(("limit", "flag"), [(10.0, 1), (18.0, 1), (21.0, 0)])
def test_missing_samples_are_not_in_the_share(limit, flag):
    # 1 of 5 valid samples out of range: 20 % (16.7 % if the missing one counted).
    u = [5.0, 5.0, 5.0, 5.0, np.nan, 1.0]
    w = [1.0, 1.0, 1.0, 1.0, np.nan, 1.0]
    assert _aoa(u, np.zeros(6), w, limit) == flag


# Non-steady horizontal wind: relative change over the period from a linear fit.


def _ns(u, v, limit: float = 0.5) -> int:
    tests = {"non_steady_wind": {"enabled": True, "hard_flag_relative": limit}}
    st = period({"u": np.asarray(u, float), "v": np.asarray(v, float)})
    return _flags(st, tests, 1800.0)["ns"]["period"]


def test_steady_wind_is_not_flagged():
    assert _ns(np.full(50, 3.0), np.zeros(50)) == 0


@pytest.mark.parametrize(("limit", "flag"), [(0.5, 1), (1.99, 1), (2.01, 0), (3.0, 0)])
def test_a_linear_trend_is_a_relative_change_of_2(limit, flag):
    # u from 0 to 2: the change (2) over the mean (1).
    assert _ns(np.linspace(0.0, 2.0, 11), np.zeros(11), limit) == flag


def test_zero_mean_wind_gives_9():
    assert _ns(np.zeros(10), np.zeros(10)) == 9


@pytest.mark.parametrize("gap", ["whole_record", "wind_only"])
def test_missing_samples_do_not_make_a_trend(gap):
    u, v = np.full(20, 3.0), np.zeros(20)
    i = 5 if gap == "whole_record" else 10
    u[i] = v[i] = np.nan
    assert _ns(u, v, 0.1) == 0


# Time lag: the lag of maximum w-co2 covariance against the expected lag (0 s), 1 Hz.

_TL = {"timelag": {"enabled": True}}


def _tl(w, co2, window: tuple[float, float]) -> tuple[dict, dict]:
    cols = {"w": w} if co2 is None else {"w": w, "co2": co2}
    st = period(cols, hz=1.0)
    st = st.evolve(products={"lag_windows": {"co2": window}})
    f = _flags(st, _TL, 3000.0)
    return f["tl"], f["tl_sf"]


def test_no_deviation_at_the_expected_lag_passes():
    w = np.random.default_rng(0).normal(0.0, 1.0, 3000)
    assert _tl(w, w.copy(), (-5.0, 5.0)) == ({"co2": 0}, {"co2": 0})


def test_a_shifted_correlation_flags():
    rng = np.random.default_rng(1)
    w = rng.normal(0.0, 1.0, 3000)
    co2 = np.empty(3000)
    co2[:15] = rng.normal(0.0, 1.0, 15)
    co2[15:] = w[:-15]
    assert _tl(w, co2, (0.0, 20.0)) == ({"co2": 1}, {"co2": 1})


def test_an_absent_gas_gets_no_flag():
    w = np.random.default_rng(2).normal(0.0, 1.0, 3000)
    assert _tl(w, None, (-5.0, 5.0)) == ({}, {})


# The kurtosis index of the first differences (Vitale et al. 2020): repeated values
# (zero differences) are left out.


def test_the_kurtosis_index_skips_missing_samples():
    x = np.random.default_rng(11).standard_normal(500)
    x[10:20] = np.nan
    assert np.isfinite(kurtosis_of_differences(x)[1])


def test_a_constant_series_has_no_kurtosis_index_and_only_repeated_values():
    x = np.zeros(100)
    assert np.isnan(kurtosis_of_differences(x)[1])
    tests = {"repeated_values": {"enabled": True, "hard_flag_pct": 99.0}}
    st = period({"u": x, "v": x.copy(), "w": x.copy()})
    flags = sample_tests(st, Qc.model_validate({"tests": tests})).products["screening"]
    assert flags.test_flags["rv"] == {"u": 1, "v": 1, "w": 1}  # 99 of 99 differences
