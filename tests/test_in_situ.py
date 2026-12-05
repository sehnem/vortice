# SPDX-License-Identifier: AGPL-3.0-or-later
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest
import tomli_w

from vortice.physics.in_situ import (
    DEGRADATION_CUTOFFS_HZ,
    AssessmentParams,
    SpectralAssessment,
    SpectralSample,
    assess,
    first_order_response,
    fit_cutoff,
    fit_ibrom_model,
    fit_rh_cutoff,
    fratini12_factor,
    horst97_factor,
    ibrom07_factor,
    period_spectra,
    separation_factor,
)


def test_cutoff_of_a_filtered_spectrum_is_found():
    f = np.geomspace(0.01, 5.0, 60)
    s_t = f ** (-5.0 / 3.0)
    s_gas = 0.8 * s_t * first_order_response(f, 1.2)
    fit = fit_cutoff(f, s_gas, s_t, np.ones_like(f), 5.0)
    assert fit is not None
    assert abs(fit[0] - 1.2) < 1e-3 and abs(fit[1] - 0.8) < 1e-3


def test_factors_grow_as_the_cutoff_falls():
    assert horst97_factor(0.5, 3.0, -0.1, 2.0) > horst97_factor(2.0, 3.0, -0.1, 2.0) > 1.0
    f = np.geomspace(0.001, 5.0, 400)
    model = f / (1.0 + (f / 0.1) ** 2)
    assert fratini12_factor(f, model, 0.5) > fratini12_factor(f, model, 2.0) > 1.0


def test_no_displacement_no_separation_factor():
    assert separation_factor(0.0, 0.0, 0.0, 90.0, -0.1, 2.0, -50.0) == 1.0


def test_cospectrum_integrates_to_the_covariance():
    rng = np.random.default_rng(3)
    w = rng.normal(size=4096)
    t = 0.5 * w + rng.normal(size=4096)
    sp = period_spectra(np.stack([w, t], axis=1), ["ts"], 10.0, 409.6, 20)
    assert sp is not None
    x = np.stack([w, t], axis=1)
    x = x - x.mean(axis=0)
    assert math.isclose(sp.cov_wt, float(np.mean(x[:, 0] * x[:, 1])), rel_tol=1e-9)


def test_assessment_file_round_trip(tmp_path: Path):
    a = SpectralAssessment(
        (0,) * 6 + (1,) * 6,
        {"co2": (1.5, None)},
        (None, 0.8),
        (0.1, -0.2, 0.3),
        (20.0, 90.0),
        (0.04, 0.015),
        None,
        {"co2": 100, "h2o": 50},
    )
    doc = tomllib.loads(tomli_w.dumps(a.to_doc()))
    assert SpectralAssessment.from_doc(doc) == a


def test_li7550_firmware_rule():
    from vortice.physics.spectral import logger_corrects_li7550

    assert logger_corrects_li7550("7.7.0") and logger_corrects_li7550("8.9")
    assert not logger_corrects_li7550("7.6.12")
    assert not logger_corrects_li7550(None) and not logger_corrects_li7550("v7")


# The prototype's known answers (plan 18, TST-5). A simulated period: w and T
# correlated red noise, the gases T through a first-order filter of cut-off fc.

FS = 10.0
N = 18000


def _first_order(x: np.ndarray, fc: float) -> np.ndarray:
    """`x` through G(f) = 1 / (1 + i f / fc), exactly, in the frequency domain."""
    f = np.fft.rfftfreq(len(x), 1.0 / FS)
    return np.fft.irfft(np.fft.rfft(x) / (1.0 + 1j * f / fc), n=len(x))


def _period(fc: float, seed: int = 0, h2o: bool = False) -> np.ndarray:
    """Samples × [w, ts, co2(, h2o)]."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(N, 1.0 / FS)
    shape = np.where(f > 0, (1.0 + f / 0.05) ** (-5.0 / 6.0), 0.0)
    t = np.fft.irfft(shape * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)), n=N)
    w = 0.6 * t + 0.4 * np.fft.irfft(
        shape * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)), n=N
    )
    cols = [w, t, _first_order(t, fc)] + ([_first_order(t, fc)] if h2o else [])
    return np.stack(cols, axis=1)


def _spectra(x: np.ndarray, **kw):
    names = ["ts", "co2", "h2o"][: x.shape[1] - 1]
    return period_spectra(x, names, FS, 1800.0, 50, **kw)


def test_the_spectral_ratio_is_the_first_order_response():
    x = _period(0.5)
    s = _spectra(x)
    assert s is not None
    # Spectra are normalized by variance: undo it to compare the densities.
    ratio = s.spectra["co2"] / s.spectra["ts"] * np.var(x[:, 2]) / np.var(x[:, 1])
    band = (s.freq > 0.01) & (s.freq < 4.0)
    # A bin averages the response over its width, which matters where it falls fast.
    np.testing.assert_allclose(ratio[band], first_order_response(s.freq[band], 0.5), rtol=0.05)


def test_the_degraded_covariances_fall_with_the_cut_off():
    x = _period(0.5)
    s = _spectra(x)
    assert s is not None
    cov = float(np.mean((x[:, 0] - x[:, 0].mean()) * (x[:, 1] - x[:, 1].mean())))
    assert s.cov_wt == pytest.approx(cov, rel=1e-9)
    assert all(a >= b for a, b in zip(s.cov_wt_degraded, s.cov_wt_degraded[1:], strict=False))
    assert s.cov_wt_degraded[0] < s.cov_wt


def test_gaps_are_interpolated_and_edges_trimmed():
    x = _period(0.5)
    x[:7, 2] = np.nan  # a lag shift
    x[5000:5003, 1] = np.nan
    s = _spectra(x)
    assert s is not None and int(s.count.sum()) == (N - 7) // 2


def test_a_short_period_has_no_spectra():
    assert _spectra(_period(0.5)[:50]) is None


@pytest.mark.parametrize("fc", [0.1, 0.5, 2.0])
def test_a_known_cut_off_is_recovered(fc: float):
    f = np.geomspace(0.001, 5.0, 50)
    s_t = f ** (-5.0 / 3.0)
    fit = fit_cutoff(f, 0.8 * s_t * first_order_response(f, fc), s_t, np.ones_like(f), 5.0)
    assert fit is not None
    assert fit[0] == pytest.approx(fc, rel=1e-3) and fit[1] == pytest.approx(0.8, rel=1e-3)


def test_without_attenuation_there_is_no_cut_off():
    f = np.geomspace(0.001, 5.0, 50)
    s_t = f ** (-5.0 / 3.0)
    assert fit_cutoff(f, s_t, s_t, np.ones_like(f), 5.0) is None


def test_the_cut_off_against_rh_is_a_quadratic():
    rh = [15.0, 35.0, 55.0, 75.0, 95.0]
    fc = [math.exp(-2.0 * (r / 100) ** 2 - 1.0 * r / 100 - 1.0) for r in rh]
    fitted = fit_rh_cutoff(rh, fc)
    assert fitted is not None
    np.testing.assert_allclose(fitted[0], (-2.0, -1.0, -1.0), atol=1e-9)
    assert fitted[1] == (15.0, 95.0)


def test_few_rh_classes():
    assert fit_rh_cutoff([50.0], [0.2]) == ((0.0, 0.0, math.log(0.2)), (50.0, 50.0))
    assert fit_rh_cutoff([10.0, 20.0], [None, None]) is None


def test_the_ibrom_model_is_recovered():
    rng = np.random.default_rng(1)
    u = rng.uniform(1.0, 6.0, 40)
    cov = rng.uniform(0.05, 0.3, 40)
    fc = np.array(DEGRADATION_CUTOFFS_HZ)
    degraded = cov[:, None] / (0.004 * u[:, None] / (0.0008 + fc[None, :]) + 1.0)
    model = fit_ibrom_model(cov, degraded, u, DEGRADATION_CUTOFFS_HZ)
    assert model == pytest.approx((0.004, 0.0008), rel=1e-3)


def test_horst97():
    # Unstable: 1 + (0.085 u / (z fc))^(7/8)
    assert horst97_factor(0.2, 3.0, -0.1, 2.0) == pytest.approx(1.0 + (0.085 * 3.0 / 0.4) ** 0.875)
    assert horst97_factor(1e6, 3.0, -0.1, 2.0) == pytest.approx(1.0, abs=1e-6)
    assert horst97_factor(0.2, 3.0, 0.5, 2.0) > horst97_factor(0.2, 3.0, -0.5, 2.0)


def test_ibrom07():
    assert ibrom07_factor(0.2, 3.0, 0.004, 0.0008) == pytest.approx(0.004 * 3.0 / 0.2008 + 1.0)


def test_fratini12_of_a_flat_cospectrum():
    f = np.linspace(0.0005, 5.0, 10000)
    want = 5.0 / (0.5 * math.atan(5.0 / 0.5))
    assert fratini12_factor(f, np.ones_like(f), 0.5) == pytest.approx(want, rel=2e-3)


def test_fratini12_restores_the_covariance_a_filter_took():
    """The factor from the w'T' cospectrum restores the gas covariance a first-order
    filter took away, when gas and T fluctuations are alike."""
    x = _period(0.3, seed=3)
    s = _spectra(x, keep_cospectrum=True)
    assert s is not None and s.cospectrum is not None
    factor = fratini12_factor(*s.cospectrum, 0.3)
    true_cov = float(np.mean(x[:, 0] * x[:, 1]))
    measured = float(np.mean(x[:, 0] * x[:, 2]))
    # Up to the simulated filter's Nyquist bin, which irfft makes real.
    assert factor * measured == pytest.approx(true_cov, rel=2e-3)


def test_separation_factor_known_values():
    common = {"zl": -0.1, "z_d": 2.0, "l_obukhov": -20.0}
    # Wind from the north: a northward displacement is along-wind, left to the lag.
    along = separation_factor(north=0.3, east=0.0, vertical=0.0, wind_dir_deg=0.0, **common)
    cross = separation_factor(north=0.0, east=0.3, vertical=0.0, wind_dir_deg=0.0, **common)
    assert along == pytest.approx(1.0)
    assert cross == pytest.approx(math.exp((2 * math.pi * 0.15 * 0.3 / 2.0) ** 1.2))
    below = separation_factor(north=0.0, east=0.0, vertical=-0.2, wind_dir_deg=0.0, **common)
    assert below > 1.0


def _params(**kw) -> AssessmentParams:
    ranges = {
        "ts": (20.0, 1000.0),
        "co2": (2.0, 100.0),
        "h2o": (20.0, 1000.0),
        "ch4": (0.01, 20.0),
        "n2o": (0.01, 20.0),
    }
    return AssessmentParams(**{"flux_range": ranges, "min_periods": 3, "h2o_rh_classes": 0, **kw})


def _sample(fc: float, *, h: float = 200.0, month: int = 6, rh: float = 50.0, seed: int = 0):
    s = _spectra(_period(fc, seed=seed, h2o=True))
    assert s is not None
    return SpectralSample(
        month=month,
        rh=rh,
        wind_speed=3.0,
        zl=-0.1,
        ustar=0.4,
        flux={"ts": h, "co2": -10.0, "h2o": 150.0},
        qc={"ts": 0, "co2": 0, "h2o": 1},
        spectra=s,
    )


def test_the_assessment_finds_the_cut_off_of_each_month_class():
    first = [_sample(0.4, month=1, seed=i) for i in range(4)]
    second = [_sample(1.0, month=7, seed=10 + i) for i in range(4)]
    a = assess(first + second, _params(month_classes=(0,) * 6 + (1,) * 6))
    fc = a.cutoffs["co2"]
    assert fc[0] == pytest.approx(0.4, rel=0.05) and fc[1] == pytest.approx(1.0, rel=0.05)
    assert a.cutoff("co2", 7, math.nan) == fc[1]


def test_the_assessment_selects_its_periods():
    good = [_sample(0.4, seed=i) for i in range(3)]
    weak_h = [_sample(0.05, h=5.0, seed=20 + i) for i in range(3)]
    a = assess(good + weak_h, _params())
    assert a.periods["co2"] == 3
    assert a.cutoffs["co2"][0] == pytest.approx(0.4, rel=0.05)
    assert assess(good, _params(max_qc_flag=0)).periods["h2o"] == 0


def test_the_assessment_classes_h2o_by_rh():
    samples = []
    for k, rh in enumerate((25.0, 45.0, 65.0, 85.0)):
        fc = math.exp(-3.0 * (rh / 100) ** 2 - 1.0)
        samples += [_sample(fc, rh=rh, seed=100 + 10 * k + i) for i in range(3)]
    a = assess(samples, _params(h2o_rh_classes=10))
    assert a.h2o_rh_fit is not None
    for rh in (25.0, 45.0, 65.0, 85.0):
        want = math.exp(-3.0 * (rh / 100) ** 2 - 1.0)
        assert a.cutoff("h2o", 6, rh) == pytest.approx(want, rel=0.05)
    # Outside the fitted range the cut-off is held, not extrapolated.
    assert a.cutoff("h2o", 6, 99.0) == a.cutoff("h2o", 6, a.h2o_rh_range[1])


def test_the_reference_cospectrum_as_measured_or_restored():
    """Fratini et al. (2012): the w'T' cospectrum as measured, or with
    `restore_sonic_cospectrum` divided by the sonic's squared transfer (time response
    × line averaging), floored at 0.1."""
    from vortice.physics import spectral as sp
    from vortice.stages.fluxes import reference_cospectrum

    f = np.geomspace(0.001, 10.0, 200)
    co = np.ones_like(f)
    assert reference_cospectrum((f, co), False, 0.01, 0.1, 3.0)[1] is co
    got = reference_cospectrum((f, co), True, 0.01, 0.1, 3.0)[1]
    dyn, line = sp.sonic_response(f, 0.01, 0.1, 3.0)
    lp = (dyn * line) ** 2
    np.testing.assert_allclose(got, 1.0 / np.maximum(lp, 0.1), rtol=1e-14)
    assert got[0] == pytest.approx(1.0, abs=1e-6) and got.max() <= 10.0 + 1e-12
