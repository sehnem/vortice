# SPDX-License-Identifier: AGPL-3.0-or-later
"""Analytic spectral corrections against the published formulas, one frequency at a
time (plan 18, TST-2): Moncrieff et al. (1997) cospectra and transfer functions,
Moore (1986) path and separation losses, Lenschow & Raupach (1991) and Massman (1991)
tube attenuation, the high-pass functions of the detrending (Moncrieff et al. 2004;
Rannik & Vesala 1999), and the LI-7550's block averaging and zero-order hold.

The scalar references, parameters and tolerance (1e-12 relative) are the
prototype's known-answer cases."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vortice.physics import spectral as sp

PI = math.pi
NF = sp.frequencies()


def _close(got, want) -> None:
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15, equal_nan=True)


def _close_cancelling(got, want, x: np.ndarray) -> None:
    """For the path-averaging formulas, which compute 1 - exp(-x) and divide it by x
    twice: one ulp of exp (vectorised and scalar exp may differ by one, depending on the
    CPU) becomes ~6 eps / x^2 in the result, 3e-7 at the lowest frequency. Elsewhere
    the bound is the usual 1e-12."""
    eps = np.finfo(np.float64).eps
    got, want = np.asarray(got), np.asarray(want)
    assert (np.isnan(got) == np.isnan(want)).all()
    ok = np.isnan(want) | (np.abs(got - want) <= 1e-12 * np.abs(want) + 8.0 * eps / x**2)
    assert ok.all(), np.flatnonzero(~ok)


def test_the_logarithmic_frequency_grid():
    nf0 = 1.0 / 7200.0
    want = [nf0] + [
        math.exp(math.log(nf0) + (math.log(10.0) - math.log(nf0)) / 500.0 * float(i + 1))
        for i in range(1, 500)
    ]
    _close(NF, want)


def test_the_linear_frequency_grid():
    got = sp.low_frequency_grid(14400)
    assert len(got) == 36000
    _close(got[:10], [(i + 1) / 14400.0 for i in range(10)])
    _close(got[-10:], [(i + 1) / 14400.0 for i in range(35990, 36000)])


@pytest.mark.parametrize("averaging", [1800.0, 3600.0])
def test_block_average_high_pass(averaging: float):
    want = []
    for f in NF:
        ph = PI * f * averaging
        want.append(1.0 - math.sin(ph) ** 2 / ph**2)
    _close(sp.high_pass("block_average", NF, averaging, 0.0, 20.0), want)


def test_linear_detrending_high_pass():
    want = []
    for f in NF:
        ph, pl = PI * f * 1800.0, PI * f * 200.0
        t = math.sin(pl) / pl - math.cos(pl)
        want.append(1.0 - math.sin(ph) ** 2 / ph**2 - 3.0 * t**2 / pl**2)
    _close(sp.high_pass("linear", NF, 1800.0, 200.0, 20.0), want)


def test_running_mean_high_pass():
    eta = math.exp(-(1.0 / 20.0) / 200.0)
    tau = eta / (20.0 * (1.0 - eta))
    want = [(2.0 * PI * f * tau) ** 2 / (1.0 + (2.0 * PI * f * tau) ** 2 / eta) for f in NF]
    _close(sp.high_pass("running_mean", NF, 1800.0, 200.0, 20.0), want)


def test_first_order_response():
    want = [1.0 / math.sqrt(1.0 + (2.0 * PI * f / 100.0) ** 2) for f in NF]
    _close(sp.sonic_response(NF, 0.01, 0.1, 3.0)[0], want)
    t = sp.Transfer.ones()
    sp.analyzer_low_pass(t, NF, 0.01, 0.1, 0.0, 0.0, 3.0)
    _close(t.lp_dirga, want)


def test_sonic_line_averaging():
    want = []
    for f in NF:
        fp = f * abs(0.1 / 3.0)
        e = math.exp(-2.0 * PI * fp)
        want.append((2.0 / (PI * fp)) * (1.0 + e / 2.0 - 3.0 * (1.0 - e) / (4.0 * PI * fp)))
    x = 2.0 * PI * NF * (0.1 / 3.0)
    _close_cancelling(sp.sonic_response(NF, 0.01, 0.1, 3.0)[1], want, x)


def _analyzer(path: float, vsep: float, hsep: float) -> sp.Transfer:
    t = sp.Transfer.ones()
    sp.analyzer_low_pass(t, NF, 0.1, path, vsep, hsep, 3.0)
    return t


def test_analyzer_path_averaging():
    want = []
    for f in NF:
        fp = f * abs(0.025 / 3.0)
        x = 2.0 * PI * fp
        e = math.exp(-x)
        arg = (3.0 + e - 4.0 / x * (1.0 - e)) / x
        want.append(math.sqrt(arg) if arg >= 0.0 else math.nan)
    _close_cancelling(_analyzer(0.025, 0.0, 0.0).lp_wirga, want, 2.0 * PI * NF * (0.025 / 3.0))


@pytest.mark.parametrize("sep", [0.1, 0.15])
def test_sensor_separation(sep: float):
    want = [math.exp(-9.9 * (f * abs(sep / 3.0)) ** 1.5) for f in NF]
    _close(_analyzer(0.1, sep, 0.0).lp_sver, want)
    _close(_analyzer(0.1, 0.0, sep).lp_shor, want)


@pytest.mark.parametrize("flow", [1e-5, 2e-4])
def test_tube_attenuation(flow: float):
    """Laminar below a Reynolds number of 2300 (1e-5 m3 s-1 in a 4 mm tube), turbulent
    above (2e-4 m3 s-1)."""
    d, length, t_air, dc = 0.004, 1.5, 293.15, 1.381e-5
    tube = sp.TubeFlow(length, d, flow)
    velocity = flow / (PI * (d / 2.0) ** 2)
    re = velocity * d / sp.air_viscosity(t_air)
    if re < 2300.0:
        transit = length / velocity
        want = [math.exp(-transit * (PI * d / 2.0 * f) ** 2 / (6.0 * dc)) for f in NF]
    else:
        want = [math.exp((-80.0 * d / 2.0 * f**2 * re**-0.125 * length) / velocity**2) for f in NF]
    assert (re < 2300.0) == (flow < 1e-4)
    _close(sp.tube_low_pass(NF, tube, t_air, dc), want)


def _sinc(x: float) -> float:
    return math.nan if x == 0.0 else math.sin(PI * x) / (PI * x)


def test_li7550_block_averaging_and_zero_order_hold():
    tba = float(int(20.0 / 20.0 + 0.5)) / 20.0
    _close(np.sqrt(np.abs(sp.sinc(NF * tba))), [math.sqrt(abs(_sinc(f * tba))) for f in NF])
    _close(
        np.sqrt(np.abs(sp.sinc(NF / 60.0 / 2.0))),
        [math.sqrt(abs(_sinc(f / 60.0 / 2.0))) for f in NF],
    )


def _stable(nf, kf, zl):
    ac = 0.284 * ((1.0 + 6.4 * zl) ** 0.75)
    bc = 2.34 * (ac ** (-1.1))
    au = 0.124 * ((1.0 + 7.9 * zl) ** 0.75)
    bu = 2.34 * (au ** (-1.1))
    return (
        [k / (n * (ac + bc * k**2.1)) for n, k in zip(nf, kf, strict=True)],
        [k / (n * (au + bu * k**2.1)) for n, k in zip(nf, kf, strict=True)],
    )


def _unstable(nf, kf):
    scalar, momentum = [], []
    for n, k in zip(nf, kf, strict=True):
        scalar.append(
            12.92 * k / (n * (1.0 + 26.7 * k) ** 1.375)
            if k < 0.54
            else 4.378 * k / (n * (1.0 + 3.8 * k) ** 2.4)
        )
        momentum.append(
            20.78 * k / (n * (1.0 + 31.0 * k) ** 1.575)
            if k < 0.24
            else 12.66 * k / (n * (1.0 + 9.6 * k) ** 2.4)
        )
    return scalar, momentum


def test_stable_model_cospectra():
    got = sp.model_cospectra(NF, NF * 2.0, 0.3)
    for g, w in zip(got, _stable(NF, NF * 2.0, 0.3), strict=True):
        _close(g, w)


@pytest.mark.parametrize(
    ("nf", "kf"),
    [
        (NF, NF * 2.0),
        # Both sides of the 0.24 and 0.54 branch boundaries.
        (np.array([0.01, 0.02, 0.05, 0.1, 0.2]), np.array([0.1, 0.23, 0.25, 0.53, 0.55])),
    ],
)
def test_unstable_model_cospectra(nf, kf):
    for g, w in zip(sp.model_cospectra(nf, kf, -0.5), _unstable(nf, kf), strict=True):
        _close(g, w)


def _factor(cosp, bp, nf) -> float:
    ideal = filtered = 0.0
    for k in range(len(nf) - 1):
        if (
            nf[k] > 1.0 / 5000.0
            and nf[k + 1] < 100.0
            and not math.isnan(cosp[k])
            and not math.isnan(bp[k])
        ):
            df = nf[k + 1] - nf[k]
            ideal += cosp[k] * df
            filtered += bp[k] * cosp[k] * df
    return ideal / filtered if filtered != 0.0 else math.nan


def test_correction_factor_of_a_flat_transfer():
    cosp = np.asarray(_stable(NF, NF * 2.0, 0.1)[0])
    bp = np.full(500, 0.9)
    assert sp.correction_factor(cosp, NF, bp) == pytest.approx(
        _factor(cosp, bp, NF), rel=1e-12, abs=1e-15
    )


def test_correction_factor_of_a_first_order_response():
    cosp = np.asarray(_unstable(NF, NF * 1.5)[0])
    bp = np.array([1.0 / math.sqrt(1.0 + (2.0 * PI * f / 20.0) ** 2) for f in NF])
    assert sp.correction_factor(cosp, NF, bp) == pytest.approx(
        _factor(cosp, bp, NF), rel=1e-12, abs=1e-15
    )


def test_correction_factor_without_transfer_is_nan():
    assert math.isnan(sp.correction_factor(np.ones(500), NF, np.zeros(500)))
