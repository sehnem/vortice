# SPDX-License-Identifier: AGPL-3.0-or-later
"""Analytic spectral correction factors (plan 10): Moncrieff et al. (1997) model
cospectra and transfer functions, the high-pass function of block averaging, and the
factor as the ratio of the ideal to the filtered integrated cospectrum.

Every array expression keeps the reference's operand order so the factors are
bit-identical in `sequential` numerics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PI_REF = 3.14159265358979323846
_NSECONDS = 7200
_NFREQ = 500


def frequencies() -> np.ndarray:
    nf = np.empty(_NFREQ, dtype=np.float64)
    nf[0] = 1.0 / float(_NSECONDS)
    i = np.arange(1, _NFREQ, dtype=np.float64)
    nf[1:] = np.exp(np.log(nf[0]) + (np.log(10.0) - np.log(nf[0])) / _NFREQ * (i + 1.0))
    return nf


def model_cospectra(nf: np.ndarray, kf: np.ndarray, zl: float) -> tuple[np.ndarray, np.ndarray]:
    """(scalar, momentum) normalized cospectra of Moncrieff et al. (1997)."""
    if zl > 0.0:
        ac = 0.284 * (1.0 + 6.4 * zl) ** 0.75
        bc = 2.34 * ac**-1.1
        scalar = kf / (nf * (ac + bc * kf**2.1))
        au = 0.124 * (1.0 + 7.9 * zl) ** 0.75
        bu = 2.34 * au**-1.1
        momentum = kf / (nf * (au + bu * kf**2.1))
    else:
        scalar = np.where(
            kf < 0.54,
            12.92 * kf / (nf * (1.0 + 26.7 * kf) ** 1.375),
            4.378 * kf / (nf * (1.0 + 3.8 * kf) ** 2.4),
        )
        momentum = np.where(
            kf < 0.24,
            20.78 * kf / (nf * (1.0 + 31.0 * kf) ** 1.575),
            12.66 * kf / (nf * (1.0 + 9.6 * kf) ** 2.4),
        )
    return scalar, momentum


@dataclass
class Transfer:
    """The transfer functions of one variable; unset ones are 1."""

    hp: np.ndarray
    lp_dirga: np.ndarray
    lp_dsonic: np.ndarray
    lp_wirga: np.ndarray
    lp_wsonic: np.ndarray
    lp_sver: np.ndarray
    lp_shor: np.ndarray
    lp_t: np.ndarray
    lp_ba_sonic: np.ndarray
    lp_ba_irga: np.ndarray
    lp_zoh_sonic: np.ndarray

    @classmethod
    def ones(cls) -> Transfer:
        o = np.ones(_NFREQ)
        return cls(*(o.copy() for _ in range(11)))


def band_pass(a: Transfer, b: Transfer) -> np.ndarray:
    """Product of both variables' transfer functions, in the reference's order."""
    one = np.ones(_NFREQ)
    return (
        a.lp_dirga
        * b.lp_dirga
        * a.lp_dsonic
        * b.lp_dsonic
        * a.lp_wirga
        * b.lp_wirga
        * a.lp_wsonic
        * b.lp_wsonic
        * a.lp_sver
        * b.lp_sver
        * a.lp_shor
        * b.lp_shor
        * a.lp_t
        * b.lp_t
        * a.lp_ba_sonic
        * b.lp_ba_sonic
        * a.lp_ba_irga
        * b.lp_ba_irga
        * a.lp_zoh_sonic
        * b.lp_zoh_sonic
        * a.hp
        * b.hp
        * one
        * one
    )


def high_pass(
    method: str, nf: np.ndarray, averaging_s: float, time_constant_s: float, freq_hz: float
) -> np.ndarray:
    """High-pass transfer function of the detrending (Moncrieff et al. 2004, sect. 7.3.2):
    block average and linear detrend over the period, running mean and exponential
    average from their recursive filter (Rannik & Vesala 1999)."""
    if method in ("block_average", "linear"):
        phase = PI_REF * nf * averaging_s
        hp = 1.0 - (np.sin(phase) ** 2) / (phase**2)
        if method == "linear":
            pl = PI_REF * nf * time_constant_s
            hp = hp - 3.0 * ((np.sin(pl) / pl - np.cos(pl)) ** 2) / (pl**2)
        return hp
    eta = math.exp(-1.0 / freq_hz / time_constant_s)
    tau = eta / (freq_hz * (1.0 - eta))
    phase = 2.0 * PI_REF * nf * tau
    return (phase**2) / (1.0 + (phase**2) / eta)


def sonic_low_pass(t: Transfer, nf: np.ndarray, tau: float, path: float, ws: float) -> None:
    """Sonic time response and line averaging (Moore 1986)."""
    t.lp_dsonic, t.lp_wsonic = sonic_response(nf, tau, path, ws)


def sonic_response(
    nf: np.ndarray, tau: float, path: float, ws: float
) -> tuple[np.ndarray, np.ndarray]:
    """(time response, line averaging) of a sonic channel (Moore 1986)."""
    freq = 1.0 / tau
    fp = nf * abs(path / ws)
    dynamic = 1.0 / np.sqrt(1.0 + (2.0 * PI_REF * nf / freq) ** 2)
    return dynamic, (2.0 / (PI_REF * fp)) * (
        1.0
        + np.exp(-2.0 * PI_REF * fp) / 2.0
        - 3.0 * (1.0 - np.exp(-2.0 * PI_REF * fp)) / (4.0 * PI_REF * fp)
    )


# Molecular diffusivities in air, m2 s-1, for the laminar tube attenuation.
DIFFUSIVITY = {"co2": 1.381e-5, "h2o": 2.178e-5, "ch4": 1.952e-5, "n2o": 1.436e-5}


@dataclass(frozen=True)
class TubeFlow:
    """A closed path's intake tube: length and inner diameter (m), flow (m3 s-1)."""

    length_m: float
    diameter_m: float
    flow_m3_s: float


def air_viscosity(t_air: float) -> float:
    """Kinematic viscosity of air (m2 s-1) at t_air (K), cubic fit."""
    return (-1.1555e-14 * t_air**3) + (9.5728e-11 * t_air**2) + (3.7604e-8 * t_air) - 3.4484e-6


def tube_low_pass(nf: np.ndarray, tube: TubeFlow, t_air: float, diffusivity: float) -> np.ndarray:
    """Attenuation of a scalar along the intake tube: laminar flow (Lenschow & Raupach
    1991) below a Reynolds number of 2300, turbulent flow (Massman 1991) above."""
    d, length = tube.diameter_m, tube.length_m
    velocity = tube.flow_m3_s / (PI_REF * (d / 2.0) ** 2)
    transit = length / velocity
    re = velocity * d / air_viscosity(t_air)
    if re < 2300.0:
        denom = 6.0 * diffusivity
        if denom == 0.0:
            return np.full_like(nf, np.nan)
        return np.exp(-transit * (PI_REF * d / 2.0 * nf) ** 2 / denom)
    return np.exp((-80.0 * d / 2.0 * (nf**2) * (re**-0.125) * length) / (velocity**2))


def analyzer_low_pass(
    t: Transfer,
    nf: np.ndarray,
    tau: float,
    path: float,
    vsep: float,
    hsep: float,
    ws: float,
    tube: TubeFlow | None = None,
    t_air: float = math.nan,
    diffusivity: float = 0.0,
) -> None:
    """Analyzer response, path averaging and sensor separation (Moore 1986), and a
    closed path's tube attenuation."""
    freq = 1.0 / tau
    fp = nf * abs(path / ws)
    fv = nf * abs(vsep / ws)
    fh = nf * abs(hsep / ws)
    t.lp_t = np.ones(_NFREQ) if tube is None else tube_low_pass(nf, tube, t_air, diffusivity)
    t.lp_dirga = 1.0 / np.sqrt(1.0 + (2.0 * PI_REF * nf / freq) ** 2)
    arg = (
        3.0
        + np.exp(-2.0 * PI_REF * fp)
        - 4.0 / (2.0 * PI_REF * fp) * (1.0 - np.exp(-2.0 * PI_REF * fp))
    ) / (2.0 * PI_REF * fp)
    t.lp_wirga = np.where(arg >= 0.0, np.sqrt(np.maximum(arg, 0.0)), np.nan)
    t.lp_sver = np.exp(-9.9 * fv**1.5)
    t.lp_shor = np.exp(-9.9 * fh**1.5)


def correction_factor(cosp: np.ndarray, nf: np.ndarray, bp: np.ndarray) -> float:
    """∫ C(f) df / ∫ T(f) C(f) df over the frequency grid (NumPy sums)."""
    if np.all(np.isnan(cosp)):
        return math.nan
    df = np.diff(nf)
    ok = (nf[:-1] > 1.0 / 5000.0) & (nf[1:] < 100.0) & ~np.isnan(cosp[:-1]) & ~np.isnan(bp[:-1])
    ideal = float(np.sum(cosp[:-1][ok] * df[ok]))
    filtered = float(np.sum(bp[:-1][ok] * cosp[:-1][ok] * df[ok]))
    return ideal / filtered if filtered != 0.0 else math.nan


def low_frequency_grid(nseconds: int = 4 * 60 * 60) -> np.ndarray:
    """Linear grid of the low-frequency-only factor: 1/T … 2.5 Hz in steps of 1/T."""
    nfreq = (5 * nseconds) // 2
    return np.arange(1, nfreq + 1, dtype=np.float64) / float(nseconds)


LI7500_FAMILY = frozenset({"li7500", "li7500a", "li7500rs", "li7500ds"})


@dataclass(frozen=True)
class MassmanAnalyzer:
    """What Massman's equivalent time constants need of a gas analyzer."""

    path_vertical_m: float
    path_horizontal_m: float
    lateral_separation_m: float
    li7500_family: bool
    tube: TubeFlow | None = None
    species: str = "co2"


# Massman (2000) tube attenuation λ against the tube's Reynolds number, per gas.
_MASSMAN_RE = (
    2300, 2500, 2600, 2800, 3000, 3400, 4000, 5000, 6000, 7000, 8000, 9000, 10000,
    11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000, 30000,
    40000, 60000, 80000, 100000,
)  # fmt: skip
_MASSMAN_LAMBDA_CO2 = (
    24.39, 12.21, 10.33, 8.13, 6.83, 5.3, 4.05, 2.97, 2.37, 1.99, 1.71, 1.51, 1.36,
    1.23, 1.13, 1.04, 0.97, 0.91, 0.86, 0.81, 0.77, 0.73, 0.7, 0.49, 0.39, 0.3, 0.25,
    0.22,
)  # fmt: skip
_MASSMAN_LAMBDA = {
    "co2": _MASSMAN_LAMBDA_CO2,
    "h2o": (
        14.03, 8.22, 7.17, 5.89, 5.09, 4.1, 3.25, 2.47, 2.02, 1.72, 1.5, 1.34, 1.21, 1.11,
        1.02, 0.95, 0.89, 0.83, 0.79, 0.75, 0.71, 0.68, 0.65, 0.47, 0.38, 0.29, 0.24, 0.21,
    ),
    "ch4": (
        14.73, 8.52, 7.42, 6.07, 5.23, 4.2, 3.32, 2.52, 2.05, 1.74, 1.52, 1.35, 1.22, 1.12,
        1.03, 0.96, 0.9, 0.84, 0.79, 0.75, 0.72, 0.68, 0.65, 0.47, 0.38, 0.29, 0.24, 0.22,
    ),
    "n2o": _MASSMAN_LAMBDA_CO2,
}  # fmt: skip


def massman_tube_lambda(re: float, species: str) -> float:
    """λ linearly interpolated in Reynolds number; NaN for laminar flow (Re < 2300);
    the last tabulated λ beyond the table."""
    if re < _MASSMAN_RE[0]:
        return math.nan
    lam = _MASSMAN_LAMBDA.get(species, _MASSMAN_LAMBDA_CO2)
    i = next((k for k in range(len(_MASSMAN_RE) - 1) if _MASSMAN_RE[k + 1] > re), None)
    if i is None:
        return float(lam[-1])
    r0, r1 = float(_MASSMAN_RE[i]), float(_MASSMAN_RE[i + 1])
    return (lam[i + 1] - lam[i]) / (r1 - r0) * (re - r0) + lam[i]


def massman_factors(
    ws: float,
    zl: float,
    z_d: float,
    averaging_s: float,
    detrend: str,
    detrend_time_constant_s: float,
    sonic_path_vertical_m: float,
    sonic_path_horizontal_m: float,
    analyzers: dict[str, MassmanAnalyzer],
    t_air: float = math.nan,
) -> dict[str, float]:
    """Massman (2000, 2001): every filter as an equivalent first-order time constant
    (Massman 2000, Table 1), combined in quadrature (eq. 9), and the closed-form
    attenuation of a model cospectrum (Massman 2001, Table 1) with the detrending and
    block-average high-pass filters. Keys: "u", "ts" and the analyzers' keys."""
    t_hla = sonic_path_horizontal_m / (2.8 * ws)
    t_vla = sonic_path_vertical_m / (5.7 * ws)
    t_la_scalar = sonic_path_vertical_m / (8.4 * ws)
    te: dict[str, float] = {}
    for key, a in analyzers.items():
        # Without a path length the volume-averaging term is undefined, and so is
        # the factor.
        if a.path_vertical_m == 0.0:
            continue
        t_lat = a.lateral_separation_m / (1.1 * ws)
        t_la = a.path_vertical_m / (4.0 * ws)
        t_va = (0.2 + 0.4 * a.path_horizontal_m / a.path_vertical_m) * (a.path_vertical_m / ws)
        # Analyzer bandwidth: only the LI-7500 family's is known.
        t_bw = 0.016 if a.li7500_family else 1e-10
        t_tube = 1e-10
        if a.tube is not None:
            velocity = a.tube.flow_m3_s / (PI_REF * (a.tube.diameter_m / 2.0) ** 2)
            re = velocity * a.tube.diameter_m / air_viscosity(t_air)
            lam = massman_tube_lambda(re, a.species)
            # Laminar flow has no tabulated λ: no tube attenuation.
            if not math.isnan(lam):
                ss = lam * a.tube.diameter_m / 2.0 * a.tube.length_m
                t_tube = math.sqrt(ss) / (0.83 * velocity) if ss >= 0.0 else math.nan
        te[key] = math.sqrt(t_la_scalar**2 + t_lat**2 + t_la**2 + t_va**2 + t_tube**2 + t_bw**2)
    te["ts"] = math.sqrt(t_hla**2 + t_vla**2)
    te["u"] = math.sqrt(t_hla**2 + t_vla**2)
    if detrend == "linear":
        t_det = averaging_s / 5.3
    elif detrend in ("running_mean", "exponential"):
        t_det = detrend_time_constant_s
    else:
        t_det = 1e10
    t_ba = averaging_s / 2.8
    # Normalized peak frequency (Massman 2000, eq. 7 and the text after it).
    if zl < 0.0:
        fx = 0.085 * ws / z_d
        alpha = 0.925
    else:
        fx = (2.0 - 1.915 / (1.0 + 0.5 * zl)) * ws / z_d
        alpha = 1.0
    a = (2.0 * PI_REF * fx * t_det) ** alpha
    b = (2.0 * PI_REF * fx * t_ba) ** alpha
    out: dict[str, float] = {}
    for key in ("u", "ts", *analyzers):
        if key not in te or math.isnan(te[key]):
            out[key] = math.nan
            continue
        p = (2.0 * PI_REF * fx * te[key]) ** alpha
        att = (
            (a * b / ((a + 1.0) * (b + 1.0)))
            * (a * b / ((a + p) * (b + p)))
            * (1.0 / (p + 1.0))
            * (1.0 + (p + 1.0) / (a + b))
        )
        out[key] = 1.0 / att if att != 0.0 else math.nan
    return out


def sinc(x: np.ndarray) -> np.ndarray:
    """sin(πx)/(πx), NaN at 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(x == 0.0, np.nan, np.sin(PI_REF * x) / (PI_REF * x))


def logger_corrects_li7550(firmware: str | None) -> bool:
    """LI-7550 firmware from 7.7.0 on removes its own block averaging and hold."""
    parts = (firmware or "").split(".")
    if len(parts) < 2:
        return False
    try:
        version = tuple(int(p) for p in parts[:3]) + (0,) * (3 - len(parts[:3]))
    except ValueError:
        return False
    return version >= (7, 7, 0)


def li7550_factors(
    nf: np.ndarray,
    scalar: np.ndarray,
    momentum: np.ndarray,
    freq_hz: float,
    sonic_output_rate_hz: int,
    block_average: bool,
    zero_order_hold: bool,
    gases: dict[str, bool],
) -> dict[str, float]:
    """The LI-7550's analog output stages: its block averaging (gas channels, and the
    sonic signal it re-samples for the gas cospectra) and the sonic's zero-order hold.
    `gases`: species → present. Keys "u", "ts" and the species."""
    n_ba = math.floor(20.0 / freq_hz + 0.5)
    t_ba = float(n_ba) / 20.0
    sonic = Transfer.ones()
    if zero_order_hold:
        sonic.lp_zoh_sonic = np.sqrt(np.abs(sinc(nf / float(sonic_output_rate_hz) / 2.0)))
    out = {
        "u": correction_factor(momentum, nf, band_pass(sonic, sonic)),
        "ts": correction_factor(scalar, nf, band_pass(sonic, sonic)),
    }
    w = Transfer.ones()
    w.lp_zoh_sonic = sonic.lp_zoh_sonic
    if block_average:
        w.lp_ba_sonic = np.sqrt(np.abs(sinc(nf * t_ba)))
    for sp, present in gases.items():
        if not present:
            continue
        g = Transfer.ones()
        if block_average and sp in ("co2", "h2o"):
            g.lp_ba_irga = np.sqrt(np.abs(sinc(nf * t_ba)))
        out[sp] = correction_factor(scalar, nf, band_pass(w, g))
    return out


# ── spectral output (SPC-9) ────────────────────────────────────────────────────

OUTPUT_BINS = 50


@dataclass(frozen=True)
class BinnedSpectra:
    """A period's spectra and cospectra with w, as f·S/σ² and f·Co/cov averaged in
    `OUTPUT_BINS` logarithmic bins of mean frequency `freq` (Hz, NaN when empty) holding
    `count` raw frequencies; `spectra` and `cospectra` are variables × bins, NaN for a
    variable without data or without variance (covariance)."""

    freq: np.ndarray
    count: np.ndarray
    spectra: np.ndarray
    cospectra: np.ndarray


def fft_length(n: int) -> int:
    """The largest power of two ≤ n (0 for n < 1)."""
    return 1 << (n.bit_length() - 1) if n >= 1 else 0


def binned_spectra(x: np.ndarray, w: int, fs: float, n_bins: int = OUTPUT_BINS) -> BinnedSpectra:
    """Spectra of the fluctuations `x` (variables × samples) and their cospectra with
    row `w`, from the first power-of-two samples, Hamming-tapered and scaled by the
    window's power so that each spectrum integrates to the variance and each
    cospectrum to the covariance. Gaps are linearly interpolated per variable; one
    with fewer than 64 values has no spectrum. The zero frequency is left out and the
    Nyquist term counted once; the bins span the lowest frequency to Nyquist."""
    n = fft_length(x.shape[1])
    nvar = x.shape[0]
    nan = np.full((nvar, n_bins), np.nan)
    if n < 64:
        return BinnedSpectra(np.full(n_bins, np.nan), np.zeros(n_bins, np.int64), nan, nan.copy())
    x = x[:, :n].copy()
    t = np.arange(n)
    present = np.zeros(nvar, bool)
    for j in range(nvar):
        ok = np.isfinite(x[j])
        if ok.sum() >= 64:
            present[j] = True
            if not ok.all():
                x[j, ~ok] = np.interp(t[~ok], t[ok], x[j, ok])
    x[~present] = 0.0
    x -= x.mean(axis=1, keepdims=True)
    window = np.hamming(n)
    spec = np.fft.rfft(x * window, axis=1)[:, 1:]
    scale = 2.0 / (fs * np.sum(window**2))
    auto = scale * np.abs(spec) ** 2
    cross = scale * (spec[w] * np.conj(spec)).real
    auto[:, -1] /= 2.0
    cross[:, -1] /= 2.0
    f = np.fft.rfftfreq(n, 1.0 / fs)[1:]
    edges = np.geomspace(f[0], f[-1], n_bins + 1)
    idx = np.clip(np.searchsorted(edges[1:], f, side="left"), 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    var = (x * x).mean(axis=1)
    cov = (x[w] * x).mean(axis=1)

    def binned(values: np.ndarray, norm: np.ndarray) -> np.ndarray:
        out = np.full((nvar, n_bins), np.nan)
        for j in np.flatnonzero(present & (norm != 0.0)):
            out[j] = np.bincount(idx, weights=f * values[j], minlength=n_bins) / norm[j]
        return out / count

    with np.errstate(invalid="ignore", divide="ignore"):
        freq = np.bincount(idx, weights=f, minlength=n_bins) / count
        spectra = binned(auto, var)
        cospectra = binned(cross, cov) if present[w] else nan.copy()
    return BinnedSpectra(freq, count, spectra, cospectra)
