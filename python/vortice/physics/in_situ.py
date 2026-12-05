# SPDX-License-Identifier: AGPL-3.0-or-later
"""In-situ high-frequency spectral corrections (plan 10): per-period spectra, the
spectral assessment that finds the gas analyzers' cut-off frequencies over a stretch of
data, and the factors that use them.

An analyzer and its sampling line act on the gas signal like a first-order low-pass
filter G(f) = 1/(1 + i f/fc): the gas spectrum is attenuated by |G|² = 1/(1 + (f/fc)²)
relative to the sonic temperature's, and the flux, the in-phase part of the
cospectrum, by Re(G), the same curve (Ibrom et al. 2007; Fratini et al. 2012). For
each gas, the spectra of periods with strong exchange are averaged into an ensemble,
with the sonic temperature's over the same periods, and f S_gas = A f S_T/(1 + (f/fc)²)
is fitted over the inertial subrange. Passive gases get one fc per class of months;
closed-path H2O one per class of relative humidity, ln fc then fitted as a quadratic
in RH (Ibrom et al. 2007). For the Ibrom et al. (2007) factor, each period's w'T'
covariance is degraded with first-order filters of known cut-offs and a u/(b + fc) + 1
is fitted to the ratios, in stable and unstable conditions separately.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

# Cut-offs (Hz) the w'T' covariance is degraded with, log-spaced over the range of
# analyzers' cut-offs.
DEGRADATION_CUTOFFS_HZ: tuple[float, ...] = (
    1.626, 0.614, 0.277, 0.133, 0.065, 0.032, 0.016, 0.008, 0.004,
)  # fmt: skip
SPECIES = ("co2", "h2o", "ch4", "n2o")


@dataclass(frozen=True)
class PeriodSpectra:
    """One period's spectra: per variable ("ts" and the species), the power spectral
    density over the variable's variance, averaged in exponentially spaced bins of mean
    frequency `freq` holding `count` raw frequencies; the w'T' covariance from the
    cospectrum and degraded at each of DEGRADATION_CUTOFFS_HZ; the full w'T'
    cospectrum (Hz, K m s-1 Hz-1) when kept."""

    freq: np.ndarray
    count: np.ndarray
    spectra: dict[str, np.ndarray]
    cov_wt: float
    cov_wt_degraded: tuple[float, ...]
    cospectrum: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)


def first_order_response(f: np.ndarray, fc: float) -> np.ndarray:
    """|G|² = Re(G) of a first-order low-pass filter of cut-off fc."""
    return 1.0 / (1.0 + (f / fc) ** 2)


def _contiguous(x: np.ndarray) -> np.ndarray | None:
    """Rows from the first to the last where every column is finite, the gaps between
    linearly interpolated; None with fewer than 64 rows."""
    ok = np.isfinite(x).all(axis=1)
    rows = np.flatnonzero(ok)
    if rows.size < 64:
        return None
    x = x[rows[0] : rows[-1] + 1].copy()
    t = np.arange(x.shape[0])
    for j in range(x.shape[1]):
        bad = ~np.isfinite(x[:, j])
        if bad.any():
            x[bad, j] = np.interp(t[bad], t[~bad], x[~bad, j])
    return x


def period_spectra(
    cols: np.ndarray,
    names: list[str],
    fs: float,
    averaging_s: float,
    n_bins: int,
    *,
    keep_cospectrum: bool = False,
) -> PeriodSpectra | None:
    """The spectra of a period's fluctuations `cols` (samples × [w, ts, gases…], named
    by `names` after w); None when too few records are left. Binned spectra are
    Hamming-tapered; the w'T' cospectrum is not, so that it integrates to the
    covariance."""
    x = _contiguous(cols)
    if x is None:
        return None
    x = x - x.mean(axis=0)
    n = x.shape[0]
    f = np.fft.rfftfreq(n, 1.0 / fs)[1:]
    window = np.hamming(n)
    tapered = np.fft.rfft(x * window[:, None], axis=0)[1:]
    psd = 2.0 * np.abs(tapered) ** 2 / (fs * np.sum(window**2))
    var = x.var(axis=0)
    edges = np.geomspace(1.0 / averaging_s, fs / 2.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, f, side="left") - 1, 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    spectra: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        freq = np.bincount(idx, weights=f, minlength=n_bins) / count
        for j, name in enumerate(names, start=1):
            if var[j] > 0.0:
                binned = np.bincount(idx, weights=psd[:, j], minlength=n_bins) / count
                spectra[name] = binned / var[j]
    raw = np.fft.rfft(x[:, :2], axis=0)[1:]
    co = 2.0 * (raw[:, 0] * np.conj(raw[:, 1])).real / (n * fs)
    if n % 2 == 0:
        co[-1] /= 2.0  # the Nyquist term appears once
    df = fs / n
    cov = float(np.sum(co) * df)
    degraded = tuple(
        float(np.sum(co * first_order_response(f, fc)) * df) for fc in DEGRADATION_CUTOFFS_HZ
    )
    return PeriodSpectra(freq, count, spectra, cov, degraded, (f, co) if keep_cospectrum else None)


# ── factors ────────────────────────────────────────────────────────────────────


def horst97_factor(fc: float, ws: float, zl: float, z_d: float) -> float:
    """Horst (1997): 1 + (2π n_m τ u/z)^α with τ = 1/(2π fc), the cospectral peak n_m
    and α set by stability."""
    if zl <= 0.0:
        n_m, alpha = 0.085, 7.0 / 8.0
    else:
        n_m, alpha = 2.0 - 1.915 / (1.0 + 0.5 * zl), 1.0
    return 1.0 + (n_m * ws / (z_d * fc)) ** alpha


def ibrom07_factor(fc: float, ws: float, a: float, b: float) -> float:
    """Ibrom et al. (2007): a u/(b + fc) + 1, a and b fitted to the site's own degraded
    w'T' covariances for the period's stability."""
    return a * ws / (b + fc) + 1.0


def ibrom_or_horst(fc: float, ws: float, zl: float, z_d: float, ibrom) -> float:
    """Ibrom et al. (2007) when its model was fitted, else Horst (1997)."""
    if ibrom is not None:
        return ibrom07_factor(fc, ws, *ibrom)
    return horst97_factor(fc, ws, zl, z_d)


def fratini12_factor(f: np.ndarray, model: np.ndarray, fc: float) -> float:
    """Fratini et al. (2012): the model cospectrum's integral over its integral
    attenuated by the gas's first-order response; NaN when either is not positive."""
    df = np.diff(f, append=f[-1] + (f[-1] - f[-2]))
    full = float(np.sum(model * df))
    attenuated = float(np.sum(model * first_order_response(f, fc) * df))
    if not attenuated > 0.0 or not full > 0.0:
        return math.nan
    return full / attenuated


def separation_factor(
    north: float,
    east: float,
    vertical: float,
    wind_dir_deg: float,
    zl: float,
    z_d: float,
    l_obukhov: float,
) -> float:
    """Horst & Lenschow (2009): the attenuation of a flux measured by a gas sensor
    displaced cross-wind and vertically from the sonic, as a correction factor;
    along-wind displacement is left to the time-lag compensation."""
    rad = math.radians(wind_dir_deg)
    from_n, from_e = math.cos(rad), math.sin(rad)
    cross = -north * from_e + east * from_n
    n_y = 0.15 if zl <= -0.05 else 2.43 - 2.28 / (1.01 + 0.2 * zl) ** 2
    factor = math.exp((2.0 * math.pi * n_y * abs(cross) / z_d) ** 1.2)
    if vertical != 0.0:
        if vertical > 0.0:
            n_z = 0.1 if zl <= 0.03 else 0.43 - 0.33 / (0.964 + 1.2 * zl) ** 2
            height = z_d
        else:
            height = z_d + vertical
            if not height > 0.0 or not math.isfinite(l_obukhov) or l_obukhov == 0.0:
                return factor
            zl_low = height / l_obukhov
            n_z = 0.013 if zl_low <= -0.03 else 0.3 - 0.287 / (1.051 + 1.7 * zl_low) ** 2
        factor *= math.exp(2.0 * math.pi * n_z * abs(vertical) / height)
    return factor


# ── the assessment ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SpectralSample:
    """One period's contribution: its spectra, and what decides whether they count.
    `flux`: level-0 fluxes, H and LE in W m-2 (keys "ts" and "h2o"), the other gases
    in µmol m-2 s-1; `qc`: their quality flags (0-2), same keys."""

    month: int
    rh: float
    wind_speed: float
    zl: float
    ustar: float
    flux: dict[str, float]
    qc: dict[str, int]
    spectra: PeriodSpectra


@dataclass(frozen=True)
class AssessmentParams:
    flux_range: dict[str, tuple[float, float]]
    ustar_range: tuple[float, float] = (0.2, 5.0)
    max_qc_flag: int = 1
    min_periods: int = 10
    fit_band: tuple[float, float] = (0.005, 2.0)
    noise_from_hz: float | None = None
    month_classes: tuple[int, ...] = (0,) * 12
    h2o_rh_classes: int = 10  # 0: H2O classed by month like the other gases
    nyquist_hz: float = 5.0


@dataclass(frozen=True)
class SpectralAssessment:
    """Per species, fc (Hz) per month class (None: no fit); closed-path H2O per RH
    class, with (a, b, c) of ln fc = a x² + b x + c, x = RH/100, over `h2o_rh_range`
    (%); the Ibrom (a, b) for unstable and stable conditions; per species the periods
    in its ensembles."""

    month_classes: tuple[int, ...]
    cutoffs: dict[str, tuple[float | None, ...]] = field(default_factory=dict)
    h2o_rh_cutoffs: tuple[float | None, ...] = ()
    h2o_rh_fit: tuple[float, float, float] | None = None
    h2o_rh_range: tuple[float, float] = (0.0, 100.0)
    ibrom_unstable: tuple[float, float] | None = None
    ibrom_stable: tuple[float, float] | None = None
    periods: dict[str, int] = field(default_factory=dict)

    def cutoff(self, species: str, month: int, rh: float) -> float | None:
        """The period's cut-off for a species, Hz; None when there is none."""
        if species == "h2o" and self.h2o_rh_fit is not None:
            if not math.isfinite(rh):
                return None
            x = min(max(rh, self.h2o_rh_range[0]), self.h2o_rh_range[1]) / 100.0
            fa, fb, fc = self.h2o_rh_fit
            return math.exp(fa * x * x + fb * x + fc)
        classes = self.cutoffs.get(species)
        if not classes:
            return None
        return classes[self.month_classes[month - 1]]

    def ibrom(self, zl: float) -> tuple[float, float] | None:
        return self.ibrom_stable if zl > 0.0 else self.ibrom_unstable

    def to_doc(self) -> dict:
        doc: dict = {"month_classes": list(self.month_classes)}
        for sp, classes in self.cutoffs.items():
            doc[sp] = {
                "periods": self.periods.get(sp, 0),
                "cutoff_hz": [math.nan if c is None else c for c in classes],
            }
        if self.h2o_rh_cutoffs:
            doc["h2o"] = {
                "periods": self.periods.get("h2o", 0),
                "rh_class_cutoff_hz": [math.nan if c is None else c for c in self.h2o_rh_cutoffs],
            }
            if self.h2o_rh_fit is not None:
                doc["h2o"]["ln_cutoff_vs_rh"] = list(self.h2o_rh_fit)
                doc["h2o"]["rh_range_pct"] = list(self.h2o_rh_range)
        for name, m in (
            ("ibrom_unstable", self.ibrom_unstable),
            ("ibrom_stable", self.ibrom_stable),
        ):
            if m is not None:
                doc[name] = {"a": m[0], "b": m[1]}
        return doc

    @classmethod
    def from_doc(cls, doc: dict) -> SpectralAssessment:

        def opt(values: list[float]) -> tuple[float | None, ...]:
            return tuple(None if math.isnan(v) else float(v) for v in values)

        def model(name: str) -> tuple[float, float] | None:
            m = doc.get(name)
            return None if m is None else (float(m["a"]), float(m["b"]))

        h2o = doc.get("h2o", {})
        fit = h2o.get("ln_cutoff_vs_rh")
        rng = h2o.get("rh_range_pct", [0.0, 100.0])
        return cls(
            month_classes=tuple(int(c) for c in doc["month_classes"]),
            cutoffs={
                sp: opt(doc[sp]["cutoff_hz"]) for sp in SPECIES if "cutoff_hz" in doc.get(sp, {})
            },
            h2o_rh_cutoffs=opt(h2o.get("rh_class_cutoff_hz", [])),
            h2o_rh_fit=None if fit is None else (float(fit[0]), float(fit[1]), float(fit[2])),
            h2o_rh_range=(float(rng[0]), float(rng[1])),
            ibrom_unstable=model("ibrom_unstable"),
            ibrom_stable=model("ibrom_stable"),
            periods={sp: int(doc[sp]["periods"]) for sp in SPECIES if sp in doc},
        )


def _minimize_log(cost: Callable[[float], float], lo: float, hi: float) -> float | None:
    """The x in [lo, hi] minimizing `cost`, searched over log x: a coarse grid, then
    golden-section refinement around its best point. None when the minimum is on a
    bound or the cost is never finite."""
    grid = np.geomspace(lo, hi, 121)
    costs = np.array([cost(float(x)) for x in grid])
    if not np.isfinite(costs).any():
        return None
    i = int(np.nanargmin(np.where(np.isfinite(costs), costs, np.inf)))
    if i in (0, len(grid) - 1):
        return None
    a, b = math.log(grid[i - 1]), math.log(grid[i + 1])
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = cost(math.exp(c)), cost(math.exp(d))
    for _ in range(60):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = cost(math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = cost(math.exp(d))
    return math.exp((a + b) / 2.0)


def fit_cutoff(
    f: np.ndarray, s_gas: np.ndarray, s_t: np.ndarray, weight: np.ndarray, nyquist: float
) -> tuple[float, float] | None:
    """(fc, A) of f S_gas = A f S_T/(1 + (f/fc)²), least squares weighted by the raw
    frequencies each bin holds; None without an interior optimum below Nyquist."""
    ok = np.isfinite(s_gas) & np.isfinite(s_t) & (weight > 0)
    if ok.sum() < 4:
        return None
    f, y, z, w = f[ok], f[ok] * s_gas[ok], f[ok] * s_t[ok], weight[ok]

    def gain(fc: float) -> float:
        g = z / (1.0 + (f / fc) ** 2)
        return float(np.sum(w * y * g) / np.sum(w * g * g))

    def cost(fc: float) -> float:
        g = z / (1.0 + (f / fc) ** 2)
        return float(np.sum(w * (y - gain(fc) * g) ** 2))

    fc = _minimize_log(cost, float(f.min()) / 10.0, nyquist)
    return None if fc is None else (fc, gain(fc))


def fit_rh_cutoff(rh_pct: Sequence[float], fc: Sequence[float | None]):
    """ln fc as a quadratic in RH/100 from four classes up, a line from two, a constant
    from one; with the RH range it was fitted on."""
    pairs = [(r, f) for r, f in zip(rh_pct, fc, strict=True) if f is not None and f > 0.0]
    if not pairs:
        return None
    x = np.array([r for r, _ in pairs]) / 100.0
    y = np.log(np.array([f for _, f in pairs]))
    deg = 2 if len(pairs) >= 4 else 1 if len(pairs) >= 2 else 0
    coef = np.polyfit(x, y, deg) if deg else np.array([float(y.mean())])
    a, b, c = (0.0,) * (3 - len(coef)) + tuple(float(v) for v in coef)
    return (a, b, c), (float(min(r for r, _ in pairs)), float(max(r for r, _ in pairs)))


def fit_ibrom_model(
    cov: np.ndarray, degraded: np.ndarray, ws: np.ndarray, cutoffs: Sequence[float]
) -> tuple[float, float] | None:
    """(a, b) of cov = (a u/(b + fc) + 1) cov_fc over every period and cut-off, least
    squares in covariance units; None without an interior optimum."""
    if cov.size == 0:
        return None
    fc = np.asarray(cutoffs, dtype=np.float64)[None, :]
    target = cov[:, None] - degraded

    def a_of(b: float) -> float:
        g = ws[:, None] * degraded / (b + fc)
        return float(np.sum(g * target) / np.sum(g * g))

    def cost(b: float) -> float:
        g = ws[:, None] * degraded / (b + fc)
        return float(np.sum((target - a_of(b) * g) ** 2))

    b = _minimize_log(cost, 1e-6, 10.0)
    return None if b is None else (a_of(b), b)


def _counts(s: SpectralSample, sp: str, p: AssessmentParams) -> bool:
    if sp not in s.spectra.spectra or "ts" not in s.spectra.spectra:
        return False
    if not p.ustar_range[0] < s.ustar < p.ustar_range[1]:
        return False
    for key in ("ts", sp):
        lo, hi = p.flux_range[key]
        if not lo < abs(s.flux.get(key, math.nan)) < hi:
            return False
        if s.qc.get(key, 2) > p.max_qc_flag:
            return False
    return True


def _ensemble_cutoff(members: list[SpectralSample], sp: str, p: AssessmentParams) -> float | None:
    if not members:
        return None
    s_gas = np.array([m.spectra.spectra[sp] for m in members])
    s_t = np.array([m.spectra.spectra["ts"] for m in members])
    both = np.isfinite(s_gas) & np.isfinite(s_t)
    n = both.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_gas = np.where(both, s_gas, 0.0).sum(axis=0) / n
        mean_t = np.where(both, s_t, 0.0).sum(axis=0) / n
        freqs = np.array([m.spectra.freq for m in members])
        has = np.isfinite(freqs)
        freq = np.where(has, freqs, 0.0).sum(axis=0) / has.sum(axis=0)
        count = np.mean(np.array([m.spectra.count for m in members]), axis=0)
    enough = n >= p.min_periods
    mean_gas[~enough] = np.nan
    mean_t[~enough] = np.nan
    if p.noise_from_hz is not None:
        high = enough & (freq >= p.noise_from_hz)
        if high.any():
            mean_gas = mean_gas - float(np.average(mean_gas[high], weights=count[high]))
    band = (freq > p.fit_band[0]) & (freq < p.fit_band[1])
    fit = fit_cutoff(freq, mean_gas, mean_t, np.where(band, count, 0.0), p.nyquist_hz)
    return None if fit is None else fit[0]


def assess(samples: Sequence[SpectralSample], p: AssessmentParams) -> SpectralAssessment:
    """The spectral assessment of the pass's samples."""
    n_month = max(p.month_classes) + 1
    cutoffs: dict[str, tuple[float | None, ...]] = {}
    periods: dict[str, int] = {}
    rh_cutoffs: tuple[float | None, ...] = ()
    rh_fit = None
    rh_range = (0.0, 100.0)
    for sp in SPECIES:
        members = [s for s in samples if _counts(s, sp, p)]
        periods[sp] = len(members)
        if sp == "h2o" and p.h2o_rh_classes > 0:
            n = p.h2o_rh_classes
            size = 100.0 / n
            by_class: list[list[SpectralSample]] = [[] for _ in range(n)]
            for s in members:
                if 0.0 <= s.rh <= 100.0:
                    by_class[min(int(s.rh / size), n - 1)].append(s)
            rh_cutoffs = tuple(_ensemble_cutoff(c, sp, p) for c in by_class)
            fitted = fit_rh_cutoff([(i + 0.5) * size for i in range(n)], rh_cutoffs)
            if fitted is not None:
                rh_fit, rh_range = fitted
            continue
        by_month: list[list[SpectralSample]] = [[] for _ in range(n_month)]
        for s in members:
            by_month[p.month_classes[s.month - 1]].append(s)
        cutoffs[sp] = tuple(_ensemble_cutoff(c, sp, p) for c in by_month)
    usable = []
    for s in samples:
        lo, hi = p.flux_range["ts"]
        if not (
            lo < abs(s.flux.get("ts", math.nan)) < hi
            and p.ustar_range[0] < s.ustar < p.ustar_range[1]
        ):
            continue
        degraded = np.array(s.spectra.cov_wt_degraded)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = s.spectra.cov_wt / degraded
        # The attenuation must grow as the cut-off falls.
        if np.isfinite(ratio).all() and ratio[0] >= 1.0 and np.all(np.diff(ratio) >= 0.0):
            usable.append(s)
    models: dict[str, tuple[float, float] | None] = {"unstable": None, "stable": None}
    for side in models:
        rows = [s for s in usable if (s.zl < 0.0 if side == "unstable" else s.zl > 0.0)]
        if len(rows) < p.min_periods:
            continue
        models[side] = fit_ibrom_model(
            np.array([s.spectra.cov_wt for s in rows]),
            np.array([s.spectra.cov_wt_degraded for s in rows]),
            np.array([s.wind_speed for s in rows]),
            DEGRADATION_CUTOFFS_HZ,
        )
    return SpectralAssessment(
        p.month_classes,
        cutoffs,
        rh_cutoffs,
        rh_fit,
        rh_range,
        models["unstable"],
        models["stable"],
        periods,
    )
