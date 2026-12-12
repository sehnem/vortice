# SPDX-License-Identifier: AGPL-3.0-or-later
"""Station series: canopy height, LAI, d, z0 (plan 04, STN-5).

The station holds measured points; the processing chooses how to fill the time
between them:

- `step`: the last point holds;
- `linear`: straight lines between points;
- `pchip`: monotone piecewise cubic through every point, never beyond its neighbours
  (Fritsch & Carlson 1980);
- `logistic`: h0 + (hmax − h0) / (1 + exp(−k (t − tm))) fitted per season (at least
  four points; the RMS residual is reported);
- `thermal_time`: growth between two points spread in proportion to growing degree
  days, ((Tmax + Tmin)/2 − Tbase) per day, at least 0 (McMaster & Wilhelm 1997), with
  the base temperature of the season's crop.

No method crosses a season boundary (cutting, grazing changes, tillage, burning,
land-cover change, and the planting and harvest dates of `station.canopy`). Before a
season's first point its value holds, after its last point the last value does (origin
`extrapolated`); a season without a point takes the configured default (origin
`default`) or has no value.
"""

from __future__ import annotations

import csv
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

_DAY = 86400.0


@dataclass(frozen=True)
class SeriesPoints:
    times: list[datetime]
    values: list[float]

    def at(self, t: datetime, method: str = "step") -> float:
        """The value at `t` without seasons (one season spanning every point)."""
        return SeriesModel(self, [], method).value(t)[0]


def read_points(path: Path) -> SeriesPoints:
    with path.open(newline="") as f:
        rows = sorted(
            (datetime.fromisoformat(r["at"]), float(r["value"])) for r in csv.DictReader(f)
        )
    return SeriesPoints([r[0] for r in rows], [r[1] for r in rows])


def _seconds(t: datetime) -> float:
    return (t - datetime(1970, 1, 1)).total_seconds()


def pchip(x: np.ndarray, y: np.ndarray, xi: float) -> float:
    """Fritsch & Carlson (1980) monotone piecewise cubic Hermite interpolation."""
    n = len(x)
    if n == 1:
        return float(y[0])
    h = np.diff(x)
    delta = np.diff(y) / h
    d = np.zeros(n)
    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] > 0.0:
            w1, w2 = 2.0 * h[k] + h[k - 1], h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
    # One-sided three-point ends, kept shape-preserving.
    for end in (0, n - 1):
        if n == 2:
            d[end] = delta[0]
            continue
        h0, h1 = (h[0], h[1]) if end == 0 else (h[-1], h[-2])
        d0, d1 = (delta[0], delta[1]) if end == 0 else (delta[-1], delta[-2])
        v = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(v) != np.sign(d0):
            v = 0.0
        elif np.sign(d0) != np.sign(d1) and abs(v) > abs(3.0 * d0):
            v = 3.0 * d0
        d[end] = v
    k = min(max(int(np.searchsorted(x, xi, side="right")) - 1, 0), n - 2)
    t = (xi - x[k]) / h[k]
    h00 = (1 + 2 * t) * (1 - t) ** 2
    h10 = t * (1 - t) ** 2
    h01 = t * t * (3 - 2 * t)
    h11 = t * t * (t - 1)
    return float(h00 * y[k] + h10 * h[k] * d[k] + h01 * y[k + 1] + h11 * h[k] * d[k + 1])


@dataclass(frozen=True)
class LogisticFit:
    h0: float
    hmax: float
    k: float  # per day
    tm: float  # seconds since the epoch
    rms: float

    def __call__(self, t: float) -> float:
        z = -self.k * (t - self.tm) / _DAY
        return self.h0 + (self.hmax - self.h0) / (1.0 + math.exp(min(z, 700.0)))


def fit_logistic(x: np.ndarray, y: np.ndarray) -> LogisticFit:
    """Least squares: for given (k, tm) the curve is linear in h0 and hmax − h0, so
    those are solved exactly while (k, tm) are searched on a grid, then refined."""
    if len(x) < 4:
        raise ValueError("a logistic series needs at least four points per season")
    span = (x[-1] - x[0]) / _DAY or 1.0

    def solve(k: float, tm: float) -> tuple[float, float, float]:
        s = 1.0 / (1.0 + np.exp(np.minimum(-k * (x - tm) / _DAY, 700.0)))
        a = np.stack([np.ones_like(s), s], axis=1)
        coef, *_ = np.linalg.lstsq(a, y, rcond=None)
        r = float(np.sqrt(np.mean((a @ coef - y) ** 2)))
        return float(coef[0]), float(coef[1]), r

    best = (math.inf, 0.0, 0.0)
    ks = np.geomspace(0.5 / span, 50.0 / span, 40)
    tms = np.linspace(x[0] - 0.25 * span * _DAY, x[-1] + 0.25 * span * _DAY, 60)
    for k in ks:
        for tm in tms:
            r = solve(k, tm)[2]
            if r < best[0]:
                best = (r, k, tm)
    _, k, tm = best
    step_k, step_t = k * 0.5, (tms[1] - tms[0])
    for _ in range(60):
        improved = False
        for dk, dt in ((step_k, 0), (-step_k, 0), (0, step_t), (0, -step_t)):
            kk, tt = k + dk, tm + dt
            if kk <= 0:
                continue
            r = solve(kk, tt)[2]
            if r < best[0]:
                best, k, tm, improved = (r, kk, tt), kk, tt, True
        if not improved:
            step_k, step_t = step_k / 2.0, step_t / 2.0
    h0, amp, rms = solve(k, tm)
    return LogisticFit(h0, h0 + amp, k, tm, rms)


@dataclass
class SeriesModel:
    """A series with its method, cut into seasons."""

    points: SeriesPoints
    boundaries: list[datetime]  # season starts, ascending
    method: str = "step"
    default: float | None = None
    crops: dict[datetime, str | None] = field(default_factory=dict)  # season start → crop
    base_temperature_c: dict[str, float] = field(default_factory=dict)
    daily_t: dict[date, tuple[float, float]] = field(default_factory=dict)  # (Tmin, Tmax) °C
    crop: str | None = None  # the crop of every season without one in `crops`
    _fits: dict[int, LogisticFit] = field(default_factory=dict)

    def _season(self, t: datetime) -> tuple[int, datetime | None, datetime | None]:
        i = bisect_right(self.boundaries, t)
        lo = self.boundaries[i - 1] if i > 0 else None
        hi = self.boundaries[i] if i < len(self.boundaries) else None
        return i, lo, hi

    def fit_rms(self, t: datetime) -> float | None:
        """The RMS residual of the logistic fit of `t`'s season, once fitted."""
        fit = self._fits.get(self._season(t)[0])
        return None if fit is None else fit.rms

    def value(self, t: datetime) -> tuple[float, str]:
        """(value, origin) at `t`."""
        i, lo, hi = self._season(t)
        times = self.points.times
        a = bisect_left(times, lo) if lo is not None else 0
        b = bisect_left(times, hi) if hi is not None else len(times)
        if a >= b:
            if self.default is not None:
                return self.default, "default"
            return math.nan, "missing"
        ts = times[a:b]
        vs = self.points.values[a:b]
        m = self.method
        if m == "logistic":
            # The curve is not through its points: it is the value from the season's
            # first point to its last, and its ends hold outside them.
            if i not in self._fits:
                x = np.array([_seconds(u) for u in ts])
                self._fits[i] = fit_logistic(x, np.array(vs))
            inside = ts[0] <= t <= ts[-1]
            u = min(max(t, ts[0]), ts[-1])
            return self._fits[i](_seconds(u)), (
                "interpolated:logistic" if inside else "extrapolated"
            )
        if t < ts[0]:
            return vs[0], "extrapolated"
        if t >= ts[-1]:
            return vs[-1], "point" if t == ts[-1] else "extrapolated"
        j = bisect_right(ts, t) - 1
        if ts[j] == t:
            return vs[j], "point"
        if m == "step":
            return vs[j], "interpolated:step"
        if m == "linear":
            f = (t - ts[j]) / (ts[j + 1] - ts[j])
            return vs[j] + f * (vs[j + 1] - vs[j]), "interpolated:linear"
        if m == "pchip":
            x = np.array([_seconds(u) for u in ts])
            return pchip(x, np.array(vs), _seconds(t)), "interpolated:pchip"
        if m == "thermal_time":
            crop = self.crops.get(lo, self.crop) if lo is not None else self.crop
            if crop is None or crop not in self.base_temperature_c:
                raise ValueError(
                    f"thermal_time needs a base temperature for the season's crop ({crop!r})"
                )
            base = self.base_temperature_c[crop]
            done = self._gdd(ts[j], t, base)
            total = self._gdd(ts[j], ts[j + 1], base)
            # No degree days between the points (cold or no record): time shares it.
            f = done / total if total > 0.0 else (t - ts[j]) / (ts[j + 1] - ts[j])
            return vs[j] + f * (vs[j + 1] - vs[j]), "interpolated:thermal_time"
        raise ValueError(f"unknown series method {m!r}")

    def _gdd(self, t0: datetime, t1: datetime, base: float) -> float:
        """Growing degree days from t0 to t1, fractions of days pro rata."""
        if not self.daily_t:
            raise ValueError("thermal_time needs an air-temperature biomet record")
        total = 0.0
        day = t0.date()
        while datetime.combine(day, datetime.min.time()) < t1:
            start = max(t0, datetime.combine(day, datetime.min.time()))
            end = min(t1, datetime.combine(day + timedelta(days=1), datetime.min.time()))
            tmin, tmax = self.daily_t.get(day, (math.nan, math.nan))
            if not math.isnan(tmin):
                share = (end - start).total_seconds() / _DAY
                total += max(0.0, (tmax + tmin) / 2.0 - base) * share
            day += timedelta(days=1)
        return total
