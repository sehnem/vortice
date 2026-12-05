# SPDX-License-Identifier: AGPL-3.0-or-later
"""Magnetic declination from the International Geomagnetic Reference Field, 14th
generation (IAGA 2024; Alken et al. 2021 for the method), plan 04, STN-9.

The coefficients ship as published (`data/igrf14coeffs.txt`, the IAGA file of Schmidt
semi-normalised Gauss coefficients, nT, epochs 1900-2025 and the 2025-30 secular
variation). Between epochs the coefficients are linear in time; after 2025 they follow
the secular variation. The model is valid from 1900.0 to 2030.0; outside it a site
must declare its declination.

The site's geodetic position (WGS84) is taken to geocentric coordinates, the field is
synthesised from the spherical-harmonic expansion, and its north and east components
are rotated back to the geodetic frame: D = atan2(Y, X).
"""

from __future__ import annotations

import math
from datetime import datetime
from functools import cache
from pathlib import Path

import numpy as np

_FILE = Path(__file__).parent / "data" / "igrf14coeffs.txt"
_A_REF = 6371.2  # km, the model's reference radius
_WGS84_A, _WGS84_B = 6378.137, 6356.752  # km
FIRST, LAST = 1900.0, 2030.0


@cache
def _coefficients() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """(epochs, g[epoch, n, m], h[epoch, n, m], (g_sv, h_sv) stacked, max degree)."""
    epochs: list[float] = []
    rows: list[tuple[str, int, int, list[float]]] = []
    for line in _FILE.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if parts[0] == "g/h":
            epochs = [float(x) for x in parts[3:-1]]
            continue
        if parts[0] not in ("g", "h"):
            continue
        rows.append((parts[0], int(parts[1]), int(parts[2]), [float(x) for x in parts[3:]]))
    nmax = max(n for _, n, _, _ in rows)
    ne = len(epochs)
    g = np.zeros((ne, nmax + 1, nmax + 1))
    h = np.zeros((ne, nmax + 1, nmax + 1))
    sv = np.zeros((2, nmax + 1, nmax + 1))
    for kind, n, m, vals in rows:
        target = g if kind == "g" else h
        target[:, n, m] = vals[:ne]
        sv[0 if kind == "g" else 1, n, m] = vals[ne]
    return np.array(epochs), g, h, sv, nmax


def decimal_year(t: datetime) -> float:
    start = datetime(t.year, 1, 1)
    length = (datetime(t.year + 1, 1, 1) - start).total_seconds()
    return t.year + (t.replace(tzinfo=None) - start).total_seconds() / length


def _at(year: float) -> tuple[np.ndarray, np.ndarray, int]:
    if not FIRST <= year <= LAST:
        raise ValueError(
            f"IGRF-14 covers {FIRST:.0f}-{LAST:.0f}; declare the site's "
            "magnetic_declination_deg for this date"
        )
    epochs, g, h, sv, nmax = _coefficients()
    if year >= epochs[-1]:
        dt = year - epochs[-1]
        return g[-1] + sv[0] * dt, h[-1] + sv[1] * dt, nmax
    i = int(np.searchsorted(epochs, year, side="right")) - 1
    f = (year - epochs[i]) / (epochs[i + 1] - epochs[i])
    return g[i] + f * (g[i + 1] - g[i]), h[i] + f * (h[i + 1] - h[i]), nmax


def field(lat_deg: float, lon_deg: float, alt_km: float, year: float) -> tuple[float, float, float]:
    """(X north, Y east, Z down) in nT, geodetic frame."""
    g, h, nmax = _at(year)
    # Geodetic → geocentric (radius r, colatitude via cos/sin), as in the IAGA code.
    colat = math.radians(90.0 - lat_deg)
    ct, st = math.cos(colat), math.sin(colat)
    a2, b2 = _WGS84_A**2, _WGS84_B**2
    one, two = a2 * st * st, b2 * ct * ct
    three = one + two
    rho = math.sqrt(three)
    r = math.sqrt(alt_km * (alt_km + 2.0 * rho) + (a2 * one + b2 * two) / three)
    cd = (alt_km + rho) / r
    sd = (a2 - b2) / rho * ct * st / r
    c, s = ct * cd - st * sd, st * cd + ct * sd
    phi = math.radians(lon_deg)
    # Schmidt semi-normalised associated Legendre functions and their θ derivatives.
    p = np.zeros((nmax + 1, nmax + 1))
    dp = np.zeros((nmax + 1, nmax + 1))
    p[0, 0] = 1.0
    for n in range(1, nmax + 1):
        if n == 1:
            p[1, 1], dp[1, 1] = s, c
        else:
            k = math.sqrt((2.0 * n - 1.0) / (2.0 * n))
            p[n, n] = k * s * p[n - 1, n - 1]
            dp[n, n] = k * (c * p[n - 1, n - 1] + s * dp[n - 1, n - 1])
        for m in range(n):
            k1 = math.sqrt((n - 1.0) ** 2 - m * m) if n - 1 >= m else 0.0
            den = math.sqrt(n * n - m * m)
            prev2 = p[n - 2, m] if n >= 2 else 0.0
            dprev2 = dp[n - 2, m] if n >= 2 else 0.0
            p[n, m] = ((2.0 * n - 1.0) * c * p[n - 1, m] - k1 * prev2) / den
            dp[n, m] = ((2.0 * n - 1.0) * (-s * p[n - 1, m] + c * dp[n - 1, m]) - k1 * dprev2) / den
    br = bt = bp = 0.0
    ratio = _A_REF / r
    for n in range(1, nmax + 1):
        rn = ratio ** (n + 2)
        for m in range(n + 1):
            cm, sm = math.cos(m * phi), math.sin(m * phi)
            gh = g[n, m] * cm + h[n, m] * sm
            br += (n + 1) * rn * gh * p[n, m]
            bt -= rn * gh * dp[n, m]
            bp += rn * m * (g[n, m] * sm - h[n, m] * cm) * p[n, m]
    bp = bp / s if s > 1e-12 else 0.0
    x, y, z = -bt, bp, -br
    # Back to the geodetic frame.
    return x * cd + z * sd, y, z * cd - x * sd


def declination_deg(lat_deg: float, lon_deg: float, alt_m: float, t: datetime) -> float:
    """Magnetic declination, degrees east of true north."""
    x, y, _z = field(lat_deg, lon_deg, alt_m / 1000.0, decimal_year(t))
    return math.degrees(math.atan2(y, x))
