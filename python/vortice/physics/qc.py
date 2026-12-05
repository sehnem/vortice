# SPDX-License-Identifier: AGPL-3.0-or-later
"""Quality flags (plan 11, QC-1..QC-3): steady state (Foken & Wichura 1996), integral
turbulence characteristics (Foken et al. 2004, Thomas & Foken 2002), and the flag
schemes of Mauder & Foken (2004), Foken (2003) and Göckede et al. (2006)."""

from __future__ import annotations

import bisect
import math

NO_DATA = -9999
_BOUNDS = [16, 31, 51, 76, 101, 251, 501, 1001]
_FOKEN = [
    [0] * 10,
    [0, 1, 1, 5, 5, 5, 7, 8, 8, 9],
    [0, 2, 2, 5, 5, 5, 7, 8, 8, 9],
    [0, 4, 4, 5, 5, 5, 7, 8, 8, 9],
    [0, 4, 4, 5, 5, 5, 7, 8, 8, 9],
    [0, 6, 6, 6, 6, 6, 7, 8, 8, 9],
    [0, 7, 7, 7, 7, 7, 7, 8, 8, 9],
    [0, 8, 8, 8, 8, 8, 8, 8, 8, 9],
    [0, 8, 8, 8, 8, 8, 8, 8, 8, 9],
    [0, 9, 9, 9, 9, 9, 9, 9, 9, 9],
]
_GOECKEDE = [
    [0] * 10,
    [0, 1, 1, 2, 2, 5, 5, 5, 5, 5],
    [0, 1, 1, 2, 2, 5, 5, 5, 5, 5],
    [0, 5, 5, 3, 3, 4, 4, 5, 5, 5],
    [0, 5, 5, 3, 3, 4, 4, 5, 5, 5],
    *([[0, 5, 5, 5, 5, 5, 5, 5, 5, 5]] * 5),
]


def partial_flag(diff: int | None) -> int:
    """Class 1..9 of a relative difference in percent (Foken 2004, Table 4.3)."""
    if diff is None or diff < 0:
        return NO_DATA
    return bisect.bisect_right(_BOUNDS, diff) + 1


def overall_flag(scheme: str, st: int, dt: int) -> int:
    if scheme == "mauder_foken_04":
        if st == NO_DATA or dt == NO_DATA:
            return 2
        if 1 <= st <= 2 and 1 <= dt <= 2:
            return 0
        return 1 if 1 <= st <= 5 and 1 <= dt <= 5 else 2
    if scheme == "foken_03":
        return 9 if st == NO_DATA or dt == NO_DATA else _FOKEN[st][dt]
    if scheme == "goeckede_06":
        return 5 if st == NO_DATA or dt == NO_DATA else _GOECKEDE[st][dt]
    raise NotImplementedError(f"QC scheme {scheme!r}: plan 11")


def percent_difference(glb: float, sub: float) -> int | None:
    """|(glb − sub)/glb| in percent, truncated; None when undefined."""
    if math.isnan(glb) or glb == 0.0 or math.isnan(sub):
        return None
    dev = abs((glb - sub) * 100.0 / glb)
    return int(dev) if dev < 2147483648.0 else None


def itc_differences(
    zl: float,
    ustar: float,
    ts_scale: float,
    cov_uu: float,
    cov_ww: float,
    cov_tt: float,
    latitude: float,
) -> dict[str, int | None]:
    """Measured vs modelled σ/u* (σ/T* for temperature), in percent."""
    omg = 2.0 * math.pi / (24.0 * 60.0 * 60.0)
    fcor = abs(2.0 * omg * math.sin(latitude * math.pi / 180.0))
    if not math.isnan(zl) and zl < -0.2:
        sw = 1.3 * (1.0 - 2.0 * zl) ** (1.0 / 3.0)
        su = 4.15 * abs(zl) ** (1.0 / 8.0)
    elif not math.isnan(zl) and zl > -0.2:
        ratio = fcor * 1.0 / ustar if (not math.isnan(ustar) and ustar > 0.0) else 0.0
        if ratio > 0.0:
            sw = 0.21 * math.log(ratio) + 3.1
            su = 0.44 * math.log(ratio) + 6.3
        else:
            sw = su = math.nan
    else:
        sw = su = math.nan
    if not math.isnan(zl) and zl < -1.0:
        st = abs(zl) ** (-1.0 / 3.0)
    elif not math.isnan(zl) and -1.0 <= zl < -0.0625:
        st = abs(zl) ** (-1.0 / 4.0)
    elif not math.isnan(zl) and -0.0625 <= zl < 0.02:
        st = 0.5 * (abs(zl) ** (-0.5))
    elif not math.isnan(zl) and zl > 0.02:
        st = 1.4 * abs(zl) ** (-1.0 / 4.0)
    else:
        st = math.nan
    mu = (
        math.sqrt(cov_uu) / ustar
        if not math.isnan(ustar) and ustar != 0.0 and not math.isnan(cov_uu)
        else math.nan
    )
    mw = (
        math.sqrt(cov_ww) / ustar
        if not math.isnan(ustar) and ustar != 0.0 and not math.isnan(cov_ww)
        else math.nan
    )
    mt = (
        abs(math.sqrt(cov_tt) / ts_scale)
        if not math.isnan(ts_scale) and ts_scale != 0.0 and not math.isnan(cov_tt)
        else math.nan
    )

    def d(model: float, meas: float) -> int | None:
        if math.isnan(model) or model == 0.0 or math.isnan(meas):
            return None
        return int(abs((model - meas) / model) * 100.0)

    return {"u": d(su, mu), "w": d(sw, mw), "ts": d(st, mt)}
