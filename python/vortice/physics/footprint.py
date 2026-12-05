# SPDX-License-Identifier: AGPL-3.0-or-later
"""One-dimensional flux footprints (plan 11, QC-6a): Kljun et al. (2004) with the
Kormann & Meixner (2001) fallback, and Hsieh et al. (2000). Distances in m: peak,
offset (1 %) and the 10-90 % cumulative distances."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_K = 0.41
_KJ_USTAR_MIN = 0.2
_KJ_ZL = (-200.0, 1.0)
_LEVELS = (
    (0.01, "offset"),
    (0.1, "x10"),
    (0.3, "x30"),
    (0.5, "x50"),
    (0.7, "x70"),
    (0.8, "x80"),
    (0.9, "x90"),
)
# L'(R) of Kljun et al. (2004), Fig. A1 (b = 3.70), indexed by percent.
_L: tuple[float, ...] = (
    0.0,
    0.302,
    0.368,
    0.414,
    0.45,
    0.482,
    0.51,
    0.536,
    0.56,
    0.579999,
    0.601999,
    0.621999,
    0.639999,
    0.657998,
    0.675998,
    0.691998,
    0.709998,
    0.725998,
    0.741997,
    0.755997,
    0.771997,
    0.785997,
    0.801997,
    0.815996,
    0.829996,
    0.843996,
    0.857996,
    0.871996,
    0.885995,
    0.899995,
    0.911995,
    0.925995,
    0.939995,
    0.953995,
    0.965994,
    0.979994,
    0.993994,
    1.005994,
    1.019994,
    1.033994,
    1.045993,
    1.059993,
    1.073993,
    1.085993,
    1.099993,
    1.113993,
    1.127992,
    1.141992,
    1.155992,
    1.169992,
    1.183992,
    1.197991,
    1.211991,
    1.225991,
    1.239991,
    1.253991,
    1.269991,
    1.28399,
    1.29999,
    1.31599,
    1.32999,
    1.34599,
    1.361989,
    1.379989,
    1.395989,
    1.411989,
    1.429989,
    1.447988,
    1.465988,
    1.483988,
    1.501988,
    1.521987,
    1.539987,
    1.559987,
    1.581987,
    1.601986,
    1.623986,
    1.647986,
    1.669985,
    1.693985,
    1.719985,
    1.745984,
    1.773984,
    1.801984,
    1.831983,
    1.863983,
    1.895983,
    1.931982,
    1.969982,
    2.009982,
    2.053984,
    2.101986,
    2.153988,
    2.211991,
    2.279994,
    2.355998,
)


@dataclass
class Footprint:
    model: str = "none"
    peak: float = math.nan
    offset: float = math.nan
    x10: float = math.nan
    x30: float = math.nan
    x50: float = math.nan
    x70: float = math.nan
    x80: float = math.nan
    x90: float = math.nan


def kljun_04(std_w: float, ustar: float, zl: float, zm: float, z0: float) -> Footprint:
    res = Footprint("kljun_04")
    if zm < 1.0 or z0 <= 0.0:
        return res
    c = 4.277 * (3.418 - math.log(z0))
    d = 1.685 * (3.418 - math.log(z0))
    if math.isnan(std_w) or ustar < _KJ_USTAR_MIN or zl < _KJ_ZL[0] or zl > _KJ_ZL[1]:
        return res
    f = (std_w / ustar) ** (-0.8)
    res.peak = (c - d) * zm * f
    for pct, name in (
        (1, "offset"),
        (10, "x10"),
        (30, "x30"),
        (50, "x50"),
        (70, "x70"),
        (80, "x80"),
        (90, "x90"),
    ):
        setattr(res, name, (_L[pct] * c - d) * zm * f)
    return res


def _crossings(res: Footprint, xs: np.ndarray, cumulative: np.ndarray) -> None:
    for level, name in _LEVELS:
        i = int(np.searchsorted(cumulative, level, side="left"))
        if i >= len(xs):
            break
        setattr(res, name, float(xs[i]))


def kormann_meixner_01(ustar: float, zl: float, ws: float, zm: float) -> Footprint:
    res = Footprint("kormann_meixner_01")
    if zl > 0.0:
        phi_m = 1.0 + 5.0 * zl
        phi_c = phi_m
        n = 1.0 / phi_m
    else:
        phi_m = (1.0 - 16.0 * zl) ** (-0.25)
        phi_c = (1.0 - 16.0 * zl) ** (-0.5)
        n = (1.0 - 24.0 * zl) / (1.0 - 16.0 * zl)
    key = _K * ustar * zm / (phi_c * zm**n)
    m = ustar * phi_m / (_K * ws)
    uu = ws / zm**m
    r = 2.0 + m - n
    mmu = (1.0 + m) / r
    zeta = uu * zm**r / (r**2 * key)
    g = math.gamma(mmu)
    xs = np.arange(1, 10001, dtype=np.float64) * 1.0
    terms = 1.0 * (zeta**mmu * np.exp(-zeta / xs) / (xs ** (1.0 + mmu) * g))
    _crossings(res, xs, np.cumsum(terms))
    res.peak = zeta / (1.0 + mmu)
    return res


def hsieh_00(mo_length: float, zm: float, z0: float) -> Footprint:
    res = Footprint("hsieh_00")
    zu = zm * (math.log(zm / z0) - 1.0 + z0 / zm)
    zl = zu / mo_length
    if abs(zl) < 0.04:
        dd, pp = 0.97, 1.0
    elif zl < 0.0:
        dd, pp = 0.28, 0.59
    else:
        dd, pp = 2.44, 1.33
    vk2 = _K**2
    al = abs(mo_length)
    xs = np.arange(1, 10001, dtype=np.float64) * 5.0
    _crossings(res, xs, np.exp(-(dd * zu**pp * al ** (1.0 - pp) / (vk2 * xs))))
    res.peak = dd * zu**pp * al ** (1.0 - pp) / (2.0 * vk2)
    return res


# Kljun et al. (2015) crosswind-integrated footprint, F(X) = a (X - d)^b exp(-c / (X - d)).
_FFP_A, _FFP_B, _FFP_C, _FFP_D = 1.4524, -1.9914, 1.4622, 0.1359
_FFP_K = 0.4  # the von Karman constant the parameterization was fitted with
_OMEGA = 7.2921e-5  # Earth's rotation, rad s-1


def boundary_layer_height(mo_length: float, ustar: float, latitude_deg: float) -> float:
    """Stable: Nieuwstadt (1981), h = L/3.8 (-1 + sqrt(1 + 2.28 u* / (f L))); else
    1000 m."""
    f = 2.0 * _OMEGA * math.sin(math.radians(abs(latitude_deg)))
    if mo_length > 0.0 and f > 0.0 and ustar > 0.0:
        return mo_length / 3.8 * (-1.0 + math.sqrt(1.0 + 2.28 * ustar / (f * mo_length)))
    return 1000.0


def kljun_15(ustar: float, mo_length: float, ws: float, zm: float, h: float) -> Footprint:
    """Kljun et al. (2015) FFP distances from the crosswind-integrated footprint: the
    peak at X* = -c/b + d and the distance R of the flux comes from at X* = -c/ln R +
    d, with X* = (x / zm)(1 - zm/h) / (k u / u*), u the mean wind. Outside the
    parameterization's range (u* < 0.1 m/s, zm/L < -15.5, zm above 0.8 h) nothing."""
    res = Footprint("kljun_15")
    if (
        any(math.isnan(v) for v in (ustar, mo_length, ws, zm, h))
        or ustar < 0.1
        or ws <= 0.0
        or zm <= 0.0
        or zm / mo_length < -15.5
        or zm > 0.8 * h
    ):
        return res
    scale = zm * _FFP_K * ws / ustar / (1.0 - zm / h)
    res.peak = (-_FFP_C / _FFP_B + _FFP_D) * scale
    for pct, name in (
        (1, "offset"),
        (10, "x10"),
        (30, "x30"),
        (50, "x50"),
        (70, "x70"),
        (80, "x80"),
        (90, "x90"),
    ):
        res_x = (-_FFP_C / math.log(pct / 100.0) + _FFP_D) * scale
        setattr(res, name, res_x)
    return res


def footprint(
    model: str,
    var_w: float,
    ustar: float,
    zl: float,
    ws: float,
    mo_length: float,
    height: float,
    d: float,
    z0: float,
    strict: bool = False,
    h: float | None = None,
    latitude_deg: float = 0.0,
) -> Footprint:
    """The configured model; Kljun 2004 outside its validity falls back to Kormann &
    Meixner 2001, or gives nothing when `strict`."""
    if model == "none":
        return Footprint()
    active = model
    if model == "kljun_04" and (
        math.isnan(var_w)
        or math.isnan(ustar)
        or math.isnan(zl)
        or var_w <= 0.0
        or ustar < _KJ_USTAR_MIN
        or zl < _KJ_ZL[0]
        or zl > _KJ_ZL[1]
        or height < 1.0
    ):
        if strict:
            return Footprint("kljun_04")
        active = "kormann_meixner_01"
    std_w = math.sqrt(var_w) if var_w >= 0.0 else math.nan
    zm = height - d
    if active == "kljun_04":
        return kljun_04(std_w, ustar, zl, zm, z0)
    if active == "kormann_meixner_01":
        return kormann_meixner_01(ustar, zl, ws, zm)
    if active == "hsieh_00":
        return hsieh_00(mo_length, zm, z0)
    if active == "kljun_15":
        hh = h if h is not None else boundary_layer_height(mo_length, ustar, latitude_deg)
        return kljun_15(ustar, mo_length, ws, zm, hh)
    raise NotImplementedError(f"footprint model {model!r}: plan 11")
