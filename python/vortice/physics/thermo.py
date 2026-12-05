# SPDX-License-Identifier: AGPL-3.0-or-later
"""Air and water-vapour thermodynamics of a period (plan 09, FLX-2..FLX-4).

Constants are the reference's, including the float32-rounded molar mass of water
(D3 replaces it after parity).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

RD = 287.04  # J kg-1 K-1, dry air
RW = 461.5  # J kg-1 K-1, water vapour
RU = 8.314  # J mol-1 K-1
MW_H2O = float(np.float64(np.float32(18.02e-3)))  # kg mol-1, float32-rounded (D3)
MW_H2O_EXACT = 18.02e-3


def mw_h2o() -> float:
    """The water molar mass: float32-rounded as the reference has it, exact in
    compensated numerics (master plan D3)."""
    from ..numerics import compensated

    return MW_H2O_EXACT if compensated() else MW_H2O


RH_MAX = 130.0
ALPHA = 0.51  # Ts = T (1 + 0.51 q)


@dataclass
class Ambient:
    """The period's air state; names follow the quantities reported."""

    Ta: float = math.nan
    Va: float = math.nan
    Vd: float = math.nan
    RhoCp: float = math.nan
    lambda_: float = math.nan
    sigma: float = math.nan
    us: float = math.nan
    WS: float = math.nan
    L: float = math.nan
    zL: float = math.nan
    Ts: float = math.nan
    Bowen: float = math.nan
    MWS: float = math.nan
    es: float = math.nan
    e: float = math.nan
    VPD: float = math.nan
    Td: float = math.nan
    p_d: float = math.nan
    Q: float = math.nan
    Tmap: float = math.nan
    Tcell: float = math.nan
    Pcell: float = math.nan
    alpha: float = math.nan


@dataclass
class Densities:
    d: float = math.nan  # dry air, kg m-3
    a: float = math.nan  # moist air
    w: float = math.nan  # water vapour


@dataclass
class GasMeans:
    """Per gas variable: molar density (d), mole fraction (chi), mixing ratio (r)."""

    d: dict[str, float] = field(default_factory=dict)
    chi: dict[str, float] = field(default_factory=dict)
    r: dict[str, float] = field(default_factory=dict)


def _cpd(t: float) -> float:
    return 1005.0 + (t - 273.15 + 23.12) ** 2 / 3364.0


def _es(t: float) -> float:
    return (math.exp(77.345 + 0.0057 * t - 7235.0 / t)) / (t**8.2)


def _dew_point(e: float) -> float:
    lt = math.log(e * 1e-3 / 0.611)
    return (240.97 * lt / (17.502 - lt)) + 273.15


def gas_means(
    mean: dict[str, float],
    quantity: dict[str, str | None],
    species: dict[str, str],
    va: dict[str, float],
) -> GasMeans:
    """Mean molar density, mole fraction and mixing ratio of each gas from its
    measured quantity, with the molar volume where it is measured (`va` per gas: the
    ambient one for an open path, the cell's for a closed path)."""
    g = GasMeans()
    h2o = next((v for v, s in species.items() if s == "h2o"), None)
    for v in species:
        g.d[v] = g.chi[v] = g.r[v] = math.nan
    if h2o is not None:
        m, q, vw = mean[h2o], quantity[h2o], va[h2o]
        if q == "mixing_ratio":
            g.r[h2o] = m
            g.chi[h2o] = m / (1.0 + m / 1e3)
            g.d[h2o] = g.chi[h2o] / vw if vw > 0.0 else math.nan
        elif q == "mole_fraction":
            g.chi[h2o] = m
            g.r[h2o] = m / (1.0 - m / 1e3)
            g.d[h2o] = g.chi[h2o] / vw if vw > 0.0 else math.nan
        elif q == "molar_density":
            g.d[h2o] = m
            if vw > 0.0:
                g.chi[h2o] = m * vw
                g.r[h2o] = g.chi[h2o] / (1.0 - g.chi[h2o] / 1e3)
    chi_w = g.chi[h2o] if h2o is not None else math.nan
    r_w = g.r[h2o] if h2o is not None else math.nan
    for v, sp in species.items():
        if v == h2o:
            continue
        m, q, vg = mean[v], quantity[v], va[v]
        if q == "mixing_ratio":
            g.r[v] = m
            g.chi[v] = m / (1.0 + r_w * 1e-3) if not math.isnan(r_w) else m
            g.d[v] = g.chi[v] / vg * 1e-3 if vg > 0.0 else math.nan
        elif q == "mole_fraction":
            g.chi[v] = m
            g.r[v] = g.chi[v] / (1.0 - chi_w * 1e-3) if not math.isnan(chi_w) else m
            g.d[v] = g.chi[v] / vg * 1e-3 if vg > 0.0 else math.nan
        elif q == "molar_density":
            g.d[v] = m
            if vg > 0.0:
                g.chi[v] = m * vg * 1e3
                g.r[v] = g.chi[v] / (1.0 - chi_w * 1e-3) if not math.isnan(chi_w) else g.chi[v]
        del sp
    return g


@dataclass
class FluxParams:
    ambient: Ambient
    rho: Densities
    rh: float


def flux_parameters(
    t: float,
    pr: float,
    va: float,
    chi_h2o: float,
    ts_mean: float,
    air_t_measured: bool,
) -> FluxParams:
    """Vapour pressure, densities, heat capacity and latent heat of the period, from
    the ambient T and P and the period's H2O mole fraction (plan 09, FLX-4)."""
    a = Ambient(Va=va, alpha=ALPHA)
    rho = Densities()
    a.es = _es(t) if t > 0.0 else math.nan
    rh = math.nan
    rho.w = (chi_h2o / va) * mw_h2o() * 1e-3 if chi_h2o > 0.0 and va > 0.0 else math.nan
    if t > 0.0 and rho.w >= 0.0:
        a.e = rho.w * RW * t
        if a.es > 0.0:
            rh = a.e * 1e2 / a.es
            a.VPD = a.es - a.e
        else:
            rh, a.VPD = 0.0, 0.0
    else:
        a.e = a.es = rh = a.VPD = math.nan
    rh, a.VPD = _clamp(rh, a.VPD)
    a.Td = _dew_point(a.e) if a.e > 0.0 else math.nan
    if pr > 0.0:
        a.p_d = pr - a.e if a.e > 0.0 else pr
    a.Vd = (pr * a.Va) / a.p_d if a.p_d > 0.0 else math.nan
    rho.d = a.p_d / (RD * t) if t > 0.0 else math.nan
    cpd = _cpd(t)
    if rho.d > 0.0:
        rho.a = rho.d + rho.w if rho.w >= 0.0 else rho.d
    a.Q = rho.w / rho.a if rho.a > 0.0 and rho.w >= 0.0 else math.nan
    if air_t_measured:
        a.Ta = t
        a.Tmap = a.Ta / ts_mean if ts_mean > 0.0 else math.nan
    else:
        if a.Q > 0.0 and ts_mean > 0.0:
            a.Ta = ts_mean / (1.0 + a.alpha * a.Q)
            a.Tmap = a.Ta / ts_mean
        else:
            a.Ta, a.Tmap = ts_mean, 1.0
        if a.Ta > 0.0:
            a.es = _es(a.Ta)
            if rho.w >= 0.0:
                a.e = rho.w * RW * a.Ta
                rh = a.e * 1e2 / a.es
                a.VPD = a.es - a.e
                rh, a.VPD = _clamp(rh, a.VPD)
                a.Td = _dew_point(a.e)
                a.p_d = pr - a.e
                a.Vd = (pr * a.Va) / a.p_d if a.p_d > 0.0 else math.nan
                rho.d = a.p_d / (RD * a.Ta)
                rho.a = rho.d + rho.w
                cpd = _cpd(a.Ta)
                a.Q = rho.w / rho.a
                if a.Q > 0.0 and ts_mean > 0.0:
                    a.Ta = ts_mean / (1.0 + a.alpha * a.Q)
                    a.Tmap = a.Ta / ts_mean
                else:
                    a.Ta, a.Tmap = ts_mean, 1.0
            else:
                a.e = rh = a.Q = a.Td = math.nan
                a.p_d = pr
                a.Vd = (pr * a.Va) / a.p_d if a.p_d != 0.0 else math.nan
                rho.d = a.p_d / (RD * a.Ta)
                rho.a = rho.d
                cpd = _cpd(a.Ta)
                a.Ta, a.Tmap = ts_mean, 1.0
    # Heat capacity of water vapour as a function of RH and T (the reference's form).
    cpv = (
        1859.0
        + 0.13 * rh
        + (0.193 + 5.6e-3 * rh) * (a.Ta - 273.15)
        + (1e-3 + 5e-5 * rh) * (a.Ta - 273.15) ** 2
    )
    if rho.d > 0.0 and rho.w >= 0.0:
        a.RhoCp = cpv * rho.w + cpd * rho.d
    elif rho.d > 0.0:
        a.RhoCp = cpd * rho.d
    a.lambda_ = (3147.5 - 2.37 * a.Ta) * 1e3 if a.Ta > 0.0 else math.nan
    a.sigma = rho.w / rho.d if rho.d > 0.0 and rho.w > 0.0 else math.nan
    return FluxParams(a, rho, rh)


def _clamp(rh: float, vpd: float) -> tuple[float, float]:
    if math.isnan(rh) or rh < 0.0 or rh > RH_MAX:
        return math.nan, math.nan
    if rh > 100.0:
        return 100.0, 0.0
    return rh, vpd
