# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sonic corrections after screening (plan 08): the cross-wind correction of the sonic
temperature (Liu et al. 2001; COR-2) and the angle-of-attack calibration of Gill
sonics with the WindMaster w gain (Nakai et al. 2006; Nakai & Shimoyama 2012; COR-3)."""

from __future__ import annotations

import numpy as np

from .. import _core
from ..data.roles import Role
from ..engine.state import PeriodState


def _rows(state: PeriodState, *roles: Role) -> list[int]:
    s, f = state.settings, state.frame
    return [f.row(next(i for i in s.sample_ids if s.variables[i].role is r)) for r in roles]


def cross_wind(state: PeriodState) -> PeriodState:
    """Sonic temperature plus (Uₙ + Vₙ + Wₙ)/1209 with each path's normal wind
    Xₙ = A·u² + B·v² + C·u·v (Liu et al. 2001)."""
    coef = state.settings.sonic.cross_wind
    if coef is None:
        return state
    a, b, c = coef
    u, v, ts = _rows(state, Role.WIND_U, Role.WIND_V, Role.SONIC_TEMPERATURE)
    data = state.frame.data.copy()
    x, y, t = data[u], data[v], data[ts]
    valid = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(t)
    un = a[0] * x * x + b[0] * y * y + c[0] * x * y
    vn = a[1] * x * x + b[1] * y * y + c[1] * x * y
    wn = a[2] * x * x + b[2] * y * y + c[2] * x * y
    data[ts] = np.where(valid, t + (un + vn + wn) / 1209.0, t)
    return state.evolve(frame=state.frame.with_data(data))


def angle_of_attack(state: PeriodState) -> PeriodState:
    """The angle-of-attack calibration, then the WindMaster gain on w for a unit whose
    firmware leaves it out (the 2012 calibration takes w without the gain)."""
    sc = state.settings.sonic
    if sc.angle_of_attack == "none" and sc.w_boost != "apply":
        return state
    rows = _rows(state, Role.WIND_U, Role.WIND_V, Role.WIND_W)
    data = state.frame.data.copy()
    if sc.angle_of_attack != "none":
        uvw = np.ascontiguousarray(data[rows])
        data[rows] = _core.angle_of_attack(uvw, sc.angle_of_attack, sc.w_boost == "remove")
    if sc.w_boost == "apply":
        data[rows[2]] = _core.w_boost(np.ascontiguousarray(data[rows[2]]))
    return state.evolve(frame=state.frame.with_data(data))


_TS_RANGE = (220.0, 340.0)


def fast_temperature_substitution(state: PeriodState) -> PeriodState:
    """A period whose sonic temperature averages outside [220, 340] K (or is missing)
    takes the fast thermocouple's samples instead, when those average strictly inside
    (220, 340) K (plan 08, COR-6).
    The raw statistics keep the sonic's own."""
    s, f = state.settings, state.frame
    fast = next(
        (v for v, i in s.variables.items() if i.role is Role.FAST_TEMPERATURE and f.has(v)), None
    )
    ts = next((v for v in s.sample_ids if s.variables[v].role is Role.SONIC_TEMPERATURE), None)
    if fast is None or ts is None:
        return state
    st = state.raw_stats
    if st is None:
        return state
    ts_mean = float(dict(zip(st.ids, st.mean, strict=True)).get(ts, np.nan))
    # Implausible: below 220 K, above 340 K, or missing; the limits themselves pass.
    if _TS_RANGE[0] <= ts_mean <= _TS_RANGE[1]:
        return state
    x = f.col(fast)
    real = x[~f.padding]
    ok = real[~np.isnan(real)]
    if ok.size == 0 or not (_TS_RANGE[0] < float(ok.mean()) < _TS_RANGE[1]):
        return state
    data = f.data.copy()
    data[f.row(ts)] = x
    return state.evolve(
        frame=f.with_data(data),
        products={**state.products, "sonic_temperature_source": fast},
    )
