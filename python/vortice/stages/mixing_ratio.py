# SPDX-License-Identifier: AGPL-3.0-or-later
"""Point-by-point mixing ratios of a closed path (plan 08, COR-7): each sample of the
analyzer's gases converted with its own cell's molar volume and water vapour, before
the rotation, so the covariances need no density terms (Ibrom et al. 2007)."""

from __future__ import annotations

import numpy as np

from ..config.processing import Processing
from ..data.roles import Role
from ..engine.state import PeriodState

_RU = 8.314


def mixing_ratio(state: PeriodState, config: Processing) -> PeriodState:
    """Mole fractions and molar densities of a closed-path analyzer to mixing ratios,
    sample by sample (`wpl = "point_by_point"`). Densities need the analyzer's own cell
    temperature and pressure; without them they stay as they are."""
    if config.processing.wpl != "point_by_point":
        return state
    s, f = state.settings, state.frame
    removed = state.products.get("removed", {})
    gases = [v for v in s.sample_ids if s.variables[v].role is Role.GAS and v not in removed]
    h2o = next((v for v in gases if s.variables[v].species == "h2o"), None)
    if h2o is None or s.path_type.get(h2o) != "closed":
        return state
    pos = s.variables[h2o].position

    def at(role: Role) -> str | None:
        return next(
            (
                i
                for i in s.sample_ids
                if s.variables[i].role is role and s.variables[i].position == pos
            ),
            None,
        )

    data = f.data.copy()
    tc, pi = at(Role.CELL_TEMPERATURE), at(Role.CELL_PRESSURE)
    n = f.n
    if tc is not None and pi is not None and pi not in removed:
        t, p = data[f.row(tc)], data[f.row(pi)]
        with np.errstate(invalid="ignore"):
            va = np.where((p > 0.0) & (t > 0.0), _RU * t / p, np.nan)
    else:
        va = np.full(n, np.nan)
    have_va = not np.all(np.isnan(va))
    quantities = dict(state.products.get("quantities", {}))
    q_w = state.quantity(h2o)
    w = data[f.row(h2o)].copy()
    if q_w == "mixing_ratio":
        mf = np.where(~np.isnan(w), w / (1.0 + w / 1e3), np.nan)
    elif q_w == "mole_fraction":
        mf = w.copy()
    elif q_w == "molar_density":
        mf = np.where(~np.isnan(va) & ~np.isnan(w), w * va, np.nan)
    else:
        mf = np.full(n, np.nan)
    r = f.row(h2o)
    if q_w == "mole_fraction":
        data[r] = np.where(~np.isnan(mf), w / (1.0 - mf * 1e-3), np.nan)
        quantities[h2o] = "mixing_ratio"
    elif q_w == "molar_density" and have_va:
        data[r] = np.where(~np.isnan(va) & ~np.isnan(mf), w * va / (1.0 - mf * 1e-3), np.nan)
        quantities[h2o] = "mixing_ratio"
    for v in gases:
        if v == h2o or s.variables[v].position != pos:
            continue
        q, r = state.quantity(v), f.row(v)
        x = data[r]
        if q == "mole_fraction":
            data[r] = np.where(~np.isnan(mf) & ~np.isnan(x), x / (1.0 - mf * 1e-3), np.nan)
            quantities[v] = "mixing_ratio"
        elif q == "molar_density" and have_va:
            ok = ~np.isnan(va) & ~np.isnan(mf) & ~np.isnan(x)
            data[r] = np.where(ok, x * va * 1e3 / (1.0 - mf * 1e-3), np.nan)
            quantities[v] = "mixing_ratio"
    return state.evolve(
        frame=f.with_data(data), products={**state.products, "quantities": quantities}
    )
