# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic periods for stage tests: a sonic (u, v, w, Ts) and four gases (co2,
h2o, ch4, n2o), each column given or absent."""

from __future__ import annotations

from datetime import datetime

import numpy as np

from vortice.data.roles import Role
from vortice.engine.frame import Frame
from vortice.engine.settings import PeriodSettings, VariableInfo
from vortice.engine.state import PeriodState

SLOTS = {
    "u": (Role.WIND_U, None),
    "v": (Role.WIND_V, None),
    "w": (Role.WIND_W, None),
    "ts": (Role.SONIC_TEMPERATURE, None),
    "co2": (Role.GAS, "co2"),
    "h2o": (Role.GAS, "h2o"),
    "ch4": (Role.GAS, "ch4"),
    "n2o": (Role.GAS, "n2o"),
}
FLUX = tuple(SLOTS)  # in the order of the prototype's flag digits


def period(
    columns: dict[str, np.ndarray],
    hz: float = 10.0,
    quantity: str = "mole_fraction",
    quantities: dict[str, str] | None = None,
    padding: np.ndarray | None = None,
    extra: dict[str, Role] | None = None,
    models: dict[str, str] | None = None,
    derived: tuple[str, ...] = (),
    positions: dict[str, str] | None = None,
    **settings,
) -> PeriodState:
    """A period holding `columns` (ids from `SLOTS`, then the `extra` ids with their
    roles), sampled at `hz`. Gases are `quantity` unless `quantities` says otherwise;
    `models` names a variable's instrument model; `derived` ids have no recorded
    column (a stage computes them); `positions` places a variable elsewhere than its
    role's default (gases with the analyzer, the rest with the sonic); `padding`
    marks the samples of absent records."""
    slots = {**SLOTS, **{i: (r, None) for i, r in (extra or {}).items()}}
    ids = tuple(i for i in slots if i in columns)
    infos = {}
    for i in ids:
        role, species = slots[i]
        q = (quantities or {}).get(i, quantity) if role is Role.GAS else None
        position = (positions or {}).get(i, "irga" if role is Role.GAS else "sonic")
        model = (models or {}).get(i)
        column = "" if i in derived else i
        infos[i] = VariableInfo(i, role, "hf", column, None, species, q, position, model)
    n = len(next(iter(columns.values())))
    data = np.ascontiguousarray(np.array([columns[i] for i in ids], dtype=np.float64))
    s = PeriodSettings("d", "ec", ids, infos, interval_us=round(1e6 / hz), **settings)
    t = datetime(2025, 1, 1)
    return PeriodState(
        settings=s,
        frame=Frame(ids, data, np.zeros(n, bool) if padding is None else padding, t, t),
        station=None,  # type: ignore[arg-type]
        n_records=n,
    )
