# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parameters from data (plan 04, STN-11): a numeric installation or unit parameter
bound to a variable that measures it takes that variable's period mean.

`positions.<name>.from_data = { <parameter> = "<variable>" }`, where the parameter is
a numeric field of the position (`height_m`, `depth_m`, `north_offset_deg`,
`mast_azimuth_deg`), of its tube, separation or lag window (`tube.flow_rate_lpm`,
`separation_m.north`, `lag_window.max_s`, or the flat `tube_flow_rate_lpm` form), or
a numeric property of the unit installed there (`unit.<property>`).

The period mean is the despiked mean of a user variable, the mean of the period's
samples of another fast variable, or the period value of a slow biomet variable. A
period without a valid mean (tube parameters also need a positive one) keeps the
station value, recorded as `fallback`. The period settings are resolved again from
the updated station, so every stage sees the bound values.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING

import numpy as np

from ..engine.state import PeriodState
from ..station.state import Position

if TYPE_CHECKING:
    from ..config.loader import Config

_SIMPLE = ("height_m", "depth_m", "north_offset_deg", "mast_azimuth_deg")
_NESTED = {"tube": "tube", "separation_m": "separation_m", "lag_window": "lag_window"}
_FLAT = {
    "tube_flow_rate_lpm": "tube.flow_rate_lpm",
    "tube_length_m": "tube.length_m",
    "tube_diameter_m": "tube.diameter_m",
}


def parameter_path(name: str) -> tuple[str, ...]:
    """A from_data parameter name as a path; ValueError for an unknown one."""
    name = _FLAT.get(name, name)
    parts = tuple(name.split("."))
    if len(parts) == 1 and parts[0] in _SIMPLE:
        return parts
    if len(parts) == 2 and (parts[0] in _NESTED or parts[0] == "unit"):
        return parts
    raise ValueError(f"from_data: {name!r} is not a numeric position or unit parameter")


def _mean(state: PeriodState, var: str) -> float:
    user = state.products.get("user_means", {})
    if var in user:
        return float(user[var])
    f = state.frame
    if f.has(var):
        x = f.col(var)
        ok = ~np.isnan(x)
        return float(x[ok].mean()) if ok.any() else math.nan
    bio = state.products.get("biomet")
    if bio is not None:
        key = next((k for k, src in bio.sources.items() if src == var), None)
        if key is not None:
            return bio.get(key)
    return math.nan


def _set(pos: Position, path: tuple[str, ...], value: float) -> Position:
    if len(path) == 1:
        return replace(pos, **{path[0]: value})
    head, leaf = path
    sub = getattr(pos, head)
    if sub is None:
        raise ValueError(f"from_data: position {pos.name!r} has no {head}")
    return replace(pos, **{head: sub.model_copy(update={leaf: value})})


def bound(config: Config, averaging: timedelta):
    """The stage: apply every binding of the period's station."""
    from ..engine.settings import resolve

    def stage(state: PeriodState) -> PeriodState:
        st = state.station
        if not any(p.from_data for p in st.positions.values()):
            return state
        positions = dict(st.positions)
        equipment = dict(st.equipment)
        report: dict[str, tuple[str, float]] = {}
        for name, pos in st.positions.items():
            for param, var in pos.from_data.items():
                path = parameter_path(param)
                value = _mean(state, var)
                valid = math.isfinite(value) and (path[0] != "tube" or value > 0.0)
                label = f"{name}.{'.'.join(path)}"
                if not valid:
                    report[label] = ("fallback", math.nan)
                    continue
                report[label] = ("data", value)
                if path[0] == "unit":
                    if pos.unit is None:
                        raise ValueError(f"from_data: no unit installed at {name!r}")
                    u = equipment[pos.unit]
                    equipment[pos.unit] = u.model_copy(
                        update={"properties": {**u.properties, path[1]: value}}
                    )
                else:
                    positions[name] = _set(positions[name], path, value)
        new = replace(st, positions=positions, equipment=equipment)
        end = state.frame.end
        settings = resolve(config, new, averaging, end)
        # Keep what earlier stages put on the settings' variables (none change).
        products = {**state.products, "parameters": report}
        if "heights" in products:
            sonic = next(
                p
                for p in new.positions.values()
                if new.is_sonic_position(p.name) and p.system == settings.system
            )
            _old, d = products["heights"]
            products["heights"] = (float(sonic.height_m or 0.0), d)
        return state.evolve(station=new, settings=settings, products=products)

    return stage


def column(state: PeriodState | None) -> str | None:
    """The period's `parameters_from_data` column: parameter:origin[=value];…"""
    if state is None:
        return None
    rep = state.products.get("parameters") or {}
    return (
        ";".join(f"{k}:{o}" + (f"={v:.6g}" if o == "data" else "") for k, (o, v) in rep.items())
        or None
    )
