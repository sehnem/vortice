# SPDX-License-Identifier: AGPL-3.0-or-later
"""Logbook flags (plan 11, QC-9; plan 04, STN-7): the station's interval entries with a
`flag` over the period.

A flag names positions, variables or systems. A period partly covered by an interval
is covered. With `[processing.logbook] invalid = "remove"` the flagged variables are
removed for the period with the reason `logbook_invalid:<reason>` (their statistics
are still computed and reported); with `"flag"` they stay and the quality flag of every
flux they feed is raised to the worst class after the QC stage. Suspect entries add
their reason and, with `suspect = "flag"`, raise those flags to at least 1. A removed
wind component skips the period. Every applied entry is listed in the period's
`logbook` column.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..config.processing import Logbook
from ..config.station import Flag
from ..data.roles import Role
from ..engine.state import PeriodState, Skip

_WIND = (Role.WIND_U, Role.WIND_V, Role.WIND_W)


@dataclass(frozen=True)
class Applied:
    severity: str  # invalid or suspect
    reason: str
    variables: tuple[str, ...]
    action: str  # remove, flag or ignore


def targets(state: PeriodState, flag: Flag) -> set[str]:
    """The variable ids a flag covers: listed ones, those at its positions, and those
    at the positions of its systems."""
    st = state.station
    positions = set(flag.positions)
    positions |= {n for n, p in st.positions.items() if p.system in flag.systems}
    ids = set(flag.variables)
    ids |= {v.id for v in st.variables.values() if v.position in positions}
    return ids


def applied(state: PeriodState, config: Logbook) -> list[Applied]:
    tl = state.products["timeline"]
    out = []
    for f in tl.flags_overlapping(state.frame.start, state.frame.end):
        action = config.invalid if f.severity == "invalid" else config.suspect
        out.append(Applied(f.severity, f.reason, tuple(sorted(targets(state, f))), action))
    return out


def logbook(state: PeriodState, config: Logbook) -> PeriodState | Skip:
    """Remove the variables of invalid entries (when configured); record every entry."""
    entries = applied(state, config)
    if not entries:
        return state
    s = state.settings
    removed = dict(state.products.get("removed", {}))
    bio = state.products.get("biomet")
    for e in entries:
        if e.severity != "invalid" or e.action != "remove":
            continue
        for v in e.variables:
            if v in s.variables and v in s.sample_ids:
                removed.setdefault(v, f"logbook_invalid:{e.reason}")
            elif bio is not None and v in bio.sources.values():
                key = next(k for k, src in bio.sources.items() if src == v)
                bio = replace(
                    bio,
                    values={**bio.values, key: math.nan},
                    removed={**bio.removed, key: f"logbook_invalid:{e.reason}"},
                )
        if any(s.variables[v].role in _WIND for v in e.variables if v in s.variables):
            return Skip(f"logbook_invalid:{e.reason}")
    products = {**state.products, "removed": removed, "logbook": entries}
    if bio is not None:
        products["biomet"] = bio
    return state.evolve(products=products)


def _fed(state: PeriodState, variables: tuple[str, ...]) -> set[str]:
    """The QC flag keys the variables feed: a wind component feeds every flux, the
    sonic temperature the sensible heat, a gas its own flux."""
    s = state.settings
    roles = {s.variables[v].role for v in variables if v in s.variables}
    keys: set[str] = set()
    flags = state.products["qc"]["qc_flag"]
    if roles & set(_WIND):
        return set(flags)
    if Role.SONIC_TEMPERATURE in roles:
        keys.add("H")
    keys |= {v for v in variables if v in flags}
    return keys


def raise_flags(state: PeriodState) -> PeriodState:
    """After the QC stage: invalid entries kept with `flag` raise the fluxes they feed
    to 2, suspect ones with `flag` to at least 1."""
    entries = state.products.get("logbook")
    if not entries or "qc" not in state.products:
        return state
    flags = dict(state.products["qc"]["qc_flag"])
    for e in entries:
        if e.action != "flag":
            continue
        floor = 2 if e.severity == "invalid" else 1
        for k in _fed(state, e.variables):
            if flags.get(k) is not None:
                flags[k] = max(flags[k], floor)
    qc = {**state.products["qc"], "qc_flag": flags}
    return state.evolve(products={**state.products, "qc": qc})


def column(state: PeriodState | None) -> str | None:
    """The period's `logbook` column: severity:reason:action per entry."""
    if state is None:
        return None
    entries = state.products.get("logbook") or []
    return ";".join(f"{e.severity}:{e.reason}:{e.action}" for e in entries) or None
