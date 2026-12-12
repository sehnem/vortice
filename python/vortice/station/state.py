# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay of the station log into the state at any moment (plan 04, STN-2).

The log is the only history: the installation is its first entry. Entries are sorted
by time; each states only what changed and everything else carries over. A period
uses the state at its end, so a change at 10:00 applies to the period ending at 10:00.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import cached_property

from ..config._base import Separation, Tube
from ..config.station import (
    SEASON_BOUNDARIES,
    Calibration,
    Check,
    ClockObservation,
    Entry,
    Equipment,
    Flag,
    LagWindow,
    Obstacle,
    Profile,
    Scale,
    Site,
    Station,
    Stream,
)
from ..data.roles import Role


class StationError(ValueError):
    """The station's log is inconsistent (conflicting entries, unknown ids)."""


@dataclass(frozen=True)
class Position:
    name: str
    unit: str | None = None
    system: str | None = None
    height_m: float | None = None
    depth_m: float | None = None
    separation_m: Separation = field(default_factory=Separation)
    north_offset_deg: float = 0.0
    north_reference: str = "true"
    mast_azimuth_deg: float | None = None
    tube: Tube = field(default_factory=Tube)
    lag_window: LagWindow | None = None
    from_data: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Variable:
    id: str
    stream: str | None = None
    column: str | None = None
    position: str | None = None
    role: Role = Role.USER
    species: str | None = None
    quantity: str | None = None
    units: str | None = None
    scale: Scale | None = None
    aggregate: str | None = None
    reference_gas: str | None = None
    reference_scale: float | None = None


@dataclass(frozen=True)
class StationState:
    """Everything that holds at one moment."""

    at: datetime
    site: Site
    equipment: dict[str, Equipment]
    streams: dict[str, Stream]
    positions: dict[str, Position]
    variables: dict[str, Variable]
    obstacles: dict[str, Obstacle]
    profiles: dict[str, Profile]
    calibrations: dict[str, Calibration]
    deployment: str
    season_start: datetime | None
    crops: tuple[str, ...]  # the crops on the field

    @cached_property
    def digest(self) -> str:
        """A short hash of the state (its time excluded): periods with the same digest
        were processed with the same station, so a tool can find which periods an edit
        changes."""
        body = repr(
            (
                self.site,
                sorted(self.equipment.items()),
                sorted(self.streams.items()),
                sorted(self.positions.items()),
                sorted(self.variables.items()),
                sorted(self.obstacles.items()),
                sorted(self.profiles.items()),
                sorted(self.calibrations.items()),
                self.deployment,
                self.season_start,
                self.crops,
            )
        )
        return hashlib.sha256(body.encode()).hexdigest()[:12]

    def profile_owned(self) -> set[str]:
        """The variables a concentration profile owns: its analyzer's and its valve
        variable (kept out of the EC sample set and the biomet values)."""
        pos = {p.position for p in self.profiles.values()}
        out = {v.id for v in self.variables.values() if v.position in pos}
        return out | {p.valve_variable for p in self.profiles.values()}

    def _gas_head(self, position: str) -> bool:
        """An integrated sonic's analyzer head: a position of a unit with a gas head
        that records a gas (plan 15, S5)."""
        from ..instruments.models import model_info

        unit = self.unit_at(position)
        if unit is None or not _has_gas_head(unit.model, model_info):
            return False
        return any(v.position == position and v.role is Role.GAS for v in self.variables.values())

    def is_sonic_position(self, position: str) -> bool:
        unit = self.unit_at(position)
        return unit is not None and unit.kind == "sonic" and not self._gas_head(position)

    def is_analyzer_position(self, position: str) -> bool:
        unit = self.unit_at(position)
        return unit is not None and (unit.kind == "gas_analyzer" or self._gas_head(position))

    def unit_at(self, position: str) -> Equipment | None:
        p = self.positions.get(position)
        return None if p is None or p.unit is None else self.equipment.get(p.unit)

    def systems(self) -> dict[str, list[Position]]:
        out: dict[str, list[Position]] = {}
        for p in self.positions.values():
            if p.system is not None:
                out.setdefault(p.system, []).append(p)
        return out


_POSITION_FIELDS = {f for f in Position.__dataclass_fields__ if f != "name"}
_VARIABLE_FIELDS = {f for f in Variable.__dataclass_fields__ if f != "id"}


def _merge(obj, updates: dict, allowed: set[str]):
    changes = {k: v for k, v in updates.items() if v is not None and k in allowed}
    if hasattr(obj, "model_copy"):
        data = obj.model_dump()
        for k, v in changes.items():
            # A nested settings block updates only the fields it names.
            if isinstance(v, dict) and hasattr(getattr(obj, k, None), "model_dump"):
                data[k] = {**data[k], **{a: b for a, b in v.items() if b is not None}}
            elif isinstance(v, dict) and k != "properties":
                data[k] = {a: b for a, b in v.items() if b is not None}
            else:
                data[k] = v
        return type(obj).model_validate(data)
    return replace(obj, **changes)


def _reads_data(entry: Entry) -> bool:
    """Whether an entry changes what is read: it starts a new deployment."""
    added_or_removed = any(k.split(".")[0] in ("positions", "variables") for k in entry.remove)
    new_positions = any(
        u.unit is not None or u.system is not None for u in entry.positions.values()
    )
    return bool(entry.variables or entry.streams or added_or_removed or new_positions)


@dataclass(frozen=True)
class Timeline:
    """The replayed log: one state per distinct moment, looked up by time."""

    times: list[datetime]
    states: list[StationState]
    checks: list[tuple[datetime, str, Check]]
    clocks: list[tuple[datetime, str, ClockObservation]]
    flags: list[tuple[datetime, datetime | None, Flag, str | None]]
    events: list[Entry]

    def at(self, t: datetime) -> StationState:
        """The state in force at `t` (entries at exactly `t` included)."""
        i = bisect_right(self.times, t) - 1
        if i < 0:
            raise StationError(f"no station state before {t}: the log starts at {self.times[0]}")
        return self.states[i]

    def during(self, end: datetime) -> StationState:
        """The state of a period, or a part of one, ending at `end`. An entry at
        `end` starts with the next period (plan 04, Reference time)."""
        return self.at(end - timedelta(microseconds=1))

    def flags_overlapping(self, start: datetime, end: datetime) -> list[Flag]:
        return [f for (a, b, f, _) in self.flags if a < end and (b is None or b > start)]


def replay(station: Station) -> Timeline:
    """Replay the station's log (STN-2)."""
    entries = sorted(station.log, key=lambda e: e.time)
    _check_conflicts(entries)
    # A planting or harvest changes what stands without a log entry of its own.
    cropping = {t for t, _, _ in station.crop_events()}
    boundaries = sorted(
        cropping | {e.time for e in entries if e.event in SEASON_BOUNDARIES and e.from_ is None}
    )
    if entries:
        logged = {e.time for e in entries if e.from_ is None}
        added = [Entry(at=t) for t in cropping - logged if t > entries[0].time]
        entries = sorted([*entries, *added], key=lambda e: e.time)
    equipment = {e.id: e for e in station.equipment}
    streams = {s.id: s for s in station.streams}
    site = station.site
    positions: dict[str, Position] = {}
    variables: dict[str, Variable] = {}
    obstacles: dict[str, Obstacle] = {}
    profiles: dict[str, Profile] = {}
    calibrations: dict[str, Calibration] = {}
    deployment = ""
    times: list[datetime] = []
    states: list[StationState] = []
    checks: list[tuple[datetime, str, Check]] = []
    clocks: list[tuple[datetime, str, ClockObservation]] = []
    flags: list[tuple[datetime, datetime | None, Flag, str | None]] = []
    events: list[Entry] = []

    for e in entries:
        t = e.time
        if e.from_ is not None:
            if e.flag is not None:
                flags.append((t, e.until, e.flag, e.note))
            events.append(e)
            continue
        if e.event is not None or e.note:
            events.append(e)
        if e.site is not None:
            site = _merge(site, e.site.model_dump(), set(type(e.site).model_fields))
        for uid, upd in e.equipment.items():
            if uid not in equipment:
                raise StationError(f"{t}: unknown equipment {uid!r}")
            equipment[uid] = _merge(equipment[uid], upd.model_dump(), set(type(upd).model_fields))
        for sid, upd in e.streams.items():
            if sid not in streams:
                raise StationError(f"{t}: unknown stream {sid!r}")
            streams[sid] = _merge(streams[sid], upd.model_dump(), set(type(upd).model_fields))
        for item in e.remove:
            kind, _, ident = item.partition(".")
            table = {
                "positions": positions,
                "variables": variables,
                "obstacles": obstacles,
                "profiles": profiles,
            }[kind]
            if ident not in table:
                raise StationError(f"{t}: cannot remove {item!r}: it doesn't exist")
            del table[ident]
        for name, upd in e.positions.items():
            fields = {k: getattr(upd, k) for k in type(upd).model_fields}
            if upd.unit is not None and upd.unit not in equipment:
                raise StationError(f"{t}: position {name!r}: unknown equipment {upd.unit!r}")
            positions[name] = _merge(positions.get(name, Position(name)), fields, _POSITION_FIELDS)
        for vid, upd in e.variables.items():
            fields = {k: getattr(upd, k) for k in type(upd).model_fields}
            variables[vid] = _merge(variables.get(vid, Variable(vid)), fields, _VARIABLE_FIELDS)
        obstacles.update(e.obstacles)
        profiles.update(e.profiles)
        for uid, cal in e.calibration.items():
            if uid not in equipment:
                raise StationError(f"{t}: calibration of unknown equipment {uid!r}")
            calibrations[uid] = cal
        for uid, chk in e.checks.items():
            checks.append((t, uid, chk))
        for sid, obs in e.clock.items():
            if sid not in streams:
                raise StationError(f"{t}: clock of unknown stream {sid!r}")
            clocks.append((t, sid, obs))
        if _reads_data(e) or not deployment:
            deployment = e.deployment or t.isoformat(timespec="minutes")
        _check_units_unique(positions, t, equipment)
        state = StationState(
            at=t,
            site=site,
            equipment=dict(equipment),
            streams=dict(streams),
            positions=dict(positions),
            variables=dict(variables),
            obstacles=dict(obstacles),
            profiles=dict(profiles),
            calibrations=dict(calibrations),
            deployment=deployment,
            season_start=boundaries[i - 1] if (i := bisect_right(boundaries, t)) else None,
            crops=tuple(
                p.crop
                for p in station.plantings
                if (p.start is None or p.start <= t) and (p.end is None or t < p.end)
            ),
        )
        if times and times[-1] == t:
            states[-1] = state
        else:
            times.append(t)
            states.append(state)
    if not states:
        raise StationError("the station log is empty: the installation is its first entry")
    return Timeline(times, states, checks, clocks, flags, events)


def _check_units_unique(
    positions: dict[str, Position], t: datetime, equipment: dict[str, Equipment]
) -> None:
    """A unit is in one place; an integrated sonic (a model with a gas head) may fill
    a second position, its analyzer head's (plan 15, S5)."""
    from ..instruments.models import model_info

    seen: dict[str, list[str]] = {}
    for p in positions.values():
        if p.unit is None:
            continue
        where = seen.setdefault(p.unit, [])
        where.append(p.name)
        eq = equipment.get(p.unit)
        heads = 2 if eq is not None and _has_gas_head(eq.model, model_info) else 1
        if len(where) > heads:
            first = positions[where[0]]
            if first.system and p.system and first.system != p.system:
                raise StationError(
                    f"{t}: unit {p.unit!r} can't serve systems {first.system!r} and "
                    f"{p.system!r}: an analyzer samples the air at one place, so pairing "
                    "it with a distant sonic's wind is not an eddy-covariance flux "
                    "(for switched inlets, declare a profile)"
                )
            raise StationError(f"{t}: unit {p.unit!r} is in both {where[0]!r} and {p.name!r}")


def _has_gas_head(model: str, model_info) -> bool:
    try:
        return model_info(model).gas_head is not None
    except KeyError:
        return False


def _check_conflicts(entries: list[Entry]) -> None:
    """Two entries at the same moment may not set the same field."""
    seen: dict[tuple[datetime, str], int] = {}
    for i, e in enumerate(entries):
        if e.at is None:
            continue
        keys: list[str] = []
        for table in ("positions", "variables", "equipment", "streams", "calibration"):
            for ident, upd in getattr(e, table).items():
                dumped = upd.model_dump(exclude_none=True)
                keys += [f"{table}.{ident}.{k}" for k in dumped] or [f"{table}.{ident}"]
        if e.site is not None:
            keys += [f"site.{k}" for k in e.site.model_dump(exclude_none=True)]
        for k in keys:
            if (e.time, k) in seen:
                raise StationError(f"two log entries at {e.time} both set {k}")
            seen[(e.time, k)] = i
