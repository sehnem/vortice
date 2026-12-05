# SPDX-License-Identifier: AGPL-3.0-or-later
"""`vortice station check` (plan 04, STN-14): the station's rules, each a function
returning findings, so every rule has a fixture that fails it.

Errors stop a run; warnings are things a person should look at.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise

from ..config.loader import Config
from ..config.station import SEASON_BOUNDARIES, Event
from ..data.roles import Role
from .series import read_points
from .state import StationError, Timeline, replay

_EC_ROLES = frozenset({Role.WIND_U, Role.WIND_V, Role.WIND_W, Role.SONIC_TEMPERATURE, Role.GAS})


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str  # error | warning
    at: datetime | None
    message: str

    def __str__(self) -> str:
        when = f"{self.at:%Y-%m-%d %H:%M} " if self.at else ""
        return f"{self.severity}: {when}[{self.rule}] {self.message}"


type Rule = Callable[[Config, Timeline], Iterator[Finding]]


def variable_without_unit(config: Config, tl: Timeline) -> Iterator[Finding]:
    """A recorded variable on a position with no unit installed."""
    seen: set[tuple[str, str]] = set()
    for t, st in zip(tl.times, tl.states, strict=True):
        for v in st.variables.values():
            if v.position is None or v.column is None:
                continue
            pos = st.positions.get(v.position)
            key = (v.id, v.position)
            if pos is None:
                if key not in seen:
                    seen.add(key)
                    yield Finding(
                        "variable_position",
                        "error",
                        t,
                        f"variable {v.id!r} is on position {v.position!r}, which doesn't exist",
                    )
            elif pos.unit is None and key not in seen:
                seen.add(key)
                yield Finding(
                    "variable_without_unit",
                    "warning",
                    t,
                    f"variable {v.id!r} is on position {v.position!r}, which has no unit",
                )


def ec_role_without_system(config: Config, tl: Timeline) -> Iterator[Finding]:
    """A wind, sonic temperature or gas variable on a position outside any system
    (a profile's analyzer excepted)."""
    seen: set[str] = set()
    for t, st in zip(tl.times, tl.states, strict=True):
        owned = st.profile_owned()
        for v in st.variables.values():
            if v.role not in _EC_ROLES or v.id in owned or v.position is None or v.id in seen:
                continue
            pos = st.positions.get(v.position)
            if pos is not None and pos.system is None:
                seen.add(v.id)
                yield Finding(
                    "ec_role_without_system",
                    "error",
                    t,
                    f"{v.role.value} variable {v.id!r} is on position {v.position!r}, "
                    "which belongs to no system",
                )


def calibration_after_data(config: Config, tl: Timeline) -> Iterator[Finding]:
    """A unit whose first certificate comes after it started recording: its data
    before that date are processed without one."""
    first_installed: dict[str, datetime] = {}
    for t, st in zip(tl.times, tl.states, strict=True):
        for p in st.positions.values():
            if p.unit is not None:
                first_installed.setdefault(p.unit, t)
    first_cal: dict[str, datetime] = {}
    for e in sorted(config.station.log, key=lambda e: e.time):
        for uid in e.calibration:
            first_cal.setdefault(uid, e.time)
    for uid, t in first_cal.items():
        start = first_installed.get(uid)
        if start is not None and t > start:
            yield Finding(
                "calibration_after_data",
                "warning",
                t,
                f"unit {uid!r} recorded from {start:%Y-%m-%d %H:%M} but its first "
                "calibration is dated here",
            )


def open_flag(config: Config, tl: Timeline) -> Iterator[Finding]:
    """A flag interval never closed."""
    for a, b, f, _note in tl.flags:
        if b is None:
            yield Finding("open_flag", "warning", a, f"flag {f.reason!r} has no `to`")


def season_without_point(config: Config, tl: Timeline) -> Iterator[Finding]:
    """A season of a canopy-height series with no point in it."""
    starts = sorted(
        {e.time for e in config.station.log if e.event in SEASON_BOUNDARIES and e.from_ is None}
    )
    default = config.processing.processing.series
    for ser in config.station.series:
        if ser.quantity != "canopy_height" or not ser.file:
            continue
        choice = default.get(ser.id) or default.get(ser.quantity) or default.get("canopy")
        if choice is not None and choice.default is not None:
            continue
        pts = read_points(config.resolve(ser.file)).times
        edges: list[datetime | None] = [tl.times[0], *[s for s in starts if s > tl.times[0]]]
        for lo, hi in pairwise([*edges, None]):
            assert lo is not None
            if not any(lo <= p and (hi is None or p < hi) for p in pts):
                yield Finding(
                    "season_without_point",
                    "error",
                    lo,
                    f"series {ser.id!r} has no point in the season starting here "
                    "(add one, or a processing default)",
                )


def crop_settings(config: Config, tl: Timeline) -> Iterator[Finding]:
    """A sown crop the processing has no ratios or base temperature for, when it
    gives them for others."""
    proc = config.processing.processing
    by_crop = proc.roughness.by_crop
    for e in config.station.log:
        if e.event is not Event.SOWING or not e.crop:
            continue
        if by_crop and e.crop not in by_crop:
            yield Finding(
                "unknown_crop",
                "warning",
                e.time,
                f"crop {e.crop!r} has no roughness.by_crop ratios; the general ones apply",
            )
        for sid, m in proc.series.items():
            if m.method == "thermal_time" and e.crop not in m.base_temperature_c:
                yield Finding(
                    "unknown_crop",
                    "error",
                    e.time,
                    f"crop {e.crop!r} has no base temperature in series.{sid}",
                )


def sowing_without_boundary(config: Config, tl: Timeline) -> Iterator[Finding]:
    """Two sowings with no harvest, cutting or other boundary between them."""
    last: datetime | None = None
    for e in sorted(config.station.log, key=lambda e: e.time):
        if e.event is Event.SOWING:
            if last is not None:
                yield Finding(
                    "sowing_without_boundary",
                    "warning",
                    e.time,
                    f"sowing with no season boundary since the sowing of {last:%Y-%m-%d}",
                )
            last = e.time
        elif e.event in SEASON_BOUNDARIES:
            last = None


def obstacle_redeclared(config: Config, tl: Timeline) -> Iterator[Finding]:
    """An obstacle declared again while the earlier one with that id is in place."""
    present: set[str] = set()
    for e in sorted(config.station.log, key=lambda e: e.time):
        for item in e.remove:
            kind, _, ident = item.partition(".")
            if kind == "obstacles":
                present.discard(ident)
        for oid in e.obstacles:
            if oid in present:
                yield Finding(
                    "obstacle_redeclared",
                    "error",
                    e.time,
                    f"obstacle {oid!r} is declared again without being removed",
                )
            present.add(oid)


def missing_columns(config: Config, tl: Timeline) -> Iterator[Finding]:
    """A variable's column absent from the files of its deployment (the first and the
    last file overlapping each deployment are read)."""
    from datetime import timedelta

    from ..io.stream import StreamSource, discover

    sources: dict[str, StreamSource] = {}
    bounds = [*tl.times[1:], None]
    for (t, st), end in zip(zip(tl.times, tl.states, strict=True), bounds, strict=True):
        need: dict[str, set[str]] = {}
        for v in st.variables.values():
            if v.stream is not None and v.column is not None:
                need.setdefault(v.stream, set()).add(v.column)
        for sid, cols in need.items():
            stream = st.streams.get(sid)
            if stream is None:
                continue
            if sid not in sources:
                sources[sid] = StreamSource(
                    stream,
                    discover(stream, config.resolve),
                    timedelta(minutes=30),
                    zone=config.station.site.timezone,
                )
            src = sources[sid]
            files = [s for s in src.spans if s.last >= t and (end is None or s.first < end)]
            for span in {f.path: f for f in (files[:1] + files[-1:])}.values():
                have = set(src.reader.read(span.path, sorted(cols)).columns)
                for c in sorted(cols - have):
                    yield Finding(
                        "missing_column",
                        "error",
                        t,
                        f"stream {sid!r}: column {c!r} is not in {span.path.name}",
                    )


def integrated_separation(config: Config, tl: Timeline) -> Iterator[Finding]:
    """An integrated sonic's analyzer head declared away from its sonic (plan 15, S5):
    the two heads share one body."""
    seen: set[str] = set()
    for t, st in zip(tl.times, tl.states, strict=True):
        for name, p in st.positions.items():
            if not st.is_analyzer_position(name) or st.is_sonic_position(name):
                continue
            unit = st.unit_at(name)
            if unit is None or unit.kind != "sonic" or name in seen:
                continue
            sep = p.separation_m
            if (sep.north, sep.east, sep.vertical) != (0.0, 0.0, 0.0):
                seen.add(name)
                yield Finding(
                    "integrated_separation",
                    "warning",
                    t,
                    f"position {name!r} is the analyzer head of {unit.id!r} but has a "
                    "separation from the sonic",
                )


RULES: tuple[Rule, ...] = (
    variable_without_unit,
    ec_role_without_system,
    calibration_after_data,
    open_flag,
    season_without_point,
    crop_settings,
    sowing_without_boundary,
    obstacle_redeclared,
    integrated_separation,
)


def check(config: Config, *, data: bool = True) -> list[Finding]:
    """Every rule's findings, by time; a log that doesn't replay is one error."""
    try:
        tl = replay(config.station)
    except StationError as e:
        return [Finding("replay", "error", None, str(e))]
    out: list[Finding] = []
    for rule in (*RULES, missing_columns) if data else RULES:
        out += rule(config, tl)
    return sorted(out, key=lambda f: (f.at or datetime.min, f.rule))
