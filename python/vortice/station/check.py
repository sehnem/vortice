# SPDX-License-Identifier: AGPL-3.0-or-later
"""`vortice station check` (plan 04, STN-14): the station's rules, each a function
returning findings, so every rule has a fixture that fails it.

Errors stop a run; warnings are things a person should look at.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise

from ..config.loader import Config
from ..config.station import SEASON_BOUNDARIES, Event
from ..data.roles import Role
from .canopy import Canopy
from .series import read_points
from .state import StationError, Timeline, replay

# A real instrument is rarely bad for more than a few records in ten: a diagnostic column
# flagging this share of a day is not that instrument's status word.
_DIAGNOSTIC_REJECTS_MOST = 0.9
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
    """A planted crop the processing has no ratios or base temperature for, when it
    gives them for others."""
    proc = config.processing.processing
    by_crop = proc.roughness.by_crop
    seen: set[str] = set()
    for p in config.station.plantings:
        if p.crop in seen:
            continue
        seen.add(p.crop)
        if by_crop and p.crop not in by_crop:
            yield Finding(
                "unknown_crop",
                "warning",
                p.start,
                f"crop {p.crop!r} has no roughness.by_crop ratios; the general ones apply",
            )
        for sid, m in proc.series.items():
            if m.method == "thermal_time" and p.crop not in m.base_temperature_c:
                yield Finding(
                    "unknown_crop",
                    "error",
                    p.start,
                    f"crop {p.crop!r} has no base temperature in series.{sid}",
                )


def _canopy_measured(config: Config) -> bool:
    """A variable measures the canopy height."""
    return any(s.quantity == "canopy_height" and s.variable for s in config.station.series)


def crop_without_height(config: Config, tl: Timeline) -> Iterator[Finding]:
    """A planting, or what grows again after it is cut, with no height to give."""
    series = config.processing.processing.series
    names = [s.id for s in config.station.series if s.quantity == "canopy_height"]
    choice = next((series[a] for a in [*names, "canopy_height", "canopy"] if a in series), None)
    if (choice is not None and choice.default is not None) or _canopy_measured(config):
        return
    canopy = Canopy(config.station.plantings, config.station.log)
    for p in config.station.plantings:
        if not p.heights:
            yield Finding(
                "crop_without_height",
                "error",
                p.start,
                f"planting {p.id!r} has no canopy height (add one, or a processing default)",
            )
            continue
        cuts = [t for t, e in canopy.cuts(p) if e is not Event.BURNING]
        times = [h.time for h in p.heights]
        for t in cuts:
            later = [c for c, _ in canopy.cuts(p) if c > t]
            until = min(later, default=p.end)
            if not any(t <= x and (until is None or x <= until) for x in times):
                yield Finding(
                    "crop_without_height",
                    "error",
                    t,
                    f"planting {p.id!r} has no canopy height after this cut: add the "
                    "height left, then how it grows again",
                )


def long_crop_overlap(config: Config, tl: Timeline) -> Iterator[Finding]:
    """Two annual crops on the field together for longer than a relay sowing takes."""
    annual = sorted(
        (p for p in config.station.plantings if not p.permanent),
        key=lambda p: p.start or datetime.min,
    )
    for first, second in pairwise(annual):
        if first.start is None or second.start is None:
            continue
        if first.end is None:
            if second.start - first.start > timedelta(days=200):
                yield Finding(
                    "long_crop_overlap",
                    "warning",
                    second.start,
                    f"planting {first.id!r} has no harvest date and {second.id!r} was "
                    "planted over 200 days after it: add the harvest, or mark it permanent",
                )
        else:
            days = (min(first.end, second.end or first.end) - second.start).days
            if days > 90:
                yield Finding(
                    "long_crop_overlap",
                    "warning",
                    second.start,
                    f"{first.id!r} and {second.id!r} share the field for {days} days; "
                    "check their dates",
                )


def canopy_near_sensor(config: Config, tl: Timeline) -> Iterator[Finding]:
    """A canopy so tall that the sonic sits inside the roughness sublayer (below 1.5
    canopy heights; Raupach & Thom 1981), where flux and footprint models weaken."""
    points: list[tuple[datetime, float, str]] = [
        (h.time, h.height_m, f"planting {p.id!r}")
        for p in config.station.plantings
        for h in p.heights
    ]
    for ser in config.station.series:
        if ser.quantity == "canopy_height" and ser.file:
            pts = read_points(config.resolve(ser.file))
            points += [
                (t, v, f"series {ser.id!r}") for t, v in zip(pts.times, pts.values, strict=True)
            ]
    seen: set[str] = set()
    for t, height, what in sorted(points, key=lambda x: x[0]):
        state = tl.at(max(t, tl.times[0]))
        sonics = [
            p.height_m
            for p in state.positions.values()
            if p.height_m and state.is_sonic_position(p.name)
        ]
        if what not in seen and sonics and min(sonics) < 1.5 * height:
            seen.add(what)
            yield Finding(
                "canopy_near_sensor",
                "warning",
                t,
                f"{what}: a {height:g} m canopy is close to the sonic at {min(sonics):g} m "
                "(less than 1.5 canopy heights): check that the sensor was not raised",
            )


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


def data_columns(config: Config, tl: Timeline) -> Iterator[Finding]:
    """A variable's column absent from the files of its deployment, and a diagnostic
    word that rejects every record (the first and the last file overlapping each
    deployment are read)."""
    from ..io.stream import StreamSource, discover

    sources: dict[str, StreamSource] = {}
    rejected: set[str] = set()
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
                # Only the column names matter: ask for the first record alone.
                have = set(
                    src.reader.read_window(span.path, sorted(cols), span.first, span.first).columns
                )
                for c in sorted(cols - have):
                    yield Finding(
                        "missing_column",
                        "error",
                        t,
                        f"stream {sid!r}: column {c!r} is not in {span.path.name}",
                    )
        yield from _rejecting_diagnostics(st, t, sources, rejected)


def _rejecting_diagnostics(st, t: datetime, sources: dict, rejected: set[str]):
    """A diagnostic word that marks nearly every sampled record of its instrument as bad
    (counters and other columns that are not a status word do): processing would discard
    almost all of them and still finish, so the instrument model or the diagnostic column
    is not the right one."""
    from ..instruments import model_info
    from ..stages.raw import diagnostic_bad

    for ident, v in st.variables.items():
        if v.role != Role.DIAGNOSTIC or ident in rejected or v.stream not in sources:
            continue
        unit = st.unit_at(v.position) if v.position else None
        if unit is None or unit.model is None or v.column is None:
            continue
        info = model_info(unit.model)
        layout = info.diagnostic_layout
        src = sources[v.stream]
        spans = [s for s in src.spans if s.last >= t]
        if layout is None or not spans:
            continue
        start = max(spans[0].first, t)
        frame = src.reader.read_window(spans[0].path, [v.column], start, start + timedelta(days=1))
        if v.column not in frame.columns:
            continue
        word = frame[v.column].drop_nulls().drop_nans()
        if not word.len():
            continue
        share = float(diagnostic_bad(word.to_numpy(), layout, unit.model).mean())
        if share < _DIAGNOSTIC_REJECTS_MOST:
            continue
        rejected.add(ident)
        yield Finding(
            "diagnostic_rejects_most",
            "warning",
            t,
            f"diagnostic column {v.column!r} (for example {word[0]:g}) marks {share:.0%} of "
            f"the sampled records of {unit.id!r} ({unit.model}) as bad, so almost all its "
            "readings would be discarded: check the instrument model and that this column "
            "is its status word (a counter is not)",
        )


def diagnostic_unmapped(config: Config, tl: Timeline) -> Iterator[Finding]:
    """An instrument whose diagnostic word is applied (a sonic, a closed-path or methane
    analyzer) with measurements mapped but no diagnostic column: its records that the
    instrument marked as bad would stay in the fluxes."""
    from ..instruments import model_info

    seen: set[str] = set()
    for t, st in zip(tl.times, tl.states, strict=True):
        mapped = {v.position for v in st.variables.values() if v.role == Role.DIAGNOSTIC}
        measured = {v.position for v in st.variables.values() if v.role in _EC_ROLES}
        for name in sorted(p for p in measured - mapped - seen if p):
            unit = st.unit_at(name)
            if (
                unit is None
                or unit.model is None
                or model_info(unit.model).diagnostic_layout is None
            ):
                continue
            seen.add(name)
            yield Finding(
                "diagnostic_unmapped",
                "warning",
                t,
                f"{unit.id!r} ({unit.model}) has no diagnostic column mapped, so the "
                "records it marks as bad are not removed",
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
    crop_without_height,
    long_crop_overlap,
    canopy_near_sensor,
    obstacle_redeclared,
    integrated_separation,
    diagnostic_unmapped,
)


def check(config: Config, *, data: bool = True) -> list[Finding]:
    """Every rule's findings, by time; a log that doesn't replay is one error."""
    try:
        tl = replay(config.station)
    except StationError as e:
        return [Finding("replay", "error", None, str(e))]
    out: list[Finding] = []
    for rule in (*RULES, data_columns) if data else RULES:
        out += rule(config, tl)
    return sorted(out, key=lambda f: (f.at or datetime.min, f.rule))
