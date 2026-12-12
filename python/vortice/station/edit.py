# SPDX-License-Identifier: AGPL-3.0-or-later
"""The station editing API for configuration tools (plan 14, API-9): load a station
file, look at it, preview an entry's effect, add it, write the file. Tools never
write station TOML themselves; validation, replay and the layout are vortice's.

    st = vortice.station.load("station.toml")
    entry = vortice.station.Entry(at=t, positions={"irga": {"unit": "li7500rs-2345"}})
    impact = st.preview(entry)
    st = st.add(entry)
    st.write("station.toml")
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import tomlkit
from pydantic import ValidationError

from ..config.station import Entry, Station, Stream
from .state import StationError, StationState, Timeline, replay


@dataclass(frozen=True)
class Preview:
    """What adding an entry would do."""

    errors: tuple[str, ...]
    changes: tuple[str, ...]  # `key: old -> new` at the entry's time
    affected: tuple[tuple[datetime, datetime | None], ...]  # where the state changes
    deployments: tuple[str, ...]  # deployments that appear or disappear

    @property
    def ok(self) -> bool:
        return not self.errors

    def affects(self, period_end: datetime) -> bool:
        """Whether a period ending at `period_end` sees another station state."""
        return any(a <= period_end and (b is None or period_end < b) for a, b in self.affected)


@dataclass(frozen=True)
class HistoryItem:
    at: datetime
    entries: tuple[Entry, ...]
    changes: tuple[str, ...]
    digest: str


@dataclass(frozen=True)
class StationFile:
    station: Station
    text: str
    path: Path | None = None
    _added: tuple[Entry, ...] = field(default=())
    _units: tuple[dict, ...] = field(default=())
    _streams: tuple[Stream, ...] = field(default=())
    _updates: tuple[Stream, ...] = field(default=())
    _replacement: Station | None = None

    # Looking at it

    def timeline(self) -> Timeline:
        return replay(self.station)

    def state_at(self, t: datetime) -> StationState:
        return self.timeline().at(t)

    def intervals(self):
        """The installation stretches: position, unit, geometry, from, to."""
        from ..outputs.station import installations

        return installations(self._config())

    def history(self) -> list[HistoryItem]:
        from .history import changes

        tl = self.timeline()
        by_time: dict[datetime, list[Entry]] = {}
        for e in self.station.log:
            by_time.setdefault(e.time, []).append(e)
        for t, _, _ in self.station.crop_events():
            by_time.setdefault(t, [])
        states = dict(zip(tl.times, tl.states, strict=True))
        out, prev = [], None
        for t in sorted(by_time):
            state = states.get(t)
            if state is None:
                out.append(HistoryItem(t, tuple(by_time[t]), (), prev.digest if prev else ""))
                continue
            out.append(HistoryItem(t, tuple(by_time[t]), tuple(changes(prev, state)), state.digest))
            prev = state
        return out

    def check(self, data: bool = False):
        from .check import check

        return check(self._config(), data=data)

    def _config(self):
        from ..config.loader import Config
        from ..config.processing import Processing

        path = self.path or Path("station.toml")
        return Config(Processing(station=path.name), self.station, path, path)

    # Changing it

    def update(self, station: Station) -> StationFile:
        """Replace station settings with a validated definition, preserving comments.

        Used by forms that edit site, equipment, series or dated log entries.
        Log replay, instrument models, units and required quantities are checked
        before any file is written. Existing source values are never changed.
        """
        from ..config.loader import _instruments, _strict

        value = Station.model_validate(station.model_dump())
        _instruments(value, self.path or Path("station.toml"))
        if value.log:
            replay(value)
        _strict(value, self.path or Path("station.toml"))
        return replace(self, station=value, _replacement=value)

    def _with(self, entry: Entry) -> Station:
        data = self.station.model_dump(by_alias=True, exclude_none=True)
        data["log"] = [*data["log"], entry.model_dump(by_alias=True, exclude_none=True)]
        return Station.model_validate(data)

    def preview(self, entry: Entry) -> Preview:
        from .history import changes

        try:
            new = self._with(entry)
            new_tl = replay(new)
        except (ValidationError, StationError, ValueError) as e:
            return Preview((str(e),), (), (), ())
        old_tl = self.timeline()
        before = _at(old_tl, entry.time)
        after = new_tl.at(entry.time)
        times = sorted(set(old_tl.times) | set(new_tl.times))
        affected: list[tuple[datetime, datetime | None]] = []
        for i, t in enumerate(times):
            a, b = _at(old_tl, t), new_tl.at(t) if t >= new_tl.times[0] else None
            differs = (a.digest if a else None) != (b.digest if b else None)
            if not differs:
                continue
            end = times[i + 1] if i + 1 < len(times) else None
            if affected and affected[-1][1] == t:
                affected[-1] = (affected[-1][0], end)
            else:
                affected.append((t, end))
        deps_old = {s.deployment for s in old_tl.states}
        deps_new = {s.deployment for s in new_tl.states}
        return Preview(
            (),
            tuple(changes(before, after)),
            tuple(affected),
            tuple(sorted(deps_old ^ deps_new)),
        )

    def add_equipment(self, unit: dict[str, Any]) -> StationFile:
        """A new station with one more unit in the register (refused if its id is
        taken)."""
        if any(e.id == unit["id"] for e in self.station.equipment):
            raise ValueError(f"equipment {unit['id']!r} is already in the register")
        data = self.station.model_dump(by_alias=True, exclude_none=True)
        data["equipment"] = [*data["equipment"], unit]
        new = Station.model_validate(data)
        return replace(self, station=new, _units=(*self._units, unit))

    def add_streams(self, streams: list[Stream]) -> StationFile:
        """Return a station with additional validated streams, preserving its log.

        Stream ids must be new and distinct. Variables and equipment are never
        inferred here; callers can preview and add installation entries separately.
        """
        ids = [s.id for s in (*self.station.streams, *streams)]
        if len(ids) != len(set(ids)):
            raise ValueError("stream ids must be distinct")
        data = self.station.model_dump(by_alias=True, exclude_none=True)
        data["streams"] = [
            s.model_dump(exclude_none=True) for s in (*self.station.streams, *streams)
        ]
        new = Station.model_validate(data)
        return replace(self, station=new, _streams=(*self._streams, *streams))

    def update_stream(self, stream: Stream) -> StationFile:
        """Replace the stream with this id, preserving all other station settings.

        The id is retained because log variables refer to it. This edits the base
        reader definition; time-dependent sampling/clock changes belong in log
        entries and are never inferred by this method.
        """
        if not any(s.id == stream.id for s in self.station.streams):
            raise ValueError(f"No stream {stream.id!r}")
        data = self.station.model_dump(by_alias=True, exclude_none=True)
        data["streams"] = [
            s.model_dump(exclude_none=True)
            for s in (stream if s.id == stream.id else s for s in self.station.streams)
        ]
        new = Station.model_validate(data)
        updates = (*(s for s in self._updates if s.id != stream.id), stream)
        return replace(self, station=new, _updates=updates)

    def add(self, entry: Entry) -> StationFile:
        """A new station with the entry; this one is unchanged. Raises on an entry that
        doesn't validate or replay."""
        new = self._with(entry)
        replay(new)
        return replace(self, station=new, _added=(*self._added, entry))

    def write(self, path: str | Path | None = None) -> Path:
        """The file in the canonical layout, comments kept, added entries appended."""
        from ..config.fmt import fmt

        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("no path to write to")
        doc = tomlkit.parse(self.text)
        if self._streams:
            if "streams" not in doc:
                doc["streams"] = tomlkit.aot()
            for stream in self._streams:
                doc["streams"].append(stream.model_dump(exclude_defaults=True, exclude_none=True))
        for stream in self._updates:
            table = next(t for t in doc["streams"] if t["id"] == stream.id)
            old = Stream.model_validate(table).model_dump()
            for key, value in stream.model_dump().items():
                if value == old[key]:
                    continue
                if value is None:
                    if key in table:
                        del table[key]
                elif isinstance(value, dict) and key in table:
                    for nested, v in value.items():
                        if v is None:
                            if nested in table[key]:
                                del table[key][nested]
                        else:
                            table[key][nested] = v
                else:
                    table[key] = value
        if self._units:
            if "equipment" not in doc:
                doc["equipment"] = tomlkit.array()
            eq = doc["equipment"]
            for u in self._units:
                eq.append(_plain(u))  # type: ignore[union-attr]
        if self._added:
            if "log" not in doc:
                doc["log"] = tomlkit.aot()
            for e in self._added:
                doc["log"].append(_table(e))  # type: ignore[union-attr]
        if self._replacement is not None:
            from ..config._edit import patch

            before = Station.model_validate(doc).model_dump(by_alias=True)
            patch(doc, before, self.station.model_dump(by_alias=True))
        target.write_text(fmt(tomlkit.dumps(doc)), encoding="utf-8")
        return target


def _at(tl: Timeline, t: datetime) -> StationState | None:
    return tl.at(t) if tl.times and t >= tl.times[0] else None


def _table(entry: Entry) -> Any:
    data = entry.model_dump(by_alias=True, exclude_none=True, exclude_defaults=True)
    for key in ("at", "from", "to"):
        v = getattr(entry, {"from": "from_"}.get(key, key), None)
        if v is not None:
            data[key] = v
    t = tomlkit.table()
    for key in ("at", "from", "to"):
        if key in data:
            t[key] = data.pop(key)
    for key, value in data.items():
        t[key] = _plain(value)
    return t


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    if hasattr(x, "value") and not isinstance(x, (int, float, str, bool, datetime)):
        return x.value
    return x


def load(path: str | Path) -> StationFile:
    """A station file, validated (with its instrument models and strictness checks)."""
    from ..config.loader import load_station

    p = Path(path)
    return StationFile(load_station(p), p.read_text(encoding="utf-8"), p)


__all__ = ["Entry", "HistoryItem", "Preview", "StationFile", "load"]
