# SPDX-License-Identifier: AGPL-3.0-or-later
"""`vortice station history` and `show` (plan 04, STN-14): each log moment with what it
changed, and the state at a date."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import fields, is_dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from ..config.station import Station
from .state import StationState, Timeline, replay

_PARTS = (
    "site",
    "equipment",
    "streams",
    "positions",
    "variables",
    "obstacles",
    "profiles",
    "calibrations",
)


def _plain(x: Any) -> Any:
    if isinstance(x, BaseModel):
        return _plain(x.model_dump(mode="json", exclude_none=True))
    if is_dataclass(x) and not isinstance(x, type):
        return _plain({f.name: getattr(x, f.name) for f in fields(x)})
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items() if v is not None and v != [] and v != {}}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "value") and not isinstance(x, (int, float, str)):
        return x.value
    return x


def _flat(x: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(x, dict):
        out: dict[str, Any] = {}
        for k, v in x.items():
            out |= _flat(v, f"{prefix}.{k}" if prefix else str(k))
        return out
    return {prefix: x}


def snapshot(state: StationState) -> dict[str, Any]:
    """The state as plain nested data."""
    out = {p: _plain(getattr(state, p)) for p in _PARTS}
    out["deployment"] = state.deployment
    out["season_start"] = state.season_start
    out["crops"] = state.crops
    return out


def changes(before: StationState | None, after: StationState) -> list[str]:
    """`key: old → new` for every leaf that differs (`+` added, `−` removed)."""
    a = _flat(snapshot(before)) if before is not None else {}
    b = _flat(snapshot(after))
    lines = []
    for k in sorted(a.keys() | b.keys()):
        if k not in a:
            lines.append(f"+ {k} = {b[k]!r}")
        elif k not in b:
            lines.append(f"- {k} (was {a[k]!r})")
        elif a[k] != b[k]:
            lines.append(f"  {k}: {a[k]!r} → {b[k]!r}")
    return lines


def history(station: Station) -> Iterator[str]:
    """Each log moment: its entries (event, note, source), then what changed."""
    tl = replay(station)
    by_time: dict[datetime, list] = {}
    for e in station.log:
        by_time.setdefault(e.time, []).append(e)
    cropping: dict[datetime, list[str]] = {}
    for t, what, p in station.crop_events():
        cropping.setdefault(t, []).append(f"{what} {p.crop} ({p.id})")
    states = dict(zip(tl.times, tl.states, strict=True))
    prev: StationState | None = None
    for t in sorted(by_time.keys() | cropping.keys()):
        yield f"{t:%Y-%m-%d %H:%M}"
        for line in cropping.get(t, []):
            yield f"  {line}"
        for e in by_time.get(t, []):
            what = ", ".join(
                x
                for x in (
                    e.event.value if e.event else None,
                    f"until {e.until:%Y-%m-%d %H:%M}" if e.from_ is not None and e.until else None,
                    f"flag {e.flag.severity}: {e.flag.reason}" if e.flag else None,
                    e.note,
                    f"source: {e.source}" if e.source else None,
                )
                if x
            )
            if what:
                yield f"  {what}"
        state = states.get(t)
        if state is None:
            continue
        for line in changes(prev, state):
            yield f"    {line}"
        yield f"    state {state.digest}"
        prev = state


def show(station: Station, at: datetime | None = None) -> dict[str, Any]:
    """The state in force at `at` (the latest when None), with its flags."""
    tl: Timeline = replay(station)
    t = at or tl.times[-1]
    state = tl.at(t)
    out = snapshot(state)
    out["at"] = t
    out["digest"] = state.digest
    out["flags"] = [
        {"from": a, "to": b, **_plain(f)}
        for a, b, f, _ in tl.flags
        if a <= t and (b is None or b > t)
    ]
    return out


def as_text(data: dict[str, Any]) -> str:
    return "\n".join(f"{k} = {v!r}" for k, v in sorted(_flat(data).items()))
