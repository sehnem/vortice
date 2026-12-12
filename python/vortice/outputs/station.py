# SPDX-License-Identifier: AGPL-3.0-or-later
"""Station metadata tables (plan 12, OUT-8): the context the outputs need, written
with every run from the station file, not from the processing."""

from __future__ import annotations

import json
from typing import Any

import polars as pl

from ..config.loader import Config
from ..station.series import read_points
from ..station.state import replay


def _text(x: Any) -> str | None:
    if x is None:
        return None
    return x if isinstance(x, str) else json.dumps(x, default=str, ensure_ascii=False)


def equipment(config: Config) -> pl.DataFrame:
    """Every unit in the register, used or not."""
    rows = [
        {
            "unit": e.id,
            "kind": e.kind.value,
            "model": e.model,
            "serial": e.serial,
            "firmware": e.firmware,
            "owner": e.owner,
            "notes": e.notes,
            "properties": _text(e.properties or None),
            "sonic": _text(e.sonic.model_dump() if e.sonic else None),
            "attachments": ";".join(e.attachments) or None,
        }
        for e in config.station.equipment
    ]
    return pl.DataFrame(rows, infer_schema_length=None)


def installations(config: Config) -> pl.DataFrame:
    """Each position's stretches with one unit and one geometry: from, to."""
    tl = replay(config.station)
    rows: list[dict[str, Any]] = []
    open_: dict[str, dict[str, Any]] = {}
    for t, st in zip(tl.times, tl.states, strict=True):
        current = {}
        for name, p in st.positions.items():
            current[name] = {
                "position": name,
                "unit": p.unit,
                "system": p.system,
                "height_m": p.height_m,
                "depth_m": p.depth_m,
                "separation_north_m": p.separation_m.north,
                "separation_east_m": p.separation_m.east,
                "separation_vertical_m": p.separation_m.vertical,
                "north_offset_deg": p.north_offset_deg,
                "north_reference": p.north_reference,
                "tube_length_m": p.tube.length_m,
                "tube_diameter_m": p.tube.diameter_m,
                "tube_flow_rate_lpm": p.tube.flow_rate_lpm,
            }
        for name, row in open_.items():
            if current.get(name) != {k: v for k, v in row.items() if k not in ("from", "to")}:
                rows.append({**row, "to": t})
        open_ = {
            name: (
                open_[name]
                if name in open_
                and current[name]
                == {k: v for k, v in open_[name].items() if k not in ("from", "to")}
                else {**row, "from": t}
            )
            for name, row in current.items()
        }
    rows += [{**row, "to": None} for row in open_.values()]
    return pl.DataFrame(
        sorted(rows, key=lambda r: (r["position"], r["from"])), infer_schema_length=None
    )


_TEXT, _TIME = pl.String, pl.Datetime("us")
# The columns of a table without rows (a station without flags, events or series).
_EMPTY = {
    "events": {
        "at": _TIME, "event": _TEXT, "crop": _TEXT, "note": _TEXT, "source": _TEXT,
        "attachments": _TEXT,
    },
    "flags": {
        "from": _TIME, "to": _TIME, "positions": _TEXT, "variables": _TEXT, "systems": _TEXT,
        "severity": _TEXT, "reason": _TEXT,
    },
    "series": {
        "series": _TEXT, "quantity": _TEXT, "target": _TEXT, "at": _TIME, "value": pl.Float64,
    },
}  # fmt: skip


def _frame(rows: list[dict], table: str) -> pl.DataFrame:
    return (
        pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame(schema=_EMPTY[table])
    )


def events(config: Config) -> pl.DataFrame:
    """Every log entry with an event or a note, and every planting and harvest."""
    rows = [
        {
            "at": e.time,
            "event": e.event.value if e.event else None,
            "crop": None,
            "note": e.note,
            "source": e.source,
            "attachments": ";".join(e.attachments) or None,
        }
        for e in config.station.log
        if e.event is not None or e.note
    ]
    rows += [
        {
            "at": t,
            "event": what,
            "crop": p.crop,
            "note": p.note,
            "source": p.source,
            "attachments": None,
        }
        for t, what, p in config.station.crop_events()
    ]
    return _frame(sorted(rows, key=lambda r: r["at"]), "events")


def flags(config: Config) -> pl.DataFrame:
    """Interval entries: from, to, targets, severity, reason."""
    rows = []
    for e in config.station.log:
        if e.flag is None:
            continue
        f = e.flag
        rows.append(
            {
                "from": e.time,
                "to": e.until,
                "positions": ";".join(f.positions) or None,
                "variables": ";".join(f.variables) or None,
                "systems": ";".join(f.systems) or None,
                "severity": f.severity,
                "reason": f.reason,
            }
        )
    return _frame(rows, "flags")


def series(config: Config) -> pl.DataFrame:
    """The series points and the plantings' canopy heights, as given."""
    rows = [
        {
            "series": p.id,
            "quantity": "canopy_height",
            "target": "site",
            "at": h.time,
            "value": h.height_m,
        }
        for p in config.station.plantings
        for h in sorted(p.heights, key=lambda h: h.time)
    ]
    for s in config.station.series:
        if not s.file:
            continue
        pts = read_points(config.resolve(s.file))
        rows += [
            {"series": s.id, "quantity": s.quantity, "target": s.target, "at": t, "value": v}
            for t, v in zip(pts.times, pts.values, strict=True)
        ]
    return _frame(rows, "series")


def tables(config: Config) -> dict[str, pl.DataFrame]:
    return {
        "station_equipment": equipment(config),
        "station_installations": installations(config),
        "station_events": events(config),
        "station_flags": flags(config),
        "station_series": series(config),
    }
