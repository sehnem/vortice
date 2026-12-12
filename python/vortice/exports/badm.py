# SPDX-License-Identifier: AGPL-3.0-or-later
"""BADM export of a station (plan 12, OUT-10): the site's location and time offset,
canopy height and LAI from its series, its instruments from the equipment register and
the installation stretches, and management and disturbance from the log, written in
the BADM interchange layout (SITE_ID, GROUP_ID, VARIABLE_GROUP, VARIABLE, DATAVALUE).

Every group and variable is checked against the vendored BADM list
(`badm_variables.toml`). A station value with no BADM home, or written with an
assumption, goes to a sidecar (`<SITE>_BADM_unmapped.csv`), never silently dropped.
"""

from __future__ import annotations

import csv
import tomllib
from datetime import datetime
from pathlib import Path

from ..config.loader import Config
from ..config.station import Event
from ..station.series import read_points
from ..station.state import replay

_HERE = Path(__file__).parent

# Instrument models → BADM INST_MODEL values confirmed in the vendored list; others go
# to the sidecar for the person submitting to choose.
INST_MODEL = {
    "li7200": "GA_CP-LI-COR LI-7200",
    "li7500": "GA_OP-LI-COR LI-7500",
    "r3_50": "SA-Gill R3-50",
    "csat3": "SA-Campbell CSAT-3",
}
# Log events → (group, LIST value); a None value takes "Other" with the event in the
# comment.
EVENTS: dict[Event, tuple[str, str | None]] = {
    Event.CUTTING: ("DM_AGRICULTURE", None),
    Event.TILLAGE: ("DM_TILL", None),
    Event.FERTILIZATION: ("DM_FERT_M", None),
    Event.IRRIGATION: ("DM_WATER", "Irrigation"),
    Event.BURNING: ("DM_FIRE", None),
    Event.LAND_COVER_CHANGE: ("DM_GENERAL", None),
}
_WIND_FORMAT = {"uvw": "U, V, W", "polar": "Polar and W", "axis": "Axis"}


def badm_list() -> dict:
    return tomllib.loads((_HERE / "badm_variables.toml").read_text())["groups"]


def _ts(t: datetime) -> str:
    return t.strftime("%Y%m%d%H%M")


def _utc_offset(tz: str) -> float | None:
    t = tz.strip().upper()
    if t == "UTC":
        return 0.0
    if t.startswith("UTC") and len(t) > 3:
        sign = -1.0 if t[3] == "-" else 1.0
        hh, _, mm = t[4:].partition(":")
        return sign * (int(hh) + int(mm or 0) / 60.0)
    return None


class _Rows:
    def __init__(self, site: str, groups: dict) -> None:
        self.site, self.groups = site, groups
        self.rows: list[list[str]] = []
        self.unmapped: list[list[str]] = []
        self._next = 0

    def group(self, name: str, values: dict[str, object]) -> None:
        spec = self.groups[name]
        self._next += 1
        gid = str(self._next)
        for var, val in values.items():
            if val is None:
                continue
            if var not in spec["variables"]:
                raise ValueError(f"{var!r} is not a variable of BADM group {name}")
            if var == name and "options" in spec and val not in spec["options"]:
                raise ValueError(f"{val!r} is not an option of {name}")
            text = f"{val:.10g}" if isinstance(val, float) else str(val)
            self.rows.append([self.site, gid, f"GRP_{name}", var, text])

    def note(self, what: str, value: object, why: str) -> None:
        self.unmapped.append([what, str(value), why])


def export(config: Config, site_id: str, target: Path) -> list[Path]:
    groups = badm_list()
    out = _Rows(site_id, groups)
    st = config.station
    tl = replay(st)
    first = tl.times[0]
    out.group(
        "LOCATION",
        {
            "LOCATION_LAT": f"{st.site.latitude_deg:.6f}",
            "LOCATION_LONG": f"{st.site.longitude_deg:.6f}",
            "LOCATION_ELEV": st.site.altitude_m,
            "LOCATION_DATE_START": _ts(first),
        },
    )
    for e in st.log:
        if e.site is not None and (
            e.site.latitude_deg is not None or e.site.longitude_deg is not None
        ):
            state = tl.at(e.time)
            out.group(
                "LOCATION",
                {
                    "LOCATION_LAT": f"{state.site.latitude_deg:.6f}",
                    "LOCATION_LONG": f"{state.site.longitude_deg:.6f}",
                    "LOCATION_ELEV": state.site.altitude_m,
                    "LOCATION_DATE_START": _ts(e.time),
                    "LOCATION_COMMENT": e.note,
                },
            )
    off = _utc_offset(st.site.timezone)
    if off is None:
        out.note("site.timezone", st.site.timezone, "a named zone has no single UTC offset")
    else:
        out.group("UTC_OFFSET", {"UTC_OFFSET": off})
    for s in st.series:
        if not s.file or s.quantity not in ("canopy_height", "lai"):
            if s.file:
                out.note(f"series.{s.id}", s.quantity, "no BADM group for this quantity")
            continue
        pts = read_points(config.resolve(s.file))
        for t, v in zip(pts.times, pts.values, strict=True):
            if s.quantity == "canopy_height":
                _height(out, t, v)
            else:
                out.group(
                    "LAI",
                    {
                        "LAI": v,
                        "LAI_TYPE": "LAI",
                        "LAI_CANOPY_TYPE": "Total",
                        "LAI_STATISTIC": "Mean",
                        "LAI_DATE": _ts(t),
                    },
                )
        out.note(f"series.{s.id}", "statistic", "the series does not say; written as Mean")
    for p in st.plantings:
        for h in sorted(p.heights, key=lambda h: h.time):
            _height(out, h.time, h.height_m)
        if p.heights:
            out.note(f"plantings.{p.id}", "statistic", "heights not described; written as Mean")
    _instruments(config, tl, out)
    _plantings(config, out)
    _events(config, out)
    target.mkdir(parents=True, exist_ok=True)
    main = target / f"{site_id}_BADM.csv"
    with main.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["SITE_ID", "GROUP_ID", "VARIABLE_GROUP", "VARIABLE", "DATAVALUE"])
        w.writerows(out.rows)
    side = target / f"{site_id}_BADM_unmapped.csv"
    with side.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["station_item", "value", "reason"])
        w.writerows(out.unmapped)
    return [main, side]


def _height(out: _Rows, t: datetime, v: float) -> None:
    out.group("HEIGHTC", {"HEIGHTC": v, "HEIGHTC_STATISTIC": "Mean", "HEIGHTC_DATE": _ts(t)})


def _plantings(config: Config, out: _Rows) -> None:
    """Planting and harvest dates as management groups."""
    for t, what, p in config.station.crop_events():
        crop = config.station.crops[p.crop]
        name = " ".join(x for x in (crop.name, crop.variety, p.note) if x)
        group, value = (
            ("DM_PLANTING", "Sowing crop seeds")
            if what == "planting"
            else ("DM_AGRICULTURE", "Harvest")
        )
        out.group(group, {group: value, "DM_DATE": _ts(t), "DM_COMMENT": name or None})


def _instruments(config: Config, tl, out: _Rows) -> None:
    from ..instruments import model_info

    seen: set[tuple[str, str]] = set()
    for t, st in zip(tl.times, tl.states, strict=True):
        for name, pos in st.positions.items():
            # One entry per unit and position, dated when the unit went in.
            if pos.unit is None or (pos.unit, name) in seen:
                continue
            seen.add((pos.unit, name))
            unit = st.equipment[pos.unit]
            model = INST_MODEL.get(unit.model)
            if model is None:
                out.note(f"equipment.{unit.id}", unit.model, "no confirmed BADM INST_MODEL value")
                continue
            info = model_info(unit.model)
            values: dict[str, object] = {
                "INST_MODEL": model,
                "INST_SN": unit.serial or unit.id,
                "INST_DATE": _ts(t),
                "INST_FIRMWARE": unit.firmware,
            }
            if info.kind == "sonic":
                values["INST_SA_OFFSET_NORTH"] = pos.north_offset_deg % 360.0
                sonic = unit.sonic
                values["INST_SA_WIND_FORMAT"] = _WIND_FORMAT[sonic.wind_format if sonic else "uvw"]
                if info.firm == "gill":
                    align = sonic.axis_reference if sonic else "spar"
                    values["INST_SA_GILL_ALIGN"] = align.capitalize()
            if info.path_type == "closed" and pos.tube.length_m > 0.0:
                values["INST_GA_CP_TUBE_LENGTH"] = pos.tube.length_m * 100.0
                values["INST_GA_CP_TUBE_IN_DIAM"] = pos.tube.diameter_m * 1000.0
                values["INST_GA_CP_FLOW_RATE"] = pos.tube.flow_rate_lpm
            out.group("INST", values)
            out.note(
                f"positions.{name}",
                f"height {pos.height_m} m, separation {pos.separation_m}",
                "heights and separations belong to BADM INSTPAIR, not vendored yet",
            )


def _events(config: Config, out: _Rows) -> None:
    grazing_start: datetime | None = None
    for e in sorted(config.station.log, key=lambda e: e.time):
        if e.event is None:
            continue
        if e.event is Event.GRAZING_START:
            grazing_start = e.time
            continue
        if e.event is Event.GRAZING_END:
            out.group(
                "DM_GRAZE",
                {
                    "DM_GRAZE": "Other",
                    "DM_DATE_START": _ts(grazing_start or e.time),
                    "DM_DATE_END": _ts(e.time),
                    "DM_COMMENT": e.note,
                },
            )
            grazing_start = None
            continue
        if e.event not in EVENTS:
            continue
        group, value = EVENTS[e.event]
        comment = " ".join(x for x in (e.event.value if value is None else None, e.note) if x)
        out.group(
            group,
            {group: value or "Other", "DM_DATE": _ts(e.time), "DM_COMMENT": comment or None},
        )
