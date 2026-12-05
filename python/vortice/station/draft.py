# SPDX-License-Identifier: AGPL-3.0-or-later
"""Drafts from data files (plan 14, API-7): the equipment and log entries GHG metadata
implies (`vortice station from-ghg`), and a draft station from a set of data files
(`vortice station new`). A draft is a starting point for a person: anything the files
don't say is left for them, marked, never guessed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import tomlkit

from ..io.facts import Fact, inspect, read_facts, sniff

_SONIC_FIRMS = {"csi", "gill", "metek", "young"}


@dataclass
class Proposal:
    """Equipment and log entries proposed from GHG metadata, with notes on what the
    metadata didn't settle."""

    equipment: list[dict[str, Any]] = field(default_factory=list)
    entries: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_toml(self) -> str:
        doc = tomlkit.document()
        for n in self.notes:
            doc.add(tomlkit.comment(n))
        if self.equipment:
            doc["equipment"] = self.equipment
        log = tomlkit.aot()
        for e in self.entries:
            log.append(e)
        if self.entries:
            doc["log"] = log
        return tomlkit.dumps(doc)


def _start(path: Path) -> datetime | None:
    m = re.match(r"(\d{4}-\d{2}-\d{2}T\d{6})", path.name)
    return datetime.strptime(m.group(1), "%Y-%m-%dT%H%M%S") if m else None


def _model(raw: str) -> str:
    return re.sub(r"_\d+$", "", raw.strip().lower())


def _instruments(facts: list[Fact]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for f in facts:
        if f.key.startswith("instrument."):
            _, n, key = f.key.split(".", 2)
            out.setdefault(n, {})[key] = f.value
    return out


def from_ghg(paths: Sequence[str | Path]) -> Proposal:
    """One entry per change of the archives' metadata (the first archive gives the
    installation), dated by the archive's start, with the archive as `source`."""
    from ..instruments import MODELS

    prop = Proposal()
    units: dict[str, dict[str, Any]] = {}
    previous: dict[str, Any] | None = None
    archives = sorted((Path(p) for p in paths), key=lambda p: (_start(p) or datetime.min, p.name))
    for path in archives:
        facts = read_facts(path)
        ins = _instruments(facts)
        positions: dict[str, dict[str, Any]] = {}
        analyzers = 0
        for _n, i in sorted(ins.items()):
            model = _model(str(i.get("model", "")))
            if not model:
                continue
            kind = MODELS[model].kind if model in MODELS else None
            if kind is None:
                kind = "sonic" if i.get("manufacturer") in _SONIC_FIRMS else "gas_analyzer"
                prop.notes.append(f"{path.name}: model {model!r} is not in the model tables")
            uid = f"{model}-{i.get('serial', 'unknown')}"
            unit = {"id": uid, "kind": kind, "model": model}
            if i.get("serial"):
                unit["serial"] = str(i["serial"])
            if i.get("firmware"):
                unit["firmware"] = str(i["firmware"])
            if kind == "sonic" and (i.get("wind_format") or i.get("axis_reference")):
                unit["sonic"] = {
                    k: str(i[k]) for k in ("wind_format", "axis_reference") if i.get(k)
                }
            units.setdefault(uid, unit)
            if kind == "sonic":
                name = "sonic"
                pos: dict[str, Any] = {"unit": uid, "system": "ec"}
                if "height_m" in i:
                    pos["height_m"] = i["height_m"]
                if "north_offset_deg" in i:
                    pos["north_offset_deg"] = i["north_offset_deg"]
            else:
                analyzers += 1
                name = "irga" if analyzers == 1 else f"irga_{analyzers}"
                pos = {"unit": uid, "system": "ec"}
                sep = {
                    k: i[f"separation_{k}_m"]
                    for k in ("north", "east", "vertical")
                    if f"separation_{k}_m" in i
                }
                if sep:
                    pos["separation_m"] = sep
                if MODELS.get(model) and MODELS[model].path_type == "closed":
                    pos["tube"] = {
                        "length_m": i.get("tube_length_m", 0.0),
                        "diameter_m": i.get("tube_diameter_m", 0.0),
                        "flow_rate_lpm": i.get("tube_flow_rate_lpm", 0.0),
                    }
            positions[name] = pos
        if positions == previous:
            continue
        at = _start(path) or datetime.min
        entry: dict[str, Any] = {
            "at": at,
            "event": "installation" if previous is None else "swap",
            "source": path.name,
            "positions": positions,
        }
        prop.entries.append(entry)
        previous = positions
    prop.equipment = list(units.values())
    return prop


_ROLES = {
    "u": ("wind_u", None),
    "v": ("wind_v", None),
    "w": ("wind_w", None),
    "ts": ("sonic_temperature", None),
    "t_sonic": ("sonic_temperature", None),
    "sos": ("sonic_temperature", None),
    "co2": ("gas", "co2"),
    "h2o": ("gas", "h2o"),
    "ch4": ("gas", "ch4"),
    "n2o": ("gas", "n2o"),
}


_UNIT = re.compile(r"^(?P<name>.*?)\s*\((?P<unit>[^)]*)\)\s*$")
# LI-COR's GHG column names (with their units in parentheses).
_LICOR = (
    (re.compile(r"^aux \d+ - u$"), "u", {"role": "wind_u"}),
    (re.compile(r"^aux \d+ - v$"), "v", {"role": "wind_v"}),
    (re.compile(r"^aux \d+ - w$"), "w", {"role": "wind_w"}),
    (re.compile(r"^aux \d+ - ts$"), "ts", {"role": "sonic_temperature"}),
    (re.compile(r"^temperature$"), "air_t", {"role": "air_temperature"}),
    (re.compile(r"^pressure$"), "air_p", {"role": "air_pressure"}),
    (re.compile(r"^diagnostic value$"), "diag", {"role": "diagnostic"}),
)
_UNITS = {"c": "degC", "kpa": "kPa", "m/s": "m s-1"}


def _guess(column: str) -> tuple[str, dict[str, Any]] | None:
    """A variable id and its declaration for a column whose role its name settles."""
    m = _UNIT.match(column)
    name, unit = (m["name"], m["unit"]) if m else (column, None)
    low = name.strip().lower()
    for pattern, vid, decl in _LICOR:
        if pattern.match(low):
            out = dict(decl)
            if unit:
                out["units"] = _UNITS.get(unit.lower(), unit)
            return vid, out
    gas = re.match(r"^(co2|h2o|ch4|n2o)( dry)?$", low)
    if gas:
        out = {"role": "gas", "species": gas[1]}
        if unit:
            out["units"] = unit
            if "m^3" in unit or "m3" in unit:
                out["quantity"] = "molar_density"
            elif gas[2]:
                out["quantity"] = "mixing_ratio"
        return gas[1] + ("_dry" if gas[2] else ""), out
    role = _ROLES.get(low)
    if role is None:
        return None
    decl = {"role": role[0], **({"species": role[1]} if role[1] else {})}
    if unit:
        decl["units"] = _UNITS.get(unit.lower(), unit)
    return low, decl


# LI-COR biomet names (the prefix before `_1_1_1`) -> role.
_BIOMET = {
    "TA": "air_temperature",
    "PA": "air_pressure",
    "RH": "relative_humidity",
    "SWIN": "global_radiation",
    "SW_IN": "global_radiation",
    "RG": "global_radiation",
    "LWIN": "longwave_in",
    "LW_IN": "longwave_in",
    "PPFD": "ppfd",
    "RN": "net_radiation",
    "NETRAD": "net_radiation",
    "SHF": "soil_heat_flux",
    "G": "soil_heat_flux",
    "P": "precipitation",
    "P_RAIN": "precipitation",
    "SWC": "soil_water_content",
    "TS": "soil_temperature",
    "WS": "wind_speed",
    "WD": "wind_direction",
}
_BIOMET_UNITS = {
    "C": "degC",
    "K": "K",
    "kPa": "kPa",
    "Pa": "Pa",
    "%": "%",
    "W/m^2": "W m-2",
    "umol/m^2/s^1": "umol m-2 s-1",
    "mm": "mm",
    "m/s": "m s-1",
    "degrees": "deg",
}


def _ghg_biomet(path: Path) -> tuple[list[str], dict[str, str], float | None] | None:
    """The embedded biomet stream of an archive: its columns, their units, the step."""
    import zipfile

    import numpy as np

    with zipfile.ZipFile(path) as zf:
        member = next((n for n in zf.namelist() if n.endswith("-biomet.data")), None)
        if member is None:
            return None
        text = zf.read(member).decode("utf-8", "replace").splitlines()
    header = next((ln for ln in text if ln.startswith("DATAH")), None)
    if header is None:
        return None
    units: dict[str, str] = {}
    cols: list[str] = []
    for raw in header.split("\t")[3:]:
        m = re.match(r"^(.*?)\s*\(([^)]*)\)\s*$", raw)
        name, unit = (m[1], m[2]) if m else (raw, "")
        if name == "CHK":
            continue
        cols.append(name)
        units[name] = unit
    from ..config.station import Stream, TimestampSpec
    from ..io.readers import reader_for

    stream = Stream(
        id="b",
        format="ghg_biomet",
        files=[str(path)],
        sampling="1 min",
        timestamp=TimestampSpec(column="TIMESTAMP"),
    )
    df = reader_for(stream).read(path, cols)
    us = df["TIMESTAMP"].sort().dt.epoch("us").to_numpy()
    step = None
    if us.size > 1:
        vals, counts = np.unique(np.diff(us), return_counts=True)
        step = float(vals[np.argmax(counts)]) / 1e6
    return cols, units, step


def from_files(paths: Sequence[str | Path], name: str = "site") -> str:
    """A draft station (TOML text) from data files: one stream per folder and format,
    its sampling from the timestamps, the site facts the files state, the GHG
    metadata's equipment and positions, and variables for the columns whose role is
    unambiguous; every other column is listed for the user to declare."""
    files = sorted(Path(p) for p in paths)
    groups: dict[tuple[Path, str], list[Path]] = {}
    for p in files:
        groups.setdefault((p.parent, sniff(p)), []).append(p)
    facts = [f for p in files[:1] for f in read_facts(p)]
    site = {f.key.split(".", 1)[1]: f.value for f in facts if f.key.startswith("site.")}
    doc = tomlkit.document()
    doc.add(tomlkit.comment("Draft from data files: check every value, fill every TODO."))
    doc["schema_version"] = 1
    doc["kind"] = "station"
    ghg = [p for (_, fmt), ps in groups.items() if fmt == "ghg" for p in ps]
    prop = from_ghg(ghg) if ghg else Proposal()
    if prop.equipment:
        doc["equipment"] = prop.equipment
    s = tomlkit.table()
    s["name"] = str(site.get("name", name))
    for key in ("latitude_deg", "longitude_deg", "altitude_m"):
        value = site.get(key)
        s[key] = value if isinstance(value, float) else 0.0
        if not isinstance(value, float) or value == 0.0:
            s[key].comment("TODO: not stated by the files (or stated as 0)")
    zone = next((f.value for f in facts if f.key == "stream.timezone"), None)
    s["timezone"] = str(zone) if zone else "UTC"
    if not zone:
        s["timezone"].comment("TODO: the zone the data timestamps are in")
    doc["site"] = s
    streams = tomlkit.aot()
    variables: dict[str, dict[str, Any]] = {}
    undeclared: list[str] = []
    for i, ((folder, fmt), ps) in enumerate(sorted(groups.items())):
        sid = f"s{i + 1}" if len(groups) > 1 else "hf"
        info = inspect(ps[0])
        st = tomlkit.table()
        st["id"] = sid
        st["format"] = fmt
        st["paths"] = [str(folder)]
        st["pattern"] = f"*{ps[0].suffix}"
        hz = 1.0 / info.step_s if info.step_s else None
        if hz and hz >= 1.0 and abs(hz - round(hz)) < 1e-6:
            st["sampling"] = f"{round(hz)} Hz"
        elif info.step_s:
            st["sampling"] = f"{info.step_s:g} s"
        else:
            st["sampling"] = "TODO"
        streams.append(st)
        for col in info.columns:
            guess = _guess(col)
            if guess is None or guess[0] in variables:
                undeclared.append(f"{sid}.{col}")
                continue
            vid, var = guess
            variables[vid] = {"stream": sid, "column": col, **var}
    for (folder, fmt), ps in sorted(groups.items()):
        if fmt != "ghg":
            continue
        found = _ghg_biomet(ps[0])
        if found is None:
            continue
        cols, units, step = found
        st = tomlkit.table()
        st["id"] = "biomet"
        st["format"] = "ghg_biomet"
        st["paths"] = [str(folder)]
        st["pattern"] = f"*{ps[0].suffix}"
        st["sampling"] = f"{step:g} s" if step else "TODO"
        streams.append(st)
        for col in cols:
            role = _BIOMET.get(re.sub(r"(_\d+)+$", "", col).upper())
            if role is None:
                undeclared.append(f"biomet.{col}")
                continue
            var: dict[str, Any] = {"stream": "biomet", "column": col, "role": role}
            unit = units.get(col, "")
            if unit and unit != "other":
                var["units"] = _BIOMET_UNITS.get(unit, unit)
            variables[col.lower()] = var
        break
    doc["streams"] = streams
    entry = tomlkit.table()
    if prop.entries:
        first = prop.entries[0]
        entry["at"] = first["at"]
        entry["event"] = "installation"
        entry["source"] = first["source"]
        entry["positions"] = first["positions"]
    else:
        entry["at"] = datetime(2000, 1, 1)
        entry["at"].comment("TODO: when the installation started")
    entry["variables"] = variables
    log = tomlkit.aot()
    log.append(entry)
    for e in prop.entries[1:]:
        log.append(e)
    doc["log"] = log
    if any(v["role"] == "gas" for v in variables.values()):
        doc.add(tomlkit.comment("TODO: give each gas its quantity and units, and each"))
        doc.add(tomlkit.comment("variable its position."))
    for c in undeclared:
        doc.add(tomlkit.comment(f"column not declared: {c}"))
    for n in prop.notes:
        doc.add(tomlkit.comment(n))
    return tomlkit.dumps(doc)


__all__ = ["Proposal", "from_files", "from_ghg"]
