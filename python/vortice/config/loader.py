# SPDX-License-Identifier: AGPL-3.0-or-later
"""Loading station and processing files (plan 03, CFG-2)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from .processing import Processing
from .station import Station


class ConfigError(ValueError):
    """A configuration file that can't be loaded, with the file and key path."""


def _read(path: Path) -> dict[str, object]:
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(f"{path}: file not found") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None


def _validate[T: (Station, Processing)](model: type[T], data: dict[str, object], path: Path) -> T:
    try:
        return model.model_validate(data)
    except ValidationError as e:
        try:
            text = path.read_text()
        except OSError:
            text = ""
        lines = []
        for err in e.errors():
            loc = [p for p in err["loc"] if not (isinstance(p, str) and "[" in p)]
            where = ".".join(str(p) for p in loc) or "(top)"
            line = line_of(text, loc) if text else None
            at = f" (line {line})" if line else ""
            lines.append(f"  {where}{at}: {err['msg']}")
        raise ConfigError(f"{path}:\n" + "\n".join(lines)) from None


def line_of(text: str, loc: list) -> int | None:
    """The line a TOML key path points to, found by walking the text: a table header
    for the path, a `key =` (or dotted `key.`) line, the n-th `[[array]]` header or
    the n-th `{` of an inline array. Best effort: None when the path isn't found."""
    import re

    lines = text.splitlines()
    i = 0
    path: list[str] = []
    found: int | None = None
    for part in loc:
        if isinstance(part, int):
            header = re.compile(rf"^\s*\[\[\s*{re.escape('.'.join(path))}\s*\]\]")
            hits = [j for j in range(i, len(lines)) if header.match(lines[j])]
            if len(hits) > part:
                i = found = hits[part]
                continue
            items = [j for j in range(i, len(lines)) if lines[j].lstrip().startswith("{")]
            if len(items) > part:
                i = found = items[part]
                continue
            return found + 1 if found is not None else None
        path.append(str(part))
        key = re.escape(str(part))
        header = re.compile(rf"^\s*\[\[?\s*([\w.-]+\.)?{key}\s*\]\]?")
        assign = re.compile(rf"^\s*([\w.-]+\.)?{key}\s*(=|\.)")
        inline = re.compile(rf"[{{,]\s*{key}\s*=")
        hit = next(
            (
                j
                for j in range(i, len(lines))
                if header.match(lines[j]) or assign.match(lines[j]) or inline.search(lines[j])
            ),
            None,
        )
        if hit is None:
            break
        i = found = hit
    return found + 1 if found is not None else None


def load_station(path: str | Path) -> Station:
    p = Path(path)
    station = _validate(Station, _read(p), p)
    _instruments(station, p)
    _strict(station, p)
    return station


def _strict(station: Station, path: Path) -> None:
    """What would otherwise fail silently (plan 03, CFG-8): a gas without its
    quantity, an air temperature or pressure without units, and any unit vortice
    doesn't recognize for its variable's dimension. A log that doesn't replay is left
    to the run and `station check`, which report it."""
    from ..data.roles import ROLES, Role
    from ..data.units import UnitError, conversion
    from ..station.state import StationError, replay

    try:
        timeline = replay(station)
    except StationError:
        return
    problems: dict[str, str] = {}
    for st in timeline.states:
        for v in st.variables.values():
            if v.id in problems:
                continue
            if v.role is Role.GAS and v.quantity is None:
                problems[v.id] = (
                    "a gas needs `quantity` (molar_density, mole_fraction or mixing_ratio)"
                )
            elif v.role in (Role.AIR_TEMPERATURE, Role.AIR_PRESSURE) and not v.units:
                problems[v.id] = f"{v.role.value} needs `units`"
            elif v.units and (dim := ROLES[v.role].dimension) is not None:
                try:
                    conversion(dim, v.units, v.species)
                except UnitError as e:
                    problems[v.id] = str(e)
    if problems:
        lines = [f"  variables.{k}: {m}" for k, m in problems.items()]
        raise ConfigError(f"{path}:\n" + "\n".join(lines))


def _instruments(station: Station, path: Path) -> None:
    """Register the station's own models and check every sonic and analyzer has a
    complete one (plan 04, STN-13)."""
    from ..instruments.models import missing_fields, model_info, register

    try:
        register(station.instrument_models)
        for e in station.equipment:
            if e.kind.value not in ("sonic", "gas_analyzer"):
                continue
            info = model_info(e.model)
            if lacks := missing_fields(info):
                raise ValueError(
                    f"equipment {e.id!r}: model {e.model!r} lacks {', '.join(lacks)}; "
                    f"declare an [[instrument_models]] entry with base = {e.model!r}"
                )
            # An integrated sonic (IRGASON) brings its analyzer head along: the head's
            # optics are needed by every gas flux, so a station is complete only with them.
            if e.kind.value == "sonic" and info.gas_head:
                head = model_info(info.gas_head)
                if lacks := missing_fields(head):
                    raise ValueError(
                        f"equipment {e.id!r}: the gas analyzer head {info.gas_head!r} of "
                        f"model {e.model!r} lacks {', '.join(lacks)}; declare an "
                        f"[[instrument_models]] entry with base = {info.gas_head!r}, then "
                        f"another with base = {e.model!r} and gas_head set to it"
                    )
    except (KeyError, ValueError) as err:
        raise ConfigError(f"{path}: {err}") from None


@dataclass(frozen=True)
class Config:
    """A processing config with its station, paths resolved against their files."""

    processing: Processing
    station: Station
    processing_path: Path
    station_path: Path
    system: str | None = None  # the EC system a run processes, when several exist
    # A secondary channel of the system (plan 15, S2): its analyzer positions.
    channel: tuple[str, ...] | None = None

    def resolve(self, relative: str, *, from_station: bool = True) -> Path:
        base = (self.station_path if from_station else self.processing_path).parent
        p = Path(relative)
        return p if p.is_absolute() else (base / p).resolve()


def load(path: str | Path) -> Config:
    """Load a processing config and its station; a station file alone gets the defaults."""
    p = Path(path)
    data = _read(p)
    if data.get("kind") == "station":
        station = _validate(Station, data, p)
        _instruments(station, p)
        _strict(station, p)
        return Config(Processing(station=p.name), station, p, p)
    processing = _validate(Processing, data, p)
    station_path = (p.parent / processing.station).resolve()
    station = load_station(station_path)
    _cross(processing, station, p, station_path)
    return Config(processing, station, p, station_path)


def _cross(processing: Processing, station: Station, path: Path, station_path: Path) -> None:
    """Every id the processing config names exists in its station (plan 03, CFG-3)."""
    from ..data.roles import Role
    from ..station.state import StationError, replay

    try:
        timeline = replay(station)
    except StationError:
        return  # the run and `station check` report it
    variables: dict = {}
    systems: set[str] = set()
    for st in timeline.states:
        variables |= st.variables
        systems |= {p.system for p in st.positions.values() if p.system}
    series = {x.id for x in station.series} | {x.quantity for x in station.series}
    bad: list[str] = []

    def need(key: str, var: str | None) -> None:
        if var is not None and var not in variables:
            bad.append(f"  {key}: no variable {var!r} in the station")

    proc = processing.processing
    for sid, choice in processing.systems.items():
        if sid not in systems:
            bad.append(f"  systems.{sid}: no system {sid!r} in the station")
        for sp, var in choice.primary.items():
            need(f"systems.{sid}.primary.{sp}", var)
            v = variables.get(var)
            if v is not None and (v.role is not Role.GAS or (v.species or v.id) != sp):
                bad.append(f"  systems.{sid}.primary.{sp}: {var!r} is not a {sp} gas")
        if choice.water not in (None, "biomet"):
            need(f"systems.{sid}.water", choice.water)
    for key, ids in processing.biomet.sources.items():
        for var in ids:
            need(f"biomet.sources.{key}", var)
    for key in proc.series:
        if key not in series and key != "canopy":
            bad.append(f"  processing.series.{key}: no series {key!r} in the station")
    need("processing.timelag.reference_variable", proc.timelag.reference_variable)
    for i, f in enumerate(processing.filters.records):
        need(f"filters.records[{i}].variable", f.variable)
    if bad:
        raise ConfigError(f"{path} (station {station_path}):\n" + "\n".join(bad))
