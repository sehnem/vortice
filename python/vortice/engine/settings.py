# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-period settings resolved from the processing config and the station state
(plan 04, STN-2; plan 06)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from functools import cache

import numpy as np

from ..config.loader import Config
from ..config.station import Equipment, Stream
from ..data.roles import ROLES, Role
from ..instruments import InstrumentModelInfo, model_info
from ..instruments.models import missing_fields
from ..io.timing import interval_us
from ..station.state import StationState

# The order statistics are reported in: wind, sonic temperature, gases (CO2, H2O,
# CH4, N2O, others), cell temperature and pressure, air temperature and pressure.
_ROLE_ORDER = {
    Role.WIND_U: 0,
    Role.WIND_V: 1,
    Role.WIND_W: 2,
    Role.SONIC_TEMPERATURE: 3,
    Role.GAS: 4,
    Role.CELL_TEMPERATURE: 8,
    Role.CELL_TEMPERATURE_IN: 9,
    Role.CELL_TEMPERATURE_OUT: 10,
    Role.CELL_PRESSURE: 11,
    Role.AIR_TEMPERATURE: 12,
    Role.AIR_PRESSURE: 13,
}
_SPECIES_ORDER = {"co2": 0, "h2o": 1, "ch4": 2, "n2o": 3}
_ANEMOMETER_TARGETS = frozenset({Role.WIND_U, Role.WIND_V, Role.WIND_W, Role.SONIC_TEMPERATURE})
_ANALYZER_TARGETS = frozenset({Role.GAS, Role.CELL_PRESSURE})


@dataclass(frozen=True)
class VariableInfo:
    id: str
    role: Role
    stream: str
    column: str
    units: str | None
    species: str | None
    quantity: str | None
    position: str | None
    model: str | None
    scale: tuple[float, float] | None = None  # (gain, offset) on the recorded value
    reference_gas: str | None = None  # COR-5
    reference_scale: float = 1.0


type Coefficients = tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]


@dataclass(frozen=True)
class SonicCorrections:
    """The sonic's frame and corrections for a period (plan 08, COR-1..COR-3)."""

    frame: str | None = None  # the model's frame transformation
    wind_format: str = "uvw"
    axis_reference: str = "spar"
    cross_wind: Coefficients | None = None  # (A, B, C), None when not corrected
    angle_of_attack: str = "none"
    w_boost: str | None = None  # "apply" the WindMaster gain, or "remove" it first


@dataclass(frozen=True)
class PeriodSettings:
    deployment: str
    system: str
    sample_ids: tuple[str, ...]
    variables: dict[str, VariableInfo]
    diagnostics: dict[str, str] = field(default_factory=dict)  # diag var -> layout
    diagnostic_targets: dict[str, tuple[str, ...]] = field(default_factory=dict)
    sonic_model: str = ""
    north_offset_deg: float = 0.0
    # The declination included in north_offset_deg and its origin (declared, igrf).
    declination: tuple[float, str | None] = (0.0, None)
    wind_offsets: tuple[float, float, float] = (0.0, 0.0, 0.0)
    expected_samples: int = 0
    interval_us: int = 0
    max_missing_pct: float = 10.0
    count_absent: bool = True  # absent records count as missing samples
    numerics: str = "sequential"
    path_type: dict[str, str | None] = field(default_factory=dict)  # gas var -> open|closed
    ec_stream: str = ""  # the sonic's stream; other streams' columns are namespaced
    water_source: str | None = None  # analyzer, or biomet (plan 15, S14)
    sonic: SonicCorrections = field(default_factory=SonicCorrections)
    # Wind directions whose samples are removed: open intervals (start, end), degrees.
    excluded_sectors: tuple[tuple[float, float], ...] = ()
    # Record filters: (variable, threshold, above).
    record_filters: tuple[tuple[str, float, bool], ...] = ()


def cross_wind_coefficients(info: InstrumentModelInfo) -> Coefficients | None:
    """Liu et al. (2001) coefficients of a sonic model: from its transducer half-angle
    φ, or literal; None when it has none (no correction)."""
    if info.cross_wind_angle_deg is not None:
        phi = info.cross_wind_angle_deg * np.pi / 180.0
        c2 = np.cos(phi) ** 2
        a = (float(1.0 - c2), float(1.0 - 0.25 * c2), float(1.0 - 0.25 * c2))
        b = (1.0, float(1.0 - 0.75 * c2), float(1.0 - 0.75 * c2))
        c = (0.0, float(0.5 * np.sqrt(3.0) * c2), float(-0.5 * np.sqrt(3.0) * c2))
        return a, b, c
    if info.cross_wind_a is not None and info.cross_wind_b and info.cross_wind_c:
        return info.cross_wind_a, info.cross_wind_b, info.cross_wind_c
    return None


_EC_STREAM: dict[int, str] = {}


def _ec_stream_id(config: Config) -> str:
    key = id(config)
    if key not in _EC_STREAM:
        _EC_STREAM[key] = ec_stream(config).id
    return _EC_STREAM[key]


DERIVED_CELL_TEMPERATURE = "cell_t"


def _derive_cell_temperature(infos: dict[str, VariableInfo]) -> None:
    """Without a cell temperature, one derived from the analyzer's thermistors (filled
    in `prepare`), in place."""
    roles = {i.role: i for i in infos.values()}
    if Role.CELL_TEMPERATURE in roles:
        return
    src = roles.get(Role.CELL_TEMPERATURE_IN) or roles.get(Role.CELL_TEMPERATURE_OUT)
    if src is None or DERIVED_CELL_TEMPERATURE in infos:
        return
    infos[DERIVED_CELL_TEMPERATURE] = VariableInfo(
        id=DERIVED_CELL_TEMPERATURE,
        role=Role.CELL_TEMPERATURE,
        stream="",
        column="",
        units=None,
        species=None,
        quantity=None,
        position=src.position,
        model=src.model,
    )


def declination(state: StationState, reference: str, t: datetime) -> tuple[float, str | None]:
    """The magnetic declination to add to a north offset measured with a compass, with
    its origin: the site's declared value, else IGRF-14 for the site on the period's
    day (plan 04, STN-9). Nothing for a true-north reference."""
    if reference != "magnetic":
        return 0.0, None
    d = state.site.magnetic_declination_deg
    if d is not None:
        return d, "declared"
    site = state.site
    return _igrf(site.latitude_deg, site.longitude_deg, site.altitude_m, t.date()), "igrf"


@cache
def _igrf(lat: float, lon: float, alt_m: float, day: date) -> float:
    from ..station.igrf import declination_deg

    return declination_deg(lat, lon, alt_m, datetime.combine(day, datetime.min.time()))


def _interval(start: float, end: float) -> tuple[tuple[float, float], ...]:
    """An open sector from `start` clockwise to `end`, split at north if it crosses it."""
    start, end = start % 360.0, end % 360.0
    if start == end:
        return ()
    if start < end:
        return ((start, end),)
    return ((start, 360.0), (-1.0, end))


def excluded_sectors(config: Config, state: StationState, sonic_position: str) -> tuple:
    """The wind-direction sectors to exclude at a date (plan 07, SCR-9): absolute ones,
    the mast's (its azimuth, by default behind the sonic, ± a half width) and every
    obstacle in place (widened by the half width)."""
    out: list[tuple[float, float]] = []
    pos = state.positions[sonic_position]
    for sec in config.processing.filters.wind_direction.exclude:
        hw = sec.half_width_deg
        if sec.sector == "mast":
            az = pos.mast_azimuth_deg
            if az is None:
                az = (pos.north_offset_deg + 180.0) % 360.0
            if hw >= 180.0:
                out.append((-1.0, 360.0))
            elif hw > 0.0:
                out += _interval(az - hw, az + hw)
        elif sec.sector == "obstacles":
            for ob in state.obstacles.values():
                out += _interval(ob.from_deg - hw, ob.to_deg + hw)
        elif sec.from_deg is not None and sec.to_deg is not None:
            out += _interval(sec.from_deg, sec.to_deg)
    return tuple(out)


def _sonic_corrections(config: Config, unit: Equipment) -> SonicCorrections:
    """The sonic's frame, cross-wind and angle-of-attack settings for a period."""
    info = model_info(unit.model)
    sc = config.processing.processing.sonic
    cw = sc.cross_wind == "on" or (sc.cross_wind == "auto" and info.cross_wind_default)
    aoa = sc.angle_of_attack
    if aoa == "auto":
        aoa = info.angle_of_attack or "none"
    elif aoa != "none" and aoa != info.angle_of_attack:
        raise ValueError(f"angle_of_attack {aoa!r} does not apply to a {unit.model} sonic")
    settings = unit.sonic
    bug = bool(settings and settings.w_boost_bug)
    if aoa == "none":
        boost = "apply" if bug else None
    else:
        boost = "remove" if aoa == "nakai_12" and not bug else None
    return SonicCorrections(
        frame=info.frame,
        wind_format=settings.wind_format if settings else "uvw",
        axis_reference=settings.axis_reference if settings else "spar",
        cross_wind=cross_wind_coefficients(info) if cw and not info.cross_wind_on_board else None,
        angle_of_attack=aoa,
        w_boost=boost,
    )


def _order_key(v: VariableInfo) -> tuple[int, int, str]:
    species = _SPECIES_ORDER.get(v.species or "", 4) if v.role is Role.GAS else 0
    return (_ROLE_ORDER[v.role], species, v.id)


def systems(config: Config) -> list[str]:
    """The EC systems of the station, in order of first appearance."""
    from ..station.state import replay

    out: list[str] = []
    for st in replay(config.station).states:
        for p in st.positions.values():
            if (
                p.system is not None
                and p.unit is not None
                and st.is_sonic_position(p.name)
                and p.system not in out
            ):
                out.append(p.system)
    return out


def for_system(config: Config, system: str) -> Config:
    """The config of one of the station's EC systems."""
    from dataclasses import replace

    return replace(config, system=system)


def ec_stream(config: Config) -> Stream:
    """The stream the EC system's sonic is read from: the period frames come from it,
    every other stream is biomet. With several systems, the config's system's."""
    from ..station.state import replay

    for st in replay(config.station).states:
        for v in st.variables.values():
            if v.role is not Role.WIND_U or v.stream is None:
                continue
            pos = st.positions.get(v.position or "")
            if config.system is not None and (pos is None or pos.system != config.system):
                continue
            return next(s for s in config.station.streams if s.id == v.stream)
    if config.system is not None:
        raise ValueError(f"system {config.system!r} has no wind_u variable")
    return config.station.streams[0]


# An analyzer position's variables that belong to its channel only; the others (air
# temperature and pressure, humidity, user variables) are shared by every channel.
_ANALYZER_OWN = frozenset(
    {
        Role.GAS,
        Role.CELL_TEMPERATURE,
        Role.CELL_TEMPERATURE_IN,
        Role.CELL_TEMPERATURE_OUT,
        Role.CELL_PRESSURE,
        Role.FLOW_RATE,
        Role.SIGNAL_STRENGTH,
        Role.DIAGNOSTIC,
    }
)


@dataclass(frozen=True)
class Channel:
    """A secondary channel (plan 15, S2): analyzers measuring a gas the primary
    channel already has, processed against the same sonic. `positions` are its
    analyzers (and the water reference's, for an analyzer without H2O); `reported`
    the gas variables whose results it contributes."""

    positions: tuple[str, ...]
    reported: tuple[str, ...]
    water: str | None = None  # the borrowed water variable, if any


def channel_plan(
    config: Config, state: StationState, system: str
) -> tuple[dict[str, str], list[Channel]]:
    """The primary gas variable per species (`systems.<id>.primary`, else the first
    declared) and the secondary channels, one per analyzer position holding a
    non-primary gas."""
    positions = {p.name for p in state.systems().get(system, [])}
    fast = _ec_stream_id(config)
    gas = [
        v
        for v in state.variables.values()
        if v.role is Role.GAS and v.position in positions and v.stream == fast and v.column
    ]
    choice = config.processing.systems.get(system)
    primary: dict[str, str] = {}
    for v in gas:
        sp = v.species or v.id
        wanted = choice.primary.get(sp) if choice else None
        if wanted is not None:
            primary[sp] = wanted
        else:
            primary.setdefault(sp, v.id)
    chosen = choice.water if choice and choice.water != "biomet" else None
    water = chosen or primary.get("h2o")
    out: list[Channel] = []
    for pos in dict.fromkeys(v.position for v in gas):
        mine = [v for v in gas if v.position == pos]
        extra = tuple(v.id for v in mine if primary.get(v.species or v.id) != v.id)
        if not extra:
            continue
        has_water = any(v.species == "h2o" for v in mine)
        wpos = state.variables[water].position if water and not has_water else None
        out.append(
            Channel(
                (pos or "",) + ((wpos,) if wpos and wpos != pos else ()),
                extra,
                water if wpos else None,
            )
        )
    if config.processing.processing.fast_temperature.use == "second_channel":
        # A fast thermocouple's own sensible heat flux (plan 15, S12).
        for v in state.variables.values():
            if v.role is Role.FAST_TEMPERATURE and v.stream == fast and v.column:
                out.append(Channel((f"@{v.id}",), (v.id,)))
    return primary, out


def fast_channel(config: Config) -> str | None:
    """The fast-temperature variable a second-H channel run is for."""
    ch = config.channel
    return ch[0][1:] if ch and ch[0].startswith("@") else None


def _in_channel(
    config: Config, state: StationState, plan: tuple[dict[str, str], list[Channel]], v
) -> bool:
    """Whether a variable of the system belongs to the run's channel."""
    if v.role not in _ANALYZER_OWN or v.position is None:
        return True
    pos = state.positions.get(v.position)
    if pos is None or not state.is_analyzer_position(pos.name):
        return True
    primary, channels = plan
    if not channels:
        return True
    if config.channel is None or fast_channel(config) is not None:
        if v.role is Role.GAS:
            return primary.get(v.species or v.id) == v.id
        # An analyzer with no primary gas is a secondary channel's alone.
        return any(
            g.position == v.position and primary.get(g.species or g.id) == g.id
            for g in state.variables.values()
            if g.role is Role.GAS
        )
    ch = next((c for c in channels if c.positions == config.channel), None)
    if ch is None or v.position not in ch.positions:
        return False
    if v.position == ch.positions[0]:
        return True
    # The water reference's analyzer lends its water only.
    return v.role is not Role.GAS or v.id == ch.water


def aux_variable(state: StationState, v, fast: str) -> bool:
    """A sample-level variable of an EC system's position recorded on another stream
    than the sonic's (plan 15, S3): read from its stream onto the sonic's grid."""
    if v.stream is None or v.stream == fast or v.column is None or v.position is None:
        return False
    pos = state.positions.get(v.position)
    return pos is not None and pos.system is not None and ROLES[v.role].sample_level


def grid_key(stream: str, column: str, fast: str) -> str:
    """The grid column of a stream's column (another stream's are namespaced)."""
    return column if stream == fast else f"{stream}:{column}"


class NotDeployed(ValueError):
    """The run's system isn't installed at the period."""


def resolve(
    config: Config, state: StationState, averaging: timedelta, end: datetime | None = None
) -> PeriodSettings:
    """The settings of one period from the state at its end (`end`, for the
    declination's date; the state's time when not given)."""
    systems = state.systems()
    if config.system is not None:
        if config.system not in systems:
            raise NotDeployed(f"system {config.system!r} is not installed at {state.at}")
        system = config.system
    elif len(systems) == 1:
        system = next(iter(systems))
    else:
        raise ValueError(f"several EC systems ({', '.join(systems)}): choose one per run")
    positions = systems[system]
    others = {p.name for s, ps in systems.items() if s != system for p in ps}
    sonic = next((p for p in positions if state.is_sonic_position(p.name)), None)
    if sonic is None:
        raise ValueError(f"system {system!r} has no sonic position at {state.at}")
    infos: dict[str, VariableInfo] = {}
    fast = _ec_stream_id(config)
    owned = state.profile_owned()  # a profile's analyzer and valve
    plan = channel_plan(config, state, system)
    heads = {p for p in state.positions if state._gas_head(p)}
    for v in state.variables.values():
        if v.column is None or v.id in owned or v.position in others:
            continue
        if v.stream is None or (v.stream != fast and not aux_variable(state, v, fast)):
            continue
        if not _in_channel(config, state, plan, v):
            continue
        role = v.role
        if (ft := fast_channel(config)) is not None:
            if role is Role.SONIC_TEMPERATURE:
                continue  # the thermocouple stands in for it
            if v.id == ft:
                role = Role.SONIC_TEMPERATURE
        unit = state.unit_at(v.position) if v.position else None
        model = unit.model if unit else None
        if model is not None and v.position in heads:
            model = model_info(model).gas_head  # the integrated sonic's analyzer head
        infos[v.id] = VariableInfo(
            id=v.id,
            role=role,
            stream=v.stream,
            column=v.column,
            units=v.units,
            species=v.species,
            quantity=v.quantity,
            position=v.position,
            model=model,
            scale=(v.scale.gain, v.scale.offset) if v.scale else None,
            reference_gas=v.reference_gas,
            reference_scale=v.reference_scale if v.reference_scale is not None else 1.0,
        )
    _derive_cell_temperature(infos)
    for info in infos.values():
        gas = info.role is Role.GAS and info.model is not None
        lacks = missing_fields(model_info(info.model)) if gas and info.model else []
        if lacks:
            raise ValueError(
                f"gas {info.id!r}: model {info.model!r} lacks {', '.join(lacks)}; "
                f"declare an [[instrument_models]] entry with base = {info.model!r}"
            )
    sample = sorted(
        (i for i in infos.values() if i.role in _ROLE_ORDER and ROLES[i.role].sample_level),
        key=_order_key,
    )
    # A system without an H2O analyzer takes the vapour density from the biomet
    # humidity only when the processing says so (plan 15, S14).
    gas_species = {i.species for i in sample if i.role is Role.GAS}
    choice = config.processing.systems.get(system)
    water_source = "analyzer" if "h2o" in gas_species else None
    if gas_species and water_source is None:
        if not (choice and choice.water == "biomet"):
            raise ValueError(
                f"system {system!r} has no H2O analyzer: set "
                f'[systems.{system}] water = "biomet" to take the vapour '
                "density from the biomet humidity"
            )
        water_source = "biomet"
    diagnostics: dict[str, str] = {}
    targets: dict[str, tuple[str, ...]] = {}
    for i in infos.values():
        if i.role is not Role.DIAGNOSTIC or i.model is None:
            continue
        info = model_info(i.model)
        layout = "anemometer" if info.kind == "sonic" else info.diagnostics
        if layout is None:
            continue
        diagnostics[i.id] = layout
        # A sonic's word masks its wind and temperature; an analyzer's its gases and
        # cell pressure, never the thermistors (their readings stay valid when the
        # optics fail).
        roles = _ANEMOMETER_TARGETS if layout == "anemometer" else _ANALYZER_TARGETS
        targets[i.id] = tuple(s.id for s in sample if s.position == i.position and s.role in roles)
    sonic_unit = state.unit_at(sonic.name)
    assert sonic_unit is not None
    cal = state.calibrations.get(sonic_unit.id)
    offsets: tuple[float, float, float] = (0.0, 0.0, 0.0)
    if cal and cal.wind_offsets_m_s:
        ou, ov, ow = cal.wind_offsets_m_s
        offsets = (ou, ov, ow)
    proc = config.processing.processing
    stream = next(s for s in config.station.streams if s.id == fast)
    step = interval_us(stream.sampling)
    decl, decl_origin = declination(state, sonic.north_reference, end or state.at)
    for info in infos.values():
        if info.stream != fast:
            other = next(x for x in config.station.streams if x.id == info.stream)
            if interval_us(other.sampling) != interval_us(stream.sampling):
                raise ValueError(
                    f"variable {info.id!r} on stream {info.stream!r} ({other.sampling}) "
                    f"must share the sonic stream's sampling ({stream.sampling})"
                )
    return PeriodSettings(
        water_source=water_source,
        ec_stream=fast,
        deployment=state.deployment,
        system=system,
        sample_ids=tuple(i.id for i in sample),
        variables=infos,
        diagnostics=diagnostics,
        diagnostic_targets=targets,
        sonic_model=sonic_unit.model,
        north_offset_deg=sonic.north_offset_deg
        + model_info(sonic_unit.model).north_adjust_deg
        + decl,
        declination=(decl, decl_origin),
        wind_offsets=offsets,
        expected_samples=round(averaging / timedelta(microseconds=step)),
        interval_us=step,
        max_missing_pct=proc.max_missing_pct,
        count_absent=proc.missing_samples == "period",
        numerics=proc.numerics,
        path_type={
            i.id: model_info(i.model).path_type if i.model else None
            for i in sample
            if i.role is Role.GAS
        },
        sonic=_sonic_corrections(config, sonic_unit),
        excluded_sectors=excluded_sectors(config, state, sonic.name),
        record_filters=tuple(
            (f.variable, f.threshold, f.above) for f in config.processing.filters.records
        ),
    )
