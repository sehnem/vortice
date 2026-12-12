# SPDX-License-Identifier: AGPL-3.0-or-later
"""The station file schema (plan 04): fixed facts in tables, everything that happened
in the log."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from ..data.roles import Role
from ._base import Model, Separation, Tube, as_datetime


class EquipmentKind(StrEnum):
    SONIC = "sonic"
    GAS_ANALYZER = "gas_analyzer"
    TEMPERATURE_HUMIDITY = "temperature_humidity"
    BAROMETER = "barometer"
    RADIOMETER = "radiometer"
    PYRANOMETER = "pyranometer"
    QUANTUM = "quantum"
    RAIN_GAUGE = "rain_gauge"
    SOIL_MOISTURE = "soil_moisture"
    SOIL_TEMPERATURE = "soil_temperature"
    HEAT_FLUX_PLATE = "heat_flux_plate"
    ANEMOMETER = "anemometer"
    THERMOCOUPLE = "thermocouple"
    LOGGER = "logger"
    POWER = "power"
    MODEM = "modem"
    CAMERA = "camera"
    OTHER = "other"


class Event(StrEnum):
    INSTALLATION = "installation"
    REMOVAL = "removal"
    SWAP = "swap"
    MAINTENANCE = "maintenance"
    VISIT = "visit"
    PROGRAM_CHANGE = "program_change"
    CALIBRATION = "calibration"
    EMERGENCE = "emergence"
    CUTTING = "cutting"
    GRAZING_START = "grazing_start"
    GRAZING_END = "grazing_end"
    TILLAGE = "tillage"
    IRRIGATION = "irrigation"
    FERTILIZATION = "fertilization"
    BURNING = "burning"
    LAND_COVER_CHANGE = "land_cover_change"
    OTHER = "other"


SEASON_BOUNDARIES: frozenset[Event] = frozenset(
    {
        Event.CUTTING,
        Event.GRAZING_START,
        Event.GRAZING_END,
        Event.TILLAGE,
        Event.BURNING,
        Event.LAND_COVER_CHANGE,
    }
)


class Site(Model):
    name: str = Field(min_length=1, description="Site name.")
    latitude_deg: float = Field(ge=-90.0, le=90.0, description="Latitude, degrees north.")
    longitude_deg: float = Field(ge=-180.0, le=180.0, description="Longitude, degrees east.")
    altitude_m: float = Field(ge=-500.0, description="Altitude above sea level, m.")
    timezone: str = Field("UTC", description="Time zone of every date in the station file.")
    magnetic_declination_deg: float | None = Field(
        None, description="Measured magnetic declination; unset: IGRF for each date."
    )
    surface: str | None = Field(None, description="Surface description.")
    notes: str | None = None
    attachments: list[str] = Field(default_factory=list)


class SiteUpdate(Model):
    name: str | None = None
    latitude_deg: float | None = Field(None, ge=-90.0, le=90.0)
    longitude_deg: float | None = Field(None, ge=-180.0, le=180.0)
    altitude_m: float | None = None
    magnetic_declination_deg: float | None = None
    surface: str | None = None


class SonicSettings(Model):
    """How a sonic unit is set up to report its wind."""

    wind_format: Literal["uvw", "polar", "axis"] = Field(
        "uvw", description="u, v, w; direction and speed with w; or the three axis speeds."
    )
    axis_reference: Literal["spar", "axis"] = Field(
        "spar", description="Gill: whether u and v are given in the spar or the axis frame."
    )
    output_rate_hz: int | None = Field(
        None, gt=0, description="Output rate as the unit is set; unset: the rate it is logged at."
    )
    w_boost_bug: bool = Field(
        False,
        description="Gill WindMaster: the unit's firmware leaves w without its gain "
        "(the w-boost bug); w is then corrected, or kept for the 2012 angle-of-attack "
        "calibration.",
    )


class SonicSettingsUpdate(Model):
    wind_format: Literal["uvw", "polar", "axis"] | None = None
    axis_reference: Literal["spar", "axis"] | None = None
    w_boost_bug: bool | None = None
    output_rate_hz: int | None = None


class Equipment(Model):
    id: str = Field(min_length=1, description="Unique id of the physical unit.")
    kind: EquipmentKind
    model: str = Field(min_length=1, description="Model id from the model tables.")
    serial: str | None = None
    firmware: str | None = None
    owner: str | None = None
    notes: str | None = None
    properties: dict[str, float | int | str | bool] = Field(default_factory=dict)
    sonic: SonicSettings | None = Field(None, description="Sonic units: output settings.")
    attachments: list[str] = Field(default_factory=list)


class EquipmentUpdate(Model):
    model: str | None = None
    serial: str | None = None
    firmware: str | None = None
    owner: str | None = None
    notes: str | None = None
    properties: dict[str, float | int | str | bool] | None = None
    sonic: SonicSettingsUpdate | None = None


class TimestampSpec(Model):
    column: str = Field("TIMESTAMP", description="Timestamp column.")
    reference: Literal["start", "end", "middle"] = Field(
        "end", description="What each record's timestamp marks within its interval."
    )
    timezone: str = Field("UTC", description="Time zone the timestamps are in.")
    format: str | None = Field(None, description="strptime format for text timestamps.")


class Stream(Model):
    id: str = Field(min_length=1)
    format: Literal["parquet", "toa5", "csv", "ghg", "ghg_biomet", "tob"] = Field(
        description="ghg_biomet: the biomet stream embedded in LI-COR .ghg archives."
    )
    paths: list[str] = Field(default_factory=list, description="Folders or files.")
    pattern: str | None = Field(None, description="Glob within each path.")
    files: list[str] = Field(default_factory=list, description="Explicit file list.")
    sampling: str = Field(description="A frequency ('10 Hz') or an interval ('30 min').")
    timestamp: TimestampSpec = Field(default_factory=TimestampSpec)
    missing: list[str] = Field(default_factory=list, description="Tokens read as missing.")
    delimiter: str = Field(",", min_length=1, max_length=1, description="csv: field separator.")
    header_rows: int = Field(0, ge=0, description="csv: lines before the names line.")
    has_header: bool = Field(True, description="csv: a names line (else col_1 … col_N).")

    @model_validator(mode="after")
    def _source(self) -> Stream:
        if not self.files and not self.paths:
            raise ValueError(f"stream {self.id!r} needs `paths` (with `pattern`) or `files`")
        return self


class StreamUpdate(Model):
    sampling: str | None = None
    timestamp: TimestampSpec | None = None
    missing: list[str] | None = None


class Series(Model):
    id: str = Field(min_length=1)
    quantity: Literal[
        "canopy_height", "lai", "displacement_height", "roughness_length", "other"
    ] = "canopy_height"
    file: str | None = Field(None, description="CSV: at,value[,note,source].")
    variable: str | None = Field(None, description="A variable that measures it.")
    target: str = Field("site", description="'site' or a position.")


class LagWindow(Model):
    nominal_s: float = Field(0.0, description="Expected time lag, s.")
    min_s: float = Field(0.0, description="Shortest lag searched, s.")
    max_s: float = Field(0.0, description="Longest lag searched, s.")


class PositionUpdate(Model):
    unit: str | None = Field(None, description="Equipment id installed here.")
    system: str | None = Field(None, description="EC system this position belongs to.")
    height_m: float | None = Field(None, description="Measurement height above ground, m.")
    depth_m: float | None = Field(None, description="Depth below ground (soil sensors), m.")
    separation_m: Separation | None = Field(
        None, description="An analyzer: its distance from the sonic."
    )
    north_offset_deg: float | None = Field(
        None,
        ge=0.0,
        le=360.0,
        description="A sonic: where its reference axis points, degrees clockwise from north.",
    )
    north_reference: Literal["true", "magnetic"] | None = Field(
        None, description="Whether north_offset_deg was measured from true or magnetic north."
    )
    mast_azimuth_deg: float | None = Field(
        None, description="Direction of the mast seen from the sonic (default: behind it)."
    )
    tube: Tube | None = Field(None, description="A closed-path analyzer: its sampling tube.")
    lag_window: LagWindow | None = Field(
        None, description="Overrides the time-lag window derived from the setup."
    )
    from_data: dict[str, str] | None = Field(
        None, description="Parameter name → variable id that measures it."
    )


class Scale(Model):
    gain: float = 1.0
    offset: float = 0.0


class VariableUpdate(Model):
    stream: str | None = Field(None, description="The stream it is recorded in.")
    column: str | None = Field(None, description="Its column in the stream files.")
    position: str | None = Field(
        None, description="The position of the instrument that measures it."
    )
    role: Role | None = Field(
        None, description="What it is (wind_u, gas, air_temperature, diagnostic, user, ...)."
    )
    species: str | None = Field(None, description="A gas: co2, h2o, ch4 or n2o.")
    quantity: Literal["molar_density", "mole_fraction", "mixing_ratio"] | None = Field(
        None, description="A gas: what its values measure."
    )
    units: str | None = Field(
        None, description="Units as recorded, e.g. m s-1, degC, mmol m-3, kPa."
    )
    scale: Scale | None = Field(
        None, description="Linear correction of the recorded values: gain × x + offset."
    )
    aggregate: Literal["mean", "sum", "min", "max", "last"] | None = Field(
        None, description="A slow variable: how a period reduces it (default mean)."
    )
    reference_gas: str | None = Field(
        None,
        description="A gas: the variable measuring its reference gas; the gas is scaled "
        "by the reference's period mean over its own (plan 08, COR-5).",
    )
    reference_scale: float | None = Field(
        None, description="Factor on that ratio (units between the two), default 1."
    )


class Calibration(Model):
    certificate: str | None = None
    co2_direct: list[float] | None = None
    h2o_direct: list[float] | None = None
    co2_inverse: list[float] | None = None
    h2o_inverse: list[float] | None = None
    temperature_sensitivity_b: float | None = None
    temperature_sensitivity_c: float | None = None
    wind_offsets_m_s: list[float] | None = Field(None, min_length=3, max_length=3)
    sensitivity: float | None = None
    kw: float | None = Field(
        None, description="Krypton/Lyman-alpha hygrometer: water vapour absorption coefficient."
    )
    ko: float | None = Field(
        None, description="Krypton/Lyman-alpha hygrometer: oxygen absorption coefficient."
    )


class Check(Model):
    cleaning: bool = False
    temperature_k: float | None = None
    co2_offset_umol_mol: float | None = None
    co2_reference_umol_mol: float | None = None
    h2o_offset_mmol_mol: float | None = None
    h2o_reference_mmol_mol: float | None = None


class ClockObservation(Model):
    offset_s: float = Field(description="Logger time minus true time, s.")
    synced: bool = Field(False, description="The clock was set right after.")


class Obstacle(Model):
    from_deg: float = Field(ge=0.0, le=360.0)
    to_deg: float = Field(ge=0.0, le=360.0)
    note: str | None = None


class ProfileLevel(Model):
    valve: int
    height_m: float


class Profile(Model):
    position: str = Field(description="The profile analyzer's position.")
    valve_variable: str
    levels: list[ProfileLevel] = Field(min_length=2)
    flush_s: float = Field(0.0, ge=0.0)


class Flag(Model):
    positions: list[str] = Field(default_factory=list)
    variables: list[str] = Field(default_factory=list)
    systems: list[str] = Field(default_factory=list)
    severity: Literal["invalid", "suspect"] = Field(
        "invalid", description="How bad the data are; [processing.logbook] decides what each does."
    )
    reason: str = Field(min_length=1)


class Entry(Model):
    """One log entry: something happened (`at`) or was true for a while (`from`/`to`).
    A change at 10:00 holds from the period that begins at 10:00."""

    at: datetime | date | None = Field(
        None, description="When it happened (in the site time zone)."
    )
    from_: datetime | date | None = Field(
        None, alias="from", description="Start of an interval entry."
    )
    to: datetime | date | None = Field(None, description="End of an interval entry.")
    note: str | None = None
    event: Event | None = Field(
        None, description="What happened; the fields below say what changed."
    )
    source: str | None = Field(None, description="Where the information comes from.")
    attachments: list[str] = Field(default_factory=list)
    deployment: str | None = Field(
        None, description="Name of the deployment this entry starts (default: its date)."
    )
    site: SiteUpdate | None = Field(None, description="Site fields that change.")
    equipment: dict[str, EquipmentUpdate] = Field(
        default_factory=dict, description="Equipment fields that change (firmware, settings)."
    )
    streams: dict[str, StreamUpdate] = Field(
        default_factory=dict, description="Stream fields that change."
    )
    positions: dict[str, PositionUpdate] = Field(
        default_factory=dict, description="Positions added or changed: what is installed where."
    )
    variables: dict[str, VariableUpdate] = Field(
        default_factory=dict, description="Variables added or changed: what each column holds."
    )
    remove: list[str] = Field(
        default_factory=list,
        description="What ends here: positions.<id>, variables.<id>, obstacles.<id> or "
        "profiles.<id>.",
    )
    calibration: dict[str, Calibration] = Field(
        default_factory=dict, description="A unit calibrated: its new coefficients."
    )
    checks: dict[str, Check] = Field(
        default_factory=dict,
        description="A unit checked against reference gases (drift correction).",
    )
    clock: dict[str, ClockObservation] = Field(
        default_factory=dict, description="A logger clock compared with true time, per stream."
    )
    obstacles: dict[str, Obstacle] = Field(
        default_factory=dict, description="Obstacles from now on, as wind sectors."
    )
    profiles: dict[str, Profile] = Field(
        default_factory=dict, description="Concentration profile systems."
    )
    flag: Flag | None = Field(
        None, description="An interval entry: data known to be bad or suspect."
    )

    @model_validator(mode="after")
    def _when(self) -> Entry:
        if (self.at is None) == (self.from_ is None):
            raise ValueError("a log entry needs either `at` or `from`")
        if self.from_ is not None and self.changes_state():
            raise ValueError("an interval entry (`from`/`to`) can't change the station")
        if self.at is not None and self.flag is not None:
            raise ValueError("`flag` needs an interval (`from`/`to`), not `at`")
        for item in self.remove:
            kind, _, ident = item.partition(".")
            if kind not in ("positions", "variables", "obstacles", "profiles") or not ident:
                raise ValueError(f"cannot remove {item!r}: use positions.<id>, variables.<id>, …")
        return self

    def changes_state(self) -> bool:
        return bool(
            self.site
            or self.equipment
            or self.streams
            or self.positions
            or self.variables
            or self.remove
            or self.calibration
            or self.clock
            or self.obstacles
            or self.profiles
        )

    @property
    def time(self) -> datetime:
        when = self.at if self.at is not None else self.from_
        assert when is not None
        return as_datetime(when)

    @property
    def until(self) -> datetime | None:
        return None if self.to is None else as_datetime(self.to)


class InstrumentModel(Model):
    """A user-declared instrument model (plan 04, STN-13), with the fields of the model
    tables. `base` starts from a built-in model and changes only what is given."""

    id: str = Field(min_length=1)
    base: str | None = Field(None, description="A built-in model to start from.")
    kind: EquipmentKind | None = None
    path_type: Literal["open", "closed"] | None = None
    path_length_vertical_m: float | None = Field(None, ge=0.0)
    path_length_horizontal_m: float | None = Field(None, ge=0.0)
    time_constant_s: float | None = Field(None, ge=0.0)
    time_constant_hz: int | None = Field(None, gt=0)
    north_adjust_deg: float | None = None
    diagnostics: str | None = None
    firm: str | None = None
    output_rate_hz: int | None = Field(None, gt=0)
    frame: Literal["gill_axis", "gill_r2", "flip_v"] | None = None
    cross_wind_on_board: bool | None = None
    cross_wind_default: bool | None = None
    cross_wind_angle_deg: float | None = None
    angle_of_attack: Literal["nakai_06", "nakai_12"] | None = None
    diagnostic_ok_codes: list[int] | None = None
    diagnostic_flag_mask: int | None = Field(
        None, gt=0, description="The bits of the sonic's diagnostic word that are fault flags."
    )
    gas_head: str | None = Field(
        None, description="An integrated sonic's analyzer head: its model id."
    )
    note: str | None = Field(None, description="Where the values come from.")

    @model_validator(mode="after")
    def _kind(self) -> InstrumentModel:
        if self.base is None and self.kind is None:
            raise ValueError(f"instrument model {self.id!r} needs `kind` or `base`")
        return self


class CropDefinition(Model):
    name: str = Field(
        min_length=1, description="Crop display name; references use the registry key."
    )
    variety: str | None = Field(None, description="Variety or cultivar, as recorded.")
    source: str | None = Field(None, description="Source of the crop identification.")
    notes: str | None = None


class HeightPoint(Model):
    """One measured canopy height of a planting."""

    at: datetime | date = Field(description="When it was measured (in the site time zone).")
    height_m: float = Field(ge=0.0, description="Canopy height, m.")
    note: str | None = None
    source: str | None = Field(None, description="Where the measurement comes from.")

    @property
    def time(self) -> datetime:
        return as_datetime(self.at)


class Planting(Model):
    """One crop on the field, from planting to harvest. Plantings may overlap (a crop
    sown into one not yet harvested) and the field is bare between them. A permanent
    vegetation (a grassland, an orchard) has no harvest and may be older than the
    record; what is cut from it is a `cutting` log entry."""

    id: str = Field(min_length=1)
    crop: str = Field(min_length=1, description="A key of `crops`.")
    planted: datetime | date | None = Field(
        None, description="Planting date; may be left out only for a permanent vegetation."
    )
    harvested: datetime | date | None = Field(
        None, description="Harvest (or removal) date; left out while it is standing."
    )
    permanent: bool = Field(False, description="A perennial vegetation, not harvested yearly.")
    stubble_height_m: float = Field(
        0.0, ge=0.0, description="Height left standing after the harvest, m."
    )
    heights: list[HeightPoint] = Field(
        default_factory=list, description="Canopy heights measured as it grows."
    )
    note: str | None = None
    source: str | None = Field(None, description="Where the dates come from.")

    @property
    def start(self) -> datetime | None:
        return None if self.planted is None else as_datetime(self.planted)

    @property
    def end(self) -> datetime | None:
        return None if self.harvested is None else as_datetime(self.harvested)

    def standing(self, t: datetime) -> bool:
        """Whether it is on the field in the period ending at `t`."""
        start, end = self.start, self.end
        return (start is None or start < t) and (end is None or t <= end)

    @model_validator(mode="after")
    def _dates(self) -> Planting:
        start, end = self.start, self.end
        if start is None and not self.permanent:
            raise ValueError(f"planting {self.id!r} needs `planted` (or `permanent = true`)")
        if start is not None and end is not None and end <= start:
            raise ValueError(f"planting {self.id!r}: `harvested` must be after `planted`")
        times = [h.time for h in self.heights]
        if len(set(times)) != len(times):
            raise ValueError(f"planting {self.id!r}: two heights at one time")
        for t in times:
            if (start is not None and t < start) or (end is not None and t > end):
                raise ValueError(
                    f"planting {self.id!r}: the height of {t:%Y-%m-%d %H:%M} is outside "
                    "its planting and harvest dates"
                )
        return self


class Station(Model):
    schema_version: Literal[1] = 1
    kind: Literal["station"] = "station"
    site: Site
    crops: dict[str, CropDefinition] = Field(
        default_factory=dict,
        description="Crop ID to definition. What grows when is in `plantings`.",
    )
    plantings: list[Planting] = Field(
        default_factory=list,
        description="The crops on the field over time; they give the canopy height.",
    )
    variable_names: dict[str, str] = Field(
        default_factory=dict,
        description="Variable ID to human-readable display name. Descriptive metadata only; "
        "does not rename source columns, processing references or output columns.",
    )
    equipment: list[Equipment] = Field(default_factory=list)
    instrument_models: list[InstrumentModel] = Field(default_factory=list)
    streams: list[Stream] = Field(default_factory=list)
    series: list[Series] = Field(default_factory=list)
    log: list[Entry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self) -> Station:
        for name, items in (
            ("equipment", self.equipment),
            ("streams", self.streams),
            ("series", self.series),
            ("plantings", self.plantings),
        ):
            ids = [i.id for i in items]
            dup = {i for i in ids if ids.count(i) > 1}
            if dup:
                raise ValueError(f"duplicate {name} ids: {sorted(dup)}")
        return self

    def crop_events(self) -> list[tuple[datetime, str, Planting]]:
        """(time, "planting" or "harvest", planting) in time order."""
        found = []
        for p in self.plantings:
            if p.start is not None:
                found.append((p.start, "planting", p))
            if p.end is not None:
                found.append((p.end, "harvest", p))
        return sorted(found, key=lambda x: x[0])

    @model_validator(mode="after")
    def _canopy(self) -> Station:
        unknown = sorted({p.crop for p in self.plantings} - set(self.crops))
        if unknown:
            raise ValueError(f"plantings of crops not declared in `crops`: {unknown}")
        for s in self.series:
            if self.plantings and s.quantity == "canopy_height" and s.file:
                raise ValueError(
                    f"series {s.id!r}: with `plantings`, canopy heights belong to a "
                    "planting's `heights`, not to a file"
                )
        return self
