# SPDX-License-Identifier: AGPL-3.0-or-later
"""The role catalog: what the physics uses a variable for, and its dimension."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .units import Dimension


class Role(StrEnum):
    WIND_U = "wind_u"
    WIND_V = "wind_v"
    WIND_W = "wind_w"
    SONIC_TEMPERATURE = "sonic_temperature"
    FAST_TEMPERATURE = "fast_temperature"
    GAS = "gas"
    CELL_TEMPERATURE = "cell_temperature"
    CELL_TEMPERATURE_IN = "cell_temperature_in"
    CELL_TEMPERATURE_OUT = "cell_temperature_out"
    CELL_PRESSURE = "cell_pressure"
    AIR_TEMPERATURE = "air_temperature"
    AIR_PRESSURE = "air_pressure"
    FLOW_RATE = "flow_rate"
    SIGNAL_STRENGTH = "signal_strength"
    DIAGNOSTIC = "diagnostic"
    # Biomet catalog (plan 05): slow variables, aggregated per period.
    RELATIVE_HUMIDITY = "relative_humidity"
    GLOBAL_RADIATION = "global_radiation"
    NET_RADIATION = "net_radiation"
    PPFD = "ppfd"
    LONGWAVE_IN = "longwave_in"
    SOIL_WATER_CONTENT = "soil_water_content"
    SOIL_TEMPERATURE = "soil_temperature"
    SOIL_HEAT_FLUX = "soil_heat_flux"
    PRECIPITATION = "precipitation"
    WIND_SPEED = "wind_speed"
    WIND_DIRECTION = "wind_direction"
    USER = "user"


@dataclass(frozen=True)
class RoleInfo:
    dimension: Dimension | None
    sample_level: bool  # part of the high-frequency period frame


ROLES: dict[Role, RoleInfo] = {
    Role.WIND_U: RoleInfo(Dimension.VELOCITY, True),
    Role.WIND_V: RoleInfo(Dimension.VELOCITY, True),
    Role.WIND_W: RoleInfo(Dimension.VELOCITY, True),
    Role.SONIC_TEMPERATURE: RoleInfo(Dimension.TEMPERATURE, True),
    Role.FAST_TEMPERATURE: RoleInfo(Dimension.TEMPERATURE, True),
    Role.GAS: RoleInfo(Dimension.GAS, True),
    Role.CELL_TEMPERATURE: RoleInfo(Dimension.TEMPERATURE, True),
    Role.CELL_TEMPERATURE_IN: RoleInfo(Dimension.TEMPERATURE, True),
    Role.CELL_TEMPERATURE_OUT: RoleInfo(Dimension.TEMPERATURE, True),
    Role.CELL_PRESSURE: RoleInfo(Dimension.PRESSURE, True),
    Role.AIR_TEMPERATURE: RoleInfo(Dimension.TEMPERATURE, True),
    Role.AIR_PRESSURE: RoleInfo(Dimension.PRESSURE, True),
    Role.FLOW_RATE: RoleInfo(Dimension.FLOW_RATE, True),
    Role.SIGNAL_STRENGTH: RoleInfo(None, True),
    Role.DIAGNOSTIC: RoleInfo(None, True),
    Role.RELATIVE_HUMIDITY: RoleInfo(None, False),
    Role.GLOBAL_RADIATION: RoleInfo(None, False),
    Role.NET_RADIATION: RoleInfo(None, False),
    Role.PPFD: RoleInfo(None, False),
    Role.LONGWAVE_IN: RoleInfo(None, False),
    Role.SOIL_WATER_CONTENT: RoleInfo(None, False),
    Role.SOIL_TEMPERATURE: RoleInfo(Dimension.TEMPERATURE, False),
    Role.SOIL_HEAT_FLUX: RoleInfo(None, False),
    Role.PRECIPITATION: RoleInfo(None, False),
    Role.WIND_SPEED: RoleInfo(Dimension.VELOCITY, False),
    Role.WIND_DIRECTION: RoleInfo(None, False),
    Role.USER: RoleInfo(None, True),
}

# Roles that make up the sample matrix the statistics run over, in the order the
# reference reports them. Checkpoint quantity names use these role names (plan 13).
STAT_ROLES: tuple[Role, ...] = (
    Role.WIND_U,
    Role.WIND_V,
    Role.WIND_W,
    Role.SONIC_TEMPERATURE,
    Role.GAS,
    Role.CELL_TEMPERATURE,
    Role.CELL_TEMPERATURE_IN,
    Role.CELL_TEMPERATURE_OUT,
    Role.CELL_PRESSURE,
    Role.AIR_TEMPERATURE,
    Role.AIR_PRESSURE,
)
