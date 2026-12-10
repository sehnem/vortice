# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit spellings and their conversion to vortice's internal units.

Internal units (plan 02): wind in m s-1, temperatures in K, pressures in Pa, gas
molar densities in mmol m-3, H2O mole fractions and mixing ratios in mmol mol-1,
other gases' in µmol mol-1, flow rates in m3 s-1. Values are converted once, at the
input, and the original unit is kept for provenance.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TypedDict

import numpy as np
import numpy.typing as npt

type Array = npt.NDArray[np.float64]


class Dimension(StrEnum):
    TEMPERATURE = "temperature"
    PRESSURE = "pressure"
    VELOCITY = "velocity"
    GAS = "gas"
    FLOW_RATE = "flow_rate"


@dataclass(frozen=True)
class Conversion:
    """How one recognized unit spelling reaches the internal unit."""

    unit: str
    dimension: Dimension
    convert: Callable[[Array], Array]

    def __call__(self, values: Array) -> Array:
        return self.convert(values)


def _identity(x: Array) -> Array:
    return x


def _scale(factor: float) -> Callable[[Array], Array]:
    def f(x: Array) -> Array:
        return x * factor

    return f


# The arithmetic of each conversion is written out as the reference performs it, so
# converted values are bit-identical (`x + 273.15`, not `x * 1 + 273.15`).
_TEMPERATURE: dict[str, Callable[[Array], Array]] = {
    "k": _identity,
    "kelvin": _identity,
    "ckelvin": lambda x: x * 0.01,
    "c": lambda x: x + 273.15,
    "°c": lambda x: x + 273.15,
    "deg c": lambda x: x + 273.15,
    "deg_c": lambda x: x + 273.15,
    "degc": lambda x: x + 273.15,
    "celsius": lambda x: x + 273.15,
    "ccelsius": lambda x: x * 0.01 + 273.15,
    "f": lambda x: (x - 32.0) * 5.0 / 9.0 + 273.15,
    "°f": lambda x: (x - 32.0) * 5.0 / 9.0 + 273.15,
    "deg f": lambda x: (x - 32.0) * 5.0 / 9.0 + 273.15,
    "deg_f": lambda x: (x - 32.0) * 5.0 / 9.0 + 273.15,
    "degf": lambda x: (x - 32.0) * 5.0 / 9.0 + 273.15,
    "fahrenheit": lambda x: (x - 32.0) * 5.0 / 9.0 + 273.15,
}

_PRESSURE: dict[str, Callable[[Array], Array]] = {
    "pa": _identity,
    "pascal": _identity,
    "hpa": _scale(100.0),
    "mbar": _scale(100.0),
    "hectopascal": _scale(100.0),
    "kpa": _scale(1000.0),
    "kilopascal": _scale(1000.0),
    "mmhg": _scale(133.322),
    "torr": _scale(133.322),
    "psi": _scale(6894.76),
    "bar": _scale(1.0e5),
    "atm": _scale(101325.0),
}

_VELOCITY: dict[str, Callable[[Array], Array]] = {
    "m s-1": _identity,
    "m/s": _identity,
    "ms-1": _identity,
    "m_sec": _identity,
    "m+1s-1": _identity,
    "mm s-1": _scale(1e-3),
    "mm/s": _scale(1e-3),
    "mm_sec": _scale(1e-3),
    "cm s-1": _scale(1e-2),
    "cm/s": _scale(1e-2),
    "cm_sec": _scale(1e-2),
}

_FLOW_RATE: dict[str, Callable[[Array], Array]] = {
    "m3 s-1": _identity,
    "m3/s": _identity,
    "m3_s": _identity,
    "m+3s-1": _identity,
    "cm3_s": _scale(1e-6),
    "l min-1": _scale(1.66666667e-5),
    "l/min": _scale(1.66666667e-5),
    "lpm": _scale(1.66666667e-5),
    "lit_m": _scale(1.66666667e-5),
    "ft3_s": _scale(0.028316846592),
    "in3_s": _scale(1.6387064e-5),
}

# Molar masses in kg mol-1, rounded to float32 as the reference stores them.
# D3 (master plan §8) replaces them with exact values after parity.
_MOLAR_MASS: dict[str, float] = {
    "co2": float(np.float32(44.01e-3)),
    "h2o": float(np.float32(18.02e-3)),
    "ch4": float(np.float32(16.04e-3)),
    "n2o": float(np.float32(44.01e-3)),
}
# The same values exact (compensated numerics, master plan D3).
_MOLAR_MASS_EXACT: dict[str, float] = {
    "co2": 44.01e-3,
    "h2o": 18.02e-3,
    "ch4": 16.04e-3,
    "n2o": 44.01e-3,
}

_GAS_TOKENS: dict[str, str] = {
    "mmol m-3": "mmol_m3",
    "mmol/m3": "mmol_m3",
    "mmol/m^3": "mmol_m3",
    "mmol m^-3": "mmol_m3",
    "umol m-3": "umol_m3",
    "umol/m3": "umol_m3",
    "umol/m^3": "umol_m3",
    "µmol/m^3": "umol_m3",
    "g m-3": "g_m3",
    "g/m3": "g_m3",
    "g/m^3": "g_m3",
    "mg m-3": "mg_m3",
    "mg/m3": "mg_m3",
    "mg/m^3": "mg_m3",
    "ug m-3": "ug_m3",
    "ug/m3": "ug_m3",
    "ug/m^3": "ug_m3",
    "µg/m^3": "ug_m3",
    "mmol mol-1": "mmol_mol",
    "mmol/mol": "mmol_mol",
    "umol mol-1": "umol_mol",
    "umol/mol": "umol_mol",
    "µmol/mol": "umol_mol",
    "ppm": "umol_mol",
    "nmol mol-1": "nmol_mol",
    "nmol/mol": "nmol_mol",
    "ppb": "nmol_mol",
}


def _gas_conversion(species: str, token: str) -> Callable[[Array], Array] | None:
    if token in ("mmol_m3",):
        return _identity
    mass = {"g_m3": 1.0, "mg_m3": 1e-3, "ug_m3": 1e-6}
    if token in mass:
        if species not in _MOLAR_MASS:
            return None
        from ..numerics import compensated

        molar = _MOLAR_MASS_EXACT if compensated() else _MOLAR_MASS
        return _scale(mass[token] / molar[species])
    if token == "umol_m3":
        return _scale(1e-3)
    if species == "h2o":
        return {"mmol_mol": _identity, "umol_mol": _scale(1e-3), "nmol_mol": _scale(1e-6)}.get(
            token
        )
    return {"mmol_mol": _scale(1e3), "umol_mol": _identity, "nmol_mol": _scale(1e-3)}.get(token)


class UnitError(ValueError):
    """A unit spelling vortice doesn't recognize for a variable's dimension."""


class UnitCatalogs(TypedDict):
    units: dict[str, list[str]]
    gas_units: dict[str, list[str]]
    species: list[str]


def catalogs() -> UnitCatalogs:
    """Unit choices for editors, derived from the conversion tables.

    Catalogs describe supported spellings, not a unit inferred for a source
    column. Gas density and fraction spellings are listed separately so an editor
    can filter by the declared quantity. Conversion arithmetic is unchanged.
    """
    display = {
        "k": "K",
        "°c": "°C",
        "degc": "degC",
        "°f": "°F",
        "degf": "degF",
        "pa": "Pa",
        "hpa": "hPa",
        "kpa": "kPa",
        "mmhg": "mmHg",
    }
    tables = {
        Dimension.TEMPERATURE.value: _TEMPERATURE,
        Dimension.PRESSURE.value: _PRESSURE,
        Dimension.VELOCITY.value: _VELOCITY,
        Dimension.FLOW_RATE.value: _FLOW_RATE,
        Dimension.GAS.value: _GAS_TOKENS,
    }
    units = {
        dim: list(dict.fromkeys(display.get(key, key) for key in table))
        for dim, table in tables.items()
    }
    density = [key for key, token in _GAS_TOKENS.items() if token.endswith("_m3")]
    fractions = [key for key, token in _GAS_TOKENS.items() if token.endswith("_mol")]
    return {
        "units": units,
        "gas_units": {
            "molar_density": density,
            "mole_fraction": fractions,
            "mixing_ratio": fractions,
        },
        "species": list(_MOLAR_MASS),
    }


def conversion(dimension: Dimension, unit: str, species: str | None = None) -> Conversion:
    """The conversion of `unit` to the internal unit of `dimension`."""
    key = unit.strip().lower()
    table = {
        Dimension.TEMPERATURE: _TEMPERATURE,
        Dimension.PRESSURE: _PRESSURE,
        Dimension.VELOCITY: _VELOCITY,
        Dimension.FLOW_RATE: _FLOW_RATE,
    }.get(dimension)
    fn: Callable[[Array], Array] | None
    if table is not None:
        fn = table.get(key)
    else:
        fn = _gas_conversion((species or "").lower(), _GAS_TOKENS.get(key, key))
    if fn is None:
        raise UnitError(f"unrecognized {dimension.value} unit {unit!r}")
    return Conversion(unit=unit, dimension=dimension, convert=fn)
