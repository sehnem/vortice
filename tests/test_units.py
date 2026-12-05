# SPDX-License-Identifier: AGPL-3.0-or-later
import numpy as np
import pytest

from vortice.data.units import Dimension, UnitError, conversion


def test_temperature_and_pressure_reach_internal_units() -> None:
    x = np.array([0.0, 25.0])
    assert np.array_equal(conversion(Dimension.TEMPERATURE, "degC")(x), x + 273.15)
    assert conversion(Dimension.PRESSURE, "kPa")(np.array([101.3]))[0] == 101.3 * 1000.0


def test_gas_units_by_species() -> None:
    one = np.array([1.0])
    assert conversion(Dimension.GAS, "mmol m-3", "co2")(one)[0] == 1.0
    assert conversion(Dimension.GAS, "ppm", "h2o")(one)[0] == 1e-3
    assert conversion(Dimension.GAS, "ppm", "co2")(one)[0] == 1.0


def test_unknown_unit_is_an_error() -> None:
    with pytest.raises(UnitError):
        conversion(Dimension.PRESSURE, "furlongs")


# The prototype's known answers (plan 18, TST-6).


def test_centikelvin_and_centicelsius():
    x = np.array([29815.0, 30000.0, 2500.0, 0.0])
    assert np.array_equal(conversion(Dimension.TEMPERATURE, "ckelvin")(x), x * 0.01)
    assert np.array_equal(conversion(Dimension.TEMPERATURE, "ccelsius")(x), x * 0.01 + 273.15)


@pytest.mark.parametrize(
    ("gas", "unit", "factor"),
    [
        ("co2", "mmol m-3", 1.0),
        ("co2", "ppm", 1.0),
        ("co2", "mg m-3", 1e-3 / 44.01e-3),
        ("co2", "ug m-3", 1e-6 / 44.01e-3),
        ("co2", "umol m-3", 1e-3),
        ("co2", "mmol mol-1", 1e3),
        ("co2", "ppb", 1e-3),
        ("h2o", "g m-3", 1.0 / 18.02e-3),
        ("h2o", "mmol/mol", 1.0),
        ("h2o", "ppm", 1e-3),
        ("h2o", "ppb", 1e-6),
        ("ch4", "mg m-3", 1e-3 / 16.04e-3),
    ],
)
def test_the_gas_concentration_factors(gas: str, unit: str, factor: float):
    assert conversion(Dimension.GAS, unit, gas)(np.array([1.0]))[0] == pytest.approx(
        factor, rel=1e-6
    )


def test_a_mass_concentration_needs_a_known_species():
    with pytest.raises(UnitError):
        conversion(Dimension.GAS, "mg m-3", "u")
