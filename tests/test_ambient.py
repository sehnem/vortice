# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ambient and cell state of a period: the prototype's known answers (plan 18, TST-4).

The air temperature and pressure come from the first plausible source in the
configured order: the biomet means, the period's own air sensors (strictly inside
220–340 K and 40–110 kPa), else the sonic temperature (corrected for humidity) and
the pressure of the standard atmosphere at the site's altitude. A closed-path
analyzer's cell takes its own temperature and pressure sensors, else the air's."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from synthetic import period

from vortice.config.processing import Processing
from vortice.data.roles import Role
from vortice.engine.state import PeriodState
from vortice.stages.timelag import _air_temperature_from_sonic, ambient_from

CONFIG = Processing(station="station.toml")
SENSORS = {
    "air_t": Role.AIR_TEMPERATURE,
    "air_p": Role.AIR_PRESSURE,
    "cell_t": Role.CELL_TEMPERATURE,
    "cell_p": Role.CELL_PRESSURE,
}
MEAN = {
    "u": 1.0,
    "v": 0.0,
    "w": 0.0,
    "ts": 303.5,
    "co2": 16.5,
    "air_t": 304.3,
    "air_p": 100373.0,
    "cell_t": 301.7,
    "cell_p": 100318.5,
}


def _state(
    sensors: tuple[str, ...], altitude: float = 0.0, products: dict | None = None
) -> PeriodState:
    ids = ("u", "v", "w", "ts", "co2", *sensors)
    st = period(
        {i: np.ones(4) for i in ids},
        extra={i: SENSORS[i] for i in sensors},
        positions={"cell_t": "irga", "cell_p": "irga"},
        path_type={"co2": "closed"},
    )
    station = SimpleNamespace(site=SimpleNamespace(altitude_m=altitude))
    return st.evolve(station=station, products=products or {})


def _ambient(sensors=(), mean: dict | None = None, **kw) -> dict:
    return ambient_from(_state(sensors, **kw), CONFIG, {**MEAN, **(mean or {})})


def _standard_atmosphere(altitude: float) -> float:
    return 1000.0 * 101.3 * math.exp(-altitude / 8200.0)


def test_without_air_sensors_the_sonic_and_the_altitude_are_used():
    amb = _ambient(altitude=350.0)
    assert amb["T"] == MEAN["ts"] and amb["T_source"] == "sonic"
    assert amb["Pr"] == _standard_atmosphere(350.0) and amb["Pr_source"] == "altitude"


def test_plausible_air_sensors_are_used():
    amb = _ambient(("air_t", "air_p"))
    assert (amb["T"], amb["Pr"]) == (MEAN["air_t"], MEAN["air_p"])
    assert amb["Va"] == 8.314 * MEAN["air_t"] / MEAN["air_p"]


def test_removed_air_sensors_are_ignored():
    removed = {"air_t": "diagnostic", "air_p": "diagnostic"}
    amb = _ambient(("air_t", "air_p"), products={"removed": removed})
    assert (amb["T"], amb["Pr"]) == (MEAN["ts"], _standard_atmosphere(0.0))


@pytest.mark.parametrize(
    ("t", "p"), [(220.0, 40000.0), (340.0, 110000.0), (350.0, 30000.0), (math.nan, math.nan)]
)
def test_implausible_air_sensors_are_ignored(t: float, p: float):
    amb = _ambient(("air_t", "air_p"), mean={"air_t": t, "air_p": p})
    assert (amb["T_source"], amb["Pr_source"]) == ("sonic", "altitude")


def test_biomet_means_win_over_the_air_sensors():
    amb = _ambient(("air_t", "air_p"), products={"biomet": {"ta": 290.0, "pa": 95000.0}})
    assert (amb["T"], amb["Pr"]) == (290.0, 95000.0)


def test_without_cell_sensors_the_cell_is_at_the_air_state():
    amb = _ambient(("air_t", "air_p"))
    assert amb["cell_tp"]["co2"] == (MEAN["air_t"], MEAN["air_p"])
    assert (amb["Tcell"], amb["Pcell"]) == (MEAN["air_t"], MEAN["air_p"])


def test_cell_sensors_give_the_cell_state():
    amb = _ambient(("air_t", "air_p", "cell_t", "cell_p"))
    assert (amb["Tcell"], amb["Pcell"]) == (MEAN["cell_t"], MEAN["cell_p"])
    assert amb["cell_va"]["co2"] == 8.314 * MEAN["cell_t"] / MEAN["cell_p"]


# The air temperature from the sonic temperature, Ts = T (1 + 0.32 e/p).

_T, _E, _P = 300.0, 3000.0, 100000.0
_TS = _T * (1.0 + 0.32 * _E / _P)


def test_from_a_molar_density():
    c = _E / (8.314 * _T) * 1e3  # mmol m-3
    assert _air_temperature_from_sonic(_TS, c, "molar_density", _P) == pytest.approx(_T)


def test_from_a_mole_fraction_and_a_mixing_ratio():
    chi = _E / _P
    assert _air_temperature_from_sonic(_TS, chi * 1e3, "mole_fraction", _P) == pytest.approx(_T)
    r = chi / (1.0 - chi)
    assert _air_temperature_from_sonic(_TS, r * 1e3, "mixing_ratio", _P) == pytest.approx(_T)


@pytest.mark.parametrize("h2o", [math.nan, -1.0])
def test_unknown_humidity_leaves_the_sonic_temperature(h2o: float):
    assert _air_temperature_from_sonic(_TS, h2o, "mole_fraction", _P) == _TS
    assert _air_temperature_from_sonic(_TS, 10.0, None, _P) == _TS
