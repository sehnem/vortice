# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sonic and analyzer corrections on synthetic periods: the prototype's known-answer
cases (plan 18, TST-4) for the cross-wind coefficients, the sonic's north
convention, the fast-temperature substitution and the cell temperature from the
thermistors."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from synthetic import period

from vortice.data.roles import Role
from vortice.engine.settings import (
    SonicCorrections,
    VariableInfo,
    _derive_cell_temperature,
    cross_wind_coefficients,
)
from vortice.instruments.models import model_info
from vortice.stages.raw import prepare
from vortice.stages.sonic import cross_wind, fast_temperature_substitution


def _phi(deg: float):
    """Liu et al. (2001) coefficients from the transducer half-angle φ."""
    phi = deg * np.pi / 180.0
    c2 = np.cos(phi) ** 2
    return (
        (1.0 - c2, 1.0 - 0.25 * c2, 1.0 - 0.25 * c2),
        (1.0, 1.0 - 0.75 * c2, 1.0 - 0.75 * c2),
        (0.0, 0.5 * np.sqrt(3.0) * c2, -0.5 * np.sqrt(3.0) * c2),
    )


@pytest.mark.parametrize(
    ("model", "want"),
    [
        ("hs_50", _phi(48.75)),
        ("hs_100", _phi(48.75)),
        ("r3_50", _phi(45.0)),
        ("r3_100", _phi(45.0)),
        ("r3a_100", _phi(45.0)),
        ("wm", _phi(45.0)),
        ("wmpro", _phi(45.0)),
        ("81000", _phi(45.0)),
        ("r2", ((1.5, 0.0, 0.0), (3.0, 0.0, 0.0), (0.0, 0.0, 0.0))),
        (
            "usoni3_classa_mp",
            (
                (1.0, 5.0 / 8.0, 5.0 / 8.0),
                (0.5, 7.0 / 8.0, 7.0 / 8.0),
                (0.0, 0.25 * np.sqrt(3.0), -0.25 * np.sqrt(3.0)),
            ),
        ),
    ],
)
def test_cross_wind_coefficients(model: str, want):
    got = cross_wind_coefficients(model_info(model))
    assert got is not None
    for g, w in zip(got, want, strict=True):
        assert list(g) == [float(x) for x in w]  # exactly


@pytest.mark.parametrize("model", ["csat3", "csat3b", "irgason", "generic_sonic"])
def test_self_compensated_or_unknown_sonics_have_no_cross_wind_correction(model: str):
    assert cross_wind_coefficients(model_info(model)) is None


def _sonic(seed: int = 11, n: int = 1000) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "u": rng.standard_normal(n) * 2.0,
        "v": rng.standard_normal(n) * 2.0,
        "w": rng.standard_normal(n),
        "ts": 300.0 + rng.standard_normal(n),
    }


def test_without_coefficients_the_sonic_temperature_is_kept():
    st = period(_sonic())
    assert np.array_equal(cross_wind(st).frame.col("ts"), st.frame.col("ts"))


def test_the_cross_wind_correction_adds_the_normal_wind_terms():
    coef = cross_wind_coefficients(model_info("wm"))
    st = period(_sonic(), sonic=SonicCorrections(cross_wind=coef))
    (a, b, c), cols = coef, _sonic()
    u, v, ts = cols["u"], cols["v"], cols["ts"]
    terms = [a[k] * u * u + b[k] * v * v + c[k] * u * v for k in range(3)]
    want = ts + (terms[0] + terms[1] + terms[2]) / 1209.0
    out = cross_wind(st)
    assert np.array_equal(out.frame.col("ts"), want)
    assert np.array_equal(out.frame.col("u"), u) and out.frame.data is not st.frame.data


def test_csat3_north_is_turned_by_180_degrees():
    assert model_info("csat3").north_adjust_deg == -180.0


def test_stages_never_change_their_input():
    st = period(
        _sonic(), sonic=SonicCorrections(cross_wind=cross_wind_coefficients(model_info("wm")))
    )
    before = st.frame.data.copy()
    cross_wind(st)
    prepare(st)
    assert np.array_equal(st.frame.data, before)


# The fast thermocouple replaces the sonic temperature when the sonic's mean is
# implausible (below 220 K or above 340 K), and the thermocouple's is plausible.


def _substitute(ts_value: float, fast: np.ndarray | None) -> np.ndarray:
    cols = {"u": np.ones(6), "v": np.ones(6), "w": np.ones(6), "ts": np.full(6, ts_value)}
    extra = {}
    if fast is not None:
        cols["fast_t"], extra["fast_t"] = fast, Role.FAST_TEMPERATURE
    st = period(cols, extra=extra)
    st = st.evolve(raw_stats=SimpleNamespace(ids=("ts",), mean=np.array([ts_value])))
    return fast_temperature_substitution(st).frame.col("ts")


@pytest.mark.parametrize(
    ("ts", "fast", "replaced"),
    [
        (280.0, np.full(6, 285.0), False),
        (200.0, np.full(6, 285.0), True),
        (350.0, np.full(6, 290.0), True),
        (100.0, None, False),
        (220.0, np.full(6, 280.0), False),  # the limits themselves are plausible
        (340.0, np.full(6, 280.0), False),
        (400.0, np.arange(270.0, 276.0), True),
        (100.0, np.full(6, 350.0), False),  # an implausible thermocouple is not used
    ],
)
def test_fast_temperature_substitution(ts, fast, replaced):
    got = _substitute(ts, fast)
    want = fast if replaced else np.full(6, ts)
    assert np.array_equal(got, want)


# The cell temperature from the inlet and outlet thermistors: 0.2·inlet + 0.8·outlet
# where both are valid, else whichever is.


def _cell(t_in=None, t_out=None, recorded=None) -> tuple[np.ndarray, dict]:
    n = 6
    cols = {"u": np.ones(n), "v": np.ones(n), "w": np.ones(n), "cell_t": np.full(n, np.nan)}
    extra = {"cell_t": Role.CELL_TEMPERATURE}
    if recorded is not None:
        cols["cell_t"] = np.full(n, recorded)
    for name, x, role in (
        ("t_in", t_in, Role.CELL_TEMPERATURE_IN),
        ("t_out", t_out, Role.CELL_TEMPERATURE_OUT),
    ):
        if x is not None:
            cols[name], extra[name] = np.array(x, float), role
    st = period(cols, extra=extra, derived=() if recorded is not None else ("cell_t",))
    out = prepare(st)
    return out.frame.col("cell_t"), out.products["removed"]


NAN = math.nan


def test_a_recorded_cell_temperature_is_kept_and_the_thermistors_end():
    cell, removed = _cell(t_in=[290.0] * 6, recorded=300.0)
    assert (cell == 300.0).all() and removed == {"t_in": "in_cell_temperature"}


def test_both_thermistors_are_weighted():
    t_in = [290.0, 295.0, NAN, 300.0, NAN, 305.0]
    t_out = [280.0, NAN, 285.0, 290.0, NAN, 295.0]
    cell, removed = _cell(t_in, t_out)
    want = [
        0.2 * 290.0 + 0.8 * 280.0,
        295.0,
        285.0,
        0.2 * 300.0 + 0.8 * 290.0,
        NAN,
        0.2 * 305.0 + 0.8 * 295.0,
    ]
    np.testing.assert_array_equal(cell, want)
    assert set(removed) == {"t_in", "t_out"}


@pytest.mark.parametrize("which", ["t_in", "t_out"])
def test_one_thermistor_is_the_cell_temperature(which):
    x = [290.0, NAN, 295.0, 300.0, NAN, 305.0]
    cell, _ = _cell(**{which: x})
    np.testing.assert_array_equal(cell, x)


def test_thermistors_without_values_give_no_cell_temperature():
    cell, _ = _cell([NAN] * 6, [NAN] * 6)
    assert np.isnan(cell).all()


def test_without_thermistors_no_cell_temperature_is_derived():
    infos = {"u": VariableInfo("u", Role.WIND_U, "hf", "u", None, None, None, "sonic", "csat3")}
    _derive_cell_temperature(infos)
    assert list(infos) == ["u"]
    infos["t_in"] = VariableInfo(
        "t_in", Role.CELL_TEMPERATURE_IN, "hf", "t_in", None, None, None, "irga", "li7200"
    )
    _derive_cell_temperature(infos)
    assert infos["cell_t"].role is Role.CELL_TEMPERATURE and infos["cell_t"].column == ""
