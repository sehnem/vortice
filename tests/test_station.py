# SPDX-License-Identifier: AGPL-3.0-or-later
from datetime import datetime

import pytest

from vortice.config.station import Station
from vortice.station.state import StationError, replay

BASE = {
    "site": {"name": "S", "latitude_deg": -30.0, "longitude_deg": -53.0, "altitude_m": 80.0},
    "equipment": [
        {"id": "a", "kind": "gas_analyzer", "model": "li7500"},
        {"id": "b", "kind": "gas_analyzer", "model": "li7500rs"},
        {"id": "s", "kind": "sonic", "model": "csat3"},
    ],
    "streams": [{"id": "hf", "format": "parquet", "paths": ["x"], "sampling": "10 Hz"}],
}


def station(*log: dict) -> Station:
    return Station.model_validate({**BASE, "log": list(log)})


INSTALL = {
    "at": datetime(2024, 1, 1),
    "event": "installation",
    "positions": {
        "sonic": {"unit": "s", "system": "ec", "height_m": 3.0},
        "irga": {"unit": "a", "system": "ec", "height_m": 3.0, "separation_m": {"north": -0.2}},
    },
    "variables": {"co2": {"stream": "hf", "column": "CO2", "position": "irga", "role": "gas"}},
}


def test_a_swap_is_one_line_and_geometry_stays() -> None:
    tl = replay(
        station(INSTALL, {"at": datetime(2024, 6, 1), "positions": {"irga": {"unit": "b"}}})
    )
    before, after = tl.at(datetime(2024, 3, 1)), tl.at(datetime(2024, 7, 1))
    assert before.unit_at("irga").model == "li7500"
    assert after.unit_at("irga").model == "li7500rs"
    assert after.positions["irga"].separation_m.north == -0.2


def test_a_change_holds_from_the_period_beginning_at_it() -> None:
    tl = replay(
        station(INSTALL, {"at": datetime(2024, 6, 1, 10), "positions": {"irga": {"height_m": 4.0}}})
    )
    assert tl.at(datetime(2024, 6, 1, 10)).positions["irga"].height_m == 4.0
    # Every sample of the period ending at 10:00 was recorded before the change.
    assert tl.during(datetime(2024, 6, 1, 10)).positions["irga"].height_m == 3.0
    assert tl.during(datetime(2024, 6, 1, 10, 30)).positions["irga"].height_m == 4.0


def test_same_field_twice_at_one_moment_is_an_error() -> None:
    e = {"at": datetime(2024, 6, 1), "positions": {"irga": {"height_m": 4.0}}}
    with pytest.raises(StationError):
        replay(station(INSTALL, e, {**e, "positions": {"irga": {"height_m": 5.0}}}))


def test_a_unit_in_two_positions_is_an_error() -> None:
    with pytest.raises(StationError):
        replay(station(INSTALL, {"at": datetime(2024, 6, 1), "positions": {"x": {"unit": "a"}}}))


def test_column_change_starts_a_deployment() -> None:
    tl = replay(
        station(INSTALL, {"at": datetime(2024, 6, 1), "variables": {"co2": {"column": "C"}}})
    )
    assert tl.at(datetime(2024, 3, 1)).deployment != tl.at(datetime(2024, 7, 1)).deployment


def test_display_names_leave_variable_bindings_digests_and_deployments_unchanged():
    original = station(INSTALL)
    named = original.model_copy(update={"variable_names": {"co2": "CO₂ concentration"}})
    before, after = replay(original).states[0], replay(named).states[0]
    assert before.variables == after.variables
    assert before.digest == after.digest
    assert before.deployment == after.deployment
    assert named.model_dump()["variable_names"] == {"co2": "CO₂ concentration"}


def test_crop_definitions_are_metadata_and_preserve_legacy_crop_tokens():
    original = station(INSTALL, {"at": "2024-02-01", "event": "sowing", "crop": "legacy-wheat"})
    defined = Station.model_validate(
        {
            **original.model_dump(),
            "crops": {
                "wheat": {"name": "Wheat", "variety": "Recorded cultivar", "source": "Field book"}
            },
        }
    )
    assert defined.log == original.log
    assert defined.crops["wheat"].variety == "Recorded cultivar"
    assert [s.digest for s in replay(defined).states] == [s.digest for s in replay(original).states]
    assert replay(defined).states[-1].crop == "legacy-wheat"


def test_interval_entries_cannot_change_state() -> None:
    with pytest.raises(ValueError):
        station(INSTALL, {"from": datetime(2024, 6, 1), "positions": {"irga": {"height_m": 4.0}}})


def test_before_the_first_log_entry_there_is_no_state() -> None:
    """The prototype's metadata before its first row: none, never the first row's."""
    with pytest.raises(StationError, match="no station state before"):
        replay(station(INSTALL)).at(datetime(2023, 12, 31))
