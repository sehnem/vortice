# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validated complete-form edits preserve values and comments in existing files."""

import shutil
from pathlib import Path

import pytest

import vortice
from vortice.config.processing import Processing
from vortice.config.station import Station

SOURCE = Path(__file__).parent / "data/ci_cs120"


@pytest.fixture
def project(tmp_path):
    shutil.copytree(SOURCE, tmp_path / "project")
    return tmp_path / "project"


def test_full_station_edit_keeps_comments_and_unrelated_values(project):
    path = project / "station.toml"
    path.write_text(path.read_text() + "\n# Field notes must survive\n")
    original = vortice.station.load(path)
    values = original.station.model_dump(by_alias=True)
    values["site"]["notes"] = "Site metadata verified"
    values["equipment"][0]["serial"] = "recorded serial"
    values["log"][0]["positions"]["sonic"]["height_m"] = 3.5
    original.update(Station.model_validate(values)).write()
    updated = vortice.station.load(path)
    assert "# Field notes must survive" in path.read_text()
    assert updated.station.site.notes == "Site metadata verified"
    assert updated.station.equipment[0].serial == "recorded serial"
    assert updated.station.log[0].positions["sonic"].height_m == 3.5
    assert updated.station.streams == original.station.streams
    assert updated.station.log[0].variables == original.station.log[0].variables


def test_invalid_gas_units_or_unknown_models_cannot_be_written(project):
    path = project / "station.toml"
    original = vortice.station.load(path)
    before = path.read_bytes()
    values = original.station.model_dump()
    values["log"][0]["variables"]["co2"]["quantity"] = None
    with pytest.raises(ValueError, match="quantity"):
        original.update(Station.model_validate(values))
    values = original.station.model_dump()
    values["equipment"][0]["model"] = "unregistered"
    with pytest.raises(ValueError, match="unregistered"):
        original.update(Station.model_validate(values))
    assert path.read_bytes() == before


def test_processing_edit_keeps_comments_and_checks_model_fields(project):
    path = project / "processing.toml"
    path.write_text(
        path.read_text().replace('averaging = "30 min"', 'averaging = "30 min" # chosen period')
    )
    original = vortice.processing.load(path)
    values = original.processing.model_dump()
    values["processing"]["rotation"]["method"] = "double"
    values["processing"]["ambient"]["temperature"] = ["sonic", "air_temperature"]
    updated = original.update(Processing.model_validate(values))
    updated.write()
    loaded = vortice.processing.load(path)
    assert "# chosen period" in path.read_text()
    assert loaded.processing.processing.rotation.method == "double"
    assert loaded.processing.processing.ambient.temperature == ["sonic", "air_temperature"]
    assert loaded.processing.qc == original.processing.qc


def test_unsetting_optional_settings_removes_toml_keys(project):
    path = project / "station.toml"
    original = vortice.station.load(path)
    values = original.station.model_dump()
    values["site"]["magnetic_declination_deg"] = None
    original.update(Station.model_validate(values)).write()
    assert "magnetic_declination_deg" not in path.read_text()
    assert vortice.station.load(path).station.site.magnetic_declination_deg is None


def test_site_can_be_configured_before_an_installation_exists(project):
    path = project / "station.toml"
    original = vortice.station.load(path)
    values = original.station.model_dump()
    values["log"] = []
    values["site"]["notes"] = "Site defined; installation pending"
    original.update(Station.model_validate(values)).write()
    assert vortice.station.load(path).station.log == []
