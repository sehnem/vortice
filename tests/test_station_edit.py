# SPDX-License-Identifier: AGPL-3.0-or-later
"""The station editing API (plan 14, API-9)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import vortice

TEXT = """schema_version = 1
kind = "station"
equipment = [
    { id = "s1", kind = "sonic", model = "csat3" },
    { id = "g1", kind = "gas_analyzer", model = "li7500" },
    { id = "g2", kind = "gas_analyzer", model = "li7500" },
]

[site]
name = "T"  # the test site
latitude_deg = -30.0
longitude_deg = -53.0
altitude_m = 80.0

[[streams]]
id = "hf"
format = "parquet"
files = ["hf.parquet"]
sampling = "10 Hz"

# installation
[[log]]
at = 2024-01-01T00:00:00
event = "installation"
positions.sonic = { unit = "s1", system = "ec", height_m = 3.0 }
positions.irga = { unit = "g1", system = "ec", height_m = 3.0 }
"""
SWAP = datetime(2024, 3, 1, 10, 0)


def _load(tmp: Path):
    p = tmp / "station.toml"
    p.write_text(TEXT)
    return vortice.station.load(p)


def test_look(tmp_path: Path):
    st = _load(tmp_path)
    assert st.state_at(datetime(2024, 2, 1)).positions["irga"].unit == "g1"
    assert st.intervals().height == 2
    (h,) = st.history()
    assert h.entries[0].event.value == "installation" and h.digest
    assert st.check() == []


def test_preview_of_a_swap_lists_exactly_the_periods_after_it(tmp_path: Path):
    st = _load(tmp_path)
    entry = vortice.station.Entry(at=SWAP, event="swap", positions={"irga": {"unit": "g2"}})
    pv = st.preview(entry)
    assert pv.ok and any("positions.irga.unit" in c for c in pv.changes)
    assert pv.affected == ((SWAP, None),)
    step = timedelta(minutes=30)
    assert not pv.affects(SWAP - step) and pv.affects(SWAP) and pv.affects(SWAP + 100 * step)


def test_add_write_load(tmp_path: Path):
    st = _load(tmp_path)
    entry = vortice.station.Entry(at=SWAP, event="swap", positions={"irga": {"unit": "g2"}})
    new = st.add(entry)
    assert st.state_at(SWAP).positions["irga"].unit == "g1"  # unchanged
    out = new.write(tmp_path / "out.toml")
    again = vortice.station.load(out)
    for t in (datetime(2024, 2, 1), SWAP, datetime(2025, 1, 1)):
        assert again.state_at(t).digest == new.state_at(t).digest
    text = out.read_text()
    assert "# the test site" in text and "# installation" in text


def test_an_invalid_entry_is_reported(tmp_path: Path):
    st = _load(tmp_path)
    pv = st.preview(vortice.station.Entry(at=SWAP, positions={"irga": {"unit": "nope"}}))
    assert not pv.ok and "nope" in pv.errors[0]
