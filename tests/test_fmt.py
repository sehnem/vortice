# SPDX-License-Identifier: AGPL-3.0-or-later
"""Canonical layout (plan 03, CFG-7)."""

from __future__ import annotations

import tomllib
from pathlib import Path

from vortice.cli import main
from vortice.config.fmt import fmt

MESSY = """[site]
name = "T"  # where
latitude_deg = 0.0
longitude_deg = 0.0
altitude_m = 0.0

# installation day
[[log]]
at = 2024-03-01T00:00:00
note = "second"

# the first visit
[[log]]
at = 2024-01-01T00:00:00
note = "first"

[[streams]]
id = "hf"
format = "parquet"
files = ["hf.parquet"]
sampling = "10 Hz"
"""
HEAD = 'kind = "station"\nschema_version = 1\n'


def test_order_comments_and_idempotence():
    out = fmt(HEAD + MESSY)
    assert out.index("schema_version") < out.index("kind") < out.index("[site]")
    assert out.index("[[streams]]") < out.index("[[log]]")  # the schema's order
    first, second = out.index('note = "first"'), out.index('note = "second"')
    assert first < second
    assert out.index("# the first visit") < first < out.index("# installation day") < second
    assert fmt(out) == out
    a, b = tomllib.loads(HEAD + MESSY), tomllib.loads(out)
    a["log"].sort(key=lambda e: e["at"])
    assert a == b


def test_equivalent_files_give_identical_bytes():
    other = 'schema_version = 1\nkind = "station"\n' + MESSY
    assert fmt(HEAD + MESSY) == fmt(other)


def test_cli(tmp_path: Path, capsys):
    p = tmp_path / "station.toml"
    p.write_text(HEAD + MESSY)
    assert main(["fmt", "--check", str(p)]) == 1
    assert main(["fmt", str(p)]) == 0
    assert main(["fmt", "--check", str(p)]) == 0
