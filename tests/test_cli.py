# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every CLI command on the fast fixture (plan 14, API-5)."""

from __future__ import annotations

from pathlib import Path

import pytest

from vortice.cli import main

C = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day/processing.toml"
WIN = ["--start", "2025-01-15T10:00", "--end", "2025-01-15T11:00"]

pytestmark = pytest.mark.skipif(not C.exists(), reason="scenario not translated")


def test_check(capsys):
    assert main(["check", str(C), "--no-data"]) == 0
    assert "system ec" in capsys.readouterr().out


def test_run_and_exports(tmp_path: Path, capsys):
    out = tmp_path / "out"
    assert main(["run", str(C), "-o", str(out), *WIN]) == 0
    assert (out / "fluxes.parquet").exists() and (out / "resolved.toml").exists()
    assert main(["export", "wide", str(out), "-o", str(tmp_path / "w.parquet")]) == 0


def test_a_bad_config_exits_1(tmp_path: Path):
    bad = tmp_path / "p.toml"
    bad.write_text('schema_version = 1\nkind = "processing"\nstation = "nope.toml"\n')
    assert main(["run", str(bad)]) == 1


def test_explain_timeline_fit(tmp_path: Path, capsys):
    assert main(["explain", str(C), "--period", "2025-01-15T12:00"]) == 0
    assert "stages:" in capsys.readouterr().out
    csv = tmp_path / "t.csv"
    assert main(["timeline", "show", str(C), *WIN, "-o", str(csv)]) == 0
    assert csv.read_text().count("\n") == 4  # header + 3 periods
    fit = tmp_path / "pf.toml"
    args = ["fit", "planar", str(C), "-o", str(fit)]
    assert main([*args, "--start", "2025-01-15T00:00", "--end", "2025-01-15T23:30"]) == 0
    assert "[fit]" in fit.read_text()


def test_schema_and_fmt(tmp_path: Path, capsys):
    assert main(["schema", "station"]) == 0
    st = tmp_path / "station.toml"
    st.write_text(C.with_name("station.toml").read_text())
    assert main(["fmt", str(st)]) == 0
    assert main(["fmt", "--check", str(st)]) == 0
