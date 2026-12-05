# SPDX-License-Identifier: AGPL-3.0-or-later
"""The getting-started guide runs as written: its commands and Python blocks on a copy
of the example, and its station and processing files on the example's data."""

from __future__ import annotations

import os
import re
import shlex
import shutil
from datetime import datetime
from pathlib import Path

import pytest

import vortice
from vortice.cli import main

ROOT = Path(__file__).resolve().parent.parent
GUIDE = ROOT / "docs/GETTING_STARTED.md"
EXAMPLE = ROOT / "tests/data/ci_cs120"
SETUP = ("git ", "cd ", "pip ", "cp ", "uv ")


def _blocks(lang: str) -> list[str]:
    return re.findall(rf"```{lang}\n(.*?)```", GUIDE.read_text(), flags=re.DOTALL)


@pytest.fixture
def example(tmp_path: Path):
    d = tmp_path / "example"
    shutil.copytree(EXAMPLE, d)
    here = Path.cwd()
    os.chdir(d)
    yield d
    os.chdir(here)


def test_the_commands_and_the_python_run_in_order(example: Path):
    for block in _blocks("bash"):
        for line in block.splitlines():
            line = line.split(" #")[0].strip()
            if not line or line.startswith(("#", *SETUP)):
                continue
            argv = shlex.split(line)
            assert argv[0] == "vortice", line
            if argv[1:] == ["--version"]:
                continue
            assert main(argv[1:]) == 0, line
    assert (example / "out/fluxes.parquet").exists() and (example / "draft.toml").exists()
    ns: dict = {}
    for block in _blocks("python"):
        exec(compile(block, str(GUIDE), "exec"), ns)


def test_the_station_and_processing_examples_run_on_the_example_data(tmp_path: Path):
    tomls = _blocks("toml")
    (station,) = [b for b in tomls if 'kind = "station"' in b]
    (processing,) = [b for b in tomls if 'kind = "processing"' in b]
    (swap,) = [b for b in tomls if 'event = "swap"' in b]
    site = tmp_path / "site"
    shutil.copytree(EXAMPLE / "hf", site / "hf")
    spare = '\n[[equipment]]\nid = "csat3-0777"\nkind = "sonic"\nmodel = "csat3"\n'
    (site / "station.toml").write_text(station + spare + swap)
    (site / "processing.toml").write_text(processing)
    cfg = vortice.load(site / "processing.toml")
    assert vortice.check(cfg).ok
    w = vortice.Periods(datetime(2025, 1, 15, 12, 0), datetime(2025, 1, 15, 13, 30))
    r = vortice.run(cfg, periods=w)
    assert r.summary.ok == 4
    t = vortice.timeline(cfg, w.start, w.end)
    assert t["sonic_height_m"].to_list() == [3.1] * 4  # the swap entry applies
