# SPDX-License-Identifier: AGPL-3.0-or-later
"""The biomet stream embedded in LI-COR .ghg archives."""

from __future__ import annotations

import shutil
import tomllib
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import tomli_w

from vortice.config.loader import load
from vortice.engine.run import run

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
T = datetime(2025, 1, 15, 10, 0)


def _archive(folder: Path, start: datetime, ta_c: float) -> Path:
    name = start.strftime("%Y-%m-%dT%H%M%S") + "_TEST"
    rows = ["DATAH\tDATE\tTIME\tTA_1_1_1(C)\tRH_1_1_1(%)\tCHK"]
    for i in range(1, 31):
        t = start + timedelta(minutes=i)
        rows.append(f"DATA\t{t:%Y-%m-%d}\t{t:%H:%M:%S}:000\t{ta_c}\t60\t1")
    path = folder / f"{name}.ghg"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{name}-biomet.data", "Timezone:\tUTC\n" + "\n".join(rows))
        z.writestr(f"{name}.data", "DATAH\tDATE\tTIME\tX\nDATA\t2025-01-15\t10:00:00:000\t1")
    return path


@pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")
def test_embedded_biomet_feeds_the_period(tmp_path: Path):
    d = tmp_path / "cfg"
    shutil.copytree(SRC, d)
    ghg = d / "ghg"
    ghg.mkdir()
    for k in range(-1, 4):
        _archive(ghg, T + timedelta(minutes=30 * k), 20.0 + k)
    st = tomllib.loads((d / "station.toml").read_text())
    zone = st["streams"][0]["timestamp"]["timezone"]
    st["streams"].append(
        {
            "id": "bio",
            "format": "ghg_biomet",
            "paths": [str(ghg)],
            "pattern": "*.ghg",
            "sampling": "1 min",
            "timestamp": {"column": "TIMESTAMP", "reference": "end", "timezone": zone},
        }
    )
    st["log"][0]["variables"]["ta_bio"] = {
        "stream": "bio",
        "column": "TA_1_1_1",
        "role": "air_temperature",
        "units": "degC",
    }
    st["log"][0]["variables"]["rh_bio"] = {
        "stream": "bio",
        "column": "RH_1_1_1",
        "role": "relative_humidity",
        "units": "%",
    }
    (d / "station.toml").write_text(tomli_w.dumps(st))
    out = {}
    run(load(d / "processing.toml"), start=T, end=T, sink=lambda k, s, r, x: out.__setitem__(k, x))
    bio = out[T].products["biomet"]
    assert bio.get("ta") == pytest.approx(293.15)  # 20 degC in the archive of 10:00
    assert bio.get("rh") == pytest.approx(60.0)
