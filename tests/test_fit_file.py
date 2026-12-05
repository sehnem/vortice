# SPDX-License-Identifier: AGPL-3.0-or-later
"""The fit envelope (plan 03, CFG-9)."""

from __future__ import annotations

import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from vortice.config.loader import load
from vortice.engine import fit_file

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_planar_fit"
PAYLOAD = {"method": "planar_fit", "north_offset_deg": 0.0, "sector": []}

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")


def test_round_trip_and_header(tmp_path: Path):
    cfg = load(SRC / "processing.toml")
    path = tmp_path / "planar_fit.toml"
    fit_file.write(path, "planar_fit", PAYLOAD, cfg, periods_used=12)
    head = tomllib.loads(path.read_text())["fit"]
    assert head["kind"] == "planar_fit" and head["format_version"] == 1
    assert head["system"] == "ec" and head["periods_used"] == 12
    assert len(head["processing_sha256"]) == 64
    assert fit_file.read(path, "planar_fit", cfg) == PAYLOAD


def test_a_fit_from_other_settings_is_refused_with_the_difference(tmp_path: Path):
    cfg = load(SRC / "processing.toml")
    path = tmp_path / "planar_fit.toml"
    fit_file.write(path, "planar_fit", PAYLOAD, cfg)
    pf = cfg.processing.processing.rotation.planar_fit
    rot = cfg.processing.processing.rotation.model_copy(
        update={"planar_fit": pf.model_copy(update={"min_periods_per_sector": 99})}
    )
    pp = cfg.processing.processing.model_copy(update={"rotation": rot})
    other = replace(cfg, processing=cfg.processing.model_copy(update={"processing": pp}))
    with pytest.raises(fit_file.FitMismatch, match=r"rotation\.planar_fit\.min_periods_per_sector"):
        fit_file.read(path, "planar_fit", other)
    with pytest.raises(fit_file.FitMismatch, match="kind"):
        fit_file.read(path, "spectral_assessment", cfg)
