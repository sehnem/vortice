# SPDX-License-Identifier: AGPL-3.0-or-later
"""The spectral output table (plan 10, SPC-9; plan 18, TST-5 `fft_cospectra`): binned
spectra f·S/σ² and cospectra with w f·Co/cov from the first power-of-two samples, the
zero frequency left out, a variable without data or variance as NaN."""

from __future__ import annotations

import shutil
import tomllib
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import tomli_w

import vortice
from vortice.physics.spectral import OUTPUT_BINS, binned_spectra, fft_length

FS = 20.0


@pytest.mark.parametrize(("n", "want"), [(1024, 1024), (1800, 1024), (36000, 32768), (63, 32)])
def test_the_fft_length_is_a_power_of_two(n: int, want: int):
    assert fft_length(n) == want


def _noise(nvar: int = 3, n: int = 36000, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((nvar, n))


def test_shapes_and_bins():
    sp = binned_spectra(_noise(), 0, FS)
    assert sp.spectra.shape == sp.cospectra.shape == (3, OUTPUT_BINS)
    n = fft_length(36000)
    assert sp.count.sum() == n // 2  # every frequency but zero, once
    f = sp.freq[sp.count > 0]
    assert f[0] >= FS / n and f[-1] <= FS / 2.0 and (np.diff(f) > 0).all()
    assert np.isnan(sp.freq[sp.count == 0]).all()


def test_white_noise_is_flat_and_integrates_to_the_variance():
    """A white spectrum is 2σ²/fs, so f·S/σ² / f is 2/fs in every well-filled bin."""
    sp = binned_spectra(_noise(), 0, FS)
    full = sp.count >= 50
    ratio = sp.spectra[:, full] / sp.freq[full]
    np.testing.assert_allclose(ratio.mean(axis=1), 2.0 / FS, rtol=0.03)


def test_a_sine_puts_its_energy_in_its_bin():
    t = np.arange(32768) / FS
    f0 = 0.5
    x = np.vstack([np.sin(2 * np.pi * f0 * t), _noise(1, 32768)[0] * 1e-3])
    sp = binned_spectra(x, 1, FS)
    peak = int(np.nanargmax(sp.spectra[0]))
    lo = sp.freq[peak - 1] if peak > 0 else 0.0
    hi = sp.freq[peak + 1]
    assert lo < f0 < hi


def test_the_cospectrum_of_w_with_itself_is_its_spectrum():
    x = _noise()
    x[2] = 3.0 * x[0]  # proportional to w: the same normalized cospectrum
    sp = binned_spectra(x, 0, FS)
    np.testing.assert_allclose(sp.cospectra[0], sp.spectra[0], rtol=1e-12)
    np.testing.assert_allclose(sp.cospectra[2], sp.spectra[0], rtol=1e-12)
    x[2] = -x[0]  # the sign is the covariance's: normalized, still the same
    np.testing.assert_allclose(binned_spectra(x, 0, FS).cospectra[2], sp.spectra[0], rtol=1e-12)


def test_an_absent_or_constant_variable_is_nan():
    x = _noise(4)
    x[1] = np.nan
    x[2] = 5.0
    sp = binned_spectra(x, 0, FS)
    for j in (1, 2):
        assert np.isnan(sp.spectra[j]).all() and np.isnan(sp.cospectra[j]).all()
    assert np.isfinite(sp.spectra[3][sp.count > 0]).all()


def test_without_w_there_are_no_cospectra():
    x = _noise()
    x[0] = np.nan
    sp = binned_spectra(x, 0, FS)
    assert np.isnan(sp.cospectra).all() and np.isfinite(sp.spectra[1][sp.count > 0]).all()


def test_gaps_are_interpolated_and_short_series_have_none():
    x = _noise()
    x[1, 100:110] = np.nan
    sp = binned_spectra(x, 0, FS)
    assert np.isfinite(sp.spectra[1][sp.count > 0]).all()
    assert np.isnan(binned_spectra(_noise(n=63), 0, FS).spectra).all()
    few = _noise()
    few[1, 63:] = np.nan  # 63 values left
    assert np.isnan(binned_spectra(few, 0, FS).spectra[1]).all()


DATA = Path(__file__).parent / "data/ci_cs120"
OPTIONAL = ["statistics", "qc_tests", "flux_levels", "biomet", "user_variables", "spectra"]


def test_the_optional_tables(tmp_path: Path):
    """Every optional table asked for is written, one row per period (biomet only
    when the station has any), and `spectra` one row per variable and bin."""
    d = tmp_path / "cfg"
    shutil.copytree(DATA, d)
    proc = d / "processing.toml"
    doc = tomllib.loads(proc.read_text())
    doc.setdefault("output", {})["tables"] = OPTIONAL
    proc.write_text(tomli_w.dumps(doc))
    w = vortice.Periods(start=datetime(2025, 1, 15, 12, 0), end=datetime(2025, 1, 15, 13, 30))
    vortice.run(vortice.load(proc), periods=w, output=tmp_path / "out")
    for name in ("statistics", "qc_tests", "flux_levels", "user_variables"):
        assert pl.read_parquet(tmp_path / "out" / f"{name}.parquet").height == 4, name
    assert not (tmp_path / "out" / "biomet.parquet").exists()
    flags = pl.read_parquet(tmp_path / "out" / "station_flags.parquet")  # none: still its columns
    assert flags.height == 0 and flags.columns[:2] == ["from", "to"]
    t = pl.read_parquet(tmp_path / "out" / "spectra.parquet")
    assert t.columns == [
        "period_start", "system", "variable", "bin", "frequency", "count", "spectrum", "cospectrum"
    ]  # fmt: skip
    # CH4 is removed on this day (too many missing samples): no spectrum.
    assert set(t["variable"]) == {"u", "v", "w", "ts", "co2", "h2o"}
    per = t.group_by("period_start", "variable").len()
    assert per.height == 4 * 6 and (per["len"] == OUTPUT_BINS).all()
    # The heat flux is upward at noon: the w-T cospectrum is mostly positive.
    co = t.filter(pl.col("variable") == "ts")["cospectrum"].drop_nulls()
    assert (co > 0).mean() > 0.6
