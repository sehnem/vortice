# SPDX-License-Identifier: AGPL-3.0-or-later
"""Diagnostic words (plan 07, SCR-2) on synthetic periods: the prototype's
known-answer cases (plan 18, TST-3). The bit layouts are the analyzers' and
sonics' manuals'; a missing diagnostic value never removes a sample."""

from __future__ import annotations

import numpy as np
import pytest
from synthetic import period

from vortice.data.roles import Role
from vortice.engine.settings import _ANALYZER_TARGETS
from vortice.stages.raw import diagnostic_counts, diagnostics

SONIC = ("u", "v", "w", "ts")
LI7200_OK = (0b1111 << 5) | (1 << 12)  # every status bit fine, head detected


def _masked(cols: dict, diag: str, layout: str, targets: tuple, model: str) -> np.ndarray:
    n = len(next(iter(cols.values())))
    st = period(
        cols,
        extra={diag: Role.DIAGNOSTIC},
        models={diag: model},
        diagnostics={diag: layout},
        diagnostic_targets={diag: targets},
    )
    out = diagnostics(st).frame
    return np.array([np.isnan(out.col(v)) for v in cols if v != diag]).reshape(-1, n)


def _ones(n: int, ids=(*SONIC, "co2", "h2o", "ch4")) -> dict:
    return {v: np.ones(n) for v in ids}


# Sonic anemometers: any non-zero word is bad, except the codes a model declares fine.


def test_a_sonic_word_masks_wind_and_temperature_only():
    cols = {**_ones(3), "diag": np.array([0.0, 4096.0, 0.0])}
    m = _masked(cols, "diag", "anemometer", SONIC, "csat3")
    assert m[:4].tolist() == [[False, True, False]] * 4
    assert not m[4:].any()  # the gases


def test_a_csat3_word_is_flagged_by_bits_12_to_15_only():
    # The low bits count records; they are not faults.
    word = np.array([0.0, 7.0, 63.0, 4096.0, 4096.0 + 5, 32768.0, 61440.0])
    cols = {**_ones(len(word)), "diag": word}
    bad = _masked(cols, "diag", "anemometer", SONIC, "csat3")[0].tolist()
    assert bad == [False, False, False, True, True, True, True]


def test_a_missing_sonic_word_removes_nothing():
    cols = {**_ones(3), "diag": np.array([np.nan, 4096.0, np.nan])}
    m = _masked(cols, "diag", "anemometer", SONIC, "csat3")
    assert m[0].tolist() == [False, True, False]


@pytest.mark.parametrize(
    ("model", "word", "bad"),
    [
        ("wm", [0.0, 10.0, 11.0, 1.0], [False, False, False, True]),
        ("hs_50", [10.0, 11.0, 2.0], [False, False, True]),
    ],
)
def test_gill_codes_10_and_11_are_fine(model, word, bad):
    cols = {**_ones(len(word)), "diag": np.array(word)}
    assert _masked(cols, "diag", "anemometer", SONIC, model)[0].tolist() == bad


def test_without_a_diagnostic_word_nothing_changes():
    st = period(_ones(10))
    assert np.array_equal(diagnostics(st).frame.data, st.frame.data)


# LI-7700: the calibration bit (5) and the error fields remove the methane sample.


def test_the_li7700_calibrating_bit_removes_its_samples():
    cols = {**_ones(3), "diag77": np.array([0.0, 32.0, 0.0])}
    m = _masked(cols, "diag77", "li7700", ("ch4",), "li7700")
    assert m[list(cols).index("ch4")].tolist() == [False, True, False]
    assert m.sum() == 1


def test_a_missing_li7700_word_removes_nothing():
    cols = {**_ones(3), "diag77": np.array([np.nan, 32.0, np.nan])}
    m = _masked(cols, "diag77", "li7700", ("ch4",), "li7700")
    assert m[list(cols).index("ch4")].tolist() == [False, True, False]


def test_a_word_without_targets_removes_nothing():
    cols = {**_ones(5), "diag77": np.arange(5.0) * 32.0}
    assert not _masked(cols, "diag77", "li7700", (), "li7700").any()


# LI-7200: the status nibble (bits 5-8) must be all set and the head detected (bit 12).


@pytest.mark.parametrize(
    ("word", "bad"),
    [
        ([LI7200_OK] * 3, [False] * 3),
        ([LI7200_OK, 0b1111 << 5, LI7200_OK], [False, True, False]),  # head not detected
        ([(0b0111 << 5) | (1 << 12), LI7200_OK], [True, False]),  # one status bit clear
        ([np.nan, 0.0], [False, True]),
    ],
)
def test_li7200_words(word, bad):
    cols = {**_ones(len(word)), "diag72": np.array(word, float)}
    m = _masked(cols, "diag72", "li7200", ("co2", "h2o"), "li7200")
    ids = [v for v in cols if v != "diag72"]
    assert m[ids.index("co2")].tolist() == bad == m[ids.index("h2o")].tolist()


def test_an_analyzer_word_never_masks_its_thermistors():
    for role in (Role.CELL_TEMPERATURE, Role.CELL_TEMPERATURE_IN, Role.CELL_TEMPERATURE_OUT):
        assert role not in _ANALYZER_TARGETS
    assert {Role.GAS, Role.CELL_PRESSURE} <= _ANALYZER_TARGETS


# Counts of the diagnostic bits and the mean AGC.


def _counts(cols: dict, extra: dict, models: dict, layouts: dict, means=None) -> dict:
    st = period(cols, extra=extra, models=models, diagnostics=layouts)
    if means is not None:
        st = st.evolve(products={"user_means": means})
    return diagnostic_counts(st).products["diagnostic_counts"]


def test_no_diagnostic_word_gives_no_counts():
    assert _counts(_ones(3), {}, {}, {}) == {}


def test_li7700_counts_skip_missing_words():
    c = _counts(
        {**_ones(3), "d": np.array([0.0, np.nan, 1.0])},
        {"d": Role.DIAGNOSTIC},
        {"d": "li7700"},
        {"d": "li7700"},
    )
    assert c["diag77.15"] == 1  # bit 0, in one of the two words


def test_li7500_agc_from_its_word():
    c = _counts({**_ones(1), "d": np.array([1.0])}, {"d": Role.DIAGNOSTIC}, {"d": "li7500"}, {})
    assert c["agc75"] == pytest.approx(12.5, rel=1e-12)


def test_li7200_bit_counts_and_agc():
    word = sum(1 << b for b in range(4, 13)) | 1  # bits 4-12 set, AGC nibble 1
    cols = {**_ones(2), "d": np.array([float(word), 0.0])}
    c = _counts(cols, {"d": Role.DIAGNOSTIC}, {"d": "li7200"}, {"d": "li7200"})
    assert [c[f"diag72.{i}"] for i in range(9)] == [1.0] * 9
    assert c["agc72"] == pytest.approx((12.5 + 6.25) / 2, rel=1e-12)


def test_li7200_counts_skip_missing_words():
    cols = {**_ones(3), "d": np.array([0.0, np.nan, float(0b1111 << 4)])}
    c = _counts(cols, {"d": Role.DIAGNOSTIC}, {"d": "li7200"}, {"d": "li7200"})
    assert c["diag72.8"] == 1  # sync (bit 4) missing in one word
    assert c["diag72.0"] == 2  # head detect (bit 12) missing in both


# Without the LI-7200's word, a user column named AGC or RSSI on an LI-7200 stands in.


def _agc72(means: dict, models: dict, word=None) -> float | None:
    cols = _ones(2)
    extra = {k: Role.USER for k in means}
    cols |= {k: np.ones(2) for k in means}
    layouts = {}
    if word is not None:
        cols["d"], extra["d"], models = (
            np.array([word, word]),
            Role.DIAGNOSTIC,
            {**models, "d": "li7200"},
        )
        layouts = {"d": "li7200"}
    return _counts(cols, extra, models, layouts, means).get("agc72")


def test_the_decoded_agc_wins():
    assert _agc72({"agc": 42.0}, {"agc": "li7200"}, word=float(LI7200_OK | 7)) == 7 * 6.25 + 6.25


@pytest.mark.parametrize(
    ("means", "models", "want"),
    [
        ({"agc": 42.0}, {"agc": "li7200"}, 42.0),
        ({"rssi": 33.0}, {"rssi": "li7200rs"}, 33.0),
        ({"agc": 42.0, "rssi": 10.0}, {"agc": "li7500", "rssi": "li7700"}, None),
        ({"flowrate": 5.0}, {"flowrate": "li7200"}, None),
        ({}, {}, None),
    ],
)
def test_a_user_agc_or_rssi_column_stands_in(means, models, want):
    assert _agc72(means, models) == want


# The word reaches the stage the same way from every file format: a number per record.

_WORD = [0, 5, 63, 4096 + 7, 61440, 4095]  # zero, counter values, flags with a counter, flags
_CSAT3_BAD = [False, False, False, True, True, False]  # bits 12-15 only: 4095 has none
_WORD_ALL_BAD = [False, True, True, True, True, True]  # any non-zero word, as a Gill or CSAT3B


def _flags(df, model: str) -> list[bool]:
    from vortice.stages.raw import diagnostic_bad

    return diagnostic_bad(df["diag"].to_numpy(), "anemometer", model).tolist()


def test_a_csat3_word_is_read_the_same_from_a_toa5_table(tmp_path):
    from vortice.config.station import Stream
    from vortice.io.readers import Toa5Reader

    rows = "".join(f'"2025-01-01 00:00:00.{i + 1}",{w}\n' for i, w in enumerate(_WORD))
    p = tmp_path / "t.dat"
    p.write_text(
        '"TOA5","x","CR1000","1","os","prog","1","t"\n"TIMESTAMP","diag"\n"TS",""\n"","Smp"\n'
        + rows
    )
    df = Toa5Reader(Stream(id="hf", format="toa5", paths=[str(tmp_path)], sampling="10 Hz")).read(
        p, ["diag"]
    )
    assert _flags(df, "csat3") == _CSAT3_BAD
    assert _flags(df, "csat3b") == _WORD_ALL_BAD  # its flags are the low bits


@pytest.mark.parametrize(("kind", "code"), [("ULONG", "I"), ("IEEE4", "f")])
def test_a_csat3_word_is_read_the_same_from_a_tob1_binary(tmp_path, kind, code):
    import struct
    from datetime import datetime

    pytest.importorskip("tob")
    from vortice.config.station import Stream
    from vortice.io.readers import reader_for

    t0 = int((datetime(2025, 1, 1) - datetime(1990, 1, 1)).total_seconds())
    head = "\n".join(
        [
            '"TOB1","ST","CR1000X","123","OS","PROG","SIG","ts_data"',
            '"SECONDS","NANOSECONDS","RECORD","diag"',
            '"Seconds","Nanoseconds","",""',
            '"","","","Smp"',
            f'"ULONG","ULONG","ULONG","{kind}"',
            "",
        ]
    ).encode()
    body = b"".join(
        struct.pack(f"<III{code}", t0, (i + 1) * 100_000_000, i, w if code == "I" else float(w))
        for i, w in enumerate(_WORD)
    )
    p = tmp_path / "x.dat"
    p.write_bytes(head + body)
    s = Stream(id="hf", format="tob", paths=[str(tmp_path)], sampling="10 Hz")
    df = reader_for(s).read(p, ["diag"])
    assert df["diag"].dtype.is_float()
    assert _flags(df, "csat3") == _CSAT3_BAD
    assert _flags(df, "hs_50")[1:] == _WORD_ALL_BAD[1:]
