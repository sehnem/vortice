# SPDX-License-Identifier: AGPL-3.0-or-later
import math

import numpy as np

from vortice.engine.settings import PeriodSettings, SonicCorrections
from vortice.stages.raw import _sonic_frame


def _apply(sc: SonicCorrections, u, v, w, offsets=(0.0, 0.0, 0.0)) -> np.ndarray:
    data = np.array([u, v, w], dtype=float)
    s = PeriodSettings("d", "ec", (), {}, wind_offsets=offsets, sonic=sc)
    _sonic_frame(data, 0, 1, 2, s)
    return data


def test_polar_output_becomes_components():
    d = _apply(SonicCorrections(wind_format="polar"), [0.0, 90.0], [2.0, 2.0], [0.1, 0.1])
    assert np.allclose(d[:, 0], [2.0, 0.0, 0.1])
    assert np.allclose(d[:, 1], [0.0, -2.0, 0.1], atol=1e-12)


def test_axis_output_becomes_components():
    d = _apply(SonicCorrections(wind_format="axis"), [1.0], [1.0], [1.0])
    assert np.allclose(d[:, 0], [0.0, 0.0, 3.0 / 2.1213])


def test_gill_axis_reference_rotates_30_degrees():
    d = _apply(SonicCorrections(frame="gill_axis", axis_reference="axis"), [1.0], [0.0], [0.0])
    assert np.allclose(d[:, 0], [math.cos(math.pi / 6), math.sin(math.pi / 6), 0.0])
    spar = _apply(SonicCorrections(frame="gill_axis"), [1.0], [0.0], [0.0])
    assert np.array_equal(spar[:, 0], [1.0, 0.0, 0.0])


def test_offsets_come_before_the_frame():
    d = _apply(SonicCorrections(frame="flip_v"), [1.0], [1.0], [0.0], offsets=(0.0, 0.5, 0.0))
    assert np.allclose(d[:, 0], [1.0, -0.5, 0.0])
