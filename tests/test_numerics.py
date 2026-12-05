# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compensated numerics (master plan D1, D2): the two-pass covariance keeps the digits
the single-pass formula loses over large means."""

from __future__ import annotations

import numpy as np

from vortice import _core
from vortice.numerics import compensated, set_mode


def test_two_pass_covariance_over_large_means():
    rng = np.random.default_rng(0)
    x = 1e3 + rng.normal(0.0, 1e-4, 18000)
    y = 1e3 + 0.5 * (x - 1e3) + rng.normal(0.0, 1e-4, 18000)
    data = np.ascontiguousarray(np.stack([x, y]))
    exact = float(np.mean((x - x.mean()) * (y - y.mean())))
    seq = _core.covariances(data, [(0, 1)])[0][0]
    comp = _core.covariances(data, [(0, 1)], compensated=True)[0][0]
    assert abs(comp - exact) / abs(exact) < 1e-10
    assert abs(comp - exact) < abs(seq - exact)


def test_mode_switch():
    set_mode("compensated")
    assert compensated()
    set_mode("sequential")
    assert not compensated()
