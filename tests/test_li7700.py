# SPDX-License-Identifier: AGPL-3.0-or-later
"""LI-7700 spectroscopic multipliers: the prototype's known answers (plan 18, TST-5).
Without a usable pressure, temperature or humidity the multipliers are 1."""

from __future__ import annotations

import math

import pytest

from vortice.physics.li7700 import multipliers

NAN = math.nan


@pytest.mark.parametrize(
    ("p", "t", "chi"),
    [(NAN, 293.15, 15.0), (1e9, 293.15, 15.0), (NAN, NAN, NAN)],
)
def test_without_a_usable_state_the_multipliers_are_one(p: float, t: float, chi: float):
    assert multipliers(p, t, chi) == (1.0, 1.0, 1.0)


def test_inside_the_tables_the_multipliers_are_found():
    a, b, c = multipliers(100000.0, 293.15, 15.0)
    assert all(math.isfinite(x) and x != 0.0 for x in (a, b, c))
    assert (a, b, c) != (1.0, 1.0, 1.0)
