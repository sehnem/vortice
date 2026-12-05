# SPDX-License-Identifier: AGPL-3.0-or-later
"""The configuration reference is generated from the schemas and kept in step
(plan 03, CFG-10): `make docs` after changing a schema."""

from __future__ import annotations

from pathlib import Path

import pytest

from vortice.config.docs import TARGETS, render

ROOT = Path(__file__).parent.parent


@pytest.mark.parametrize("kind", sorted(TARGETS))
def test_docs_match_the_schemas(kind: str):
    assert (ROOT / TARGETS[kind]).read_text() == render(kind), "run `make docs`"
