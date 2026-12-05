# SPDX-License-Identifier: AGPL-3.0-or-later
"""Option coverage (plan 13, VAL-9): every enum value and boolean of the configuration
is exercised by an oracle scenario (`debug/coverage.toml`, written by
`python -m oracle.coverage`), named by a test, or declared descriptive. A new option
without any of them fails here."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "debug"))

from oracle.coverage import COVERAGE, TESTED, uncovered  # noqa: E402


def test_every_option_is_exercised():
    scenarios = tomllib.loads(COVERAGE.read_text())["options"]
    missing = uncovered(scenarios)
    assert not missing, "options with no scenario or test:\n  " + "\n  ".join(missing)


def test_the_named_tests_exist():
    for opt, path in TESTED.items():
        assert (ROOT / path).is_file(), (opt, path)
