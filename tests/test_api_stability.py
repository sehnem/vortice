# SPDX-License-Identifier: AGPL-3.0-or-later
"""The public API is locked (plan 14, API-8): `vortice.__all__` and every exported
callable's signature. A deliberate change updates `tests/data/api.lock.json`:

    .venv/bin/python -m tests.test_api_stability
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import vortice

LOCK = Path(__file__).parent / "data" / "api.lock.json"


def surface() -> dict[str, str]:
    out = {}
    for name in sorted(vortice.__all__):
        obj = getattr(vortice, name)
        if inspect.ismodule(obj):
            out[name] = "module: " + ", ".join(sorted(getattr(obj, "__all__", [])))
        elif callable(obj):
            try:
                out[name] = str(inspect.signature(obj))
            except (TypeError, ValueError):
                out[name] = "callable"
        else:
            out[name] = type(obj).__name__
    return out


def test_the_public_api_is_unchanged():
    assert surface() == json.loads(LOCK.read_text()), "update tests/data/api.lock.json"


if __name__ == "__main__":
    LOCK.write_text(json.dumps(surface(), indent=1, sort_keys=True) + "\n")
