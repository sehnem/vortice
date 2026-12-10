# SPDX-License-Identifier: AGPL-3.0-or-later
"""Patch validated values into TOML while retaining unchanged items and comments."""

from __future__ import annotations

from typing import Any

import tomlkit


def patch(target: Any, before: dict[str, Any], after: dict[str, Any]) -> None:
    for key in before.keys() | after.keys():
        old, new = before.get(key), after.get(key)
        if old == new:
            continue
        if new is None:
            if key in target:
                del target[key]
        elif isinstance(old, dict) and isinstance(new, dict) and key in target:
            patch(target[key], old, new)
        elif (
            isinstance(old, list)
            and isinstance(new, list)
            and len(old) == len(new)
            and key in target
            and all(isinstance(v, dict) for v in (*old, *new))
        ):
            for item, a, b in zip(target[key], old, new, strict=True):
                patch(item, a, b)
        else:
            target[key] = plain(new)


def plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [plain(v) for v in value]
    return value


def edited(text: str, before: dict[str, Any], after: dict[str, Any]) -> str:
    from .fmt import fmt

    doc = tomlkit.parse(text)
    patch(doc, before, after)
    return fmt(tomlkit.dumps(doc))
