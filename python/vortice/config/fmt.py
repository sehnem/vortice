# SPDX-License-Identifier: AGPL-3.0-or-later
"""Canonical layout of station and processing files (plan 03, CFG-7; `vortice fmt`).

Top-level keys follow the schema's field order, plain values before tables (TOML
needs them first), each keeping the comments written above it; the station log is
sorted by time (stable for entries at one moment). Everything else, comments and
the author's layout inside a table included, is kept. Formatting is idempotent.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import tomlkit
from tomlkit.items import AoT, Comment, Key, Table, Whitespace

from .processing import Processing
from .station import Station


def _order(kind: str) -> list[str]:
    model = Station if kind == "station" else Processing
    out = []
    for name, f in model.model_fields.items():
        out.append(f.alias or name)
    return out


def _when(t: Table) -> tuple:
    v = t.get("at", t.get("from"))
    v = getattr(v, "unwrap", lambda: v)()
    if isinstance(v, datetime):
        return (v.replace(tzinfo=None),)
    if isinstance(v, date):
        return (datetime(v.year, v.month, v.day),)
    return (datetime.max,)


def _split_tail(t: Table) -> list:
    """Remove and return the comments and blank lines after a table's last key: they
    are written above the next table's header, so they belong to it."""
    body = t.value.body
    cut = len(body)
    while cut > 0 and body[cut - 1][0] is None:
        cut -= 1
    tail = body[cut:]
    del body[cut:]
    return [it for _, it in tail if isinstance(it, Comment)]


def _sorted_log(log: AoT, above_first: list) -> tuple[list, AoT]:
    """The log by time, each entry with the comments written above it; returns the
    comments that go above the earliest entry and the sorted entries."""
    tables = list(log.body)
    lead: list[list] = [above_first] + [[] for _ in tables]
    for i, t in enumerate(tables):
        lead[i + 1] = _split_tail(t)  # above entry i + 1 (or after the last)
    order = sorted(range(len(tables)), key=lambda i: _when(tables[i]))
    out = [tables[i] for i in order]
    for pos, t in enumerate(out):
        above_next = lead[order[pos + 1]] if pos + 1 < len(out) else lead[len(tables)]
        if above_next or pos + 1 < len(out):  # one blank line between entries
            t.value.body.append((None, Whitespace("\n")))
        for c in above_next:
            t.value.body.append((None, c))
    return lead[order[0]] if order else above_first, AoT(out)


def fmt(text: str) -> str:
    doc = tomlkit.parse(text)
    kind = str(doc.get("kind", "processing"))
    order = _order(kind)
    # Each top-level key with the comments written above it; a table's trailing
    # comments are written above the next key, so they go with it.
    groups: list[tuple[str, list, Key, Any]] = []
    pending: list = []
    for key, item in doc.body:
        if key is None:
            if isinstance(item, Comment):
                pending.append(item)
            continue
        groups.append((key.key, pending, key, item))
        pending = []
        if isinstance(item, Table):
            pending = _split_tail(item)
        elif isinstance(item, AoT) and key.key != "log" and item.body:
            pending = _split_tail(item.body[-1])

    def rank(group: tuple) -> tuple[int, int]:
        name, _, _, value = group
        table = isinstance(value, (Table, AoT))
        return (int(table), order.index(name) if name in order else len(order))

    out = tomlkit.document()
    trailing: list = pending
    for name, above, key, item in sorted(groups, key=rank):
        if name == "log" and isinstance(item, AoT):
            above, item = _sorted_log(item, above)
            if item.body:
                trailing = trailing + _split_tail(item.body[-1])
        if isinstance(item, (Table, AoT)) and len(out.body) > 0:
            out.append(None, Whitespace("\n"))
        for c in above:
            out.append(None, c)
        out.append(key, item)
        # A comment sits right above the header it describes.
        tables = item.body if isinstance(item, AoT) else [item] if isinstance(item, Table) else []
        for t in tables:
            t.trivia.indent = ""
    if trailing:
        out.append(None, Whitespace("\n"))
        for c in trailing:
            out.append(None, c)
    text = tomlkit.dumps(out)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text
