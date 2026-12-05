# SPDX-License-Identifier: AGPL-3.0-or-later
"""Configuration reference generated from the schemas (plan 03, CFG-10), so the docs
can't drift from the code: `docs/STATION.md` and `docs/CONFIGURATION.md`.

    .venv/bin/python -m vortice.config.docs      # rewrite them (make docs)
"""

from __future__ import annotations

import enum
import re
import types
import typing
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from .processing import Processing
from .schema import _unit
from .station import Station

_TITLES = {
    "station": (
        "Station file reference",
        "What the station holds: the site, the equipment register, the streams, the "
        "series and the log of everything that happened.",
    ),
    "processing": (
        "Processing configuration reference",
        "How a station's data are processed. Every key is optional unless "
        "marked required; the default applies otherwise.",
    ),
}


def _type(t: Any) -> str:
    origin = typing.get_origin(t)
    args = typing.get_args(t)
    if origin is typing.Literal:
        return " \\| ".join(f'`"{a}"`' if isinstance(a, str) else f"`{a}`" for a in args)
    if origin in (typing.Union, types.UnionType):
        return " \\| ".join(_type(a) for a in args)
    if origin in (list, tuple):
        return f"list of {_type(args[0])}" if args else "list"
    if origin is dict:
        return f"table of {_type(args[1])}" if len(args) == 2 else "table"
    if typing.get_origin(t) is typing.Annotated:
        return _type(args[0])
    if isinstance(t, type) and issubclass(t, enum.Enum):
        return " \\| ".join(f'`"{m.value}"`' for m in t)
    if isinstance(t, type) and issubclass(t, BaseModel):
        return "table"
    if t is type(None):
        return "none"
    name = getattr(t, "__name__", str(t))
    return {"str": "string", "float": "number", "int": "integer", "bool": "boolean"}.get(name, name)


def _default(field) -> str:
    if field.default is not PydanticUndefined:
        d = field.default
        if d is None:
            return ""
        if isinstance(d, enum.Enum):
            d = d.value
        if isinstance(d, bool):
            return f"`{str(d).lower()}`"
        return f"`{d!r}`".replace("'", '"')
    if field.default_factory is not None:
        try:
            d = field.default_factory()
        except TypeError:
            return ""
        if isinstance(d, BaseModel):
            return ""
        return f"`{d!r}`".replace("'", '"')
    return "**required**"


def _models(t: Any) -> list[tuple[str, type[BaseModel]]]:
    """Nested models of an annotation: ("", M) for a table, ("<id>", M) for a table
    of them, ("[]", M) for a list of them."""
    origin = typing.get_origin(t)
    args = typing.get_args(t)
    if isinstance(t, type) and issubclass(t, BaseModel):
        return [("", t)]
    if origin in (typing.Union, types.UnionType):
        return [m for a in args for m in _models(a)]
    if origin is dict and len(args) == 2:
        return [("<id>", m) for _, m in _models(args[1])]
    if origin in (list, tuple) and args:
        return [("[]", m) for _, m in _models(args[0])]
    return []


_CITATION = re.compile(r"\s*\((?:plan \d+[^)]*)\)|;\s*plan \d+[^;)]*")


def _public(text: str) -> str:
    """Text for the reference: the code's citations of design plans left out."""
    return _CITATION.sub("", text)


def _sections(model: type[BaseModel], path: str, out: list, seen: set) -> None:
    rows = []
    nested = []
    for name, field in model.model_fields.items():
        if name == "resolved":
            continue
        key = field.alias or name
        desc = _public((field.description or "").replace("\n", " ").replace("|", "\\|"))
        unit = _unit(key) or ""
        typ, default = _type(field.annotation), _default(field)
        rows.append(f"| `{key}` | {typ} | {unit} | {default} | {desc} |")
        for how, sub in _models(field.annotation):
            suffix = {"": "", "<id>": ".<id>", "[]": "[]"}[how]
            sub_path = f"{path}.{key}{suffix}".lstrip(".")
            nested.append((sub_path, sub))
    title = path or "(top level)"
    doc = (model.__doc__ or "").strip()
    if doc.startswith(("Usage docs", "A base class")):
        doc = ""
    out.append(f"## `{title}`\n")
    if doc:
        out.append(_public(re.sub(r"\s+", " ", doc)) + "\n")
    out.append("| Key | Type | Unit | Default | Description |\n|---|---|---|---|---|")
    out.extend(rows)
    out.append("")
    for sub_path, sub in nested:
        if (sub_path, sub) in seen:
            continue
        seen.add((sub_path, sub))
        _sections(sub, sub_path, out, seen)


def render(kind: str) -> str:
    model = {"station": Station, "processing": Processing}[kind]
    title, intro = _TITLES[kind]
    out = [
        f"# {title}\n",
        intro + "\n",
        "Generated from the schemas by `make docs`; edit the descriptions in the code, "
        "not this file. In section names, `x[]` is an array of tables (`[[x]]` in TOML) "
        "and `<id>` a table keyed by an id of your choice.\n",
    ]
    _sections(model, "", out, set())
    return "\n".join(out).rstrip() + "\n"


TARGETS = {"station": "docs/STATION.md", "processing": "docs/CONFIGURATION.md"}


def main(root: Path | None = None) -> None:
    root = root or Path(__file__).resolve().parents[3]
    for kind, rel in TARGETS.items():
        (root / rel).write_text(render(kind), encoding="utf-8")


if __name__ == "__main__":
    main()
