# SPDX-License-Identifier: AGPL-3.0-or-later
"""JSON Schema of the station and processing files (plan 03, CFG-6), for editors that
build their forms from it: descriptions, enums, defaults and bounds from the models,
plus `x-unit` (from the field's unit suffix) and `x-catalog` for ids that must come
from a catalog, whose entries are listed under `x-catalogs`."""

from __future__ import annotations

from typing import Any

from .processing import Processing
from .station import Station

# Field-name suffix → unit, longest first.
_UNITS = (
    ("_umol_m2_s", "µmol m-2 s-1"),
    ("_w_m2", "W m-2"),
    ("_m_s", "m s-1"),
    ("_lpm", "L min-1"),
    ("_deg", "degree"),
    ("_pct", "%"),
    ("_hz", "Hz"),
    ("_m", "m"),
    ("_s", "s"),
    ("_c", "°C"),
)
_CATALOG_FIELDS = {"model": "instrument_models", "base": "instrument_models"}


def _unit(name: str) -> str | None:
    return next((u for suffix, u in _UNITS if name.endswith(suffix)), None)


def _annotate(node: Any) -> None:
    if isinstance(node, dict):
        props = node.get("properties")
        if isinstance(props, dict):
            for name, prop in props.items():
                if isinstance(prop, dict):
                    if (u := _unit(name)) is not None:
                        prop.setdefault("x-unit", u)
                    if name in _CATALOG_FIELDS:
                        prop["x-catalog"] = _CATALOG_FIELDS[name]
        for v in node.values():
            _annotate(v)
    elif isinstance(node, list):
        for v in node:
            _annotate(v)


def schema(kind: str) -> dict[str, Any]:
    """The JSON Schema of a `station` or `processing` file."""
    from ..data.roles import Role
    from ..instruments import MODELS
    from .station import Event

    model = {"station": Station, "processing": Processing}[kind]
    out = model.model_json_schema()
    _annotate(out)
    out["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    out["x-catalogs"] = {
        "instrument_models": {
            k: {"kind": m.kind, "path_type": m.path_type} for k, m in sorted(MODELS.items())
        },
        "roles": [r.value for r in Role],
        "events": [e.value for e in Event],
    }
    return out
