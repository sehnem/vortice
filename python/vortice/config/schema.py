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
    from ..data.roles import ROLES, Role
    from ..data.units import catalogs
    from ..instruments import MODELS
    from ..outputs.columns import FLUX_COLUMNS, PATTERNS, PERIOD_COLUMNS
    from .station import Event

    model = {"station": Station, "processing": Processing}[kind]
    out = model.model_json_schema()
    _annotate(out)
    out["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    unit_choices = catalogs()
    out["x-catalogs"] = {
        "instrument_models": {
            k: {
                "kind": m.kind,
                "path_type": m.path_type,
                "path_length_vertical_m": m.path_length_vertical_m,
                "path_length_horizontal_m": m.path_length_horizontal_m,
                "time_constant_s": m.time_constant_s,
                "time_constant_hz": m.time_constant_hz,
                "gas_head": m.gas_head,
                "diagnostics": m.diagnostics,
            }
            for k, m in sorted(MODELS.items())
        },
        "roles": [r.value for r in Role],
        "events": [e.value for e in Event],
        "role_dimensions": {
            role.value: info.dimension.value if info.dimension else None
            for role, info in ROLES.items()
        },
        # These roles pass values through (engine.biomet._converted). Offer only
        # the existing expected scale, not alternate scales that need conversion.
        # Spellings follow station.draft._BIOMET_UNITS / outputs.columns. An
        # empty list means the source defines the unit (e.g. % versus m3 m-3 for
        # soil moisture); it must not fall back to a catalog of unrelated units.
        "role_units": {
            Role.RELATIVE_HUMIDITY.value: ["%"],
            Role.GLOBAL_RADIATION.value: ["W m-2"],
            Role.NET_RADIATION.value: ["W m-2"],
            Role.LONGWAVE_IN.value: ["W m-2"],
            Role.SOIL_HEAT_FLUX.value: ["W m-2"],
            Role.PPFD.value: ["umol m-2 s-1", "µmol m-2 s-1"],
            Role.PRECIPITATION.value: ["mm"],
            Role.WIND_DIRECTION.value: ["deg"],
            Role.SOIL_WATER_CONTENT.value: [],
            Role.SIGNAL_STRENGTH.value: [],
            Role.DIAGNOSTIC.value: [],
            Role.USER.value: [],
        },
        **unit_choices,
    }
    out["x-catalogs"]["measurement_units"] = sorted(
        {c.unit for c in (*FLUX_COLUMNS, *PATTERNS, *PERIOD_COLUMNS) if c.unit}
        | {unit for choices in unit_choices["units"].values() for unit in choices}
    )
    return out
