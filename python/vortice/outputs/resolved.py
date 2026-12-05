# SPDX-License-Identifier: AGPL-3.0-or-later
"""`resolved.toml`, written with every run (plan 03, CFG-4, CFG-5): the processing
config with every default filled in and its paths made absolute, which loads back as
a processing config giving the same results, plus a `[resolved]` table: the station
file's hash, each processing setting's origin (`user` when the file sets it, else
`default`) and, per system and deployment, the settings resolved from the station
with theirs (`station`, `unit`, `model_table`, `user_model`, `declared`, `igrf`)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import tomli_w
from pydantic import BaseModel

from ..config.loader import Config

# Processing fields holding paths, relative to the processing file.
_PATHS = (
    ("output", "path"),
    ("processing", "rotation", "planar_fit", "file"),
    ("processing", "timelag", "optimization", "file"),
    ("spectral", "in_situ", "file"),
)


def origins(model: BaseModel, prefix: str = "", user: bool = True) -> dict[str, str]:
    """Each leaf setting: `user` when the file set it, else `default`."""
    out: dict[str, str] = {}
    for name, field in type(model).model_fields.items():
        if name == "resolved":
            continue
        key = field.alias or name
        path = f"{prefix}.{key}" if prefix else key
        value = getattr(model, name)
        given = user and name in model.model_fields_set
        if isinstance(value, BaseModel):
            out |= origins(value, path, given)
        elif (
            isinstance(value, dict)
            and value
            and all(isinstance(v, BaseModel) for v in value.values())
        ):
            for k, v in value.items():
                out |= origins(v, f"{path}.{k}", given)
        else:
            out[path] = "user" if given else "default"
    return out


def _clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items() if v is not None}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def deployment(state) -> dict[str, Any]:
    """The settings one system's deployment resolved from the station, each value
    with its origin."""
    from ..instruments import model_info
    from ..instruments.models import USER_MODELS

    s = state.settings
    decl, decl_origin = s.declination
    models = {}
    for info in s.variables.values():
        if info.model and info.model not in models:
            m = model_info(info.model)
            origin = "user_model" if info.model in USER_MODELS else "model_table"
            models[info.model] = {
                "origin": origin,
                "kind": m.kind,
                "path_type": m.path_type,
                "path_length_vertical_m": m.path_length_vertical_m,
                "path_length_horizontal_m": m.path_length_horizontal_m,
                "time_constant_s": m.tau,
            }
    return {
        "system": s.system,
        "deployment": s.deployment,
        "first_period": state.frame.start,
        "station_state": state.station.digest,
        "sonic_model": {"value": s.sonic_model, "origin": "unit"},
        "north_offset_deg": {
            "value": s.north_offset_deg,
            "origin": "station + model_table" + (f" + {decl_origin}" if decl_origin else ""),
        },
        "declination_deg": {"value": decl, "origin": decl_origin or "none"},
        "sampling_interval_us": {"value": s.interval_us, "origin": "station"},
        "variables": {
            v: {
                "role": i.role.value,
                "stream": i.stream,
                "column": i.column,
                "units": i.units,
                "species": i.species,
                "quantity": i.quantity,
                "position": i.position,
                "model": i.model,
                "origin": "station" if i.column else "derived",
            }
            for v, i in s.variables.items()
        },
        "instrument_models": models,
    }


def write(path: Path, config: Config, deployments: list[dict[str, Any]]) -> None:
    from .. import __version__

    doc = config.processing.model_dump(mode="json", by_alias=True)
    doc["station"] = str(config.station_path)
    for keys in _PATHS:
        node = doc
        for k in keys[:-1]:
            node = node[k]
        if node.get(keys[-1]):
            node[keys[-1]] = str(config.resolve(node[keys[-1]], from_station=False))
    doc["resolved"] = {
        "vortice_version": __version__,
        "station_sha256": hashlib.sha256(config.station_path.read_bytes()).hexdigest(),
        "origins": origins(config.processing),
        "deployments": deployments,
    }
    path.write_text(tomli_w.dumps(_clean(doc)), encoding="utf-8")
