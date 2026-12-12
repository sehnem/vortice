# SPDX-License-Identifier: AGPL-3.0-or-later
"""Loader of the instrument model table."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class InstrumentModelInfo:
    id: str
    kind: str
    path_type: str | None = None
    north_adjust_deg: float = 0.0
    diagnostics: str | None = None
    path_length_vertical_m: float = 0.0
    path_length_horizontal_m: float = 0.0
    time_constant_s: float = 0.0
    time_constant_hz: int | None = None
    firm: str | None = None
    output_rate_hz: int | None = None
    frame: str | None = None
    cross_wind_on_board: bool = False
    cross_wind_default: bool = False
    cross_wind_angle_deg: float | None = None
    cross_wind_a: tuple[float, float, float] | None = None
    cross_wind_b: tuple[float, float, float] | None = None
    cross_wind_c: tuple[float, float, float] | None = None
    angle_of_attack: str | None = None
    krypton_lyman: bool = False
    note: str | None = None
    diagnostic_ok_codes: tuple[int, ...] = ()
    diagnostic_flag_mask: int | None = None  # the bits of a sonic's word that are flags
    gas_head: str | None = None  # an integrated sonic's analyzer head model (S5)

    @property
    def diagnostic_layout(self) -> str | None:
        """How this model's diagnostic word is read: a sonic's is an anemometer's, an
        analyzer's is its own layout (none for models whose word is not applied)."""
        return "anemometer" if self.kind == "sonic" else self.diagnostics

    @property
    def tau(self) -> float:
        """Time constant, s (a sonic's is 1 / its rate, computed as such)."""
        return 1.0 / self.time_constant_hz if self.time_constant_hz else self.time_constant_s


def _load() -> dict[str, InstrumentModelInfo]:
    raw = tomllib.loads((Path(__file__).parent / "models.toml").read_text())
    out = {}
    for k, v in raw.items():
        for key in ("cross_wind_a", "cross_wind_b", "cross_wind_c", "diagnostic_ok_codes"):
            if key in v:
                v[key] = tuple(v[key])
        out[k] = InstrumentModelInfo(id=k, **v)
    return out


MODELS: dict[str, InstrumentModelInfo] = _load()


# Models declared by stations (`[[instrument_models]]`), registered as configs load.
USER_MODELS: dict[str, InstrumentModelInfo] = {}


def model_info(model: str) -> InstrumentModelInfo:
    try:
        return MODELS[model]
    except KeyError:
        pass
    try:
        return USER_MODELS[model]
    except KeyError:
        raise KeyError(f"unknown instrument model {model!r}") from None


def missing_fields(info: InstrumentModelInfo) -> list[str]:
    """What a sonic or gas analyzer model lacks for the processing (path lengths, a
    time constant, an analyzer's path type)."""
    out = []
    if info.kind in ("sonic", "gas_analyzer"):
        if not info.path_length_vertical_m > 0.0:
            out.append("path_length_vertical_m")
        if info.kind == "gas_analyzer" and not info.path_length_horizontal_m > 0.0:
            out.append("path_length_horizontal_m")
        if not info.tau > 0.0:
            out.append("time_constant_s" if info.kind == "gas_analyzer" else "time_constant_hz")
    if info.kind == "gas_analyzer" and info.path_type not in ("open", "closed"):
        out.append("path_type")
    return out


def register(declared) -> None:
    """Register a station's `[[instrument_models]]`: each from its base (a built-in)
    with the given fields, checked complete. A built-in id can't be redeclared, and
    a user id already registered must have the same values."""
    for m in declared:
        if m.id in MODELS:
            raise ValueError(
                f"instrument model {m.id!r} is built in; declare it under another id "
                f"with base = {m.id!r}"
            )
        fields = {k: v for k, v in m.model_dump(exclude={"id", "base"}).items() if v is not None}
        if "kind" in fields:
            fields["kind"] = str(fields["kind"])
        if "diagnostic_ok_codes" in fields:
            fields["diagnostic_ok_codes"] = tuple(fields["diagnostic_ok_codes"])
        if m.base is not None:
            if m.base not in MODELS:
                raise ValueError(f"instrument model {m.id!r}: unknown base {m.base!r}")
            info = replace(MODELS[m.base], id=m.id, **fields)
        else:
            info = InstrumentModelInfo(id=m.id, **fields)
        if lacks := missing_fields(info):
            raise ValueError(f"instrument model {m.id!r} lacks {', '.join(lacks)}")
        if m.id in USER_MODELS and USER_MODELS[m.id] != info:
            raise ValueError(f"instrument model {m.id!r} declared twice with different values")
        USER_MODELS[m.id] = info
