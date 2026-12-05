# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared pydantic base and small value types."""

from __future__ import annotations

from datetime import date, datetime, time

from pydantic import BaseModel, ConfigDict, Field


class Model(BaseModel):
    """Frozen, strict about unknown keys: a typo is an error, never ignored."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


def as_datetime(value: datetime | date) -> datetime:
    """A TOML date means 00:00 of that day."""
    if isinstance(value, datetime):
        return value.replace(tzinfo=None) if value.tzinfo else value
    return datetime.combine(value, time())


class Separation(Model):
    north: float = Field(0.0, description="Northward distance from the sonic, m.")
    east: float = Field(0.0, description="Eastward distance from the sonic, m.")
    vertical: float = Field(0.0, description="Vertical distance from the sonic, m.")


class Tube(Model):
    length_m: float = Field(0.0, ge=0.0, description="Sampling tube length, m.")
    diameter_m: float = Field(0.0, ge=0.0, description="Sampling tube inner diameter, m.")
    flow_rate_lpm: float = Field(0.0, ge=0.0, description="Flow rate, L min-1.")
