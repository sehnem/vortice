# SPDX-License-Identifier: AGPL-3.0-or-later
"""The shared checkpoint vocabulary: stage names, their order, and variable names.

Both sides name things the same way so a diff needs no translation table:

- a **stage** is a point in the per-period processing where state is captured;
- a **quantity** is ``<field>.<variable>`` (``mean.co2``), ``<field>.<a>.<b>`` for a
  pair (``cov.w.ts``), or a bare field (``ustar``).

Variables are the config's variable ids. A single-sonic, single-analyzer config uses
the role names below, which is what the prototype capture adapter emits; vortice emits its
own ids, and a prototype config translated by vortice keeps these names, so the two line up.

Order matters: ``compare`` reports, per period, the *first* stage in this order that
disagrees. Fix that one first; later disagreements are usually its consequences.
"""

from __future__ import annotations

# The prototype's fixed 14-slot layout, in slot order, under role names.
REF_VARIABLES: tuple[str, ...] = (
    "u",
    "v",
    "w",
    "ts",
    "co2",
    "h2o",
    "ch4",
    "gas4",
    "cell_t",
    "int_t_1",
    "int_t_2",
    "int_p",
    "air_t",
    "air_p",
)
# The first 8 slots: wind, sonic temperature and the four gases.
REF_FLUX_VARIABLES: tuple[str, ...] = REF_VARIABLES[:8]

STAGES: tuple[tuple[str, str], ...] = (
    ("biomet", "the period's biomet values the physics reads"),
    ("raw_stats", "statistics of the converted raw signals, before any screening"),
    ("diagnostics", "instrument diagnostic counts and AGC/RSSI means"),
    ("screening", "spike counts, absolute-limit counts and per-test hard/soft flags"),
    ("pre_rotation_stats", "statistics after cross-wind and angle-of-attack corrections"),
    ("rotation", "rotation angles (yaw, pitch, roll)"),
    ("rotated_stats", "statistics after coordinate rotation"),
    ("timelag", "per-gas time lag used, found, and whether the default was used"),
    ("aligned_stats", "statistics after time-lag compensation"),
    ("fluctuation_stats", "statistics of the detrended fluctuations"),
    ("random_uncertainty", "random uncertainty, raw and scaled"),
    ("spectral_factors", "spectral correction factor per flux"),
    ("flux_l0", "fluxes from uncorrected covariances"),
    ("flux_l1", "fluxes after spectral correction"),
    ("flux_l2", "fluxes after density (WPL) terms"),
    ("flux_l3", "final fluxes"),
    ("ambient", "air and cell thermodynamic state, turbulence scales"),
    ("air_density", "dry air, water vapour and moist air densities"),
    ("qc", "quality flags and the tests that build them"),
    ("footprint", "footprint distances"),
    ("storage", "single-point storage terms (needs the previous period)"),
    ("user_variables", "period means of user variables"),
)
STAGE_ORDER: dict[str, int] = {name: i for i, (name, _) in enumerate(STAGES)}

# Per-sample arrays captured with --series, in processing order.
SERIES_STAGES: tuple[tuple[str, str], ...] = (
    ("converted", "signals in physical units, before screening"),
    ("screened", "after diagnostics, limits and despiking"),
    ("rotated", "after coordinate rotation"),
    ("aligned", "after time-lag compensation"),
    ("fluctuations", "detrended fluctuations"),
)
