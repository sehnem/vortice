# SPDX-License-Identifier: AGPL-3.0-or-later
"""The flag scheme and the random uncertainty of a period: the prototype's known
answers (plan 18, TST-6)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from synthetic import period

from vortice.config.processing import Processing
from vortice.stages.fluxes import quality, random_uncertainty

N = 1800
COLS = ("u", "v", "w", "ts", "co2", "h2o")


def _state(flux_l2: dict[str, float]):
    rng = np.random.default_rng(10)
    st = period({c: rng.standard_normal(N) for c in COLS})
    station = SimpleNamespace(site=SimpleNamespace(latitude_deg=45.0))
    products = {
        "air": SimpleNamespace(zL=-0.1, us=0.4, Ts=-0.1),
        "fluctuation_stats": SimpleNamespace(cov={}),
        "flux_l2": flux_l2,
        "primes": st.frame.data.copy(),
    }
    return st.evolve(station=station, products=products)


def _config(**processing) -> Processing:
    return Processing.model_validate(
        {"station": "s.toml", "processing": processing, "qc": {"scheme": "mauder_foken_04"}}
    )


def test_a_missing_flux_has_no_flag():
    out = quality(_state({"H": math.nan, "co2": 5.0, "h2o": math.nan}), _config())
    flags = out.products["qc"]["qc_flag"]
    assert flags["H"] is None and flags["h2o"] is None
    assert flags["co2"] in (0, 1, 2) and flags["tau"] in (0, 1, 2)


def test_without_a_method_there_is_no_random_uncertainty():
    out = random_uncertainty(_state({}), _config(random_uncertainty={"method": "none"}))
    ru = out.products["ru_raw"]
    assert all(math.isnan(raw) for raw, _ in ru.values())
    # The non-stationarity ratio is computed all the same.
    assert not all(math.isnan(nr) for _, nr in ru.values())
