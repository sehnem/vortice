# SPDX-License-Identifier: AGPL-3.0-or-later
from datetime import datetime

import numpy as np

from vortice.config.processing import Processing
from vortice.data.roles import Role
from vortice.engine.frame import Frame
from vortice.engine.settings import PeriodSettings, VariableInfo
from vortice.engine.state import PeriodState
from vortice.stages.mixing_ratio import mixing_ratio


def _info(i, role, species=None, quantity=None):
    return VariableInfo(i, role, "hf", i, None, species, quantity, "irga", "li7200")


def test_densities_become_mixing_ratios_with_the_cell_state():
    ids = ("co2", "h2o", "cell_t", "int_p")
    infos = {
        "co2": _info("co2", Role.GAS, "co2", "molar_density"),
        "h2o": _info("h2o", Role.GAS, "h2o", "molar_density"),
        "cell_t": _info("cell_t", Role.CELL_TEMPERATURE),
        "int_p": _info("int_p", Role.CELL_PRESSURE),
    }
    s = PeriodSettings("d", "ec", ids, infos, path_type={"co2": "closed", "h2o": "closed"})
    t, p = 300.0, 100000.0
    va = 8.314 * t / p
    data = np.array([[16.0], [800.0], [t], [p]])
    st = PeriodState(
        settings=s,
        frame=Frame(ids, data, np.zeros(1, bool), datetime(2025, 1, 1), datetime(2025, 1, 1)),
        station=None,  # type: ignore[arg-type]
        n_records=1,
    )
    cfg = Processing.model_validate({"station": "s.toml", "processing": {"wpl": "point_by_point"}})
    out = mixing_ratio(st, cfg)
    chi_w = 800.0 * va  # mmol mol-1
    assert np.isclose(out.frame.data[1, 0], 800.0 * va / (1.0 - chi_w * 1e-3))
    assert np.isclose(out.frame.data[0, 0], 16.0 * va * 1e3 / (1.0 - chi_w * 1e-3))
    assert out.quantity("co2") == out.quantity("h2o") == "mixing_ratio"
