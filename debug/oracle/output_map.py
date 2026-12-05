# SPDX-License-Identifier: AGPL-3.0-or-later
"""The column map of plan 13, VAL-12: each column of the reference's final table as an
expression over vortice's tables (keyed by period_start). Columns with no vortice
counterpart are listed in UNMAPPED with the reason."""

from __future__ import annotations

import polars as pl

GASES = ("co2", "h2o", "ch4")
VARS = ("u", "v", "w", "ts", "co2", "h2o", "ch4", "gas4")


def col(table: str, name: str) -> tuple[str, pl.Expr]:
    return table, pl.col(name)


MAP: dict[str, tuple[str, pl.Expr]] = {
    "daytime": col("fluxes", "daytime"),
    "file_records": col("periods", "records_read"),
    "used_records": col("periods", "records_used"),
    "Tau": col("fluxes", "tau"),
    "qc_Tau": col("fluxes", "qc_tau"),
    "rand_err_Tau": col("fluxes", "rand_err_tau"),
    "H": col("fluxes", "h"),
    "qc_H": col("fluxes", "qc_h"),
    "rand_err_H": col("fluxes", "rand_err_h"),
    "LE": col("fluxes", "le"),
    "qc_LE": col("fluxes", "qc_le"),
    "rand_err_LE": col("fluxes", "rand_err_le"),
    "sonic_temperature": col("fluxes", "sonic_temperature"),
    "air_temperature": col("fluxes", "air_temperature"),
    "air_pressure": col("fluxes", "air_pressure"),
    "air_density": col("fluxes", "air_density"),
    "air_heat_capacity": ("fluxes", pl.col("rho_cp") / pl.col("air_density")),
    "air_molar_volume": col("fluxes", "air_molar_volume"),
    "ET": col("fluxes", "et"),
    "water_vapor_density": col("fluxes", "water_vapor_density"),
    "e": col("fluxes", "e"),
    "es": col("fluxes", "es"),
    "specific_humidity": col("fluxes", "specific_humidity"),
    "RH": col("fluxes", "rh"),
    "VPD": col("fluxes", "vpd"),
    "Tdew": col("fluxes", "dew_point"),
    **{f"{c}_unrot": col("fluxes", f"{c}_unrot") for c in "uvw"},
    **{f"{c}_rot": col("fluxes", f"{c}_rot") for c in "uvw"},
    "wind_speed": col("fluxes", "wind_speed"),
    "max_wind_speed": col("fluxes", "max_wind_speed"),
    "wind_dir": col("fluxes", "wind_dir"),
    "yaw": col("fluxes", "yaw"),
    "pitch": col("fluxes", "pitch"),
    "roll": col("fluxes", "roll"),
    "u*": col("fluxes", "ustar"),
    "TKE": col("fluxes", "tke"),
    "L": col("fluxes", "monin_obukhov_length"),
    "(z-d)/L": col("fluxes", "zeta"),
    "bowen_ratio": col("fluxes", "bowen_ratio"),
    "T*": col("fluxes", "tstar"),
    "un_Tau": col("flux_levels", "tau_l0"),
    "Tau_scf": col("fluxes", "spectral_factor_tau"),
    "un_H": col("flux_levels", "h_l0"),
    "H_scf": col("fluxes", "spectral_factor_h"),
    "un_LE": col("flux_levels", "le_l0"),
    "LE_scf": col("fluxes", "h2o_spectral_factor"),
    "H_strg": col("fluxes", "h_strg"),
    "LE_strg": col("fluxes", "le_strg"),
    "model": (
        "fluxes",
        pl.col("footprint_model").replace_strict(
            {"kljun_04": 0, "kormann_meixner_01": 1, "hsieh_00": 2}, default=None
        ),
    ),
    "x_peak": col("fluxes", "footprint_peak"),
    "x_offset": col("fluxes", "footprint_offset"),
    **{f"x_{p}%": col("fluxes", f"footprint_x{p}") for p in (10, 30, 50, 70, 90)},
    **{f"{v}_spikes": col("qc_tests", f"spikes_{v}") for v in VARS[:-1]},
    **{f"{v}_var": col("statistics", f"{v}_var") for v in VARS[:-1]},
    **{f"w/{v}_cov": col("statistics", f"cov_w_{v}") for v in ("ts", *GASES)},
    "rssi_77_mean": col("user_variables", "rssi_77_mean"),
}
for g in GASES:
    MAP |= {
        f"{g}_flux": col("fluxes", f"{g}_flux"),
        f"qc_{g}_flux": col("fluxes", f"qc_{g}_flux"),
        f"rand_err_{g}_flux": col("fluxes", f"rand_err_{g}_flux"),
        f"{g}_molar_density": col("fluxes", f"{g}_molar_density"),
        f"{g}_mole_fraction": col("fluxes", f"{g}_mole_fraction"),
        f"{g}_mixing_ratio": col("fluxes", f"{g}_mixing_ratio"),
        f"{g}_time_lag": col("fluxes", f"{g}_time_lag"),
        f"{g}_def_timelag": col("fluxes", f"{g}_time_lag_default_used"),
        f"un_{g}_flux": col("flux_levels", f"{g}_flux_l0"),
        f"{g}_scf": col("fluxes", f"{g}_spectral_factor"),
        f"{g}_strg": col("fluxes", f"{g}_strg"),
        f"{g}_v-adv": col("fluxes", f"{g}_v_adv"),
    }
_LI7200 = (
    "head_detect",
    "t_out",
    "t_in",
    "aux_in",
    "delta_p",
    "chopper",
    "detector",
    "pll",
    "sync",
)
_LI7500 = ("chopper", "detector", "pll", "sync")
_LI7700 = (
    "not_ready", "no_signal", "re_unlocked", "bad_temp", "laser_temp_unregulated",
    "block_temp_unregulated", "motor_spinning", "pump_on", "top_heater_on",
    "bottom_heater_on", "calibrating", "motor_failure", "bad_aux_tc1", "bad_aux_tc2",
    "bad_aux_tc3", "box_connected",
)  # fmt: skip
MAP |= {f"{n}_LI-7200": col("qc_tests", f"diag_diag72_{i}") for i, n in enumerate(_LI7200)}
MAP |= {f"{n}_LI-7500": col("qc_tests", f"diag_diag75_{i}") for i, n in enumerate(_LI7500)}
MAP |= {f"{n}_LI-7700": col("qc_tests", f"diag_diag77_{i}") for i, n in enumerate(_LI7700)}
MAP |= {
    "mean_value_AGC_LI-7200": col("qc_tests", "diag_agc72"),
    "mean_value_AGC_LI-7500": col("qc_tests", "diag_agc75"),
}


def _pack(test: str, names: tuple[str, ...], width: int, absent: int = 9) -> tuple[str, pl.Expr]:
    """The reference's packed test word: 8, then one digit per slot (`absent` for a
    slot the station lacks)."""
    word = pl.lit(0, dtype=pl.Int64)
    for n in names:
        digit = pl.col(f"{test}_{n}").fill_null(absent).cast(pl.Int64) if n else pl.lit(absent)
        word = word * 10 + digit
    return "qc_tests", 8 * 10**width + word


_SLOTS = ("u", "v", "w", "ts", "co2", "h2o", "ch4", "")
_GAS_SLOTS = ("co2", "h2o", "ch4", "")
PACKED = {
    "spikes_hf": ("sr", _SLOTS, 8),
    "absolute_limits_hf": ("al", _SLOTS, 8),
    "amplitude_resolution_hf": ("ar", _SLOTS, 8),
    "drop_out_hf": ("do", _SLOTS, 8),
    "skewness_kurtosis_hf": ("sk", _SLOTS, 8),
    "skewness_kurtosis_sf": ("sk_sf", _SLOTS, 8),
    "discontinuities_hf": ("ds", _SLOTS, 8),
    "discontinuities_sf": ("ds_sf", _SLOTS, 8),
    "timelag_hf": ("tl", _GAS_SLOTS, 4, 0),
    "timelag_sf": ("tl_sf", _GAS_SLOTS, 4, 0),
}
PERIOD_FLAGS = {"attack_angle_hf": "aa", "non_steady_wind_hf": "ns"}

UNMAPPED = {
    "filename": "the reference's input-file label; vortice records files in `periods`",
    "date": "period_end split in two text columns; vortice keeps timestamps",
    "time": "see date",
    "DOY": "day of year; vortice keeps timestamps (plan 12, OUT-9)",
    "period_start": "the join key",
}
