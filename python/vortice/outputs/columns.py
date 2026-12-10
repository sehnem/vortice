# SPDX-License-Identifier: AGPL-3.0-or-later
"""The column registry (plan 12, OUT-1): every output column declared once, with its
unit and description. Tables, the data dictionary and the docs come from here."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Column:
    name: str
    table: str
    unit: str
    description: str


def _c(name: str, unit: str, description: str, table: str = "fluxes") -> Column:
    return Column(name, table, unit, description)


# Per-gas columns are generated for each gas variable id `<g>` (OD5: the system's
# primary channel keeps the plain species name in the FLUXNET export).
FLUX_COLUMNS: tuple[Column, ...] = (
    _c("period_start", "", "Start of the averaging period, as recorded (naive, declared zone)."),
    _c("period_end", "", "End of the averaging period."),
    _c("system", "", "EC system id."),
    _c("deployment", "", "Deployment (stretch between data-changing log entries)."),
    _c("h", "W m-2", "Sensible heat flux, final (level 3)."),
    _c("le", "W m-2", "Latent heat flux, final."),
    _c("et", "mm h-1", "Evapotranspiration, final."),
    _c("tau", "kg m-1 s-2", "Momentum flux."),
    _c("ustar", "m s-1", "Friction velocity, spectrally corrected."),
    _c("qc_h", "", "Quality flag of H (0 best, 1, 2 worst; scheme as configured)."),
    _c("qc_le", "", "Quality flag of LE (that of the H2O flux)."),
    _c("qc_tau", "", "Quality flag of tau."),
    _c("rand_err_h", "W m-2", "Random uncertainty of H."),
    _c("rand_err_le", "W m-2", "Random uncertainty of LE."),
    _c("rand_err_tau", "kg m-1 s-2", "Random uncertainty of tau."),
    _c("h_strg", "W m-2", "Storage of sensible heat below the sonic (single point)."),
    _c("le_strg", "W m-2", "Storage of latent heat (single point)."),
    _c("spectral_factor_tau", "", "Spectral correction factor of tau."),
    _c("spectral_factor_h", "", "Spectral correction factor of H."),
    _c("monin_obukhov_length", "m", "Obukhov length."),
    _c("zeta", "", "Stability parameter (z - d) / L."),
    _c("bowen_ratio", "", "H / LE."),
    _c("tstar", "K", "Temperature scale."),
    _c("wind_speed", "m s-1", "Mean wind speed."),
    _c("max_wind_speed", "m s-1", "Maximum instantaneous wind speed."),
    _c("wind_dir", "deg", "Mean wind direction (from), north-referenced."),
    _c("wind_dir_stdev", "deg", "Wind direction standard deviation (Yamartino 1984)."),
    *(_c(f"{c}_unrot", "m s-1", f"Mean {c} before the rotation.") for c in "uvw"),
    *(_c(f"{c}_rot", "m s-1", f"Mean {c} after the rotation.") for c in "uvw"),
    _c("yaw", "deg", "Rotation angle about z."),
    _c("pitch", "deg", "Rotation angle about y."),
    _c("roll", "deg", "Rotation angle about x (triple rotation)."),
    _c("sonic_temperature", "K", "Mean sonic temperature."),
    _c("air_temperature", "K", "Air temperature used by the flux computation."),
    _c("air_pressure", "Pa", "Air pressure used by the flux computation."),
    _c("rh", "%", "Relative humidity."),
    _c("vpd", "Pa", "Vapour pressure deficit."),
    _c("e", "Pa", "Water vapour partial pressure."),
    _c("es", "Pa", "Saturation vapour pressure."),
    _c("dew_point", "K", "Dew-point temperature."),
    _c("air_density", "kg m-3", "Moist air density."),
    _c("water_vapor_density", "kg m-3", "Water vapour density."),
    _c("specific_humidity", "kg kg-1", "Specific humidity."),
    _c("air_molar_volume", "m3 mol-1", "Air molar volume."),
    _c("rho_cp", "J m-3 K-1", "Volumetric heat capacity of moist air."),
    _c("latent_heat_vaporization", "J kg-1", "Latent heat of vaporization."),
    _c("tke", "m2 s-2", "Turbulent kinetic energy."),
    _c("vitale_h", "", "Vitale et al. (2020) statement for H: SevEr, ModEr or NoEr."),
    _c("vitale_tests_h", "", "The tests behind it (test:statement;…)."),
    _c("vitale_outlier_h", "", "1 when H is an outlier of the run's series."),
    _c("vitale_tau", "", "Vitale et al. (2020) statement for tau."),
    _c("vitale_tests_tau", "", "The tests behind it (test:statement;…)."),
    _c("vitale_outlier_tau", "", "1 when tau is an outlier of the run's series."),
    _c("ogive_low_fraction_h", "", "Share of H in the lowest harmonics (ogive)."),
    _c("ogive_flag_h", "", "1 when H's ogive has not levelled off."),
    _c("ogive_low_fraction_tau", "", "Share of tau in the lowest harmonics (ogive)."),
    _c("ogive_flag_tau", "", "1 when tau's ogive has not levelled off."),
    _c("net_radiation", "W m-2", "Net radiation, period value (biomet)."),
    _c("soil_heat_flux", "W m-2", "Soil heat flux, period value (biomet)."),
    _c(
        "available_energy",
        "W m-2",
        "Rn - G, less the H and LE storage when they exist (Foken 2008).",
    ),
    _c("h_plus_le", "W m-2", "H + LE (level 3)."),
    _c("energy_balance_ratio", "", "(H + LE) / available energy."),
    _c("energy_balance_residual", "W m-2", "Available energy - (H + LE)."),
    _c("canopy_height", "m", "Canopy height used for the period."),
    _c("displacement_height", "m", "Zero-plane displacement height."),
    _c("measurement_height", "m", "Height of the sonic."),
    _c("v_sigma", "m s-1", "Standard deviation of the rotated crosswind component v."),
    _c("roughness_length", "m", "Roughness length."),
    _c("leaf_area_index", "m2 m-2", "Leaf area index from the station series, when given."),
    _c("footprint_peak", "m", "Footprint peak distance."),
    _c("footprint_offset", "m", "Distance contributing 1 % of the flux."),
    *(
        _c(f"footprint_x{p}", "m", f"Distance contributing {p} % of the flux.")
        for p in (10, 30, 50, 70, 80, 90)
    ),
    _c("footprint_model", "", "Footprint model used for the period."),
    _c("daytime", "", "1 for day, 0 for night."),
)
GAS_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("{g}_flux", "µmol m-2 s-1 (H2O: mmol m-2 s-1)", "Gas flux, final (level 3)."),
    ("qc_{g}_flux", "", "Quality flag of the gas flux."),
    (
        "rand_err_{g}_flux",
        "µmol m-2 s-1 (H2O: mmol m-2 s-1)",
        "Random uncertainty of the gas flux.",
    ),
    ("{g}_strg", "µmol m-2 s-1 (H2O: mmol m-2 s-1)", "Storage of the gas below the analyzer."),
    ("{g}_spectral_factor", "", "Spectral correction factor of the gas flux."),
    ("{g}_mole_fraction", "µmol mol-1 (H2O: mmol mol-1)", "Mean mole fraction."),
    ("{g}_mixing_ratio", "µmol mol-1 (H2O: mmol mol-1)", "Mean mixing ratio."),
    ("{g}_molar_density", "mmol m-3", "Mean molar density."),
    ("{g}_time_lag", "s", "Time lag applied."),
    ("{g}_time_lag_default_used", "", "1 when the search hit the window edge."),
    (
        "{g}_time_lag_source",
        "",
        "none, nominal, covariance_max, edge (nominal on a window edge) or low_snr.",
    ),
    ("{g}_time_lag_snr", "", "Covariance peak over the noise SD (the low-SNR rule)."),
    (
        "{g}_flux_lod",
        "µmol m-2 s-1 (H2O: mmol m-2 s-1)",
        "Flux limit of detection, level-0 units (Langford et al. 2015).",
    ),
    ("{g}_noise_sd", "", "Analyzer white-noise SD, the variable's units (Lenschow et al. 2000)."),
    ("{g}_vitale", "", "Vitale et al. (2020) statement: SevEr, ModEr or NoEr."),
    ("{g}_vitale_tests", "", "The tests behind it (test:statement;…)."),
    ("{g}_vitale_outlier", "", "1 when the flux is an outlier of the run's series."),
    ("{g}_ogive_low_fraction", "", "Share of the flux in the lowest harmonics (ogive)."),
    ("{g}_ogive_flag", "", "1 when the ogive has not levelled off (Moncrieff et al. 2004)."),
    (
        "{g}_v_adv",
        "µmol m-2 s-1 (H2O: mmol m-2 s-1)",
        "Vertical advection: mean rotated w times the mean molar density.",
    ),
)
# Optional tables (`output.tables`): columns per variable `{v}`, level `{n}`, key `{k}`.
PATTERNS: tuple[Column, ...] = (
    _c("period_start", "", "Start of the averaging period.", "*"),
    _c("system", "", "EC system id.", "*"),
    _c("{v}_mean", "internal unit", "Mean at the fluctuation stage.", "statistics"),
    _c("{v}_stdev", "internal unit", "Standard deviation (N−1).", "statistics"),
    _c("{v}_skewness", "", "Skewness.", "statistics"),
    _c("{v}_kurtosis", "", "Kurtosis.", "statistics"),
    _c("{v}_var", "internal unit²", "Variance (population).", "statistics"),
    _c("cov_w_{v}", "m s-1 × internal unit", "Covariance with w.", "statistics"),
    _c("{v}_median", "internal unit", "Median of the aligned samples.", "statistics"),
    _c("{v}_q1", "internal unit", "First quartile.", "statistics"),
    _c("{v}_q3", "internal unit", "Third quartile.", "statistics"),
    _c("h_l{n}", "W m-2", "Sensible heat flux at level n (0: raw … 3: final).", "flux_levels"),
    _c("le_l{n}", "W m-2", "Latent heat flux at level n.", "flux_levels"),
    _c("tau_l{n}", "kg m-1 s-2", "Momentum flux at level n.", "flux_levels"),
    _c("ustar_l{n}", "m s-1", "Friction velocity at level n.", "flux_levels"),
    _c("{v}_flux_l{n}", "µmol m-2 s-1 (H2O: mmol m-2 s-1)", "Gas flux at level n.", "flux_levels"),
    _c(
        "e_{v}_l{n}",
        "kg m-2 s-1",
        "Closed path: water vapour flux at the gas's lag.",
        "flux_levels",
    ),
    _c("hi_{v}_l{n}", "W m-2", "Closed path: cell sensible heat at the gas's lag.", "flux_levels"),
    _c("spikes_{v}", "", "Spikes found (despiking).", "qc_tests"),
    _c("absolute_limits_{v}", "", "Samples outside the absolute limits.", "qc_tests"),
    _c("{k}_{v}", "", "Test flag of a variable (0 pass, 1 hard; soft tests: _sf).", "qc_tests"),
    _c("{k}", "", "Test flag of the period (angle of attack, non-steady wind).", "qc_tests"),
    _c("st_diff_{v}", "%", "Steady-state test: relative difference of covariances.", "qc_tests"),
    _c(
        "dt_diff_{v}", "%", "Integral turbulence characteristics: deviation from model.", "qc_tests"
    ),
    _c("st_flag_{v}", "", "Steady-state class (1-9).", "qc_tests"),
    _c("dt_flag_{v}", "", "ITC class (1-9).", "qc_tests"),
    _c("diag_{k}", "", "Records with a diagnostic bit set (or clear, for OK bits).", "qc_tests"),
    _c("{k}", "unit of the variable", "Biomet value of the period.", "biomet"),
    _c("coverage_{k}", "%", "Share of the period's expected records it had.", "biomet"),
    _c("{v}_mean", "unit of the variable", "Period mean of a user variable.", "user_variables"),
    _c("variable", "", "Variable of the spectrum.", "spectra"),
    _c("bin", "", "Frequency bin.", "spectra"),
    _c("frequency", "Hz", "Mean frequency of the bin.", "spectra"),
    _c("count", "", "Raw frequencies in the bin.", "spectra"),
    _c("spectrum", "", "Bin mean of f·S/σ², the normalized power spectrum.", "spectra"),
    _c("cospectrum", "", "Bin mean of f·Co/cov, the normalized cospectrum with w.", "spectra"),
)
# Station series reported with their origin (plan 04, STN-5).
SERIES_QUANTITIES = ("canopy_height", "displacement_height", "roughness_length", "lai")

PERIOD_COLUMNS: tuple[Column, ...] = (
    _c("period_start", "", "Start of the averaging period.", "periods"),
    _c("system", "", "EC system id.", "periods"),
    _c("status", "", "ok, skipped or error.", "periods"),
    _c("reason", "", "Reason code of a skip, or the error text.", "periods"),
    _c("records_expected", "", "Samples expected in the period.", "periods"),
    _c("records_used", "", "Samples with at least one valid value.", "periods"),
    _c("records_read", "", "Samples read for the period.", "periods"),
    _c("ambient_temperature_source", "", "Where the air temperature came from.", "periods"),
    _c("ambient_pressure_source", "", "Where the air pressure came from.", "periods"),
    _c("excluded_sectors", "deg", "Wind-direction sectors excluded (start-end;…).", "periods"),
    _c("north_offset", "deg", "North offset of the sonic frame used.", "periods"),
    _c("declination", "deg", "Magnetic declination included in the north offset.", "periods"),
    _c("declination_origin", "", "declared (the site's) or igrf (IGRF-14).", "periods"),
    _c("removed", "", "Variables removed for the period, with reasons.", "periods"),
    *(
        _c(
            f"{q}_origin",
            "",
            f"Origin of the period's {q.replace('_', ' ')}: point, "
            "interpolated:<method>, extrapolated, data or default.",
            "periods",
        )
        for q in SERIES_QUANTITIES
    ),
    _c("logbook", "", "Logbook entries over the period (severity:reason:action;…).", "periods"),
    _c(
        "parameters_from_data",
        "",
        "Parameters bound to a variable: position.parameter:data=value or :fallback;…",
        "periods",
    ),
    _c(
        "clock_offsets",
        "s",
        "Logger clock offset removed per stream at the period end (stream:offset;…).",
        "periods",
    ),
    _c("storage_method", "", "none, single_point or profile:<id>.", "periods"),
    _c(
        "split_period",
        "",
        "i/n for a part of a period split at a deployment change, else empty.",
        "periods",
    ),
    _c(
        "sonic_temperature_source",
        "",
        "The fast temperature that replaced an implausible sonic temperature, if any.",
        "periods",
    ),
    _c(
        "water_source",
        "",
        "Water vapour of the density terms: analyzer, or biomet (no H2O analyzer).",
        "periods",
    ),
    _c(
        "not_deployed",
        "",
        "Variables of the run the period's deployment doesn't have (their values are null).",
        "periods",
    ),
    _c(
        "series_fit_rms",
        "",
        "RMS residual of each logistic series fit (quantity:rms;…).",
        "periods",
    ),
    _c("deployment", "", "Deployment id.", "periods"),
    _c(
        "station_state",
        "",
        "Short hash of the station state used: periods sharing it saw the same station.",
        "periods",
    ),
    _c("numerics", "", "sequential or compensated.", "periods"),
    _c("vortice_version", "", "vortice version that produced the row.", "periods"),
)


def water_columns(ids: list[str]) -> list[Column]:
    """A secondary channel's H2O analyzer's own latent heat (plan 15, S2)."""
    spec = (
        ("le_{g}", "W m-2", "Latent heat flux from this H2O channel."),
        ("et_{g}", "mm h-1", "Evapotranspiration from this H2O channel."),
        ("qc_le_{g}", "", "Quality flag of this channel's latent heat flux."),
        ("rand_err_le_{g}", "W m-2", "Random error of this channel's latent heat flux."),
        ("le_strg_{g}", "W m-2", "Latent heat storage from this channel."),
    )
    return [_c(n.format(g=g), u, d) for g in ids for n, u, d in spec]


def heat_columns(ids: list[str]) -> list[Column]:
    """A fast thermocouple's own sensible heat (plan 15, S12)."""
    spec = (
        ("h_{g}", "W m-2", "Sensible heat flux from this fast temperature."),
        ("qc_h_{g}", "", "Quality flag of this channel's sensible heat flux."),
        ("rand_err_h_{g}", "W m-2", "Random error of this channel's sensible heat flux."),
        ("h_strg_{g}", "W m-2", "Sensible heat storage from this channel."),
        ("spectral_factor_h_{g}", "", "Spectral correction factor of this channel's H."),
    )
    return [_c(n.format(g=g), u, d) for g in ids for n, u, d in spec]


def gas_columns(gases: list[str]) -> list[Column]:
    return [_c(n.format(g=g), u, d) for g in gases for n, u, d in GAS_COLUMNS]


def describe(table: str, name: str) -> Column:
    """The registry entry of a column of an optional table (patterns matched by their
    fixed parts)."""
    import re

    candidates = [c for c in PATTERNS if c.table in (table, "*")]
    # Bare variable patterns must not shadow coverage, test flags or time keys.
    candidates.sort(key=lambda c: len(re.sub(r"\{[a-z]\}", "", c.name)), reverse=True)
    for c in candidates:
        rx = "^" + re.sub(r"\\\{[a-z]\\\}", ".+", re.escape(c.name)) + "$"
        if re.match(rx, name):
            return Column(name, table, c.unit, c.description)
    return Column(name, table, "", "")
