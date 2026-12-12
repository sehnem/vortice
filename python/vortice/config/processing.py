# SPDX-License-Identifier: AGPL-3.0-or-later
"""The processing config schema (plan 03): the analyst's choices, nothing
time-dependent. Defaults are the ones the oracle proves."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field, model_validator

from ._base import Model


class PlanarFitSector(Model):
    width_deg: float = Field(gt=0.0, le=360.0)
    exclude: bool = False


class PlanarFit(Model):
    sectors: list[PlanarFitSector] = Field(
        default_factory=lambda: [PlanarFitSector(width_deg=360.0)]
    )
    north_offset_deg: float = Field(0.0, ge=-360.0, le=360.0)
    min_periods_per_sector: int = Field(10, ge=0)
    max_w_m_s: float | None = Field(None, gt=0.0)
    min_u_m_s: float = 0.0
    fill: Literal["clockwise", "counterclockwise", "double_rotation"] = "clockwise"
    subtract_b0: bool = True
    start: datetime | None = None
    end: datetime | None = None
    file: str | None = Field(None, description="A planar-fit envelope to use.")


class Rotation(Model):
    method: Literal["double", "triple", "planar_fit", "planar_fit_no_bias", "none"] = Field(
        "double",
        description="How the wind axes are aligned with the mean flow so that the mean "
        "vertical wind is zero: double (two rotations per period), triple (a third one "
        "removes the cross-stream stress), planar fit (one tilt plane fitted to many "
        "periods, see its settings), planar fit without bias (the same, without "
        "fitting an offset of the vertical wind), or none.",
    )
    planar_fit: PlanarFit = Field(default_factory=PlanarFit)


class Detrending(Model):
    """`time_constant_s` is the window of the linear detrend (absent or longer than
    the averaging period: the whole period) and the time constant of the running
    mean and the exponential average (required for those)."""

    method: Literal["block_average", "linear", "running_mean", "exponential"] = Field(
        "block_average",
        description="How slow trends are removed from the fast data before the "
        "covariances: block average (the mean of the period), a straight line, a "
        "running mean or an exponential average (both need a time constant).",
    )
    time_constant_s: float | None = Field(
        None,
        gt=0.0,
        description="Seconds. Linear: the window of the fit (unset: the whole period); "
        "running mean and exponential: the time constant.",
    )

    @model_validator(mode="after")
    def _time_constant(self) -> Detrending:
        if self.method in ("running_mean", "exponential") and self.time_constant_s is None:
            raise ValueError(f"detrending {self.method!r} needs time_constant_s")
        return self


class LagRange(Model):
    min_s: float
    max_s: float


class LagOptimization(Model):
    start: datetime | None = None
    end: datetime | None = None
    min_co2_flux_umol_m2_s: float = 2.0
    min_ch4_flux_umol_m2_s: float = 0.2
    min_n2o_flux_umol_m2_s: float = 0.02
    min_le_w_m2: float = 20.0
    plausibility_range: float = 1.5
    h2o_rh_classes: int = Field(10, ge=1, le=20)
    min_lags: int = Field(30, ge=1)
    search: dict[str, LagRange] = Field(default_factory=dict)
    file: str | None = None


class LowSnr(Model):
    """Low signal-to-noise lags (Langford et al. 2015; plan 08, COR-13): the covariance
    maximum is used only when it stands out from the cross-covariance far from the
    search window; otherwise the window's nominal lag (or the optimization's)."""

    enabled: bool = False
    threshold_sd: float = Field(
        3.0, gt=0.0, description="Peak over the noise's standard deviation needed."
    )
    noise_lags_s: tuple[float, float] = Field(
        (150.0, 180.0), description="The noise band, s, on both sides of zero lag."
    )
    smooth_lags: int = Field(
        0, ge=0, description="Half-width, samples, of a running mean of the cross-covariance."
    )


class TimeLag(Model):
    """`fallback`: the lag used when the covariance maximum lands on an edge of its
    window, the nominal lag or the edge itself (`none`)."""

    method: Literal["none", "nominal", "covariance_max", "optimization"] = Field(
        "covariance_max",
        description="How the delay between the sonic and a gas analyzer is found: none, "
        "nominal (a fixed lag), covariance maximum (searched around the nominal lag in "
        "every period) or optimization (lags learned from a stretch of data, by "
        "humidity class).",
    )
    fallback: Literal["nominal", "none"] = Field(
        "nominal",
        description="The lag used when the covariance maximum lands on an edge of its "
        "search window: the nominal lag, or the edge itself (none).",
    )
    reference_variable: str | None = Field(
        None, description="Variable the scalars are lagged against; the vertical wind if absent."
    )
    stochastic_detrend: bool = Field(
        False, description="Maximize the covariance of first differences (stochastic detrending)."
    )
    low_snr: LowSnr = Field(default_factory=LowSnr)
    optimization: LagOptimization = Field(default_factory=LagOptimization)


class Drift(Model):
    method: Literal["none", "linear", "signal_strength"] = Field(
        "none",
        description="Correction of the drift of each analyzer's CO2 and H2O between "
        "calibrations: none, linear in time, or by the analyzer's signal strength.",
    )


class RandomUncertainty(Model):
    method: Literal["none", "finkelstein_sims_01", "mann_lenschow_94", "mahrt_98"] = Field(
        "none",
        description="Estimate of the random error of each flux: none, or the method "
        "of Finkelstein & Sims (2001), Mann & Lenschow (1994) or Mahrt (1998).",
    )
    integral_time_scale: Literal["cross_e", "cross_0", "full_integral"] = Field(
        "cross_e",
        description="How the integral time scale is taken from the autocovariance: where "
        "it falls to 1/e, at its first zero crossing, or as the full integral.",
    )
    max_lag_s: float = Field(
        10.0, gt=0.0, description="Seconds. The longest lag used to find the integral time scale."
    )


class Footprint(Model):
    model: Literal["none", "kljun_04", "kormann_meixner_01", "hsieh_00", "kljun_15"] = Field(
        "none",
        description="Model of the flux footprint, the area the flux comes from: none, "
        "Kljun et al. (2004), Kormann & Meixner (2001), Hsieh et al. (2000) or "
        "Kljun et al. (2015).",
    )
    strict: bool = Field(
        False,
        description="kljun_04: give no footprint outside the model's validity range "
        "instead of falling back to Kormann & Meixner (2001).",
    )
    boundary_layer_height_m: float | None = Field(
        None,
        gt=0.0,
        description="kljun_15: the boundary-layer height; unset: Nieuwstadt's (1981) "
        "estimate in stable conditions, 1000 m otherwise.",
    )


type TemperatureSource = Literal["biomet", "air_temperature", "sonic"]
type PressureSource = Literal["biomet", "air_pressure", "altitude"]


def _temperature_sources() -> list[TemperatureSource]:
    return ["biomet", "air_temperature", "sonic"]


def _pressure_sources() -> list[PressureSource]:
    return ["biomet", "air_pressure", "altitude"]


class Ambient(Model):
    temperature: list[TemperatureSource] = Field(
        default_factory=_temperature_sources,
        description="Where the ambient air temperature comes from, tried in this order: "
        "the first source with a valid value for the period is used.",
    )
    pressure: list[PressureSource] = Field(
        default_factory=_pressure_sources,
        description="Where the ambient air pressure comes from, tried in this order: "
        "the first source with a valid value for the period is used. altitude estimates "
        "it from the altitude of the site.",
    )


class SeriesMethod(Model):
    method: Literal["step", "linear", "pchip", "logistic", "thermal_time"] | None = Field(
        None,
        description="How the time between points is filled. Unset: linear for the "
        "heights of plantings, step for station series.",
    )
    default: float | None = None
    base_temperature_c: dict[str, float] = Field(default_factory=dict)


class Roughness(Model):
    displacement_ratio: float = Field(
        0.67, ge=0.0, description="The displacement height d over the canopy height."
    )
    roughness_ratio: float = Field(
        0.15,
        ge=0.0,
        description="z0 over the canopy height; never below 0.001 m (bare soil).",
    )
    by_crop: dict[str, dict[str, float]] = Field(
        default_factory=dict,
        description="Per crop, ratios that replace the two above.",
    )


class Clock(Model):
    apply: bool = Field(
        True,
        description="Correct the timestamps of each stream with the clock observations "
        "of the station log. Off: timestamps are used as recorded.",
    )


class Logbook(Model):
    invalid: Literal["remove", "flag", "ignore"] = Field(
        "remove",
        description="What a station-log interval marked invalid does: remove (the "
        "flagged variables are removed for the period), flag (they stay, and the quality "
        "flag of every flux they feed is raised to the worst class) or ignore.",
    )
    suspect: Literal["flag", "ignore"] = Field(
        "flag",
        description="What an interval marked suspect does: flag (the quality flags of "
        "the fluxes concerned are raised to at least 1) or ignore.",
    )


class Storage(Model):
    method: Literal["auto", "single_point", "profile", "none"] = Field(
        "auto",
        description="auto: the station's profile when it has one, else single point.",
    )


class FastTemperature(Model):
    """A fast thermocouple (`fast_temperature` role; plan 08, COR-6; plan 15, S12)."""

    use: Literal["substitute", "second_channel"] = Field(
        "substitute",
        description="substitute: it replaces the sonic temperature of a period whose "
        "mean is implausible; second_channel: a second sensible heat flux from it.",
    )


class Sonic(Model):
    """Corrections of the sonic's raw output (plan 08, COR-2, COR-3)."""

    cross_wind: Literal["auto", "on", "off"] = Field(
        "auto",
        description="Cross-wind correction of the sonic temperature (Liu et al. 2001); "
        "auto: the model table's default (off for sonics that correct on board).",
    )
    angle_of_attack: Literal["none", "auto", "nakai_06", "nakai_12"] = Field(
        "none",
        description="Angle-of-attack calibration (Nakai et al. 2006; Nakai & Shimoyama "
        "2012); auto: the one the model table gives the sonic, if any.",
    )
    humidity: Literal["van_dijk_04", "schotanus_83"] = Field(
        "van_dijk_04",
        description="Humidity correction of the sonic temperature flux: van Dijk et al. "
        "(2004), w'T' = w'Ts' - 0.51 (T w'q' + q w'Ts') to first order; Schotanus et "
        "al. (1983), w'T' = w'Ts' - 0.51 T w'q'.",
    )


class ProcessingSection(Model):
    numerics: Literal["sequential", "compensated"] = Field(
        "sequential",
        description="Arithmetic of the statistics: sequential (plain sums, the "
        "reference result) or compensated (blocked sums and two-pass moments; results "
        "differ only at rounding level, around 1e-12 relative).",
    )
    averaging: str = Field(
        "30 min", description="Length of each flux averaging period, for example 30 min."
    )
    max_missing_pct: float = Field(
        10.0,
        ge=0.0,
        le=100.0,
        description="Largest share of a variable's samples that may be missing in a "
        "period: a variable with more is removed for that period.",
    )
    missing_samples: Literal["period", "records"] = Field(
        "period",
        description="How a variable's missing share is counted: against every sample "
        "slot of the period's time grid, absent records included (period), or only "
        "among the records present (records, the reference implementation's way).",
    )
    sonic: Sonic = Field(default_factory=Sonic)
    boundary_periods: Literal["skip", "split"] = Field(
        "skip",
        description="A period that a change of deployment (sensor swap, move) falls "
        "inside: skip it, or split it into one period per part.",
    )
    duplicates: Literal["fail", "first", "last"] = Field(
        "first",
        description="Records sharing a sample slot (duplicated or off-grid timestamps): "
        "the first in file order fills it, the last does, or the period fails.",
    )
    rotation: Rotation = Field(default_factory=Rotation)
    detrending: Detrending = Field(default_factory=Detrending)
    timelag: TimeLag = Field(default_factory=TimeLag)
    wpl: Literal["none", "point_by_point"] = Field(
        "none",
        description="Density correction of the gas fluxes for fluctuations of air "
        "density (Webb, Pearman & Leuning): point by point applies the treatment "
        "that suits an open- or closed-path analyzer; none leaves the fluxes as measured.",
    )
    drift: Drift = Field(default_factory=Drift)
    random_uncertainty: RandomUncertainty = Field(default_factory=RandomUncertainty)
    footprint: Footprint = Field(default_factory=Footprint)
    ambient: Ambient = Field(default_factory=Ambient)
    series: dict[str, SeriesMethod] = Field(
        default_factory=dict,
        description="Per station series (the canopy height, leaf area index, ...): how "
        "the time between its points is filled.",
    )
    roughness: Roughness = Field(default_factory=Roughness)
    clock: Clock = Field(default_factory=Clock)
    logbook: Logbook = Field(default_factory=Logbook)
    fast_temperature: FastTemperature = Field(default_factory=FastTemperature)
    storage: Storage = Field(default_factory=Storage)


class Upper(Model):
    max: float


class Range(Model):
    min: float
    max: float


class AbsoluteLimits(Model):
    enabled: bool = True
    filter: bool = True
    u: Upper = Upper(max=30.0)
    w: Upper = Upper(max=5.0)
    ts: Range = Range(min=-40.0, max=50.0)
    co2: Range = Range(min=200.0, max=900.0)
    h2o: Range = Range(min=0.0, max=40.0)
    ch4: Range = Range(min=0.17, max=1000.0)
    n2o: Range = Range(min=0.032, max=1000.0)


class SpikeThresholds(Model):
    default: float = 3.5
    w: float = 5.0
    co2: float = 3.5
    h2o: float = 3.5
    ch4: float = 8.0
    n2o: float = 8.0


class Spikes(Model):
    enabled: bool = True
    method: Literal["vickers_mahrt_97", "mauder_13"] = Field(
        "vickers_mahrt_97",
        description="vickers_mahrt_97: moving-window mean and SD, runs of up to "
        "max_consecutive samples; mauder_13: outside the period's median +- "
        "mad_threshold MAD/0.6745 (Mauder et al. 2013).",
    )
    mad_threshold: float = Field(7.0, gt=0.0, description="mauder_13: q, in robust SDs.")
    filter: bool = True
    threshold_sd: SpikeThresholds = Field(default_factory=SpikeThresholds)
    max_consecutive: int = Field(3, gt=0)
    hard_flag_pct: float = 1.0


class AttackAngle(Model):
    enabled: bool = False
    min_deg: float = -30.0
    max_deg: float = 30.0
    hard_flag_pct: float = 10.0


class NonSteadyWind(Model):
    enabled: bool = False
    hard_flag_relative: float = 0.5


class MomentBounds(Model):
    skewness_min: float
    skewness_max: float
    kurtosis_min: float
    kurtosis_max: float


class SkewnessKurtosis(Model):
    enabled: bool = False
    hard: MomentBounds = MomentBounds(
        skewness_min=-2.0, skewness_max=2.0, kurtosis_min=1.0, kurtosis_max=8.0
    )
    soft: MomentBounds = MomentBounds(
        skewness_min=-1.0, skewness_max=1.0, kurtosis_min=2.0, kurtosis_max=5.0
    )


class AmplitudeResolution(Model):
    enabled: bool = False
    range_sd: float = 7.0
    bins: int = Field(100, gt=0)
    hard_flag_empty_bins_pct: float = 70.0


class Dropouts(Model):
    enabled: bool = False
    extreme_bins_pct: float = 10.0
    hard_flag_central_pct: float = 10.0
    hard_flag_extreme_pct: float = 6.0


class KurtosisIndex(Model):
    """Kurtosis index of the first differences, repeated values left out (Vitale et
    al. 2020; plan 11, QC-7)."""

    enabled: bool = False
    hard_flag: float = Field(50.0, gt=0.0)
    feed_flags: bool = False


class LongestGap(Model):
    """The longest run of missing samples (plan 11, QC-7)."""

    enabled: bool = False
    hard_flag_s: float = Field(180.0, gt=0.0)
    feed_flags: bool = False


class RepeatedValues(Model):
    """The share of samples equal to the one before (low resolution or a frozen
    signal; plan 11, QC-7)."""

    enabled: bool = False
    hard_flag_pct: float = Field(20.0, gt=0.0, le=100.0)
    feed_flags: bool = False


class DiscontinuityLimits(Model):
    uv: float
    w: float
    ts: float
    co2: float
    h2o: float
    ch4: float
    n2o: float
    variance: float


class Discontinuities(Model):
    enabled: bool = False
    hard: DiscontinuityLimits = DiscontinuityLimits(
        uv=4.0, w=2.0, ts=4.0, co2=40.0, h2o=3.26, ch4=40.0, n2o=40.0, variance=3.0
    )
    soft: DiscontinuityLimits = DiscontinuityLimits(
        uv=2.7, w=1.3, ts=2.7, co2=27.0, h2o=2.2, ch4=30.0, n2o=30.0, variance=2.0
    )


class TimeLagTest(Model):
    enabled: bool = False
    hard_flag_pct: float = 20.0
    soft_flag_pct: float = 10.0
    expected_s: dict[str, float] = Field(default_factory=dict)


class QcTests(Model):
    absolute_limits: AbsoluteLimits = Field(default_factory=AbsoluteLimits)
    spikes: Spikes = Field(default_factory=Spikes)
    attack_angle: AttackAngle = Field(default_factory=AttackAngle)
    non_steady_wind: NonSteadyWind = Field(default_factory=NonSteadyWind)
    skewness_kurtosis: SkewnessKurtosis = Field(default_factory=SkewnessKurtosis)
    amplitude_resolution: AmplitudeResolution = Field(default_factory=AmplitudeResolution)
    dropouts: Dropouts = Field(default_factory=Dropouts)
    discontinuities: Discontinuities = Field(default_factory=Discontinuities)
    timelag: TimeLagTest = Field(default_factory=TimeLagTest)
    kurtosis_index: KurtosisIndex = Field(default_factory=KurtosisIndex)
    longest_gap: LongestGap = Field(default_factory=LongestGap)
    repeated_values: RepeatedValues = Field(default_factory=RepeatedValues)


class DetectionLimit(Model):
    """Flux limit of detection and analyzer noise (Langford et al. 2015; Lenschow et
    al. 2000; plan 11, QC-10)."""

    enabled: bool = False
    noise_lags_s: tuple[float, float] = Field(
        (150.0, 180.0), description="Lags far from the true one, s, on both sides."
    )
    z: float = Field(1.96, gt=0.0, description="LOD = z times the random flux error.")
    fit_lags: int = Field(
        5, ge=2, description="Autocovariance lags fitted to extrapolate to zero lag."
    )


class Qc(Model):
    scheme: Literal["mauder_foken_04", "foken_03", "goeckede_06", "vitale_20", "none"] = Field(
        "mauder_foken_04",
        description="How the individual tests are combined into one quality flag per "
        "flux: the scheme of Mauder & Foken (2004), Foken (2003), Göckede et al. (2006) "
        "or Vitale et al. (2020), or none.",
    )
    tests: QcTests = Field(default_factory=QcTests)
    detection_limit: DetectionLimit = Field(default_factory=DetectionLimit)


class RecordFilter(Model):
    variable: str = Field(description="Variable id (or diagnostic) to test.")
    threshold: float
    above: bool = True


class WindSector(Model):
    sector: Literal["mast", "obstacles"] | None = None
    half_width_deg: float = Field(0.0, ge=0.0, le=180.0)
    from_deg: float | None = Field(None, ge=0.0, le=360.0)
    to_deg: float | None = Field(None, ge=0.0, le=360.0)


class WindDirectionFilter(Model):
    exclude: list[WindSector] = Field(default_factory=list)


class Filters(Model):
    records: list[RecordFilter] = Field(default_factory=list)
    wind_direction: WindDirectionFilter = Field(default_factory=WindDirectionFilter)


class InSitu(Model):
    """The spectral assessment of the in-situ methods (horst_97, ibrom_07, fratini_12):
    the analyzers' cut-off frequencies from the spectra of a stretch of data, in a pass
    before the run (plan 10)."""

    start: datetime | None = None
    end: datetime | None = None
    bins: int = Field(50, ge=10)
    min_periods: int = Field(10, ge=1, description="Periods an ensemble bin needs.")
    fit_min_hz: float = Field(0.005, gt=0.0)
    fit_max_hz: float = Field(2.0, gt=0.0)
    noise_from_hz: float | None = Field(
        None, gt=0.0, description="Subtract the ensemble gas spectrum's mean above this."
    )
    min_h_w_m2: float = Field(20.0, ge=0.0)
    max_h_w_m2: float = Field(1000.0, gt=0.0)
    min_le_w_m2: float = Field(20.0, ge=0.0)
    max_le_w_m2: float = Field(1000.0, gt=0.0)
    min_co2_flux_umol_m2_s: float = Field(2.0, ge=0.0)
    max_co2_flux_umol_m2_s: float = Field(100.0, gt=0.0)
    min_ch4_flux_umol_m2_s: float = Field(0.01, ge=0.0)
    max_ch4_flux_umol_m2_s: float = Field(20.0, gt=0.0)
    min_n2o_flux_umol_m2_s: float = Field(0.01, ge=0.0)
    max_n2o_flux_umol_m2_s: float = Field(20.0, gt=0.0)
    min_ustar_m_s: float = Field(0.2, ge=0.0)
    max_ustar_m_s: float = Field(5.0, gt=0.0)
    max_qc_flag: int = Field(1, ge=0, le=2)
    month_groups: list[list[int]] = Field(
        default_factory=lambda: [list(range(1, 13))],
        description="Groups of months (1-12) with their own cut-offs; unlisted: the first.",
    )
    h2o_rh_classes: int = Field(10, ge=2, le=20)
    separation: Literal["cross_and_vertical", "none"] = Field(
        "cross_and_vertical", description="Horst & Lenschow (2009) displacement factor."
    )
    restore_sonic_cospectrum: bool = True
    max_factor: float = Field(5.0, gt=1.0)
    max_factor_h2o: float = Field(20.0, gt=1.0)
    file: str | None = None

    @model_validator(mode="after")
    def _check(self) -> InSitu:
        if self.fit_min_hz >= self.fit_max_hz:
            raise ValueError("fit_min_hz must be below fit_max_hz")
        for group in self.month_groups:
            if not group or any(not 1 <= m <= 12 for m in group):
                raise ValueError("month_groups: months are 1-12, groups not empty")
        return self


class Ogive(Model):
    """Ogive convergence check (Moncrieff et al. 2004; plan 10, SPC-10)."""

    enabled: bool = False
    low_harmonics: int = Field(
        4, ge=2, description="Harmonics below this one (periods T .. T/(n-1)) are 'low'."
    )
    tolerance: float = Field(
        0.2, gt=0.0, description="Flag when the low harmonics carry more of the flux."
    )


class Spectral(Model):
    high_frequency: Literal[
        "none", "moncrieff_97", "massman_00", "horst_97", "ibrom_07", "fratini_12"
    ] = Field(
        "moncrieff_97",
        description="Correction of the flux lost at high frequencies (sensor response, "
        "path averaging, tube attenuation): none, or the method of Moncrieff et al. "
        "(1997), Massman (2000), Horst (1997), Ibrom et al. (2007) or Fratini et al. "
        "(2012). The last three estimate the cut-off frequencies from your own spectra.",
    )
    low_frequency: Literal["analytic", "none"] = Field(
        "analytic",
        description="Correction of the flux lost at low frequencies by detrending: "
        "analytic, or none.",
    )
    correct_ghg_block_average: bool = Field(
        False, description="Closed path: the LI-7550's block averaging of its analog outputs."
    )
    correct_ghg_zero_order_hold: bool = Field(
        False, description="Closed path: the zero-order hold of the sonic data it re-samples."
    )
    in_situ: InSitu = Field(default_factory=InSitu)
    ogive: Ogive = Field(default_factory=Ogive)


class Biomet(Model):
    min_coverage_pct: float | None = Field(
        None,
        ge=0.0,
        le=100.0,
        description="Smallest share of a period a low-frequency measurement must cover "
        "to be reported for it.",
    )
    sources: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Per measurement, the variables it is taken from, in order of preference.",
    )


class SystemChoice(Model):
    primary: dict[str, str] = Field(default_factory=dict, description="species → variable")
    water: str | None = Field(
        None,
        description="The H2O variable of the density terms, or 'biomet' for a system "
        "without an H2O analyzer (the vapour density from the biomet humidity).",
    )


class Periods(Model):
    start: datetime | None = Field(
        None, description="First period to process, in the site's recorded clock; unset: the first."
    )
    end: datetime | None = Field(
        None, description="Last period to process, in the site's recorded clock; unset: the last."
    )


type OutputFormat = Literal["parquet", "csv"]


def _parquet_only() -> list[OutputFormat]:
    return ["parquet"]


type OptionalTable = Literal[
    "statistics", "qc_tests", "flux_levels", "biomet", "user_variables", "spectra"
]


def _default_tables() -> list[OptionalTable]:
    return ["biomet", "user_variables"]


class Output(Model):
    """`tables`: the optional ones besides `fluxes` and `periods` (statistics,
    qc_tests, flux_levels, biomet, user_variables, spectra); biomet and user
    variables are written whenever there are any. `spectra` holds per period the
    normalized spectra (f·S/σ²) of the wind, the sonic temperature and the gases, and
    their cospectra with w (f·Co/cov), in 50 logarithmic frequency bins."""

    path: str = Field(
        "out", description="Folder the output tables are written to, relative to this file."
    )
    formats: list[OutputFormat] = Field(
        default_factory=_parquet_only, description="File formats of every output table."
    )
    tables: list[OptionalTable] = Field(
        default_factory=_default_tables,
        description="Tables written besides the fluxes and the periods.",
    )
    missing: str = Field("", description="CSV: how a missing value is written.")


class Processing(Model):
    schema_version: Literal[1] = 1
    kind: Literal["processing"] = "processing"
    station: str = Field(description="Path of the station file, relative to this file.")
    systems: dict[str, SystemChoice] = Field(
        default_factory=dict,
        description="Per EC system, the variables chosen for the fluxes when the "
        "station has several candidates.",
    )
    periods: Periods = Field(default_factory=Periods)
    processing: ProcessingSection = Field(default_factory=ProcessingSection)
    qc: Qc = Field(default_factory=Qc)
    filters: Filters = Field(default_factory=Filters)
    spectral: Spectral = Field(default_factory=Spectral)
    biomet: Biomet = Field(default_factory=Biomet)
    output: Output = Field(default_factory=Output)
    resolved: dict[str, Any] | None = Field(
        None,
        description="Written by vortice in a run's resolved.toml (origins, the station "
        "hash, per-deployment settings); not read back.",
    )
