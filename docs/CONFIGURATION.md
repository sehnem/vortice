# Processing configuration reference

How a station's data are processed. Every key is optional unless marked required; the default applies otherwise.

Generated from the schemas by `make docs`; edit the descriptions in the code, not this file. In section names, `x[]` is an array of tables (`[[x]]` in TOML) and `<id>` a table keyed by an id of your choice.

## `(top level)`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `schema_version` | `1` |  | `1` |  |
| `kind` | `"processing"` |  | `"processing"` |  |
| `station` | string |  | **required** | Path of the station file, relative to this file. |
| `systems` | table of table |  | `{}` | Per EC system, the variables chosen for the fluxes when the station has several candidates. |
| `periods` | table |  |  |  |
| `processing` | table |  |  |  |
| `qc` | table |  |  |  |
| `filters` | table |  |  |  |
| `spectral` | table |  |  |  |
| `biomet` | table |  |  |  |
| `output` | table |  |  |  |

## `systems.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `primary` | table of string |  | `{}` | species → variable |
| `water` | string \| none |  |  | The H2O variable of the density terms, or 'biomet' for a system without an H2O analyzer (the vapour density from the biomet humidity). |

## `periods`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `start` | datetime \| none |  |  | First period to process, in the site's recorded clock; unset: the first. |
| `end` | datetime \| none |  |  | Last period to process, in the site's recorded clock; unset: the last. |

## `processing`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `numerics` | `"sequential"` \| `"compensated"` |  | `"sequential"` | Arithmetic of the statistics: sequential (plain sums, the reference result) or compensated (blocked sums and two-pass moments; results differ only at rounding level, around 1e-12 relative). |
| `averaging` | string |  | `"30 min"` | Length of each flux averaging period, for example 30 min. |
| `max_missing_pct` | number | % | `10.0` | Largest share of a variable's samples that may be missing in a period: a variable with more is removed for that period. |
| `missing_samples` | `"period"` \| `"records"` |  | `"period"` | How a variable's missing share is counted: against every sample slot of the period's time grid, absent records included (period), or only among the records present (records, the reference implementation's way). |
| `sonic` | table |  |  |  |
| `boundary_periods` | `"skip"` \| `"split"` |  | `"skip"` | A period that a change of deployment (sensor swap, move) falls inside: skip it, or split it into one period per part. |
| `duplicates` | `"fail"` \| `"first"` \| `"last"` |  | `"first"` | Records sharing a sample slot (duplicated or off-grid timestamps): the first in file order fills it, the last does, or the period fails. |
| `rotation` | table |  |  |  |
| `detrending` | table |  |  |  |
| `timelag` | table |  |  |  |
| `wpl` | `"none"` \| `"point_by_point"` |  | `"none"` | Density correction of the gas fluxes for fluctuations of air density (Webb, Pearman & Leuning): point by point applies the treatment that suits an open- or closed-path analyzer; none leaves the fluxes as measured. |
| `drift` | table |  |  |  |
| `random_uncertainty` | table |  |  |  |
| `footprint` | table |  |  |  |
| `ambient` | table |  |  |  |
| `series` | table of table |  | `{}` | Per station series (the canopy height, leaf area index, ...): how the time between its points is filled. |
| `roughness` | table |  |  |  |
| `clock` | table |  |  |  |
| `logbook` | table |  |  |  |
| `fast_temperature` | table |  |  |  |
| `storage` | table |  |  |  |

## `processing.sonic`

Corrections of the sonic's raw output.

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `cross_wind` | `"auto"` \| `"on"` \| `"off"` |  | `"auto"` | Cross-wind correction of the sonic temperature (Liu et al. 2001); auto: the model table's default (off for sonics that correct on board). |
| `angle_of_attack` | `"none"` \| `"auto"` \| `"nakai_06"` \| `"nakai_12"` |  | `"none"` | Angle-of-attack calibration (Nakai et al. 2006; Nakai & Shimoyama 2012); auto: the one the model table gives the sonic, if any. |
| `humidity` | `"van_dijk_04"` \| `"schotanus_83"` |  | `"van_dijk_04"` | Humidity correction of the sonic temperature flux: van Dijk et al. (2004), w'T' = w'Ts' - 0.51 (T w'q' + q w'Ts') to first order; Schotanus et al. (1983), w'T' = w'Ts' - 0.51 T w'q'. |

## `processing.rotation`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `method` | `"double"` \| `"triple"` \| `"planar_fit"` \| `"planar_fit_no_bias"` \| `"none"` |  | `"double"` | How the wind axes are aligned with the mean flow so that the mean vertical wind is zero: double (two rotations per period), triple (a third one removes the cross-stream stress), planar fit (one tilt plane fitted to many periods, see its settings), planar fit without bias (the same, without fitting an offset of the vertical wind), or none. |
| `planar_fit` | table |  |  |  |

## `processing.rotation.planar_fit`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `sectors` | list of table |  | `[PlanarFitSector(width_deg=360.0, exclude=False)]` |  |
| `north_offset_deg` | number | degree | `0.0` |  |
| `min_periods_per_sector` | integer |  | `10` |  |
| `max_w_m_s` | number \| none | m s-1 |  |  |
| `min_u_m_s` | number | m s-1 | `0.0` |  |
| `fill` | `"clockwise"` \| `"counterclockwise"` \| `"double_rotation"` |  | `"clockwise"` |  |
| `subtract_b0` | boolean |  | `true` |  |
| `start` | datetime \| none |  |  |  |
| `end` | datetime \| none |  |  |  |
| `file` | string \| none |  |  | A planar-fit envelope to use. |

## `processing.rotation.planar_fit.sectors[]`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `width_deg` | number | degree | **required** |  |
| `exclude` | boolean |  | `false` |  |

## `processing.detrending`

`time_constant_s` is the window of the linear detrend (absent or longer than the averaging period: the whole period) and the time constant of the running mean and the exponential average (required for those).

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `method` | `"block_average"` \| `"linear"` \| `"running_mean"` \| `"exponential"` |  | `"block_average"` | How slow trends are removed from the fast data before the covariances: block average (the mean of the period), a straight line, a running mean or an exponential average (both need a time constant). |
| `time_constant_s` | number \| none | s |  | Seconds. Linear: the window of the fit (unset: the whole period); running mean and exponential: the time constant. |

## `processing.timelag`

`fallback`: the lag used when the covariance maximum lands on an edge of its window, the nominal lag or the edge itself (`none`).

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `method` | `"none"` \| `"nominal"` \| `"covariance_max"` \| `"optimization"` |  | `"covariance_max"` | How the delay between the sonic and a gas analyzer is found: none, nominal (a fixed lag), covariance maximum (searched around the nominal lag in every period) or optimization (lags learned from a stretch of data, by humidity class). |
| `fallback` | `"nominal"` \| `"none"` |  | `"nominal"` | The lag used when the covariance maximum lands on an edge of its search window: the nominal lag, or the edge itself (none). |
| `reference_variable` | string \| none |  |  | Variable the scalars are lagged against; the vertical wind if absent. |
| `stochastic_detrend` | boolean |  | `false` | Maximize the covariance of first differences (stochastic detrending). |
| `low_snr` | table |  |  |  |
| `optimization` | table |  |  |  |

## `processing.timelag.low_snr`

Low signal-to-noise lags (Langford et al. 2015): the covariance maximum is used only when it stands out from the cross-covariance far from the search window; otherwise the window's nominal lag (or the optimization's).

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `threshold_sd` | number |  | `3.0` | Peak over the noise's standard deviation needed. |
| `noise_lags_s` | list of number | s | `(150.0, 180.0)` | The noise band, s, on both sides of zero lag. |
| `smooth_lags` | integer |  | `0` | Half-width, samples, of a running mean of the cross-covariance. |

## `processing.timelag.optimization`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `start` | datetime \| none |  |  |  |
| `end` | datetime \| none |  |  |  |
| `min_co2_flux_umol_m2_s` | number | µmol m-2 s-1 | `2.0` |  |
| `min_ch4_flux_umol_m2_s` | number | µmol m-2 s-1 | `0.2` |  |
| `min_n2o_flux_umol_m2_s` | number | µmol m-2 s-1 | `0.02` |  |
| `min_le_w_m2` | number | W m-2 | `20.0` |  |
| `plausibility_range` | number |  | `1.5` |  |
| `h2o_rh_classes` | integer |  | `10` |  |
| `min_lags` | integer |  | `30` |  |
| `search` | table of table |  | `{}` |  |
| `file` | string \| none |  |  |  |

## `processing.timelag.optimization.search.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `min_s` | number | s | **required** |  |
| `max_s` | number | s | **required** |  |

## `processing.drift`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `method` | `"none"` \| `"linear"` \| `"signal_strength"` |  | `"none"` | Correction of the drift of each analyzer's CO2 and H2O between calibrations: none, linear in time, or by the analyzer's signal strength. |

## `processing.random_uncertainty`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `method` | `"none"` \| `"finkelstein_sims_01"` \| `"mann_lenschow_94"` \| `"mahrt_98"` |  | `"none"` | Estimate of the random error of each flux: none, or the method of Finkelstein & Sims (2001), Mann & Lenschow (1994) or Mahrt (1998). |
| `integral_time_scale` | `"cross_e"` \| `"cross_0"` \| `"full_integral"` |  | `"cross_e"` | How the integral time scale is taken from the autocovariance: where it falls to 1/e, at its first zero crossing, or as the full integral. |
| `max_lag_s` | number | s | `10.0` | Seconds. The longest lag used to find the integral time scale. |

## `processing.footprint`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `model` | `"none"` \| `"kljun_04"` \| `"kormann_meixner_01"` \| `"hsieh_00"` \| `"kljun_15"` |  | `"none"` | Model of the flux footprint, the area the flux comes from: none, Kljun et al. (2004), Kormann & Meixner (2001), Hsieh et al. (2000) or Kljun et al. (2015). |
| `strict` | boolean |  | `false` | kljun_04: give no footprint outside the model's validity range instead of falling back to Kormann & Meixner (2001). |
| `boundary_layer_height_m` | number \| none | m |  | kljun_15: the boundary-layer height; unset: Nieuwstadt's (1981) estimate in stable conditions, 1000 m otherwise. |

## `processing.ambient`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `temperature` | list of TemperatureSource |  | `["biomet", "air_temperature", "sonic"]` | Where the ambient air temperature comes from, tried in this order: the first source with a valid value for the period is used. |
| `pressure` | list of PressureSource |  | `["biomet", "air_pressure", "altitude"]` | Where the ambient air pressure comes from, tried in this order: the first source with a valid value for the period is used. altitude estimates it from the altitude of the site. |

## `processing.series.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `method` | `"step"` \| `"linear"` \| `"pchip"` \| `"logistic"` \| `"thermal_time"` \| none |  |  | How the time between points is filled. Unset: linear for the heights of plantings, step for station series. |
| `default` | number \| none |  |  |  |
| `base_temperature_c` | table of number | °C | `{}` |  |

## `processing.roughness`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `displacement_ratio` | number |  | `0.67` | The displacement height d over the canopy height. |
| `roughness_ratio` | number |  | `0.15` | z0 over the canopy height; never below 0.001 m (bare soil). |
| `by_crop` | table of table of number |  | `{}` | Per crop, ratios that replace the two above. |

## `processing.clock`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `apply` | boolean |  | `true` | Correct the timestamps of each stream with the clock observations of the station log. Off: timestamps are used as recorded. |

## `processing.logbook`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `invalid` | `"remove"` \| `"flag"` \| `"ignore"` |  | `"remove"` | What a station-log interval marked invalid does: remove (the flagged variables are removed for the period), flag (they stay, and the quality flag of every flux they feed is raised to the worst class) or ignore. |
| `suspect` | `"flag"` \| `"ignore"` |  | `"flag"` | What an interval marked suspect does: flag (the quality flags of the fluxes concerned are raised to at least 1) or ignore. |

## `processing.fast_temperature`

A fast thermocouple (`fast_temperature` role).

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `use` | `"substitute"` \| `"second_channel"` |  | `"substitute"` | substitute: it replaces the sonic temperature of a period whose mean is implausible; second_channel: a second sensible heat flux from it. |

## `processing.storage`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `method` | `"auto"` \| `"single_point"` \| `"profile"` \| `"none"` |  | `"auto"` | auto: the station's profile when it has one, else single point. |

## `qc`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `scheme` | `"mauder_foken_04"` \| `"foken_03"` \| `"goeckede_06"` \| `"vitale_20"` \| `"none"` |  | `"mauder_foken_04"` | How the individual tests are combined into one quality flag per flux: the scheme of Mauder & Foken (2004), Foken (2003), Göckede et al. (2006) or Vitale et al. (2020), or none. |
| `tests` | table |  |  |  |
| `detection_limit` | table |  |  |  |

## `qc.tests`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `absolute_limits` | table |  |  |  |
| `spikes` | table |  |  |  |
| `attack_angle` | table |  |  |  |
| `non_steady_wind` | table |  |  |  |
| `skewness_kurtosis` | table |  |  |  |
| `amplitude_resolution` | table |  |  |  |
| `dropouts` | table |  |  |  |
| `discontinuities` | table |  |  |  |
| `timelag` | table |  |  |  |
| `kurtosis_index` | table |  |  |  |
| `longest_gap` | table |  |  |  |
| `repeated_values` | table |  |  |  |

## `qc.tests.absolute_limits`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `true` |  |
| `filter` | boolean |  | `true` |  |
| `u` | table |  | `Upper(max=30.0)` |  |
| `w` | table |  | `Upper(max=5.0)` |  |
| `ts` | table |  | `Range(min=-40.0, max=50.0)` |  |
| `co2` | table |  | `Range(min=200.0, max=900.0)` |  |
| `h2o` | table |  | `Range(min=0.0, max=40.0)` |  |
| `ch4` | table |  | `Range(min=0.17, max=1000.0)` |  |
| `n2o` | table |  | `Range(min=0.032, max=1000.0)` |  |

## `qc.tests.absolute_limits.u`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `max` | number |  | **required** |  |

## `qc.tests.absolute_limits.w`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `max` | number |  | **required** |  |

## `qc.tests.absolute_limits.ts`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `min` | number |  | **required** |  |
| `max` | number |  | **required** |  |

## `qc.tests.absolute_limits.co2`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `min` | number |  | **required** |  |
| `max` | number |  | **required** |  |

## `qc.tests.absolute_limits.h2o`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `min` | number |  | **required** |  |
| `max` | number |  | **required** |  |

## `qc.tests.absolute_limits.ch4`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `min` | number |  | **required** |  |
| `max` | number |  | **required** |  |

## `qc.tests.absolute_limits.n2o`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `min` | number |  | **required** |  |
| `max` | number |  | **required** |  |

## `qc.tests.spikes`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `true` |  |
| `method` | `"vickers_mahrt_97"` \| `"mauder_13"` |  | `"vickers_mahrt_97"` | vickers_mahrt_97: moving-window mean and SD, runs of up to max_consecutive samples; mauder_13: outside the period's median +- mad_threshold MAD/0.6745 (Mauder et al. 2013). |
| `mad_threshold` | number |  | `7.0` | mauder_13: q, in robust SDs. |
| `filter` | boolean |  | `true` |  |
| `threshold_sd` | table |  |  |  |
| `max_consecutive` | integer |  | `3` |  |
| `hard_flag_pct` | number | % | `1.0` |  |

## `qc.tests.spikes.threshold_sd`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `default` | number |  | `3.5` |  |
| `w` | number |  | `5.0` |  |
| `co2` | number |  | `3.5` |  |
| `h2o` | number |  | `3.5` |  |
| `ch4` | number |  | `8.0` |  |
| `n2o` | number |  | `8.0` |  |

## `qc.tests.attack_angle`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `min_deg` | number | degree | `-30.0` |  |
| `max_deg` | number | degree | `30.0` |  |
| `hard_flag_pct` | number | % | `10.0` |  |

## `qc.tests.non_steady_wind`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `hard_flag_relative` | number |  | `0.5` |  |

## `qc.tests.skewness_kurtosis`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `hard` | table |  | `MomentBounds(skewness_min=-2.0, skewness_max=2.0, kurtosis_min=1.0, kurtosis_max=8.0)` |  |
| `soft` | table |  | `MomentBounds(skewness_min=-1.0, skewness_max=1.0, kurtosis_min=2.0, kurtosis_max=5.0)` |  |

## `qc.tests.skewness_kurtosis.hard`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `skewness_min` | number |  | **required** |  |
| `skewness_max` | number |  | **required** |  |
| `kurtosis_min` | number |  | **required** |  |
| `kurtosis_max` | number |  | **required** |  |

## `qc.tests.skewness_kurtosis.soft`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `skewness_min` | number |  | **required** |  |
| `skewness_max` | number |  | **required** |  |
| `kurtosis_min` | number |  | **required** |  |
| `kurtosis_max` | number |  | **required** |  |

## `qc.tests.amplitude_resolution`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `range_sd` | number |  | `7.0` |  |
| `bins` | integer |  | `100` |  |
| `hard_flag_empty_bins_pct` | number | % | `70.0` |  |

## `qc.tests.dropouts`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `extreme_bins_pct` | number | % | `10.0` |  |
| `hard_flag_central_pct` | number | % | `10.0` |  |
| `hard_flag_extreme_pct` | number | % | `6.0` |  |

## `qc.tests.discontinuities`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `hard` | table |  | `DiscontinuityLimits(uv=4.0, w=2.0, ts=4.0, co2=40.0, h2o=3.26, ch4=40.0, n2o=40.0, variance=3.0)` |  |
| `soft` | table |  | `DiscontinuityLimits(uv=2.7, w=1.3, ts=2.7, co2=27.0, h2o=2.2, ch4=30.0, n2o=30.0, variance=2.0)` |  |

## `qc.tests.discontinuities.hard`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `uv` | number |  | **required** |  |
| `w` | number |  | **required** |  |
| `ts` | number |  | **required** |  |
| `co2` | number |  | **required** |  |
| `h2o` | number |  | **required** |  |
| `ch4` | number |  | **required** |  |
| `n2o` | number |  | **required** |  |
| `variance` | number |  | **required** |  |

## `qc.tests.discontinuities.soft`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `uv` | number |  | **required** |  |
| `w` | number |  | **required** |  |
| `ts` | number |  | **required** |  |
| `co2` | number |  | **required** |  |
| `h2o` | number |  | **required** |  |
| `ch4` | number |  | **required** |  |
| `n2o` | number |  | **required** |  |
| `variance` | number |  | **required** |  |

## `qc.tests.timelag`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `hard_flag_pct` | number | % | `20.0` |  |
| `soft_flag_pct` | number | % | `10.0` |  |
| `expected_s` | table of number | s | `{}` |  |

## `qc.tests.kurtosis_index`

Kurtosis index of the first differences, repeated values left out (Vitale et al. 2020).

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `hard_flag` | number |  | `50.0` |  |
| `feed_flags` | boolean |  | `false` |  |

## `qc.tests.longest_gap`

The longest run of missing samples.

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `hard_flag_s` | number | s | `180.0` |  |
| `feed_flags` | boolean |  | `false` |  |

## `qc.tests.repeated_values`

The share of samples equal to the one before (low resolution or a frozen signal).

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `hard_flag_pct` | number | % | `20.0` |  |
| `feed_flags` | boolean |  | `false` |  |

## `qc.detection_limit`

Flux limit of detection and analyzer noise (Langford et al. 2015; Lenschow et al. 2000).

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `noise_lags_s` | list of number | s | `(150.0, 180.0)` | Lags far from the true one, s, on both sides. |
| `z` | number |  | `1.96` | LOD = z times the random flux error. |
| `fit_lags` | integer |  | `5` | Autocovariance lags fitted to extrapolate to zero lag. |

## `filters`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `records` | list of table |  | `[]` |  |
| `wind_direction` | table |  |  |  |

## `filters.records[]`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `variable` | string |  | **required** | Variable id (or diagnostic) to test. |
| `threshold` | number |  | **required** |  |
| `above` | boolean |  | `true` |  |

## `filters.wind_direction`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `exclude` | list of table |  | `[]` |  |

## `filters.wind_direction.exclude[]`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `sector` | `"mast"` \| `"obstacles"` \| none |  |  |  |
| `half_width_deg` | number | degree | `0.0` |  |
| `from_deg` | number \| none | degree |  |  |
| `to_deg` | number \| none | degree |  |  |

## `spectral`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `high_frequency` | `"none"` \| `"moncrieff_97"` \| `"massman_00"` \| `"horst_97"` \| `"ibrom_07"` \| `"fratini_12"` |  | `"moncrieff_97"` | Correction of the flux lost at high frequencies (sensor response, path averaging, tube attenuation): none, or the method of Moncrieff et al. (1997), Massman (2000), Horst (1997), Ibrom et al. (2007) or Fratini et al. (2012). The last three estimate the cut-off frequencies from your own spectra. |
| `low_frequency` | `"analytic"` \| `"none"` |  | `"analytic"` | Correction of the flux lost at low frequencies by detrending: analytic, or none. |
| `correct_ghg_block_average` | boolean |  | `false` | Closed path: the LI-7550's block averaging of its analog outputs. |
| `correct_ghg_zero_order_hold` | boolean |  | `false` | Closed path: the zero-order hold of the sonic data it re-samples. |
| `in_situ` | table |  |  |  |
| `ogive` | table |  |  |  |

## `spectral.in_situ`

The spectral assessment of the in-situ methods (horst_97, ibrom_07, fratini_12): the analyzers' cut-off frequencies from the spectra of a stretch of data, in a pass before the run.

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `start` | datetime \| none |  |  |  |
| `end` | datetime \| none |  |  |  |
| `bins` | integer |  | `50` |  |
| `min_periods` | integer |  | `10` | Periods an ensemble bin needs. |
| `fit_min_hz` | number | Hz | `0.005` |  |
| `fit_max_hz` | number | Hz | `2.0` |  |
| `noise_from_hz` | number \| none | Hz |  | Subtract the ensemble gas spectrum's mean above this. |
| `min_h_w_m2` | number | W m-2 | `20.0` |  |
| `max_h_w_m2` | number | W m-2 | `1000.0` |  |
| `min_le_w_m2` | number | W m-2 | `20.0` |  |
| `max_le_w_m2` | number | W m-2 | `1000.0` |  |
| `min_co2_flux_umol_m2_s` | number | µmol m-2 s-1 | `2.0` |  |
| `max_co2_flux_umol_m2_s` | number | µmol m-2 s-1 | `100.0` |  |
| `min_ch4_flux_umol_m2_s` | number | µmol m-2 s-1 | `0.01` |  |
| `max_ch4_flux_umol_m2_s` | number | µmol m-2 s-1 | `20.0` |  |
| `min_n2o_flux_umol_m2_s` | number | µmol m-2 s-1 | `0.01` |  |
| `max_n2o_flux_umol_m2_s` | number | µmol m-2 s-1 | `20.0` |  |
| `min_ustar_m_s` | number | m s-1 | `0.2` |  |
| `max_ustar_m_s` | number | m s-1 | `5.0` |  |
| `max_qc_flag` | integer |  | `1` |  |
| `month_groups` | list of list of integer |  | `[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]]` | Groups of months (1-12) with their own cut-offs; unlisted: the first. |
| `h2o_rh_classes` | integer |  | `10` |  |
| `separation` | `"cross_and_vertical"` \| `"none"` |  | `"cross_and_vertical"` | Horst & Lenschow (2009) displacement factor. |
| `restore_sonic_cospectrum` | boolean |  | `true` |  |
| `max_factor` | number |  | `5.0` |  |
| `max_factor_h2o` | number |  | `20.0` |  |
| `file` | string \| none |  |  |  |

## `spectral.ogive`

Ogive convergence check (Moncrieff et al. 2004).

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `enabled` | boolean |  | `false` |  |
| `low_harmonics` | integer |  | `4` | Harmonics below this one (periods T .. T/(n-1)) are 'low'. |
| `tolerance` | number |  | `0.2` | Flag when the low harmonics carry more of the flux. |

## `biomet`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `min_coverage_pct` | number \| none | % |  | Smallest share of a period a low-frequency measurement must cover to be reported for it. |
| `sources` | table of list of string |  | `{}` | Per measurement, the variables it is taken from, in order of preference. |

## `output`

`tables`: the optional ones besides `fluxes` and `periods` (statistics, qc_tests, flux_levels, biomet, user_variables, spectra); biomet and user variables are written whenever there are any. `spectra` holds per period the normalized spectra (f·S/σ²) of the wind, the sonic temperature and the gases, and their cospectra with w (f·Co/cov), in 50 logarithmic frequency bins.

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `path` | string |  | `"out"` | Folder the output tables are written to, relative to this file. |
| `formats` | list of OutputFormat |  | `["parquet"]` | File formats of every output table. |
| `tables` | list of OptionalTable |  | `["biomet", "user_variables"]` | Tables written besides the fluxes and the periods. |
| `missing` | string |  | `""` | CSV: how a missing value is written. |
