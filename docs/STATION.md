# Station file reference

What the station holds: the site, the equipment register, the streams, the series and the log of everything that happened.

Generated from the schemas by `make docs`; edit the descriptions in the code, not this file. In section names, `x[]` is an array of tables (`[[x]]` in TOML) and `<id>` a table keyed by an id of your choice.

## `(top level)`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `schema_version` | `1` |  | `1` |  |
| `kind` | `"station"` |  | `"station"` |  |
| `site` | table |  | **required** |  |
| `crops` | table of table |  | `{}` | Crop ID to definition. What grows when is in `plantings`. |
| `plantings` | list of table |  | `[]` | The crops on the field over time; they give the canopy height. |
| `variable_names` | table of string |  | `{}` | Variable ID to human-readable display name. Descriptive metadata only; does not rename source columns, processing references or output columns. |
| `equipment` | list of table |  | `[]` |  |
| `instrument_models` | list of table |  | `[]` |  |
| `streams` | list of table |  | `[]` |  |
| `series` | list of table |  | `[]` |  |
| `log` | list of table |  | `[]` |  |

## `site`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `name` | string |  | **required** | Site name. |
| `latitude_deg` | number | degree | **required** | Latitude, degrees north. |
| `longitude_deg` | number | degree | **required** | Longitude, degrees east. |
| `altitude_m` | number | m | **required** | Altitude above sea level, m. |
| `timezone` | string |  | `"UTC"` | Time zone of every date in the station file. |
| `magnetic_declination_deg` | number \| none | degree |  | Measured magnetic declination; unset: IGRF for each date. |
| `surface` | string \| none |  |  | Surface description. |
| `notes` | string \| none |  |  |  |
| `attachments` | list of string |  | `[]` |  |

## `crops.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `name` | string |  | **required** | Crop display name; references use the registry key. |
| `variety` | string \| none |  |  | Variety or cultivar, as recorded. |
| `source` | string \| none |  |  | Source of the crop identification. |
| `notes` | string \| none |  |  |  |

## `plantings[]`

One crop on the field, from planting to harvest. Plantings may overlap (a crop sown into one not yet harvested) and the field is bare between them. A permanent vegetation (a grassland, an orchard) has no harvest and may be older than the record; what is cut from it is a `cutting` log entry.

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string |  | **required** |  |
| `crop` | string |  | **required** | A key of `crops`. |
| `planted` | datetime \| date \| none |  |  | Planting date; may be left out only for a permanent vegetation. |
| `harvested` | datetime \| date \| none |  |  | Harvest (or removal) date; left out while it is standing. |
| `permanent` | boolean |  | `false` | A perennial vegetation, not harvested yearly. |
| `stubble_height_m` | number | m | `0.0` | Height left standing after the harvest, m. |
| `heights` | list of table |  | `[]` | Canopy heights measured as it grows. |
| `note` | string \| none |  |  |  |
| `source` | string \| none |  |  | Where the dates come from. |

## `plantings[].heights[]`

One measured canopy height of a planting.

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `at` | datetime \| date |  | **required** | When it was measured (in the site time zone). |
| `height_m` | number | m | **required** | Canopy height, m. |
| `note` | string \| none |  |  |  |
| `source` | string \| none |  |  | Where the measurement comes from. |

## `equipment[]`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string |  | **required** | Unique id of the physical unit. |
| `kind` | `"sonic"` \| `"gas_analyzer"` \| `"temperature_humidity"` \| `"barometer"` \| `"radiometer"` \| `"pyranometer"` \| `"quantum"` \| `"rain_gauge"` \| `"soil_moisture"` \| `"soil_temperature"` \| `"heat_flux_plate"` \| `"anemometer"` \| `"thermocouple"` \| `"logger"` \| `"power"` \| `"modem"` \| `"camera"` \| `"other"` |  | **required** |  |
| `model` | string |  | **required** | Model id from the model tables. |
| `serial` | string \| none |  |  |  |
| `firmware` | string \| none |  |  |  |
| `owner` | string \| none |  |  |  |
| `notes` | string \| none |  |  |  |
| `properties` | table of number \| integer \| string \| boolean |  | `{}` |  |
| `sonic` | table \| none |  |  | Sonic units: output settings. |
| `attachments` | list of string |  | `[]` |  |

## `equipment[].sonic`

How a sonic unit is set up to report its wind.

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `wind_format` | `"uvw"` \| `"polar"` \| `"axis"` |  | `"uvw"` | u, v, w; direction and speed with w; or the three axis speeds. |
| `axis_reference` | `"spar"` \| `"axis"` |  | `"spar"` | Gill: whether u and v are given in the spar or the axis frame. |
| `output_rate_hz` | integer \| none | Hz |  | Output rate as the unit is set; unset: the rate it is logged at. |
| `w_boost_bug` | boolean |  | `false` | Gill WindMaster: the unit's firmware leaves w without its gain (the w-boost bug); w is then corrected, or kept for the 2012 angle-of-attack calibration. |

## `instrument_models[]`

A user-declared instrument model, with the fields of the model tables. `base` starts from a built-in model and changes only what is given.

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string |  | **required** |  |
| `base` | string \| none |  |  | A built-in model to start from. |
| `kind` | `"sonic"` \| `"gas_analyzer"` \| `"temperature_humidity"` \| `"barometer"` \| `"radiometer"` \| `"pyranometer"` \| `"quantum"` \| `"rain_gauge"` \| `"soil_moisture"` \| `"soil_temperature"` \| `"heat_flux_plate"` \| `"anemometer"` \| `"thermocouple"` \| `"logger"` \| `"power"` \| `"modem"` \| `"camera"` \| `"other"` \| none |  |  |  |
| `path_type` | `"open"` \| `"closed"` \| none |  |  |  |
| `path_length_vertical_m` | number \| none | m |  |  |
| `path_length_horizontal_m` | number \| none | m |  |  |
| `time_constant_s` | number \| none | s |  |  |
| `time_constant_hz` | integer \| none | Hz |  |  |
| `north_adjust_deg` | number \| none | degree |  |  |
| `diagnostics` | string \| none |  |  |  |
| `firm` | string \| none |  |  |  |
| `output_rate_hz` | integer \| none | Hz |  |  |
| `frame` | `"gill_axis"` \| `"gill_r2"` \| `"flip_v"` \| none |  |  |  |
| `cross_wind_on_board` | boolean \| none |  |  |  |
| `cross_wind_default` | boolean \| none |  |  |  |
| `cross_wind_angle_deg` | number \| none | degree |  |  |
| `angle_of_attack` | `"nakai_06"` \| `"nakai_12"` \| none |  |  |  |
| `diagnostic_ok_codes` | list of integer \| none |  |  |  |
| `diagnostic_flag_mask` | integer \| none |  |  | The bits of the sonic's diagnostic word that are fault flags. |
| `gas_head` | string \| none |  |  | An integrated sonic's analyzer head: its model id. |
| `note` | string \| none |  |  | Where the values come from. |

## `streams[]`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string |  | **required** |  |
| `format` | `"parquet"` \| `"toa5"` \| `"csv"` \| `"ghg"` \| `"ghg_biomet"` \| `"tob"` |  | **required** | ghg_biomet: the biomet stream embedded in LI-COR .ghg archives. |
| `paths` | list of string |  | `[]` | Folders or files. |
| `pattern` | string \| none |  |  | Glob within each path. |
| `files` | list of string |  | `[]` | Explicit file list. |
| `sampling` | string |  | **required** | A frequency ('10 Hz') or an interval ('30 min'). |
| `timestamp` | table |  |  |  |
| `missing` | list of string |  | `[]` | Tokens read as missing. |
| `delimiter` | string |  | `","` | csv: field separator. |
| `header_rows` | integer |  | `0` | csv: lines before the names line. |
| `has_header` | boolean |  | `true` | csv: a names line (else col_1 … col_N). |

## `streams[].timestamp`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `column` | string |  | `"TIMESTAMP"` | Timestamp column. |
| `reference` | `"start"` \| `"end"` \| `"middle"` |  | `"end"` | What each record's timestamp marks within its interval. |
| `timezone` | string |  | `"UTC"` | Time zone the timestamps are in. |
| `format` | string \| none |  |  | strptime format for text timestamps. |

## `series[]`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `id` | string |  | **required** |  |
| `quantity` | `"canopy_height"` \| `"lai"` \| `"displacement_height"` \| `"roughness_length"` \| `"other"` |  | `"canopy_height"` |  |
| `file` | string \| none |  |  | CSV: at,value[,note,source]. |
| `variable` | string \| none |  |  | A variable that measures it. |
| `target` | string |  | `"site"` | 'site' or a position. |

## `log[]`

One log entry: something happened (`at`) or was true for a while (`from`/`to`). A change at 10:00 holds from the period that begins at 10:00.

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `at` | datetime \| date \| none |  |  | When it happened (in the site time zone). |
| `from` | datetime \| date \| none |  |  | Start of an interval entry. |
| `to` | datetime \| date \| none |  |  | End of an interval entry. |
| `note` | string \| none |  |  |  |
| `event` | `"installation"` \| `"removal"` \| `"swap"` \| `"maintenance"` \| `"visit"` \| `"program_change"` \| `"calibration"` \| `"emergence"` \| `"cutting"` \| `"grazing_start"` \| `"grazing_end"` \| `"tillage"` \| `"irrigation"` \| `"fertilization"` \| `"burning"` \| `"land_cover_change"` \| `"other"` \| none |  |  | What happened; the fields below say what changed. |
| `source` | string \| none |  |  | Where the information comes from. |
| `attachments` | list of string |  | `[]` |  |
| `deployment` | string \| none |  |  | Name of the deployment this entry starts (default: its date). |
| `site` | table \| none |  |  | Site fields that change. |
| `equipment` | table of table |  | `{}` | Equipment fields that change (firmware, settings). |
| `streams` | table of table |  | `{}` | Stream fields that change. |
| `positions` | table of table |  | `{}` | Positions added or changed: what is installed where. |
| `variables` | table of table |  | `{}` | Variables added or changed: what each column holds. |
| `remove` | list of string |  | `[]` | What ends here: positions.<id>, variables.<id>, obstacles.<id> or profiles.<id>. |
| `calibration` | table of table |  | `{}` | A unit calibrated: its new coefficients. |
| `checks` | table of table |  | `{}` | A unit checked against reference gases (drift correction). |
| `clock` | table of table |  | `{}` | A logger clock compared with true time, per stream. |
| `obstacles` | table of table |  | `{}` | Obstacles from now on, as wind sectors. |
| `profiles` | table of table |  | `{}` | Concentration profile systems. |
| `flag` | table \| none |  |  | An interval entry: data known to be bad or suspect. |

## `log[].site`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `name` | string \| none |  |  |  |
| `latitude_deg` | number \| none | degree |  |  |
| `longitude_deg` | number \| none | degree |  |  |
| `altitude_m` | number \| none | m |  |  |
| `magnetic_declination_deg` | number \| none | degree |  |  |
| `surface` | string \| none |  |  |  |

## `log[].equipment.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `model` | string \| none |  |  |  |
| `serial` | string \| none |  |  |  |
| `firmware` | string \| none |  |  |  |
| `owner` | string \| none |  |  |  |
| `notes` | string \| none |  |  |  |
| `properties` | table of number \| integer \| string \| boolean \| none |  |  |  |
| `sonic` | table \| none |  |  |  |

## `log[].equipment.<id>.sonic`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `wind_format` | `"uvw"` \| `"polar"` \| `"axis"` \| none |  |  |  |
| `axis_reference` | `"spar"` \| `"axis"` \| none |  |  |  |
| `w_boost_bug` | boolean \| none |  |  |  |
| `output_rate_hz` | integer \| none | Hz |  |  |

## `log[].streams.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `sampling` | string \| none |  |  |  |
| `timestamp` | table \| none |  |  |  |
| `missing` | list of string \| none |  |  |  |

## `log[].streams.<id>.timestamp`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `column` | string |  | `"TIMESTAMP"` | Timestamp column. |
| `reference` | `"start"` \| `"end"` \| `"middle"` |  | `"end"` | What each record's timestamp marks within its interval. |
| `timezone` | string |  | `"UTC"` | Time zone the timestamps are in. |
| `format` | string \| none |  |  | strptime format for text timestamps. |

## `log[].positions.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `unit` | string \| none |  |  | Equipment id installed here. |
| `system` | string \| none |  |  | EC system this position belongs to. |
| `height_m` | number \| none | m |  | Measurement height above ground, m. |
| `depth_m` | number \| none | m |  | Depth below ground (soil sensors), m. |
| `separation_m` | table \| none | m |  | An analyzer: its distance from the sonic. |
| `north_offset_deg` | number \| none | degree |  | A sonic: where its reference axis points, degrees clockwise from north. |
| `north_reference` | `"true"` \| `"magnetic"` \| none |  |  | Whether north_offset_deg was measured from true or magnetic north. |
| `mast_azimuth_deg` | number \| none | degree |  | Direction of the mast seen from the sonic (default: behind it). |
| `tube` | table \| none |  |  | A closed-path analyzer: its sampling tube. |
| `lag_window` | table \| none |  |  | Overrides the time-lag window derived from the setup. |
| `from_data` | table of string \| none |  |  | Parameter name → variable id that measures it. |

## `log[].positions.<id>.separation_m`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `north` | number |  | `0.0` | Northward distance from the sonic, m. |
| `east` | number |  | `0.0` | Eastward distance from the sonic, m. |
| `vertical` | number |  | `0.0` | Vertical distance from the sonic, m. |

## `log[].positions.<id>.tube`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `length_m` | number | m | `0.0` | Sampling tube length, m. |
| `diameter_m` | number | m | `0.0` | Sampling tube inner diameter, m. |
| `flow_rate_lpm` | number | L min-1 | `0.0` | Flow rate, L min-1. |

## `log[].positions.<id>.lag_window`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `nominal_s` | number | s | `0.0` | Expected time lag, s. |
| `min_s` | number | s | `0.0` | Shortest lag searched, s. |
| `max_s` | number | s | `0.0` | Longest lag searched, s. |

## `log[].variables.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `stream` | string \| none |  |  | The stream it is recorded in. |
| `column` | string \| none |  |  | Its column in the stream files. |
| `position` | string \| none |  |  | The position of the instrument that measures it. |
| `role` | `"wind_u"` \| `"wind_v"` \| `"wind_w"` \| `"sonic_temperature"` \| `"fast_temperature"` \| `"gas"` \| `"cell_temperature"` \| `"cell_temperature_in"` \| `"cell_temperature_out"` \| `"cell_pressure"` \| `"air_temperature"` \| `"air_pressure"` \| `"flow_rate"` \| `"signal_strength"` \| `"diagnostic"` \| `"relative_humidity"` \| `"global_radiation"` \| `"net_radiation"` \| `"ppfd"` \| `"longwave_in"` \| `"soil_water_content"` \| `"soil_temperature"` \| `"soil_heat_flux"` \| `"precipitation"` \| `"wind_speed"` \| `"wind_direction"` \| `"user"` \| none |  |  | What it is (wind_u, gas, air_temperature, diagnostic, user, ...). |
| `species` | string \| none |  |  | A gas: co2, h2o, ch4 or n2o. |
| `quantity` | `"molar_density"` \| `"mole_fraction"` \| `"mixing_ratio"` \| none |  |  | A gas: what its values measure. |
| `units` | string \| none |  |  | Units as recorded, e.g. m s-1, degC, mmol m-3, kPa. |
| `scale` | table \| none |  |  | Linear correction of the recorded values: gain × x + offset. |
| `aggregate` | `"mean"` \| `"sum"` \| `"min"` \| `"max"` \| `"last"` \| none |  |  | A slow variable: how a period reduces it (default mean). |
| `reference_gas` | string \| none |  |  | A gas: the variable measuring its reference gas; the gas is scaled by the reference's period mean over its own. |
| `reference_scale` | number \| none |  |  | Factor on that ratio (units between the two), default 1. |

## `log[].variables.<id>.scale`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `gain` | number |  | `1.0` |  |
| `offset` | number |  | `0.0` |  |

## `log[].calibration.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `certificate` | string \| none |  |  |  |
| `co2_direct` | list of number \| none |  |  |  |
| `h2o_direct` | list of number \| none |  |  |  |
| `co2_inverse` | list of number \| none |  |  |  |
| `h2o_inverse` | list of number \| none |  |  |  |
| `temperature_sensitivity_b` | number \| none |  |  |  |
| `temperature_sensitivity_c` | number \| none | °C |  |  |
| `wind_offsets_m_s` | list of number \| none | m s-1 |  |  |
| `sensitivity` | number \| none |  |  |  |
| `kw` | number \| none |  |  | Krypton/Lyman-alpha hygrometer: water vapour absorption coefficient. |
| `ko` | number \| none |  |  | Krypton/Lyman-alpha hygrometer: oxygen absorption coefficient. |

## `log[].checks.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `cleaning` | boolean |  | `false` |  |
| `temperature_k` | number \| none |  |  |  |
| `co2_offset_umol_mol` | number \| none |  |  |  |
| `co2_reference_umol_mol` | number \| none |  |  |  |
| `h2o_offset_mmol_mol` | number \| none |  |  |  |
| `h2o_reference_mmol_mol` | number \| none |  |  |  |

## `log[].clock.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `offset_s` | number | s | **required** | Logger time minus true time, s. |
| `synced` | boolean |  | `false` | The clock was set right after. |

## `log[].obstacles.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `from_deg` | number | degree | **required** |  |
| `to_deg` | number | degree | **required** |  |
| `note` | string \| none |  |  |  |

## `log[].profiles.<id>`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `position` | string |  | **required** | The profile analyzer's position. |
| `valve_variable` | string |  | **required** |  |
| `levels` | list of table |  | **required** |  |
| `flush_s` | number | s | `0.0` |  |

## `log[].profiles.<id>.levels[]`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `valve` | integer |  | **required** |  |
| `height_m` | number | m | **required** |  |

## `log[].flag`

| Key | Type | Unit | Default | Description |
|---|---|---|---|---|
| `positions` | list of string |  | `[]` |  |
| `variables` | list of string |  | `[]` |  |
| `systems` | list of string |  | `[]` |  |
| `severity` | `"invalid"` \| `"suspect"` |  | `"invalid"` | How bad the data are; [processing.logbook] decides what each does. |
| `reason` | string |  | **required** |  |
