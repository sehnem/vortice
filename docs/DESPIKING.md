# Despiking: moving-window or median/MAD

`[qc.tests.spikes] method` chooses how spikes are found:

- `vickers_mahrt_97` (default): a sample is a spike when it is further than
  `threshold_sd` standard deviations from the mean of a moving window (one sixth of
  the averaging period), in runs of at most `max_consecutive` samples; the search is
  repeated with a growing threshold (Vickers & Mahrt 1997).
- `mauder_13`: a sample is a spike when it is outside the period's median ±
  `mad_threshold` (q, default 7) × MAD / 0.6745 (Mauder et al. 2013).

Both share the rest: with `filter = true` spikes are replaced by linear interpolation
between their valid neighbours, and a variable is hard-flagged when its spikes reach
`hard_flag_pct` of the period's samples.

## On CS_120 (2025-01-15, 48 periods)

The CS_120 day of the test scenarios (`debug/scenarios/generated/v/cs120_day`) run
with each method, everything else equal. Spikes per variable over the day, and the
largest count in one period:

| Variable | moving window: total | max in a period | median/MAD: total | max in a period |
|---|---:|---:|---:|---:|
| u | 252 | 23 | 486 | 454 |
| v | 268 | 26 | 0 | 0 |
| w | 97 | 12 | 234 | 85 |
| Ts | 848 | 63 | 190 | 79 |
| CO2 | 220 | 22 | 1797 | 1780 |
| H2O | 164 | 16 | 249 | 242 |
| CH4 | 0 | 0 | 198 | 186 |
| air T | 175 | 14 | 2002 | 2002 |
| air P | 2058 | 97 | 140 | 22 |

Hard spike flags over the day: none with the moving window, 5 with median/MAD.

What the numbers show:

- The moving window finds a few spikes in many periods. Median/MAD finds none in
  most periods and many in a handful: u at 08:30, CO2 and CH4 at 17:30, H2O at 03:30,
  air temperature at 07:00. A period-wide median and MAD treat a level shift or a
  strong trend within the period as an outlier stretch, which the moving window
  follows instead. Before choosing `mauder_13`, look at the periods it flags.
- Effect on the final fluxes (relative difference, median and largest over the
  day): H 0.6 % and 8.5 %, LE 0.1 % and 7.9 %, τ 0.1 % and 3.6 %, CO2 0.09 % and
  11 %. The large differences come from the periods with concentrated flags.

The published comparison of despiking algorithms (Vitale 2021, Sci. Rep.) is the guide
for choosing a method and its threshold on other data; the numbers above describe this
one day only.
