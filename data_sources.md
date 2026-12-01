# Input schema and provenance

The experiment uses records prepared from [CNEMC monitoring data via the historical mirror](https://quotsoft.net/air/), [ERA5 through Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api), and [NOAA hourly station observations](https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly) for the independent weather coverage comparison. The new-event weather sensitivity uses the [NOAA GFS public archive](https://registry.opendata.aws/noaa-gfs-bdp-pds/). The historical static study also used [NASA POWER](https://power.larc.nasa.gov/). Provider terms apply to the underlying archives. The prepared real case files and scores are separate from this code release.

## Development cohort for the dynamic replay

Supply only the previously qualified development cases from one cohort. Use CSV or Parquet with a 146-row block per case, one per hour at offsets −98 to +47 from local midnight. Each case must have a unique `case_id`. Put the cohort files in a local data directory. These are the column names and meanings.

| Columns | Meaning |
|---|---|
| `case_id`, `event`, `support`, `province` | Case identifier, event cluster, environmental support identifier, and province label. |
| `role`, `eligible_29h` | Use `development` and boolean true for the retained cases. |
| `issue_utc`, `utc` | Issue at local midnight and interval start time, respectively, in ISO UTC. |
| `pm25`, `pm10` | Ambient particle concentrations in µg/m³. |
| `poa_wm2`, `solar_elevation_deg`, `wbgt_c`, `wind_ms`, `clear_poa` | Already derived plane-of-array irradiance, solar elevation, wet-bulb globe temperature, wind speed and clear-sky POA. |
| `pv_lat`, `pv_lon`, `ghi`, `dhi`, `temp_c`, `dew_c`, `wind_ms`, `pressure_hpa` | Use these slots for physical derivation when the derived fields are not supplied. Input shortwave is in W/m², temperature in °C, wind in m/s, pressure in hPa and positions in decimal degrees. The GFS adapter also uses latitude and longitude. |

The regional eligibility algorithm is in `pv_dispatch/qualification.py`. It takes a UTC-indexed aligned series, an issue and event window, and the event bulletin table. The case record provides the identifiers above plus event `start` and `end` dates and the asset coordinates. The aligned inputs include `pm_available_utc_archive_assumed` and `pm_order_qc`; the independent weather fields use the `obs_` prefix. The bulletin contains later national-event start dates. Its `eligible_29h` output uses the full first calendar day and five next-day recovery hours, dual-particle quality flags, the visible-history peak and decline, the local episode signal, and the next episode constraint. The dispatch code begins with the resulting eligible table.

The PM archive clock labels the hour by the reporting date of the interval end. The conservative release scenario makes that file available at 03:00 local on the following day. A late-night start-labelled interval can therefore belong to the next report date. The weather comparison uses the last available complete hourly fields and precomputable solar geometry. The archived GFS availability is an assumption based on public object timing. All paired methods use the same work order and physical outcome conditions within each comparison.

## Prepared GFS point forecasts

The matched CSV needs `case_id`, `role`, `forecast_origin`, `available_time`, `latest_archive_object_utc`, `valid_start_utc`, `ghi_wm2`, `dhi_wm2`, `temp_c`, `dew_c`, `wind_ms`, and `pressure_hpa`. Time fields use ISO UTC. Supply one archived forecast cycle per case. Each point forecast is already aligned to the case's spatial support and interval-start key. The adapter gates each use by arrival and leaves the PM inputs and task rules unchanged.

## Previously scored static experiment

The historical summary accepts scores for `fixed`, `p02_joint` and `p03_direct_d3`, one row per case, method and branch. Use case IDs and group labels consistently across methods. Required columns are `issue_id`, `roles` (pipe-separated roles), `branch`, `strict29` (boolean), `method`, `observation_cluster`, `event_component`, `ontime_units`, `effective_units`, `failed_work_h`, `dependency_wait_h`, `late_onsite_h`, `pm25_ug`, and `pm10_ug`. The primary result corresponds to `time_final`, `L2_ERA5`, and the strict-29-hour branch. For the same bootstrap random stream, supply the same full set of scored strata and original within-group labels. Group and event labels determine resampling weights. If a `reference` column is present, the input reader uses the rows for `fixed`.
