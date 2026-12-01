# Avoidable on-site waiting and potential particulate intake in post-dust photovoltaic maintenance

B-line experiment code for the dynamic dispatch study. The same hourly executor evaluates the dynamic rule and deterministic model predictive control (MPC), including the fixed recovery block. The activity ledger reports completed work, on-site worker-hours and estimated PM₂.₅ and PM₁₀ intake separately.

## Run the software checks

Use Python 3.9.20 or a compatible Python version with the libraries listed below.

```sh
python -m venv .venv
# Activate .venv using your shell.
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B reproduce.py --synthetic --out outputs/synthetic
```

The offline demonstration generates fictitious inputs. It exercises the executor, both principal policies, opportunity search and activity accounting. It is a software check.

## Run the manuscript analyses

For a prepared development table, run each cohort separately.

```sh
python -B reproduce.py --cases data/development_17.parquet --out outputs/development_17
python -B reproduce.py --cases data/new_event_4.parquet --out outputs/new_event_4
```

The conditional GFS comparison uses the same new-event table and its matched archive forecast points.

```sh
python -B reproduce.py --cases data/new_event_4.parquet --gfs data/gfs_points.csv --out outputs/gfs
```

The [input schema and provenance](data_sources.md) describe the required cohort files. Run with precomputed physical columns to use the executor without a native thermal library. Conversion from aligned weather and shortwave fields uses Liljegren's reference kernel through `lwbgt` 1.2.1. For hourly or GFS point conversion, install `lwbgt==1.2.1` in a Python 3.10 or newer environment, then set `LWBGT_LIBRARY` to the absolute path of its bundled shared library. This is `lwbgt.dll` on Windows, `liblwbgt.so` on Linux or `liblwbgt.dylib` on macOS when supported by the package.

| Component | Code | Numeric output |
|---|---|---|
| Task prerequisites, work/rest, screening and fixed next-day slots | `pv_dispatch/executor.py` | `decision_steps.csv` |
| Information clock, dynamic rule, deterministic MPC and stress or recovery sensitivity | `pv_dispatch/controller.py`, `pv_dispatch/replay.py` | `strategy_scores.csv`, `paired_days.csv` |
| Mutually exclusive activity and phase, dose sensitivity and paired tails | `pv_dispatch/accounting.py` | `activity_ledger.csv`, `activity_dose_diff.csv`, `dose_parameter_sensitivity.csv`, `tail_risk.csv` |
| Ex post fixed-recovery opportunity search | `pv_dispatch/opportunity.py` | `dynamic_opportunity.csv`, `opportunity_capture.csv` |
| Matched archived-GFS sensitivity | `pv_dispatch/forecasts.py` | `gfs_policy_scores.csv`, `gfs_paired_differences.csv` |
| Historical static score summary and crossed cluster interval | `historical_summary.py`, `pv_dispatch/historical.py` | `historical_schedule_summary.csv`, `historical_paired_intervals.csv` |

In the reported 17-day development cohort, rule and MPC each completed 65 units by the deadline and 71 by the end of recovery. Waiting totals were 133 and 14 worker-hours. The mean MPC-minus-rule intake differences were −34.91 µg for PM₂.₅ and −57.18 µg for PM₁₀ per worker and decision day. In the four new-event cases, waiting was 16 versus three worker-hours and the completed units were 18 versus 17. These figures serve as reference checks for the supplied cohort files.

The 103-case historical comparison is a separate, already scored static experiment. To recompute its counts, fixed-shift-referenced dual-decrease endpoint and crossed observation-group/event interval, use `python -B historical_summary.py --scores data/historical_scores.csv --out outputs/historical` with an author-cleared score table. The GitHub release provides the historical summary layer. The frozen legacy selectors, their weights and the one-time evaluation environment are retained with the historical study files.

The public repository contains code, a synthetic smoke test and the required schemas. Numerical reproduction of the study uses the prepared inputs or the previously scored historical ledger. Source links identify the original providers. The study estimates potential intake from ambient concentrations during modeled presence.
