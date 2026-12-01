"""Compute numeric result tables for a supplied development cohort."""
import argparse
from pathlib import Path

import pandas as pd

from pv_dispatch.fixture import synthetic_cases
from pv_dispatch.replay import run_cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--cases", type=Path, help="Explicit CSV or Parquet of eligible development rows")
    inputs.add_argument("--synthetic", action="store_true", help="Use fictitious offline software inputs")
    parser.add_argument("--gfs", type=Path, help="Matched archived GFS point forecasts for the new-event cohort")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.synthetic:
        if args.gfs:
            parser.error("--gfs requires a supplied development cohort")
        cases = synthetic_cases()
    elif args.cases.suffix.lower() == ".parquet":
        cases = pd.read_parquet(args.cases)
    elif args.cases.suffix.lower() == ".csv":
        cases = pd.read_csv(args.cases)
    else:
        parser.error("--cases must be a CSV or Parquet file")
    forecasts = pd.read_csv(args.gfs) if args.gfs else None
    tables = run_cohort(cases, forecasts=forecasts)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        frame.to_csv(args.out / f"{name}.csv", index=False)
    print(f"Wrote {len(tables)} numeric tables for {cases.case_id.nunique()} cases to {args.out}")


if __name__ == "__main__":
    main()
