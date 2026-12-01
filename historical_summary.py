"""Summarize previously scored static schedules from an explicitly supplied score table."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pv_dispatch.historical import compare, crossed_interval

METHODS = ("fixed", "p02_joint", "p03_direct_d3")
ROLES = ("time_final", "event_final", "space_final", "historical_union",
         "external_2021", "external_2023", "external_2024", "protected_union")
FIELDS = ("ontime5", "final5", "dual", "strict_joint", "late_onsite_h")


def summarize(scores):
    if "reference" in scores:
        scores = scores.loc[scores.reference.eq("fixed")]
    rng = np.random.default_rng(62207)
    results, intervals = [], []
    for role in ROLES:
        selected = scores.loc[scores.roles.str.split("|").map(lambda roles: role in roles)]
        for branch, group in selected.groupby("branch", sort=True):
            for window, sample in (("strict29", group.loc[group.strict29.eq(True)]), ("slots18", group)):
                if sample.empty:
                    continue
                arms = {name: sample.loc[sample.method.eq(name)].set_index("issue_id").sort_index()
                        for name in METHODS}
                fixed = arms["fixed"]
                if (fixed.empty or any(not a.index.is_unique or not a.index.equals(fixed.index) for a in arms.values())
                        or any(not a[["event_component", "observation_cluster"]].equals(
                              fixed[["event_component", "observation_cluster"]]) for a in arms.values())):
                    raise ValueError("A comparison requires one fully matched score per case and method")
                context = dict(role=role, branch=branch, window=window, days=len(fixed))
                for name, arm in arms.items():
                    paired = pd.DataFrame((compare(a, f) for a, f in zip(arm.itertuples(), fixed.itertuples())),
                                          index=arm.index)
                    arm = arm.assign(ontime5=arm.ontime_units.eq(5), final5=arm.effective_units.eq(5),
                                     dual=paired.dual, strict_joint=paired.strict_joint)
                    arms[name] = arm
                    results.append(dict(context, method=name, ontime5=int(arm.ontime5.sum()),
                                        final5=int(arm.final5.sum()), ontime_units=int(arm.ontime_units.sum()),
                                        final_units=int(arm.effective_units.sum()),
                                        failed_h=int(arm.failed_work_h.sum()), wait_h=int(arm.dependency_wait_h.sum()),
                                        recovery_h=int(arm.late_onsite_h.sum()), dual=int(arm.dual.sum())))
                direct, joint = arms["p03_direct_d3"], arms["p02_joint"]
                diff = direct[list(FIELDS)].to_numpy(float) - joint[list(FIELDS)].to_numpy(float)
                limits, event_weighted, groups, events, empty = crossed_interval(
                    direct.observation_cluster.to_numpy(), direct.event_component.to_numpy(), diff, rng, 3000)
                for i, metric in enumerate(FIELDS):
                    intervals.append(dict(context, metric=metric, groups=groups, events=events,
                                          point=diff[:, i].mean(), q025=limits[0, i], q975=limits[1, i],
                                          event_weighted=event_weighted.iloc[i], zero_weight_fraction=empty))
    if not results:
        raise ValueError("No recognized historical role was supplied")
    return pd.DataFrame(results), pd.DataFrame(intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path, help="Author-cleared historical scores as CSV")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    counts, intervals = summarize(pd.read_csv(args.scores))
    args.out.mkdir(parents=True, exist_ok=True)
    counts.to_csv(args.out / "historical_schedule_summary.csv", index=False)
    intervals.to_csv(args.out / "historical_paired_intervals.csv", index=False)


if __name__ == "__main__":
    main()
