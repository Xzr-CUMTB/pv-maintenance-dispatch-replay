"""Run the paper's policy comparisons on prepared, strictly eligible development cases."""
import numpy as np
import pandas as pd

from .accounting import effects, ledger_tables
from .checks import verify
from .controller import run
from .executor import F
from .forecasts import provider
from .opportunity import endpoints, solve
from .weather import prep

HOURS = np.arange(-98, 48)
STRICT = np.r_[0:24, 33:38]
ACTIVE = np.r_[5:19, 32:38]
META = ("case_id", "event", "support", "province", "role", "issue_utc")
POLICIES = (
    ("rule", "rule", "archive", False),
    ("recourse", "recourse", "archive", False),
    ("first_day", "first_day", "archive", False),
    ("scenario", "scenario", "archive", False),
    ("guarded", "guarded", "archive", False),
    ("guarded_dayahead", "guarded", "dayahead", False),
    ("flex_rule", "rule", "archive", True),
    ("flex_recourse", "recourse", "archive", True),
    ("flex_guarded", "guarded", "archive", True),
)


def prepare_case(block):
    if any(block[key].nunique(dropna=False) != 1 for key in META):
        raise ValueError("Each case must have one value for every metadata field")
    meta = {key: block[key].iat[0] for key in META}
    if meta["role"] != "development" or not block["eligible_29h"].eq(True).all():
        raise ValueError("Use only strictly eligible development cases")
    if pd.isna(meta["issue_utc"]) or pd.Timestamp(meta["issue_utc"]).tz_convert("Asia/Shanghai").hour != 0:
        raise ValueError("issue_utc must be local midnight for this replay")
    hour = ((block["utc"] - meta["issue_utc"]).dt.total_seconds() / 3600).to_numpy()
    order = np.argsort(hour)
    if not np.array_equal(hour[order], HOURS):
        raise ValueError("Each case must have one row for every hourly offset from -98 through 47")
    if set(F).issubset(block.columns):
        rows = dict(zip(HOURS, block.iloc[order][list(F)].to_numpy(float)))
    else:
        _, rows, _, holes = prep(block)
        if holes:
            raise ValueError("Required planning and recovery weather is incomplete")
    observed_pm = np.asarray([rows[h][:2] for h in STRICT])
    if not np.isfinite(observed_pm).all() or not (
        (observed_pm[:, 0] >= 0) & (observed_pm[:, 1] >= observed_pm[:, 0])
    ).all():
        raise ValueError("Strict hours need finite, ordered PM2.5 and PM10")
    if not np.isfinite([rows[h][2:6] for h in ACTIVE]).all():
        raise ValueError("Action and recovery hours need complete physical fields")
    return meta, rows


def run_cohort(frame, *, forecasts=None):
    frame = frame.copy()
    for key in ("issue_utc", "utc"):
        frame[key] = pd.to_datetime(frame[key], utc=True)
    if frame.empty or not frame["role"].eq("development").all() or frame.case_id.isna().any():
        raise ValueError("Supply a nonempty table of development cases")
    if forecasts is not None:
        if set(forecasts.case_id) != set(frame.case_id) or not forecasts.role.eq("development").all():
            raise ValueError("Forecasts must cover the same development cases as the environment")

    scores, steps, opportunity, business = [], [], [], []
    for case_id, block in frame.groupby("case_id", sort=True):
        meta, rows = prepare_case(block)
        for label, method, clock, flexible in POLICIES:
            score, ledger = run(rows, HOURS, method, clock, flexible=flexible)
            verify(score, ledger)
            scores.append({**meta, **score, "policy": label})
            for step in ledger:
                step = {key: value for key, value in step.items() if key != "decision"}
                steps.append({**meta, **step, "policy": label})
            if label == "rule":
                rule = score
        frontier = solve(rows).frontier
        possible = endpoints(frontier, rule, minimum_pm25=5.0, minimum_pm10=5.0)
        opportunity.append(dict(meta, domain="dynamic_fixed_recourse", **{
            name: possible[name] for name in ("dual", "practical_dual", "strict_joint")
        }))

        if forecasts is not None:
            entries = forecasts[forecasts.case_id.eq(case_id)]
            nwp = provider(entries, meta["issue_utc"], block.pv_lat.iat[0], block.pv_lon.iat[0], 1)
            for name, callback in (("same_clock_persistence", None), ("archived_gfs_06z", nwp)):
                score, ledger = run(rows, HOURS, "recourse", nwp=callback)
                verify(score, ledger)
                for step in ledger:
                    if step.get("nwp_available"):
                        assert pd.Timestamp(step["nwp_origin"]) <= pd.Timestamp(step["nwp_available"]) <= (
                            meta["issue_utc"] + pd.Timedelta(hours=int(step["action_time"]))
                        )
                business.append(dict(meta, arm=name, **score))

    scores = pd.DataFrame(scores)
    steps = pd.DataFrame(steps)
    categories, trace = ledger_tables(scores, steps)
    tables = effects(scores, categories, trace)
    tables.update(strategy_scores=scores, decision_steps=steps, activity_ledger=categories,
                  dynamic_opportunity=pd.DataFrame(opportunity))
    pairs = tables["paired_days"]
    chance = tables["dynamic_opportunity"].set_index("case_id")
    capture = []
    for method in ("recourse", "guarded"):
        pair = pairs.query("method == @method and reference == 'rule'").set_index("case_id")
        for reached, available in (("dual", "dual"), ("practical_dual_5", "practical_dual"),
                                   ("strict", "strict_joint")):
            can = chance.loc[pair.index, available]
            assert (pair[reached] <= can).all()
            capture.append(dict(method=method, endpoint=reached, available=int(can.sum()),
                                captured=int(pair[reached].sum()), days=len(pair)))
    tables["opportunity_capture"] = pd.DataFrame(capture)

    if business:
        comparison = pd.DataFrame(business)
        columns = ["ontime5", "final5", "ontime_units", "final_units", "wait_h", "failed_h",
                   "late_h", "rest_h", "onsite_h", "right_censored", "pm25_ug", "pm10_ug"]
        left = comparison.query("arm == 'archived_gfs_06z'").set_index("case_id")[columns]
        right = comparison.query("arm == 'same_clock_persistence'").set_index("case_id")[columns]
        tables.update(gfs_policy_scores=comparison,
                      gfs_paired_differences=(left - right).add_prefix("paired_diff_").reset_index())
    return tables
