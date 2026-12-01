"""Exact deterministic exposure opportunities in the guarded hourly action domain.

The opportunity calculation sees both days of realized environment. Its witness
actions are offline schedules, never a deployment rule. A label is dominated
only by another legal schedule with at least as much work at both deadlines
and no larger cumulative dose of either fraction.
"""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .executor import (ALL, BREAK, F, RATES, RECOVERY, STATIC, STOP, TASKS,
                         WAIT, Rules, State, advance, allowed, recover, schedule_row, score)


ARRIVE_WAIT = "arrive_wait"
DOSE_TOLERANCE_UG = 1e-9
RECOVERY_START, RECOVERY_STOP = RECOVERY.start, RECOVERY.stop


@dataclass(frozen=True)
class Schedule:
    ontime_units: int
    final_units: int
    pm25_ug: float
    pm10_ug: float
    actions: tuple
    recovery_actions: tuple


@dataclass(frozen=True)
class Opportunity:
    frontier: tuple
    stats: dict


@dataclass(frozen=True)
class StaticAudit:
    rows: tuple
    common: tuple
    original: tuple


@dataclass(frozen=True)
class _Prefix:
    pm25: int
    pm10: int
    actions: tuple


@dataclass(frozen=True)
class _Terminal:
    ontime: int
    final: int
    pm25: int
    pm10: int
    first: tuple
    late: tuple


def legal_actions(state, hour, rules):
    """Return the common domain, including the observable choice to arrive.

    An unfinished worker already on site cannot discharge the rest of that
    day's horizon by sending a STOP. WAIT occupies a full hour and does not
    reset the work streak. A break is available when actually on site.
    """
    if state.completed == ALL:
        return (STOP,)
    if state.in_site and state.streak >= rules.hours_before_break:
        return (BREAK,)
    tasks = tuple(task for task in TASKS if allowed(task, state, hour))
    if state.in_site:
        return tasks + (WAIT, BREAK)
    arrival = 6 <= hour <= 13 or RECOVERY_START <= hour < RECOVERY_STOP
    return tasks + ((WAIT, ARRIVE_WAIT) if arrival else (WAIT,))


def transition(rows, state, hour, action, weather_delay, rules):
    """Use the frozen physical executor for both planned and audited witnesses."""
    return advance(state, WAIT if action == ARRIVE_WAIT else action, hour,
                   rows[hour - 1 - weather_delay], rows[hour], rules,
                   arrive=action == ARRIVE_WAIT, recovery=hour >= RECOVERY_START)


def _checked_rows(rows, start, stop, delay):
    hours = set(range(start, stop)) | set(RECOVERY)
    required = hours | {h - 1 - delay for h in hours}
    checked = {}
    for h in sorted(required):
        if h not in rows:
            raise ValueError(f"Missing time-aligned environment row at hour {h}")
        row = np.asarray(rows[h], dtype=float)
        if row.shape != (len(F),):
            raise ValueError(f"Unexpected environment shape at hour {h}: {row.shape}")
        if h in hours and not all(isfinite(v) and v >= 0 for v in row[:2]):
            raise ValueError(f"Missing or negative PM concentration at possible exposure hour {h}")
        checked[h] = row
    return checked, hours


class _Doses:
    """Accumulate the frozen executor's IEEE step increments as exact integers.

    Float ratios have power-of-two denominators. A common binary denominator
    avoids order-dependent roundoff during dominance and tie elimination.
    Convert to µg only when serializing a terminal witness.
    """

    def __init__(self, rows, hours, rules):
        if not isfinite(rules.rate_scale) or rules.rate_scale < 0:
            raise ValueError("Invalid breathing-rate scale")
        ratios = {}
        scale = 1
        for h in sorted(hours):
            for activity, rate in RATES.items():
                a, b = [float(v * (rate * rules.rate_scale)).as_integer_ratio() for v in rows[h][:2]]
                ratios[h, activity] = a, b
                scale = max(scale, a[1], b[1])
        self.scale = scale
        self.cost = {k: (a[0] * (scale // a[1]), b[0] * (scale // b[1]))
                     for k, (a, b) in ratios.items()}

    def for_step(self, hour, activity, onsite):
        return self.cost[hour, activity] if onsite else (0, 0)


def _skyline(labels):
    """Two-dose skyline at a fixed state/time or at equal terminal work."""
    lowest_pm10 = None
    front = []
    for label in sorted(labels, key=lambda z: (z.pm25, z.pm10)):
        if lowest_pm10 is None or label.pm10 < lowest_pm10:
            front.append(label)
            lowest_pm10 = label.pm10
    return front


def _expand(active, hour, rows, delay, rules, doses, stats):
    following = defaultdict(list)
    for state, labels in active.items():
        for action in legal_actions(state, hour, rules):
            after, _, activity, onsite = transition(rows, state, hour, action, delay, rules)
            pm25, pm10 = doses.for_step(hour, activity, onsite)
            stats["physical_edges"] += 1
            bucket = following[after]
            stats["labels_extended"] += len(labels)
            bucket.extend(_Prefix(z.pm25 + pm25, z.pm10 + pm10, z.actions + ((hour, action),))
                          for z in labels)
    pruned = {state: _skyline(labels) for state, labels in following.items()}
    stats["max_labels_per_state"] = max(stats["max_labels_per_state"],
                                        max((len(labels) for labels in pruned.values()), default=0))
    stats["peak_active_states"] = max(stats["peak_active_states"], len(pruned))
    return pruned


def _fixed_recovery(state, rows, delay, rules, doses):
    ledger = []
    final = recover(ledger, state, rows, delay, rules)
    pm25 = pm10 = 0
    for row in ledger:
        a, b = doses.for_step(row["hour"], row["activity"], row["onsite"])
        pm25 += a
        pm10 += b
    scheduled = tuple((r["hour"], r["proposed_action"]) for r in ledger)
    return final, _Prefix(pm25, pm10, scheduled)


def _terminal_skyline(candidates):
    groups = defaultdict(list)
    for label in candidates:
        groups[label.ontime, label.final].append(label)
    per_work = {k: _skyline(v) for k, v in groups.items()}
    front = []
    for (ontime, final), labels in sorted(per_work.items(), reverse=True):
        better_work = _skyline(label for (on, fin), other in per_work.items()
                               if on >= ontime and fin >= final and (on, fin) != (ontime, final)
                               for label in other)
        keys = [label.pm25 for label in better_work]
        for label in labels:
            index = bisect_right(keys, label.pm25) - 1
            if index < 0 or better_work[index].pm10 > label.pm10:
                front.append(label)
    return front


def solve(rows, weather_delay=0, rules=Rules(), *, flexible=False,
          start=6, stop=19, initial=State()):
    """Enumerate the exact nondominated outcome set and retain schedule witnesses.

    At each (time, physical state), two-dose dominance is safe because identical
    states have identical continuations. Work counts join the terminal
    dominance test after recovery. Optional flexible recovery uses the same
    actions in hours 33–37 with a fresh day streak and no invented arrivals.
    """
    if not 6 <= start < stop <= 19 or weather_delay < 0:
        raise ValueError("Unrecognized scheduling clock")
    checked, hours = _checked_rows(rows, start, stop, weather_delay)
    doses = _Doses(checked, hours, rules)
    stats = dict(exact=True, recovery_domain="flexible" if flexible else "fixed",
                 physical_edges=0, labels_extended=0, peak_active_states=1, max_labels_per_state=1,
                 pm_inversion_hours=sum(bool(checked[h][0] > checked[h][1]) for h in hours))
    active = {initial: [_Prefix(0, 0, ())]}
    for hour in range(start, stop):
        active = _expand(active, hour, checked, weather_delay, rules, doses, stats)

    terminal = []
    continuations = {}
    for state, labels in active.items():
        ontime = state.units
        fresh = State(completed=state.completed)
        if fresh not in continuations:
            if flexible:
                late = {fresh: [_Prefix(0, 0, ())]}
                for hour in RECOVERY:
                    late = _expand(late, hour, checked, weather_delay, rules, doses, stats)
            else:
                final, label = _fixed_recovery(state, checked, weather_delay, rules, doses)
                late = {final: [label]}
            continuations[fresh] = late
        for final, suffixes in continuations[fresh].items():
            terminal.extend(_Terminal(ontime, final.units, prefix.pm25 + suffix.pm25,
                                      prefix.pm10 + suffix.pm10, prefix.actions, suffix.actions)
                            for prefix in labels for suffix in suffixes)

    front = tuple(Schedule(z.ontime, z.final, z.pm25 / doses.scale, z.pm10 / doses.scale, z.first, z.late)
                  for z in _terminal_skyline(terminal))
    stats.update(terminal_candidates=len(terminal), frontier_labels=len(front))
    return Opportunity(front, stats)


def _comparator_values(comparator):
    names = ("ontime_units", "final_units", "pm25_ug", "pm10_ug")
    if isinstance(comparator, Schedule):
        return tuple(getattr(comparator, name) for name in names)
    return tuple(comparator[name] for name in names)


def endpoints(frontier, comparator, *, minimum_pm25=10.0, minimum_pm10=10.0,
              tail_pm25=None, tail_pm10=None):
    """Check each endpoint against an entire feasible frontier.

    Same-work endpoints require both schedules to finish all five units and
    the candidate to complete at least the comparator's on-time units. Tail
    bounds are externally supplied absolute thresholds; absent bounds stay
    unspecified. Every True endpoint includes a single schedule witness.
    """
    ontime, final, ref25, ref10 = _comparator_values(comparator)
    if not all(isfinite(v) and v >= 0 for v in (ref25, ref10, minimum_pm25, minimum_pm10)):
        raise ValueError("Comparator doses and minimum practical improvements must be finite and nonnegative")
    for limit in (tail_pm25, tail_pm10):
        if limit is not None and (not isfinite(limit) or limit < 0):
            raise ValueError("A tail limit must be a finite nonnegative absolute dose")

    names = ("ontime5", "final5", "same_work", "dual", "strict_joint", "practical_dual",
             "pm25_improvement", "pm10_improvement", "pm25_tail_below_limit", "pm10_tail_below_limit")
    flags = dict.fromkeys(names, False)
    if tail_pm25 is None:
        flags["pm25_tail_below_limit"] = None
    if tail_pm10 is None:
        flags["pm10_tail_below_limit"] = None
    witnesses = {}
    tol = DOSE_TOLERANCE_UG
    for label in frontier:
        shared = label.final_units == final == len(TASKS) and label.ontime_units >= ontime
        d25, d10 = ref25 - label.pm25_ug, ref10 - label.pm10_ug
        dual = shared and d25 > tol and d10 > tol
        success = {
            "ontime5": label.ontime_units == len(TASKS),
            "final5": label.final_units == len(TASKS),
            "same_work": shared,
            "dual": dual,
            "strict_joint": dual and label.ontime_units == len(TASKS),
            "practical_dual": dual and d25 >= minimum_pm25 - tol and d10 >= minimum_pm10 - tol,
            "pm25_improvement": shared and d25 > tol,
            "pm10_improvement": shared and d10 > tol,
            "pm25_tail_below_limit": shared and tail_pm25 is not None and label.pm25_ug < tail_pm25 - tol,
            "pm10_tail_below_limit": shared and tail_pm10 is not None and label.pm10_ug < tail_pm10 - tol,
        }
        for key, passed in success.items():
            if passed and not flags[key]:
                flags[key] = True
                witnesses[key] = label
    return {**flags, "witnesses": witnesses}


def _original_static(rows, delay, rules, start, sequence):
    state = State()
    ledger = []
    trace = {}
    for hour, task in enumerate(sequence, start):
        state = schedule_row(ledger, state, hour, task, rows, delay, rules, arrive=True)
        trace[hour] = state, ledger[-1]["activity"], ledger[-1]["onsite"]
    ontime = state.units
    state = recover(ledger, state, rows, delay, rules)
    res = score(ledger, ontime, state.units)
    label = Schedule(ontime, state.units, res["pm25_ug"], res["pm10_ug"],
                     tuple(enumerate(sequence, start)),
                     tuple((r["hour"], r["proposed_action"]) for r in ledger if r["hour"] >= RECOVERY_START))
    return label, trace


def _path_for_static(rows, delay, rules, start, sequence, trace, repair):
    state = State()
    steps = []
    for hour in range(6, 19):
        legal = legal_actions(state, hour, rules)
        scheduled = hour in trace
        if scheduled:
            intended = sequence[hour - start]
        elif state.completed == ALL:
            intended = STOP
        else:
            intended = WAIT
        if repair:
            if intended not in legal:
                if legal == (BREAK,) or legal == (STOP,):
                    intended = legal[0]
                else:
                    intended = ARRIVE_WAIT if scheduled and not state.in_site else WAIT
            if scheduled and intended == WAIT and not state.in_site:
                intended = ARRIVE_WAIT
            after, _, activity, site = transition(rows, state, hour, intended, delay, rules)
        else:
            expected = trace[hour] if scheduled else (state, STOP, False)
            preferred = [intended] if intended in legal else []
            trials = preferred + [a for a in legal if a not in preferred]
            for intended in trials:
                after, _, activity, site = transition(rows, state, hour, intended, delay, rules)
                if (after, activity, site) == expected:
                    break
            else:
                cause = "incomplete_nominal_end" if hour >= start + len(sequence) and state.in_site else "guarded_action_difference"
                return None, cause
        steps.append((hour, intended))
        state = after
    return tuple(steps), "member"


def replay_witness(rows, schedule, weather_delay=0, rules=Rules(), *, flexible=False, initial=State()):
    """Independently replay one returned witness through the frozen executor."""
    if not schedule.actions:
        raise ValueError("The first-day witness must declare its full clock")
    start, stop = schedule.actions[0][0], schedule.actions[-1][0] + 1
    if not 6 <= start < stop <= 19 or tuple(h for h, _ in schedule.actions) != tuple(range(start, stop)):
        raise ValueError("The witness clock has a duplicate, gap, or invalid first-day hour")
    if flexible and tuple(h for h, _ in schedule.recovery_actions) != tuple(RECOVERY):
        raise ValueError("The flexible recovery witness must declare all reserved hours")
    checked, _ = _checked_rows(rows, start, stop, weather_delay)
    ledger = []
    state = initial

    def play(actions, state):
        for hour, action in actions:
            if action not in legal_actions(state, hour, rules):
                raise ValueError(f"Not a member of the dynamic action domain at hour {hour}: {action}")
            task = WAIT if action == ARRIVE_WAIT else action
            state = schedule_row(ledger, state, hour, task, checked, weather_delay, rules,
                                 arrive=action == ARRIVE_WAIT, recovery=hour >= RECOVERY_START)
            ledger[-1]["proposed_action"] = action
        return state

    state = play(schedule.actions, state)
    ontime = state.units
    if flexible:
        state = play(schedule.recovery_actions, State(completed=state.completed))
    else:
        state = recover(ledger, state, checked, weather_delay, rules)
        obtained = tuple((r["hour"], r["proposed_action"]) for r in ledger if r["hour"] >= RECOVERY_START)
        if schedule.recovery_actions and schedule.recovery_actions != obtained:
            raise ValueError("The witness recovery does not match the frozen recovery slots")
    return score(ledger, ontime, state.units), ledger


def _dominates_score(candidate, other):
    tol = DOSE_TOLERANCE_UG
    return (candidate.ontime_units >= other.ontime_units and candidate.final_units >= other.final_units
            and candidate.pm25_ug <= other.pm25_ug + tol and candidate.pm10_ug <= other.pm10_ug + tol)


def audit_static(rows, weather_delay=0, rules=Rules(), *, frontier=None):
    """Audit all 64 original guarded paths and rebuild a true dynamic subset.

    A legacy path may end its nominal attendance before the dynamic horizon
    while unfinished. Its rebuilt counterpart retains the frozen template's
    task requests, obeys the common break guard and attends through hour 18
    if still unfinished. It becomes a separate, explicitly shared comparator.
    """
    checked, _ = _checked_rows(rows, 6, 19, weather_delay)
    metadata, originals, common = [], [], []
    for name, (start, sequence) in STATIC.items():
        base, trace = _original_static(checked, weather_delay, rules, start, sequence)
        path, cause = _path_for_static(checked, weather_delay, rules, start, sequence, trace, repair=False)
        if path is not None:
            shadow, _ = replay_witness(checked, Schedule(0, 0, 0, 0, path, ()), weather_delay, rules)
            original_values = np.asarray(_comparator_values(base), dtype=float)
            proved = np.allclose(_comparator_values(shadow), original_values, rtol=0, atol=DOSE_TOLERANCE_UG)
            if not proved:
                raise AssertionError(f"Static membership trace did not reproduce scores for {name}")
        repaired, _ = _path_for_static(checked, weather_delay, rules, start, sequence, trace, repair=True)
        tally, ledger = replay_witness(checked, Schedule(0, 0, 0, 0, repaired, ()), weather_delay, rules)
        late = tuple((r["hour"], r["proposed_action"]) for r in ledger if r["hour"] >= RECOVERY_START)
        matched = Schedule(*_comparator_values(tally), repaired, late)
        covered = None if frontier is None else any(_dominates_score(z, matched) for z in frontier)
        if covered is False:
            raise AssertionError(f"Dynamic frontier failed to cover shared template {name}")
        metadata.append(dict(plan_id=name, original_trace_member=path is not None, membership_reason=cause,
                             shared_trace_member=True, shared_covered_by_frontier=covered,
                             original_ontime_units=base.ontime_units, original_final_units=base.final_units,
                             shared_ontime_units=matched.ontime_units, shared_final_units=matched.final_units,
                             pm25_shared_minus_original_ug=matched.pm25_ug - base.pm25_ug,
                             pm10_shared_minus_original_ug=matched.pm10_ug - base.pm10_ug))
        originals.append(base)
        common.append(matched)
    return StaticAudit(tuple(metadata), tuple(common), tuple(originals))
