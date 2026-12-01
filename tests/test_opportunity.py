"""Software fixtures for exact day/recovery opportunity enumeration."""

from dataclasses import replace
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).absolute().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pv_dispatch.executor import ALL, BREAK, F, RATES, STATIC, STOP, TASKS, WAIT, Rules, State, advance, allowed, recover, replay
from pv_dispatch.opportunity import ARRIVE_WAIT, Schedule, audit_static, endpoints, legal_actions, replay_witness, solve, transition


def fixture(*, daylight=True):
    return {h: np.array([2. + (h * 7) % 17, 4. + (h * 7) % 17 + (h * 11) % 43,
                         700.0 if daylight or h >= 32 else 550.0, 25.0, 20.0, 2.0, 800.0])
            for h in range(48)}


def compact(label):
    return label.ontime_units, label.final_units, round(label.pm25_ug, 9), round(label.pm10_ug, 9)


def exhaustive(rows, start, stop, rules):
    """Enumerate all action tuples first and visit each path without state pruning."""
    all_outcomes = set()
    for attempted in product((*TASKS, WAIT, BREAK, STOP, ARRIVE_WAIT), repeat=stop - start):
        state = State()
        values = [0.0, 0.0]
        for h, action in enumerate(attempted, start):
            if state.completed == ALL:
                legal = action == STOP
            elif state.in_site and state.streak >= rules.hours_before_break:
                legal = action == BREAK
            elif action in TASKS:
                legal = allowed(action, state, h)
            else:
                legal = (action == WAIT or action == BREAK and state.in_site
                         or action == ARRIVE_WAIT and not state.in_site and 6 <= h <= 13)
            if not legal:
                break
            proposal = WAIT if action == ARRIVE_WAIT else action
            state, _, act, onsite = advance(state, proposal, h, rows[h-1], rows[h], rules, arrive=action == ARRIVE_WAIT)
            if onsite:
                for i in (0, 1):
                    values[i] += rows[h][i] * (RATES[act] * rules.rate_scale)
        else:
            ontime = state.units
            late = []
            recovered = recover(late, state, rows, 0, rules)
            total25 = values[0] + sum(step["pm25_ug"] for step in late)
            total10 = values[1] + sum(step["pm10_ug"] for step in late)
            all_outcomes.add((ontime, recovered.units, round(total25, 9), round(total10, 9)))

    def dominates(a, b):
        return a[:2] != b[:2] and a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3] or (
            a[:2] == b[:2] and a[2] <= b[2] and a[3] <= b[3] and a[2:] != b[2:])

    return {a for a in all_outcomes if not any(dominates(b, a) for b in all_outcomes)}


class ExactOpportunityTests(unittest.TestCase):
    def test_short_dp_matches_independent_exhaustive_labels(self):
        for daylight in (True, False):
            base = fixture(daylight=daylight)
            for rules in (Rules(), Rules(hours_before_break=2, rate_scale=1.15)):
                with self.subTest(daylight=daylight, rules=rules):
                    expected = exhaustive(base, 6, 10, rules)
                    actual = solve(base, rules=rules, stop=10)
                    self.assertEqual({compact(x) for x in actual.frontier}, expected)
                    self.assertGreater(actual.stats["physical_edges"], 0)
                    for label in actual.frontier:
                        value, ledger = replay_witness(base, label, rules=rules)
                        self.assertEqual(value["ontime_units"], label.ontime_units)
                        self.assertEqual(value["final_units"], label.final_units)
                        for k in ("pm25_ug", "pm10_ug"):
                            self.assertAlmostEqual(value[k], getattr(label, k), places=9)
                            self.assertAlmostEqual(value[k], sum(step[k] for step in ledger), places=9)

    def test_individual_improvements_do_not_form_an_unattainable_joint_claim(self):
        options = (Schedule(5, 5, 100., 30., (), ()), Schedule(4, 5, 70., 45., (), ()))
        reference = Schedule(4, 5, 80., 40., (), ())
        result = endpoints(options, reference, tail_pm25=75.0, tail_pm10=35.0)
        self.assertTrue(result["ontime5"])
        self.assertTrue(result["final5"])
        self.assertTrue(result["pm25_improvement"])
        self.assertTrue(result["pm10_improvement"])
        self.assertTrue(result["pm25_tail_below_limit"])
        self.assertTrue(result["pm10_tail_below_limit"])
        self.assertNotEqual(result["witnesses"]["pm25_improvement"], result["witnesses"]["pm10_improvement"])
        self.assertFalse(result["dual"])
        self.assertFalse(result["strict_joint"])
        self.assertFalse(result["practical_dual"])

    def test_nondominated_nonlex_plan_can_improve_both_doses(self):
        lex = Schedule(5, 5, 100., 25., (), ())
        dual = Schedule(4, 5, 70., 34., (), ())
        reference = Schedule(4, 5, 80., 45., (), ())
        result = endpoints((lex, dual), reference, minimum_pm25=10., minimum_pm10=10.)
        self.assertTrue(result["dual"])
        self.assertTrue(result["practical_dual"])
        self.assertFalse(result["strict_joint"])
        self.assertIs(result["witnesses"]["dual"], dual)
        self.assertIsNone(result["pm25_tail_below_limit"])

    def test_static_trace_subset_requires_common_attendance(self):
        for daylight in (True, False):
            actual = fixture(daylight=daylight)
            front = solve(actual).frontier
            audit = audit_static(actual, frontier=front)
            self.assertEqual(len(audit.rows), 64)
            self.assertTrue(all(r["shared_trace_member"] and r["shared_covered_by_frontier"] for r in audit.rows))
            count = sum(r["original_trace_member"] for r in audit.rows)
            self.assertEqual(count, 64 if daylight else 8)
            for name, score in zip(STATIC, audit.original):
                frozen, _ = replay(actual, np.arange(48), "static/dayahead", static_id=name)
                for key in ("ontime_units", "final_units", "pm25_ug", "pm10_ug"):
                    self.assertEqual(getattr(score, key), frozen[key])
            if not daylight:
                self.assertTrue(any(r["membership_reason"] == "incomplete_nominal_end" for r in audit.rows))
                self.assertTrue(any(r["pm25_shared_minus_original_ug"] > 0 for r in audit.rows))

    def test_waiting_does_not_reset_break_and_shift_can_fail_recovery(self):
        rows = fixture()
        state = State(completed=3, streak=3, in_site=True)
        after, _, _, _ = transition(rows, state, 10, WAIT, 0, Rules())
        self.assertEqual(after.streak, 3)
        self.assertEqual(legal_actions(replace(after, streak=4), 11, Rules()), (BREAK,))
        self.assertNotIn(STOP, legal_actions(after, 11, Rules()))
        self.assertIn(ARRIVE_WAIT, legal_actions(State(), 10, Rules()))
        self.assertNotIn(ARRIVE_WAIT, legal_actions(State(), 14, Rules()))
        for hour in range(5, 19):
            rows[hour][F["wbgt_c"]] = 45.
        only_recovery = solve(rows)
        self.assertLess(max(label.final_units for label in only_recovery.frontier), 5)

    def test_flexible_recovery_witness_and_clock_guards(self):
        rows = fixture(daylight=False)
        flexible = solve(rows, flexible=True)
        self.assertEqual(flexible.stats["recovery_domain"], "flexible")
        for label in flexible.frontier:
            result, ledger = replay_witness(rows, label, flexible=True)
            self.assertEqual(result["final_units"], label.final_units)
            self.assertEqual([r["hour"] for r in ledger][-5:], [33, 34, 35, 36, 37])
        duplicated = replace(flexible.frontier[0], actions=((6, WAIT), (6, WAIT)))
        with self.assertRaisesRegex(ValueError, "duplicate, gap"):
            replay_witness(rows, duplicated, flexible=True)

    def test_missing_pm_is_unscorable_and_inversion_is_explicit(self):
        changed = fixture()
        changed[6][0] = np.nan
        with self.assertRaisesRegex(ValueError, "Missing or negative PM"):
            solve(changed)
        changed[6][0] = changed[6][1] + 1
        self.assertEqual(solve(changed).stats["pm_inversion_hours"], 1)
        changed[7][F["poa_wm2"]] = np.nan
        after, outcome, _, onsite = transition(changed, State(completed=3), 8, "ir_1", 0, Rules())
        self.assertEqual((after.completed, outcome, onsite), (3, "gate_unknown", True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
