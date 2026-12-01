"""Hand-computed small examples and causal properties. Synthetic test fixtures only."""
import unittest
import numpy as np

from pv_dispatch.controller import (BREAK, F, WAIT, Rules, State, action_domain, forecast_clock, physical_action,
                    plan, pm_clock, policy_rollout, predicted_recovery, run, simple)


def sample(poa=700., pm=20.):
    return np.array([pm,2*pm,poa,35.,24.,2.,700.])


def path(poa=700.):
    return {h:sample(poa) for h in range(-98,48)}


class RecourseTest(unittest.TestCase):
    def test_recovery_changes_predicted_value(self):
        only_record=State(15,0,True,False)
        rows=path()
        rows[18][F["wbgt_c"]]=42
        no=plan(only_record,18,(rows,),(1.,),sample(),use_recourse=False)
        yes=plan(only_record,18,(rows,),(1.,),sample(),use_recourse=True)
        self.assertEqual((no.forecast["final_units"],yes.forecast["final_units"]),(4.,5.))
        self.assertEqual(yes.forecast["late_h"],1.)
        rows[37][F["wbgt_c"]]=45
        miss=plan(only_record,18,(rows,),(1.,),sample(),use_recourse=True)
        self.assertEqual(miss.forecast["final_units"],4.)

    def test_actual_branch_same_current_action(self):
        # IR2 before deadline, all predecessors complete. In one scenario IR2
        # fails at execution; on the following day the failed branch repairs it.
        ready=State(7,0,True,False)
        high,low=path(),path()
        low[18]=sample(450)
        d=plan(ready,18,(high,low),(.5,.5),sample(),use_recourse=True)
        self.assertIn(d.action,action_domain(ready,18,Rules()))
        self.assertGreater(d.observed_partitions,0)
        self.assertEqual(d.forecast["p_final5"],1.)
        # An offline scenario-by-scenario choice can offer distinct actions.
        self.assertEqual(physical_action(ready,"ir_2",18,sample(),low[18],Rules())[0].completed,7)
        self.assertEqual(physical_action(ready,"ir_2",18,sample(),high[18],Rules())[0].completed,15)

    def test_poisoning_only_future_cannot_change_current_forecast(self):
        a,b=path(),path()
        for k in range(10,48):
            b[k][[0,1,2,4,5]]=400
        idx=np.arange(-98,48)
        for mode in ("archive","dayahead","lag_0","lag_1","lag_3"):
            x=forecast_clock(a,idx,10,mode,0)
            y=forecast_clock(b,idx,10,mode,0)
            for k in x:
                np.testing.assert_equal(x[k],y[k])

    def test_report_date_is_interval_end(self):
        self.assertEqual(pm_clock(22,"archive"),27)
        self.assertEqual(pm_clock(23,"archive"),51)
        self.assertEqual([pm_clock(23,f"lag_{i}") for i in (0,1,3)],[24,25,27])

    def test_dependency_rest_and_unknown(self):
        fresh=State()
        self.assertNotIn("ir_1",action_domain(fresh,8,Rules()))
        self.assertEqual(action_domain(State(15,4,True),16,Rules()),(BREAK,))
        past=sample()
        past[F["poa_wm2"]]=np.nan
        res=physical_action(State(3,0,True),"ir_1",9,past,sample(),Rules())
        self.assertEqual((res[0].completed,res[1],res[2]),(3,"gate_unknown",WAIT))

    def test_unit_conservation(self):
        a=path()
        outcome,trajectory=run(a,np.arange(-98,48),"recourse")
        self.assertEqual(outcome["final_units"],5)
        self.assertEqual(outcome["pm25_ug"],sum(r["pm25_ug"] for r in trajectory))
        self.assertEqual(outcome["pm10_ug"],2*outcome["pm25_ug"])

    def test_common_flexible_recovery_recaptures_later_window(self):
        rows=path()
        rows[34][F["poa_wm2"]]=450.
        rows[35][F["poa_wm2"]]=450.
        state=State(3)
        fixed=predicted_recovery(state,rows,0,Rules())
        flexible=predicted_recovery(state,rows,0,Rules(),flexible=True)
        self.assertGreaterEqual(flexible[1],fixed[1])

    def test_reference_cannot_use_next_interval_before_arrival(self):
        high,low=path(),path()
        low[34]=sample(300.)
        low[34][F["wind_ms"]]=9.
        calls=[]

        def record(state,hour,signal,rules):
            calls.append((hour,float(signal[F["poa_wm2"]])))
            return simple(state,hour,signal,rules)

        policy_rollout(State(3),range(34,36),(high,low),(0,1),0,Rules(),record)
        self.assertEqual(calls.count((34,700.)),1)
        self.assertEqual(sorted(v for h,v in calls if h==35),[300.,700.])


if __name__=="__main__":
    unittest.main(verbosity=2)
