"""Account for worker-hours and both exposure fractions without overlapping activity totals."""
import numpy as np
import pandas as pd

PARTICLES=("pm25_ug","pm10_ug")
COMPARISONS=(
    ("recourse","rule","same_archival_information_and_fixed_recovery"),
    ("guarded","rule","same_archival_information_and_fixed_recovery"),
    ("recourse","first_day","fixed_recovery_planning_ablation"),
    ("scenario","recourse","joint_stress_branch_ablation"),
    ("guarded","recourse","guard_vs_strong_mpc"),
    ("flex_recourse","flex_rule","same_flexible_recovery"),
    ("flex_guarded","flex_rule","same_flexible_recovery"),
    ("flex_recourse","recourse","changed_recovery_domain"),
)


def classify(ledger):
    k=ledger.outcome
    w=ledger.activity.eq("wait")
    rest=ledger.activity.eq("rest")
    groups=[~ledger.onsite,k.eq("complete"),k.str.startswith("fail_"),
            w&k.eq("dependency"),w&k.eq("gate_heat"),w&k.str.startswith("gate_"),
            w&k.eq("planned_wait"),w,rest&k.eq("mandatory_rest"),rest]
    labels=["offsite","success","failure","dependency_wait","heat_screen_wait","other_screen_wait",
            "planned_wait","other_wait","mandatory_rest","scheduled_rest"]
    result=ledger.assign(phase=np.where(ledger.hour.ge(24),"recovery","on_time"),
                         category=np.select(groups,labels,default="unknown"),
                         worker_h=ledger.onsite.astype(int),elapsed_h=1)
    assert not result.category.eq("unknown").any()
    return result


def tail(values):
    x=np.asarray(values,dtype=float)
    p90,p95=np.quantile(x,[.90,.95])
    return dict(mean=x.mean(),median=np.median(x),p90=p90,p95=p95,
                tail_mean_ge_p95=x[x>=p95].mean(),tail_n=int((x>=p95).sum()))


def ledger_tables(scores,seq):
    k=["case_id","event","support","province","policy"]
    terms={"worker_h":"sum","elapsed_h":"sum",**dict.fromkeys(PARTICLES,"sum")}
    agg=classify(seq)
    a=agg.groupby([*k,"phase","category"],sort=True).agg(terms).reset_index()
    checked=a.groupby(["case_id","policy"])[["worker_h",*PARTICLES]].sum()
    expected=scores.set_index(["case_id","policy"])[["onsite_h",*PARTICLES]].sort_index()
    np.testing.assert_allclose(checked,expected,atol=1e-8)
    success=agg[agg.category.eq("success")].groupby(["case_id","policy"]).size()
    before=agg[agg.category.eq("success")&agg.phase.eq("on_time")].groupby(["case_id","policy"]).size()
    key=scores.set_index(["case_id","policy"])
    assert success.reindex(key.index,fill_value=0).eq(key.final_units).all()
    assert before.reindex(key.index,fill_value=0).eq(key.ontime_units).all()
    assert np.allclose(agg.groupby(["case_id","policy"]).state_after.last().map(
        lambda n: bin(int(n)).count("1")).sort_index(),expected.join(key["final_units"]).final_units)
    assert (key.unresolved_units==key.task_demand-key.final_units).all()
    return a,agg


def effects(scores,levels,trace):
    key=scores.set_index(["policy","case_id"]).sort_index()
    numbers=[*PARTICLES,"ontime_units","final_units","ontime5","final5","wait_h","failed_h",
             "rest_h","late_h","onsite_h","right_censored","unresolved_units"]
    summaries=[]; contrast=[]; groups=[]; tails=[]; doses=[]; sensitivity=[]
    for method,ref,domain in COMPARISONS:
        if method not in key.index.levels[0] or ref not in key.index.levels[0]:
            continue
        a,b=key.loc[method],key.loc[ref]
        assert a.index.equals(b.index) and a.task_demand.eq(b.task_demand).all()
        p=a[numbers]-b[numbers]
        p=p.join(a[["event","support","province"]])
        p["complete_same_or_better"]=a.final5.eq(1)&b.final5.eq(1)&a.ontime_units.ge(b.ontime_units)
        p["exact_work_match"]=a.final_units.eq(b.final_units)&a.ontime_units.eq(b.ontime_units)
        p["dual"]=p.complete_same_or_better&p[list(PARTICLES)].lt(-1e-9).all(axis=1)
        p["strict"]=p.dual&a.ontime5.eq(1)
        p["both_higher"]=p[list(PARTICLES)].gt(1e-9).all(axis=1)
        for threshold in (5,10):
            p[f"practical_dual_{threshold}"]=p.complete_same_or_better&p[list(PARTICLES)].le(-threshold+1e-9).all(axis=1)
        for v in PARTICLES:
            p[v+"_relative"]=p[v].div(b[v].where(b[v]>0))
        fields=dict(method=method,reference=ref,domain=domain)
        contrast.append(p.reset_index().assign(**fields))
        levels_m=levels[levels.policy.eq(method)]
        levels_r=levels[levels.policy.eq(ref)]
        for name,index in (("all",p.index),("complete_same_or_better",p.index[p.complete_same_or_better]),
                           ("exact_work_match",p.index[p.exact_work_match])):
            if len(index)==0:
                continue
            z=p.loc[index]
            ids=dict(fields,scope=name,n=len(z),events=z.event.nunique(),supports=z.support.nunique())
            summaries.append(dict(ids,**{col:z[col].sum() for col in (*numbers[2:],"dual","strict","both_higher",
                           "practical_dual_5","practical_dual_10")},
                           pm25_mean_diff=z.pm25_ug.mean(),pm10_mean_diff=z.pm10_ug.mean(),
                           pm25_ratio=a.loc[index,"pm25_ug"].sum()/b.loc[index,"pm25_ug"].sum(),
                           pm10_ratio=a.loc[index,"pm10_ug"].sum()/b.loc[index,"pm10_ug"].sum()))
            for v in PARTICLES:
                for scope,values in (("paired_difference",z[v]),("absolute_candidate",a.loc[index,v]),
                                     ("absolute_reference",b.loc[index,v])):
                    tails.append(dict(ids,scope_type=scope,particle=v,**tail(values)))
            ar=levels_m[levels_m.case_id.isin(index)].groupby(["phase","category"])[["worker_h",*PARTICLES]].sum()
            br=levels_r[levels_r.case_id.isin(index)].groupby(["phase","category"])[["worker_h",*PARTICLES]].sum()
            parts=ar.subtract(br,fill_value=0)
            np.testing.assert_allclose(parts[list(PARTICLES)].sum(),z[list(PARTICLES)].sum(),atol=1e-8)
            for (phase,cat),line in parts.iterrows():
                doses.append(dict(ids,phase=phase,category=cat,**{f"{c}_difference":line[c] for c in line.index}))
        for axis in ("event","support","province"):
            for tag,z in p.groupby(axis):
                groups.append(dict(fields,axis=axis,group=tag,n=len(z),pm25_mean_diff=z.pm25_ug.mean(),
                                   pm10_mean_diff=z.pm10_ug.mean(),wait_h_difference=z.wait_h.sum(),work_harmed=int(
                                      (z.ontime_units.lt(0)|z.final_units.lt(0)).sum())))
        if method=="recourse" and ref=="rule":
            common=trace[trace.policy.isin([method,ref])]
            for s,ambient_factor,effort_factor in (("default",1,1),("active_ventilation_x1.3",1,1.3),
                                                  ("uniform_penetration_0.5",.5,1)):
                rate=np.where(common.category.isin(["success","failure"]),effort_factor,1)*ambient_factor
                d=common.assign(**{v:common[v]*rate for v in PARTICLES}).groupby(["policy","case_id"])[list(PARTICLES)].sum()
                outcome=d.loc[method]-d.loc[ref]
                sensitivity.append(dict(scenario=s,n=len(outcome),pm25_mean_diff=outcome.pm25_ug.mean(),
                                        pm10_mean_diff=outcome.pm10_ug.mean(),evidence="multipliers, not PPE efficacy measurements"))
    return dict(pair_summary=pd.DataFrame(summaries),paired_days=pd.concat(contrast,ignore_index=True),
                group_effects=pd.DataFrame(groups),tail_risk=pd.DataFrame(tails),activity_dose_diff=pd.DataFrame(doses),
                dose_parameter_sensitivity=pd.DataFrame(sensitivity))
