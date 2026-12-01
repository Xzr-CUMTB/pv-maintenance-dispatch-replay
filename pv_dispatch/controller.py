"""Hourly recourse planner with a common action and observed-outcome scenario tree."""
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import numpy as np

from .executor import (ALL, BREAK, F, RATES, RECOVERY, STOP, TASKS, WAIT, Rules, State, actions, advance,
                     environmental, observed_at, recover, schedule_row, score)

FIELDS=("p_final5","final_units","ontime_units","p_ontime5","wait_h","late_h","failed_h",
        "pm25_ug","pm10_ug","onsite_h")
BASE_WEIGHT=(.25,.5,.25)
MIN_DUAL_UG=5.
ARRIVE="arrive_wait"


def summary(report):
    return np.array([report["final5"],report["final_units"],report["ontime_units"],report["ontime5"],
                     report["wait_h"],report["late_h"],report["failed_h"],report["pm25_ug"],
                     report["pm10_ug"],report["onsite_h"]],dtype=float)


def penalties(row,result,rules):
    _,reason,act,occupied=result
    out=np.zeros(len(FIELDS))
    if occupied:
        pm=np.nan_to_num(row[:2],nan=500.)
        out[4]=act==WAIT
        out[6]=reason.startswith("fail_")
        out[7:9]=pm*(RATES[act]*rules.rate_scale)
        out[9]=1
    return out


def objective(x, recourse=True):
    if recourse:
        return (-x[0],-x[1],-x[2],-x[3],x[5],x[8],x[7],x[4],x[6],x[9])
    return (-x[2],-x[3],x[6],x[8],x[7],x[4],x[9])


def action_domain(state,h,rules):
    proposed=actions(state,h,state.in_site and state.streak>=rules.hours_before_break)
    if proposed in ((STOP,),(BREAK,)):
        return proposed
    if state.in_site:
        return (*proposed,BREAK)
    return (*proposed,ARRIVE) if h<=13 or h in RECOVERY else proposed


def physical_action(state,a,h,seen,reality,rules):
    return advance(state,WAIT if a==ARRIVE else a,h,seen,reality,rules,arrive=a==ARRIVE,recovery=h in RECOVERY)


def flexible_recover(log,state,rows,delay,rules):
    after=replace(state,streak=0,rested=False,in_site=False)
    for h in RECOVERY:
        if after.completed==ALL:
            break
        task=simple(after,h,observed_at(rows,h,delay),rules)
        after=schedule_row(log,after,h,task,rows,delay,rules,recovery=True,origin=h)
    return after


def predicted_recovery(state,rows,delay,rules,flexible=False):
    log=[]
    mode=flexible_recover if flexible else recover
    final=mode(log,state,rows,delay,rules)
    report=score(log,state.units,final.units)
    for i,field in enumerate(("pm25_ug","pm10_ug")):
        if not np.isfinite(report[field]):
            report[field]=sum(r[field] if np.isfinite(r[field]) else 500*r["rate_m3_h"] for r in log)
    return summary(report)


def simple(state,h,seen,rules):
    candidates=action_domain(state,h,rules)
    if candidates in ((STOP,),(BREAK,)):
        return candidates[0]
    ready=[k for k in candidates if k in TASKS and environmental(k,seen,rules)=="pass"]
    return ready[0] if ready else WAIT


def forecast_clock(rows,indices,hour,mode,delay):
    """One-hour region-product information scenario; consequences use a separate executor."""
    origin=0 if mode=="dayahead" else hour
    oldest=int(indices.min())
    empty=np.full(len(F),np.nan)
    last=rows.get(origin-1-delay,empty)
    concentration=np.full(2,np.nan)
    for k in range(origin-1,oldest-1,-1):
        if pm_clock(k,mode)<=origin and np.isfinite(rows[k][:2]).all():
            concentration=rows[k][:2].copy()
            break
    out={}
    for h in range(hour-1-delay,48):
        candidate=h-24
        while candidate+1+delay>origin:
            candidate-=24
        projected=rows.get(candidate,empty).copy()
        # Solar geometry is precomputable; every weather field comes from the legal past.
        solar=rows[h]
        projected[F["solar_elevation_deg"]]=solar[F["solar_elevation_deg"]]
        projected[F["clear_poa"]]=solar[F["clear_poa"]]
        if mode!="dayahead" and h-origin<=3 and last[F["clear_poa"]]>75 and np.isfinite(last[F["poa_wm2"]]):
            ratio=np.clip(last[F["poa_wm2"]]/last[F["clear_poa"]],0,1.3)
            projected[F["poa_wm2"]]=ratio*solar[F["clear_poa"]]
            for k in ("wbgt_c","wind_ms"):
                projected[F[k]]=last[F[k]]
        pm_from=h-24
        while pm_clock(pm_from,mode)>origin:
            pm_from-=24
        p=rows.get(pm_from,empty)[:2]
        projected[:2]=concentration if mode.startswith("lag_") and h-origin<=4 else np.where(np.isfinite(p),p,concentration)
        out[h]=projected
    return out


def pm_clock(h,mode):
    # The mirror date labels the interval end. A local 23:00 start belongs to
    # the next date's 00:00 report and that daily file is published later.
    if mode.startswith("lag_"):
        lag=int(mode.split("_")[1])
        assert lag in (0,1,3)
        return h+1+lag
    return 24*((h+1)//24+1)+3


def perturb(center):
    """Declared coherent stress paths; weights represent a scenario, not a calibrated distribution."""
    result=[]
    for light,pm,wind,heat in ((.76,1.18,1.15,1.1),(1.,1.,1.,0.),(1.14,.83,.92,-.7)):
        new={}
        for h,value in center.items():
            y=value.copy()
            y[:2]*=pm
            y[F["poa_wm2"]]*=light
            y[F["wind_ms"]]*=wind
            y[F["wbgt_c"]]+=heat
            # No silent correction to particle ordering in the measured branch.
            new[h]=y
        result.append(new)
    return tuple(result)


def observation_key(signal):
    # Product PM availability is tracked separately. Task gates may only use
    # the weather and deterministic geometry of the last observable hour.
    return tuple(float(v) if np.isfinite(v) else None for v in signal[2:])


def policy_rollout(state,hours,paths,ids,delay,rules,reference,first_signal=None):
    """Apply one policy action per common observation history, then split on outcomes."""
    results=np.zeros((len(ids),len(FIELDS)))
    terminals=[state]*len(ids)
    groups=[list(range(len(ids)))]
    for hour in hours:
        remaining=[]
        for g in groups:
            cur=terminals[g[0]]
            if cur.completed==ALL:
                continue
            arrived=defaultdict(list)
            for j in g:
                prior=(first_signal if first_signal is not None and hour==hours[0]
                       else observed_at(paths[ids[j]],hour,delay))
                arrived[observation_key(prior)].append((j,prior))
            for sub in arrived.values():
                seen=sub[0][1].copy()
                seen[:2]=np.nan
                chosen=reference(cur,hour,seen,rules)
                outcomes=defaultdict(list)
                for j,_ in sub:
                    actual=paths[ids[j]][hour]
                    result=physical_action(cur,chosen,hour,seen,actual,rules)
                    terminals[j],why,_,_=result
                    outcomes[terminals[j],why].append(j)
                    results[j]+=penalties(actual,result,rules)
                    results[j,5]+=int(hour>=24 and result[3])
                remaining.extend(outcomes.values())
        groups=remaining
    return results,terminals,groups


def recovery_branch(state,paths,ids,delay,rules,flexible=False):
    if not flexible:
        # These slots are fixed by the known work at day-end. Hidden trajectories
        # only change how the executor scores a reserved action.
        return np.array([predicted_recovery(state,paths[i],delay,rules) for i in ids])
    reset=replace(state,streak=0,rested=False,in_site=False)
    results,end,_=policy_rollout(reset,RECOVERY,paths,ids,delay,rules,simple)
    results[:,:4]=[summary(score([],state.units,t.units))[:4] for t in end]
    return results


def baseline_branch(state,h,paths,ids,delay,common,rules,reference,flexible=False):
    results,end,groups=policy_rollout(state,range(h,19),paths,ids,delay,rules,reference,common)
    for g in groups:
        results[g]+=recovery_branch(end[g[0]],paths,tuple(ids[j] for j in g),delay,rules,flexible)
    for j,t in enumerate(end):
        if t.completed==ALL:
            results[j,:4]=1.,5.,5.,1.
    return results


@dataclass(frozen=True)
class Decision:
    action: str
    reference_action: str
    reason: str
    forecast: dict
    reference_forecast: dict
    observed_partitions: int
    visited_states: int
    prior_dose_known: tuple
    expected_p90_pm25: float
    expected_p90_pm10: float
    expected_total_known_basis_pm25: float
    expected_total_known_basis_pm10: float


def upper(x,w):
    order=np.argsort(x)
    return float(x[order][min(int(np.searchsorted(np.cumsum(w[order]),.9)),len(x)-1)])


def plan(state,h,paths,weight,prior,rules=Rules(),delay=0,use_recourse=True,guard=False,
         past=(0.,0.),reference=simple,flexible=False):
    """Optimize one common current action. Branch only on observable post-action outcome."""
    if not 6<=h<19:
        raise ValueError("Expected working hour on the first day")
    weight=np.asarray(weight,float)
    assert len(paths)==len(weight) and (weight>0).all() and abs(weight.sum()-1)<1e-10
    ids=tuple(range(len(weight)))
    parts=0

    def one(cur,hour,i,action):
        arr=paths[i]
        seen=prior if hour==h else observed_at(arr,hour,delay)
        return physical_action(cur,action,hour,seen,arr[hour],rules)

    def value(a,I):
        w=weight[list(I)]
        return a.T@(w/w.sum())

    @lru_cache(maxsize=None)
    def solve(hour,cur,I):
        if hour==19 or cur.completed==ALL:
            rows=(recovery_branch(cur,paths,I,delay,rules,flexible) if use_recourse else
                  np.tile(summary(score([],cur.units,cur.units)),(len(I),1)))
            return rows,STOP
        candidate=[(evaluate(hour,cur,I,k),k) for k in action_domain(cur,hour,rules)]
        return min(candidate,key=lambda a:(objective(value(a[0],I),use_recourse),a[1]))

    def evaluate(hour,cur,I,task):
        nonlocal parts
        children=defaultdict(list)
        out=np.zeros((len(I),len(FIELDS)))
        for j,i in enumerate(I):
            result=one(cur,hour,i,task)
            nxt,outcome,_,_=result
            # Exact scenario indices and dose magnitudes cannot reveal the scenario identity.
            children[nxt,outcome].append((j,i))
            out[j]=penalties(paths[i][hour],result,rules)
        parts+=max(0,len(children)-1)
        for (nxt,_),sub in children.items():
            j,i=zip(*sub)
            out[list(j)]+=solve(hour+1,nxt,tuple(i))[0]
        return out

    ref_action=reference(state,h,prior,rules)
    reserved=baseline_branch(state,h,paths,ids,delay,prior,rules,reference,flexible)
    ref=value(reserved,ids)
    candidates=[(evaluate(h,state,ids,k),k) for k in action_domain(state,h,rules)]
    chosen=min(candidates,key=lambda a:(objective(value(a[0],ids),use_recourse),a[1]))
    reason="recourse_objective" if use_recourse else "first_day_objective"
    if guard:
        support=[]
        for matrix,k in candidates:
            m=value(matrix,ids)
            if (m[:4]+1e-9>=ref[:4]).all() and m[5]<=ref[5]+1e-9 and (
                m[7:9] <= ref[7:9]-MIN_DUAL_UG+1e-9).all() and all(
                upper(matrix[:,column],weight)<=upper(reserved[:,column],weight)+1e-9 for column in (7,8)):
                support.append((matrix,k))
        chosen=min(support,key=lambda a:(objective(value(a[0],ids)),a[1])) if support else (reserved,ref_action)
        reason="guard_supported" if support else "retain_dynamic_reference"
    m,k=chosen
    expected=value(m,ids)
    return Decision(k,ref_action,reason,dict(zip(FIELDS,expected)),dict(zip(FIELDS,ref)),parts,
                    solve.cache_info().currsize,tuple(past),
                    upper(m[:,7],weight)+past[0],upper(m[:,8],weight)+past[1],
                    expected[7]+past[0],expected[8]+past[1])


def seen_dose(ledger,rows,now,mode):
    result=np.zeros(2)
    available=0
    for r in ledger:
        h=r["hour"]
        if not r["onsite"] or pm_clock(h,mode)>now:
            continue
        if np.isfinite(rows[h][:2]).all():
            result+=rows[h][:2]*r["rate_m3_h"]
            available+=1
    return tuple(result),available


def run(rows,indices,method="guarded",info="archive",rules=Rules(),delay=0,nwp=None,reference=simple,flexible=False):
    """Keep executed ledger and forecasts separate across each irreversible action."""
    seq=[]
    cur=State()
    for h in range(6,19):
        if cur.completed==ALL:
            break
        seen=observed_at(rows,h,delay)
        origin=0 if info=="dayahead" else h
        future=forecast_clock(rows,indices,h,info,delay)
        nwp_record=nwp(future,origin) if nwp is not None else None
        past,n=seen_dose(seq,rows,h,info)
        if method=="rule":
            task=reference(cur,h,seen,rules)
            extra={"reason":"dynamic_reference","prior_dose_known":list(past)}
        else:
            risk=method in ("scenario","guarded")
            p=perturb(future) if risk else (future,)
            decision=plan(cur,h,p,BASE_WEIGHT if risk else (1.,),seen,rules,delay,
                          use_recourse=method!="first_day",guard=method=="guarded",past=past,reference=reference,
                          flexible=flexible)
            task=decision.action
            extra=asdict(decision)
        cur=schedule_row(seq,cur,h,WAIT if task==ARRIVE else task,rows,delay,rules,arrive=task==ARRIVE,origin=origin)
        seq[-1]["proposed_action"]=task
        seq[-1]["decision"]=extra
        seq[-1]["known_pm_exposure_hours"]=n
        if nwp_record is not None:
            seq[-1]["nwp_origin"],seq[-1]["nwp_available"]=nwp_record
    ontime=cur.units
    cur=(flexible_recover if flexible else recover)(seq,cur,rows,delay,rules)
    return score(seq,ontime,cur.units),seq
