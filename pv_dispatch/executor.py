"""Causal hourly dispatch and common physical replay of the standard work package."""
from dataclasses import dataclass, replace
from functools import lru_cache
from math import isfinite

import numpy as np

TASKS = ("inspection", "setup", "ir_1", "ir_2", "record")
WAIT, BREAK, STOP = "wait", "rest", "offsite"
RATES = dict(zip(TASKS, (.720, 1.620, .720, .720, .720)), wait=.258, rest=.258, offsite=0.)
ALL = 31
F = {k:i for i,k in enumerate(("pm25","pm10","poa_wm2","solar_elevation_deg","wbgt_c","wind_ms","clear_poa"))}
STATIC = {f"{h:02d}-{o}-{b}": (h, (list(TASKS[:2][::1 if not o else -1])+
             list(TASKS[2:]))[:b]+[BREAK]+(list(TASKS[:2][::1 if not o else -1])+list(TASKS[2:]))[b:])
          for h in range(6,14) for o in (0,1) for b in range(1,5)}
RECOVERY = range(33,38)


@dataclass(frozen=True)
class State:
    completed: int = 0
    streak: int = 0
    in_site: bool = False
    rested: bool = False

    @property
    def units(self):
        return bin(self.completed).count("1")


@dataclass(frozen=True)
class Rules:
    ir_threshold: float = 600.
    wind_max: float = 8.
    inspection_sun: float = 5.
    hours_before_break: int = 4
    screening_margin: float = 0.
    rate_scale: float = 1.


def allowed(task, state, h):
    if task not in TASKS:
        return True
    i=TASKS.index(task)
    if state.completed & (1<<i):
        return False
    if i in (2,3):
        return state.completed & 3 == 3 and (i==2 or state.completed & 4 != 0)
    if i==4:
        return state.completed & 3 == 3 and (state.completed & 12 == 12 or h>=16)
    return True


def environmental(task, row, rules, threshold=None):
    if task not in TASKS:
        return "pass"
    needed = ["wbgt_c"]
    if task=="inspection":
        needed.append("solar_elevation_deg")
    if task.startswith("ir_"):
        needed+=["poa_wm2","solar_elevation_deg","wind_ms"]
    if not all(isfinite(row[F[k]]) for k in needed):
        return "unknown"
    if row[F["wbgt_c"]] >= (28 if task=="setup" else 30):
        return "heat"
    if task=="inspection" and row[F["solar_elevation_deg"]]<rules.inspection_sun:
        return "visual_light"
    if task.startswith("ir_"):
        if row[F["wind_ms"]]>=rules.wind_max:
            return "wind"
        if row[F["poa_wm2"]] < (rules.ir_threshold if threshold is None else threshold) or row[F["solar_elevation_deg"]]<rules.inspection_sun:
            return "ir_light"
    return "pass"


def advance(state, task, h, observed, occurred, rules, arrive=False, recovery=False):
    """The executor alone sees the completed interval after the attempted action."""
    if task == STOP:
        return state,"offsite",STOP,False
    if task==WAIT and not (state.in_site or arrive):
        return state,"offsite_wait",STOP,False
    state=replace(state,in_site=True)
    if task==BREAK:
        return replace(state,streak=0,rested=True),"planned_rest",BREAK,True
    if task==WAIT:
        return state,"planned_wait",WAIT,True
    if not allowed(task,state,h):
        why="already_complete" if state.completed & (1<<TASKS.index(task)) else "dependency"
        return state,why,WAIT,True
    if state.streak>=rules.hours_before_break:
        return replace(state,streak=0,rested=True),"mandatory_rest",BREAK,True
    # The preceding, available, complete hour is a regional pre-start proxy.
    before=observed.copy()
    before[F["solar_elevation_deg"]]=occurred[F["solar_elevation_deg"]]  # astronomical ephemeris
    ready=environmental(task,before,rules,rules.ir_threshold+rules.screening_margin)
    if ready!="pass":
        return state,"gate_"+ready,WAIT,True
    after=environmental(task,occurred,rules)
    revised=replace(state,streak=state.streak+1)
    if after=="pass":
        revised=replace(revised,completed=state.completed | (1<<TASKS.index(task)))
        return revised,"complete",task,True
    return revised,"fail_"+after,task,True


def observed_at(rows, hour, weather_delay=0):
    """Hourly rows are interval-start labelled and enter the signal after the hour."""
    return rows[hour-1-weather_delay].copy()


def pm_visible(hour, available, rows, time_index):
    pair=np.full(2,np.nan)
    for k in range(hour-1,max(time_index.min()-1,hour-99),-1):
        if available(k)<=hour and np.isfinite(rows[k][:2]).all():
            pair=rows[k][:2].copy()
            break
    return pair


def pm_available(index, mode):
    if mode=="nowcast_hypothesis":
        return index+1
    return 24*(index//24+1)+3


def forecast(rows, time_index, hour, start, mode, weather_delay):
    """Project only arrived observations. Future entries carry deterministic geometry."""
    origin=0 if mode=="dayahead" else hour
    out={}
    previous = observed_at(rows,origin,weather_delay)
    concentration=pm_visible(origin,lambda k:pm_available(k,mode),rows,time_index)
    for h in range(start,48):
        candidate=h-24
        while candidate+1+weather_delay>origin:
            candidate-=24
        last=rows.get(candidate,np.full(len(F),np.nan)).copy()
        cel=rows[h][F["solar_elevation_deg"]]
        cs=rows[h][F["clear_poa"]]
        last[F["solar_elevation_deg"]]=cel
        last[F["clear_poa"]]=cs
        if mode!="dayahead" and h-origin<=3 and previous[F["clear_poa"]]>75 and isfinite(previous[F["poa_wm2"]]):
            ratio=np.clip(previous[F["poa_wm2"]]/previous[F["clear_poa"]],0,1.3)
            last[F["poa_wm2"]]=ratio*cs
            last[F["wind_ms"]]=previous[F["wind_ms"]]
            last[F["wbgt_c"]]=previous[F["wbgt_c"]]
        delayed=h-24
        while pm_available(delayed,mode)>origin:
            delayed-=24
        baseline=rows.get(delayed,np.full(len(F),np.nan))[:2]
        last[:2] = concentration if mode=="nowcast_hypothesis" and h-origin<=4 else np.where(np.isfinite(baseline),baseline,concentration)
        out[h]=last
    return out


def actions(state, h, required_break=False):
    if state.completed==ALL:
        return (STOP,)
    if required_break:
        return (BREAK,)
    return tuple(t for t in TASKS if allowed(t,state,h))+(WAIT,)


def recover(records,state,rows,weather_delay,rules):
    remaining=[t for t in TASKS if not state.completed&(1<<TASKS.index(t))]
    slots={h:t for h,t in zip(RECOVERY,TASKS) if t in remaining}
    if not slots:
        return state
    state=replace(state,in_site=False,streak=0,rested=False)
    for h in range(min(slots),max(slots)+1):
        task=slots.get(h,WAIT)
        state=schedule_row(records,state,h,task,rows,weather_delay,rules,True,True)
    return state


def score(records, ontime, end):
    x=[r for r in records if r["onsite"]]
    doses=[sum(r[key] for r in x) if all(isfinite(r[key]) for r in x) else np.nan for key in ("pm25_ug","pm10_ug")]
    return dict(task_demand=5,ontime_units=ontime,final_units=end,ontime5=int(ontime==5),final5=int(end==5),
        pm25_ug=doses[0],pm10_ug=doses[1],onsite_h=len(x),work_attempt_h=sum(r["activity"] in TASKS for r in x),
        failed_h=sum(r["outcome"].startswith("fail_") for r in x),
        wait_h=sum(r["activity"]==WAIT for r in x),rest_h=sum(r["activity"]==BREAK for r in x),
        late_h=sum(r["hour"]>=24 for r in x),right_censored=int(end<5),unresolved_units=5-end,
        pm_inversion_h=sum(r["pm_inversion"] for r in x))


def schedule_row(records,state,h,task,rows,weather_delay,rules,arrive=False,recovery=False,origin=0):
    last=observed_at(rows,h,weather_delay)
    to,reason,actual,onsite=advance(state,task,h,last,rows[h],rules,arrive,recovery)
    rate=RATES[actual]*rules.rate_scale
    pm25,pm10=rows[h][:2]
    cumulative=[records[-1][f"cumulative_{pm}_ug"] if records else 0. for pm in ("pm25","pm10")]
    records.append(dict(hour=h,issue_hour=0,observation_valid_start=h-1-weather_delay,available_hour=h,
        forecast_origin=origin,action_time=h,proposed_action=task,activity=actual,outcome=reason,
        state_before=state.completed,state_after=to.completed,streak_before=state.streak,
        remaining_units_before=5-state.units,hours_to_deadline=max(0,24-h),
        onsite=onsite,rate_m3_h=rate,known_prior_poa=last[F["poa_wm2"]],
        pm25_ug=pm25*rate if onsite else 0,pm10_ug=pm10*rate if onsite else 0,
        cumulative_pm25_ug=cumulative[0]+(pm25*rate if onsite else 0),
        cumulative_pm10_ug=cumulative[1]+(pm10*rate if onsite else 0),
        pm_inversion=bool(onsite and pm25>pm10)))
    return to


def planned_value(rows, weather_delay, rules, start=6, state=State(), gate_observed=None,
                  planning_prob=None, evaluate_recovery=False):
    """Finite-state lexicographic MPC or full-information opportunity search.

    Forecast transitions mark uncertain success and reserve work before ranking PM.
    """
    def dose(h,act):
        rate=RATES[act]*rules.rate_scale
        pm=np.nan_to_num(rows[h][:2],nan=500.0)
        return rate*pm[1],rate*pm[0]

    @lru_cache(maxsize=None)
    def dp(hour, cur):
        if hour==19 or cur.completed==ALL:
            if evaluate_recovery:
                follow=[]
                final=recover(follow,cur,rows,weather_delay,rules).units
                costs=score(follow,cur.units,final)
                return (-cur.units,-final,0.,costs["pm10_ug"],costs["pm25_ug"]),STOP
            return (-cur.units,-cur.units,0.,0.,0.),STOP
        end_obs=(gate_observed if hour==start and gate_observed is not None
                 else rows.get(hour-1-weather_delay,rows[hour]))
        options=actions(cur,hour,cur.in_site and cur.streak>=rules.hours_before_break)
        best=None
        for task in options:
            next_state, reason, activity, occupied=advance(cur,task,hour,end_obs,rows[hour],rules)
            if task in TASKS and activity==WAIT:
                continue
            scores,_=dp(hour+1,next_state)
            p10,p25=dose(hour,activity) if occupied else (0.,0.)
            miss=float(reason.startswith("fail_"))
            if planning_prob is not None and task.startswith("ir_") and reason=="complete":
                miss+=1-float(planning_prob(hour,cur,task))
            value=(scores[0],scores[1],scores[2]+miss,scores[3]+p10,scores[4]+p25)
            candidate=(value,task)
            if best is None or candidate<best:
                best=candidate
        return best

    return dp(start,state)


def replay(rows, indices, policy, weather_delay=0, rules=Rules(), static_id="08-0-3", model=None, nwp=None):
    records=[]
    state=State()
    first=6
    logic, info = policy.split("/",1)
    chosen=static_id
    if logic=="forecast_static":
        pred0=forecast(rows,indices,0,5,"dayahead",weather_delay)
        if nwp is not None:
            nwp(pred0,0)
        pred0={**rows, **pred0}
        def assess(pid):
            x,_=replay(pred0,indices,"static/dayahead",0,rules,pid)
            return (-x["ontime_units"],-x["final_units"],x["pm10_ug"],x["pm25_ug"],pid)
        # Include 05:00 preceding the earliest decision. Recovery stops at 37.
        chosen=min(STATIC,key=assess)
        logic="static"
    start,sequence=STATIC[chosen]
    if logic=="static":
        for h,task in enumerate(sequence,start):
            state=schedule_row(records,state,h,task,rows,weather_delay,rules,True)
    else:
        for h in range(first,19):
            if state.completed==ALL:
                break
            origin=0 if info=="dayahead" else h
            current=observed_at(rows,h,weather_delay)
            nw_update=None
            if logic=="rule":
                opts=actions(state,h,state.in_site and state.streak>=rules.hours_before_break)
                accepted=[a for a in opts if a in TASKS and environmental(a,current,rules)== "pass"]
                task=BREAK if opts==(BREAK,) else (accepted[0] if accepted else WAIT)
            elif logic in ("mpc","oracle"):
                proxy=rows if logic=="oracle" else forecast(rows,indices,h,h-1-weather_delay,info,weather_delay)
                if nwp is not None and logic!="oracle":
                    nw_update=nwp(proxy,origin)
                p=None if model is None or logic=="oracle" else model(rows,indices,h,origin,weather_delay)
                if not state.in_site or state.streak<rules.hours_before_break:
                    _,task=planned_value(proxy,weather_delay,rules,h,state,current,p,logic=="oracle")
                else:
                    task=BREAK
            else:
                raise ValueError(f"Unknown dispatch policy {policy}")
            state=schedule_row(records,state,h,task,rows,weather_delay,rules,origin=origin)
            if nw_update is not None:
                records[-1]["nwp_forecast_origin"]=nw_update[0]
                records[-1]["nwp_assumed_available"]=nw_update[1]
    ontime=state.units
    state=recover(records,state,rows,weather_delay,rules)
    summary=score(records,ontime,state.units)
    summary.update(policy=policy,planned_id=chosen,weather_delay_h=weather_delay,
                   rest_positions=sum(x["activity"]==BREAK and x["hour"]<24 for x in records))
    return summary,records
