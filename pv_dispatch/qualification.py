"""Regional product and station eligibility from aligned event data."""
import numpy as np
import pandas as pd

LOCAL = "Asia/Shanghai"
PM = ["pm25", "pm10"]
MET = ["temp_c", "dew_c", "wind_ms", "pressure_hpa"]
PRODUCT = [*PM, *MET, "ghi", "dhi"]
STATION = [*PM, *["obs_" + field for field in MET], "ghi", "dhi"]
STRICT = np.r_[0:24, 33:38]
WORK = np.r_[6:19, 33:38]


def qualify(time, case, bulletin):
    issue = pd.Timestamp(case.issue_utc)
    start = pd.Timestamp(case.start,tz=LOCAL)
    end = pd.Timestamp(case.end,tz=LOCAL)+pd.Timedelta(hours=23)
    base = time.loc[start-pd.Timedelta(days=1):start-pd.Timedelta(hours=1),'pm10']
    live = time.loc[start:end]
    reference = base.median() if base.count()>=12 else np.nan
    local_evaluable = bool(pd.notna(reference) and live[PM].notna().all(axis=1).any())
    local_criteria = bool((live.pm10.ge(250)&live.pm10.ge(2*reference)&live.pm25.le(.5*live.pm10)).any())
    grid = pd.date_range(issue-pd.Timedelta(hours=98),periods=146,freq='h')
    time = time.reindex(grid)
    hist = time.iloc[:72]
    avail = pd.to_datetime(hist.pm_available_utc_archive_assumed,utc=True)
    past = hist[avail.le(issue)&hist.pm_order_qc.eq(True)].pm10.dropna()
    peak = past.max() if len(past) else np.nan
    last = past.iloc[-1] if len(past) else np.nan
    history_trigger = bool(len(past) and peak>=150 and last<=.8*peak)
    future = time.iloc[98:]
    joint = (future[PRODUCT].notna().all(axis=1)&future.pm_order_qc.eq(True)).to_numpy()
    station = (future[STATION].notna().all(axis=1)&future.pm_order_qc.eq(True)).to_numpy()
    next_starts = pd.to_datetime(bulletin[bulletin.start.gt(case.end)].start).dt.tz_localize(LOCAL).dt.tz_convert('UTC')
    conflict = bool(next_starts.lt(issue+pd.Timedelta(hours=48)).any())
    other = history_trigger and local_criteria and not conflict
    metrics = dict(eligible_29h=bool(joint[STRICT].all() and other),eligible_18h=bool(joint[WORK].all() and other),
        joint_48h=int(joint.sum()),joint_29h=int(joint[STRICT].sum()),joint_18h=int(joint[WORK].sum()),
        station_joint_29h=int(station[STRICT].sum()),station_eligible_29h=bool(station[STRICT].all() and other),
        pm_history_h=len(past),pm_history_peak=peak,pm_history_latest=last,history_trigger=history_trigger,
        local_evaluable=local_evaluable,local_criteria=local_criteria,local_pm10_pre_event_median=reference,
        conflicts_next_national_event=conflict,
        pm_joint_29h=int((future[PM].notna().all(axis=1)&future.pm_order_qc.eq(True)).iloc[STRICT].sum()),
        obs_weather_29h=int(future[STATION[2:6]].notna().all(axis=1).iloc[STRICT].sum()),
        obs_temp_29h=int(future.obs_temp_c.iloc[STRICT].count()),obs_dew_29h=int(future.obs_dew_c.iloc[STRICT].count()),
        obs_wind_29h=int(future.obs_wind_ms.iloc[STRICT].count()),obs_pressure_29h=int(future.obs_pressure_hpa.iloc[STRICT].count()),
        product_weather_radiation_29h=int(future[PRODUCT[2:]].notna().all(axis=1).iloc[STRICT].sum()))
    conditions = [('pm_missing_or_order_qc',metrics['pm_joint_29h']!=29),('product_weather_or_radiation_missing',metrics['product_weather_radiation_29h']!=29),
        ('next_official_episode_overlap',conflict),('local_signal_not_evaluable',not local_evaluable),('local_signal_threshold_miss',local_evaluable and not local_criteria),
        ('usable_pm_history_absent',not len(past)),('history_pm10_peak_below_150',len(past)>0 and peak<150),
        ('history_pm10_not_recovered_by_issue',len(past)>0 and peak>=150 and last>.8*peak)]
    reasons = [reason for reason,failed in conditions if failed]
    metrics.update(exclusion_reasons='|'.join(reasons),first_exclusion_reason=reasons[0] if reasons else 'eligible')
    fields = dict(case_id=case.case_id,role=case.role,event=case.event,support=case.support,province=case.province,issue_utc=issue)
    out = time.assign(utc=grid,relative_hour=np.arange(-98,48),pv_lat=case.pv_lat,pv_lon=case.pv_lon,
        source='CNEMC PM archive via Quotsoft; NOAA hourly observation where present; ERA5 Open-Meteo hourly product',
        wx_inputs_actual_arrival_known=False,radiation_inputs_actual_arrival_known=False,**fields,**metrics)
    return out.reset_index(drop=True),dict(**fields,**metrics)
