"""Apply the same midpoint, units and optical geometry as P00."""

import numpy as np
import pandas as pd
import pvlib

from .executor import F


CFG = dict(day_min_deg=5, tilt_deg=30, azimuth_deg=180, albedo=0.2)


def _calculate_batch(**columns):
    # Replays with precomputed weather do not require lwbgt.
    from lwbgt.numpy import calculate_batch

    return calculate_batch(kernel="v1", psychrometric=False, **columns)


def reference():
    got = _calculate_batch(
        year=2024, month=4, day=15, hour=14, minute=30, gmt_offset_hours=8,
        averaging_minutes=60, urban=1, latitude_deg_north=1.3521, longitude_deg_east=103.8198,
        solar_w_m2=742, pressure_hpa=1008.4, air_temperature_c=32.1,
        relative_humidity_percent=68, wind_speed_m_s=2.8, wind_height_m=10,
        vertical_temperature_difference_c=-0.4,
    )
    wbgt = float(got["wbgt_c"])
    assert got["status"] == 0 and abs(wbgt - 32.50229263305664) < 1e-3
    return wbgt


def derive(frame,tilt=None):
    x=frame.reset_index(drop=True).copy()
    t=pd.DatetimeIndex(x.utc)+pd.Timedelta(minutes=30)
    lat,lon=x.pv_lat.iloc[0],x.pv_lon.iloc[0]
    pos=pvlib.solarposition.get_solarposition(t,lat,lon)
    elev=pos.elevation.to_numpy()
    zen=pos.zenith.to_numpy()
    extra=pvlib.irradiance.get_extra_radiation(t).to_numpy()
    g=x.ghi.to_numpy(float);d=x.dhi.to_numpy(float)
    dni=np.divide(np.maximum(g-d,0),np.cos(np.deg2rad(zen)),where=elev>=CFG["day_min_deg"],out=np.zeros(len(x)))
    poa=pvlib.irradiance.get_total_irradiance(tilt if tilt is not None else CFG["tilt_deg"],CFG["azimuth_deg"],zen,pos.azimuth.to_numpy(),np.minimum(dni,extra),g,d,albedo=CFG["albedo"],model="isotropic")["poa_global"]
    optical=np.isfinite(g)&np.isfinite(d)&(g>=0)&(d>=0)&(d<=g+.01)
    x["poa_wm2"]=np.where(optical,poa,np.nan)
    x["solar_elevation_deg"]=elev
    rh=pvlib.atmosphere.rh_from_tdew(x.temp_c,x.dew_c)
    good=x[["temp_c","dew_c","wind_ms","pressure_hpa","ghi"]].notna().all(axis=1)&rh.between(.01,101)&(x.wind_ms>=0)&(x.ghi>=0)&x.pressure_hpa.between(300,1100)

    x["wbgt_status"] = -99
    x[["wbgt_c", "tnw_c", "tg_c"]] = np.nan
    tm = t[good]
    if tm.empty:
        return x

    # The UTC timestamps already mark interval midpoints.
    result = _calculate_batch(
        year=tm.year, month=tm.month, day=tm.day, hour=tm.hour, minute=tm.minute,
        gmt_offset_hours=0, averaging_minutes=0, urban=0,
        latitude_deg_north=x.loc[good, "pv_lat"], longitude_deg_east=x.loc[good, "pv_lon"],
        solar_w_m2=x.loc[good, "ghi"], pressure_hpa=x.loc[good, "pressure_hpa"],
        air_temperature_c=x.loc[good, "temp_c"], relative_humidity_percent=rh[good].clip(upper=100),
        wind_speed_m_s=x.loc[good, "wind_ms"], wind_height_m=10, vertical_temperature_difference_c=1,
    )
    x.loc[good, "wbgt_status"] = result["status"]
    for var, field in [("wbgt_c", "wbgt_c"), ("tnw_c", "natural_wet_bulb_c"), ("tg_c", "globe_temperature_c")]:
        x.loc[good, var] = np.where(result["status"] == 0, result[field], np.nan)
    return x


def physical(data):
    issue = pd.Timestamp(data.issue_utc.iloc[0])
    g=data.copy()
    g["offset"]=(g.utc-issue).dt.total_seconds()/3600
    assert not g.offset.duplicated().any() and g.offset.mod(1).eq(0).all()
    g=g.set_index("offset").reindex(np.arange(-98,48))
    assert g[["pv_lat","pv_lon"]].notna().any(axis=0).all()
    g["utc"]=issue+pd.to_timedelta(g.index,unit="h")
    g[["pv_lat","pv_lon"]]=g[["pv_lat","pv_lon"]].ffill().bfill()
    lat,lon=g.pv_lat.iloc[0],g.pv_lon.iloc[0]
    time=pd.DatetimeIndex(g.utc)+pd.Timedelta(minutes=30)
    loc=pvlib.location.Location(lat,lon,altitude=0,tz="UTC")
    pos=loc.get_solarposition(time)
    if "dhi" not in g:
        g["dhi"]=np.nan
    need=g.dhi.isna()&g.ghi.notna()
    proxy=pvlib.irradiance.erbs(g.ghi.clip(lower=0).to_numpy(),pos.zenith,time)
    g.loc[need,"dhi"]=proxy.dhi.to_numpy()[need.to_numpy()]
    clear=loc.get_clearsky(time,solar_position=pos)
    cs=pvlib.irradiance.get_total_irradiance(30,180,pos.zenith,pos.azimuth,clear.dni,clear.ghi,clear.dhi,albedo=.2)
    g["clear_poa"]=cs.poa_global.to_numpy()
    if not portable_present(g):
        raise ValueError("All decision offsets must be written explicitly")
    z=derive(g)
    g[list(F)]=z[list(F)].to_numpy()
    return g, int(need.sum())


def portable_present(g):
    return g.index.equals(pd.Index(np.arange(-98,48),name="offset"))


def prep(data):
    g,n=physical(data)
    rows=dict(zip(g.index,g[list(F)].to_numpy(float)))
    active=g.loc[np.r_[np.arange(5,19),np.arange(32,38)],list(F)[:-1]]
    # The frozen physical replay requires complete PM, POA and thermal support at every feasible action.
    return g,rows,n,int(active.isna().any(axis=1).sum())
