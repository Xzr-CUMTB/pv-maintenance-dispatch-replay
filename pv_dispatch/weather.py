"""Bulk reference ABI v1; apply the same midpoint, units and optical geometry as P00."""
import ctypes as ct
from functools import lru_cache
import os
import struct

import numpy as np
import pandas as pd
import pvlib

from .executor import F


CFG = dict(day_min_deg=5, tilt_deg=30, azimuth_deg=180, albedo=0.2)

IN=np.dtype([(k,"i4") for k in ("year","month","day","hour","minute","utc_offset","average","urban")]+
            [(k,"f8") for k in ("lat","lon","ghi","pressure","temp","rh","wind","height","inversion")],align=True)
OUT_TYPE=np.dtype([("status","i4")]+[(k,"f4") for k in ("wind","tg","tnw","psych","wbgt")],align=True)
assert IN.itemsize==104 and OUT_TYPE.itemsize==24


@lru_cache(maxsize=1)
def load_kernel():
    source = os.environ.get("LWBGT_LIBRARY")
    if not source:
        raise RuntimeError("Set LWBGT_LIBRARY to the lwbgt 1.2.1 shared library for weather conversion.")
    lib = ct.CDLL(source)
    function = lib.lwbgt_calc_batch_ex_v1
    function.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_uint32]
    function.restype = ct.c_int
    return function


def kernel(records):
    out=np.zeros(len(records),dtype=OUT_TYPE)
    if len(records) and load_kernel()(records.ctypes.data,out.ctypes.data,len(records),1)!=0:
        raise ValueError("Liljegren batch rejected")
    return out
def reference():
    a=np.array([(2024,4,15,14,30,8,60,1,1.3521,103.8198,742,1008.4,32.1,68,2.8,10,-.4)],dtype=IN)
    got=kernel(a)[0]
    assert got["status"]==0 and abs(got["wbgt"]-struct.unpack("<f",bytes.fromhex("59020242"))[0])<1e-3
    return float(got["wbgt"])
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
    a=np.zeros(int(good.sum()),dtype=IN);tm=t[good]
    for k in ["year","month","day","hour","minute"]:a[k]=getattr(tm,k)
    for k,source in [("lat","pv_lat"),("lon","pv_lon"),("ghi","ghi"),("pressure","pressure_hpa"),("temp","temp_c"),("wind","wind_ms")]:
        a[k]=x.loc[good,source]
    a["rh"]=rh[good].clip(upper=100);a["height"]=10;a["inversion"]=1
    result=kernel(a)
    x["wbgt_status"]=-99
    x.loc[good,"wbgt_status"]=result["status"]
    for var,field in [("wbgt_c","wbgt"),("tnw_c","tnw"),("tg_c","tg")]:
        x[var]=np.nan
        x.loc[good,var]=np.where(result["status"]==0,result[field],np.nan)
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
