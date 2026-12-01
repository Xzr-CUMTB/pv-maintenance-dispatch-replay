"""Construct the published availability-gated GFS callback."""
import numpy as np
import pandas as pd

from .executor import F
from .weather import derive


def provider(g, issue, lat, lon, expected_cycles):
    fields=("poa_wm2","wind_ms","wbgt_c")
    cycles=[]
    for origin,z in g.groupby("forecast_origin"):
        z=z.rename(columns={"valid_start_utc":"utc","ghi_wm2":"ghi","dhi_wm2":"dhi"}).copy()
        z["utc"]=pd.to_datetime(z.utc,utc=True)
        clock=pd.to_datetime(z.available_time,utc=True).max()
        assert clock>=pd.Timestamp(origin)
        assert pd.to_datetime(z.latest_archive_object_utc,utc=True).max()<=clock
        assert z.utc.is_unique and z.utc.min()>=max(clock,issue)
        z["pv_lat"],z["pv_lon"]=lat,lon
        x=derive(z)
        offsets=((z.utc-issue).dt.total_seconds()/3600).astype(int)
        m=dict(zip(offsets,x[list(fields)].to_numpy()))
        cycles.append((pd.Timestamp(origin),clock,m))
    assert len(cycles)==expected_cycles

    def update(proxy,t):
        now=issue+pd.Timedelta(hours=t)
        available=[(o,c,m) for o,c,m in cycles if c<=now]
        if not available:
            return None
        o,c,m=max(available,key=lambda a:a[0])
        for h,row in proxy.items():
            if h>=t and h in m:
                for k,v in zip(fields,m[h]):
                    if np.isfinite(v):
                        row[F[k]]=v
        return o.isoformat(),c.isoformat()

    return update
