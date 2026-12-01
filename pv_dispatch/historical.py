"""Summaries of approved historical schedule scores and paired uncertainty."""
import numpy as np
import pandas as pd


def compare(a,b):
    work=bool(a.effective_units==b.effective_units==5 and a.ontime_units>=b.ontime_units)
    d25=float(a.pm25_ug-b.pm25_ug)
    d10=float(a.pm10_ug-b.pm10_ug)
    dual=work and d25<0 and d10<0
    return dict(work=work,dual=dual,strict_joint=dual and a.ontime_units==5,
        delta25=d25,delta10=d10,relative25=d25/float(b.pm25_ug) if b.pm25_ug>0 else np.nan,
        relative10=d10/float(b.pm10_ug) if b.pm10_ug>0 else np.nan,
        ontime_lost=bool(a.ontime_units<b.ontime_units),final_lost=bool(a.effective_units<b.effective_units))

def crossed_interval(g, e, matrix, rng, draws):
    groups, gi = np.unique(g, return_inverse=True)
    events, ei = np.unique(e, return_inverse=True)
    gw = rng.multinomial(len(groups), np.ones(len(groups))/len(groups), draws)
    ew = rng.multinomial(len(events), np.ones(len(events))/len(events), draws)
    products = gw[:, gi] * ew[:, ei]
    totals = products.sum(axis=1)
    valid = totals > 0
    distribution = (products[valid] @ matrix) / totals[valid, None]
    limits = np.percentile(distribution, [2.5, 97.5], axis=0)
    balance = pd.DataFrame(matrix).groupby(e).mean().mean()
    return limits, balance, len(groups), len(events), 1-valid.mean()
