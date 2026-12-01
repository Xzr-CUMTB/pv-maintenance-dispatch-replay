"""Study invariants for paired replay ledgers."""


def verify(result,ledger):
    for v in ("pm25_ug","pm10_ug"):
        assert abs(result[v]-sum(x[v] for x in ledger))<1e-8
    prev=0
    for x in ledger:
        assert x["state_before"]==prev and prev & x["state_after"]==prev
        assert x["forecast_origin"]<=x["action_time"]
        assert x["observation_valid_start"]+1<=x["available_hour"]<=x["action_time"]
        prev=x["state_after"]
    assert bin(prev).count("1")==result["final_units"]
