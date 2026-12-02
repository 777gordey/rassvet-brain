"""Synthetic mixed v2 clock, closure, lag and provenance checks."""
from contextlib import contextmanager
import io
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd
from fold_inputs import DenseCursor, FoldInputs
from mixed_prefix import _route
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare_v2_clocks import compare_versions


def check():
    a=1_609_459_200_000
    c="SYNTHETICUSDT"
    native="F_5s__synthetic__level"
    parts=[]
    assets={}
    def table(kind,year,version,ts,df,**extra):
        key=(kind,year)
        assets[key]=pd.DataFrame({"decision_ms":a+np.array(ts),**df}).to_parquet(index=False)
        parts.append({"kind":kind,"coin":c,"start_ms":a+min(ts),"end_ms":a+max(ts),"year":year,
                      "version":version,"key":key,**extra})
    for year,ver,ts,level,period in [(2020,"v1",[-120000,-60000],[1.,2.],60_000),
                                     (2021,"v2",[0,5000,15000],[3.,4.,5.],5000)]:
        for kind in ("events","dense"):
            table(kind,year,ver,ts,{"x":level},clock_ms=period)
    nt=list(range(-120000,20000,5000))
    for year,ver in [(2020,"v1"),(2021,"v2")]:
        sel=[x for x in nt if (x<0)==(year==2020)]
        table("native",year,ver,sel,{native:sel},timeframe="5s",first_close_ms=a+sel[0])
    @contextmanager
    def resolve(p):
        with io.BytesIO(assets[p["key"]]) as io_file:
            yield io_file
    opts=dict(ticks={c:1.},roles={c:"training"},resolve=resolve,step_ms=5000)
    inputs=FoldInputs(parts,["x",native],**opts)
    feats=["x","lag1_x",native,"lag1_"+native]
    ev=pd.concat(list(inputs.events(["decision_ms",*feats]))).set_index("decision_ms")
    assert ev.at[a-60_000,"lag1_x"]==1. and ev.at[a-60_000,"lag1_"+native]==-120_000
    assert np.isnan(ev.at[a,"lag1_x"]) and ev.at[a,"lag1_"+native]==-5000
    assert ev.at[a+5000,"lag1_x"]==3. and ev.at[a+5000,"lag1_"+native]==0
    assert np.isnan(ev.at[a+15000,"lag1_x"])
    cursor=DenseCursor(inputs,c,a-60_000,a+20_000,feats)
    x=cursor.at(a-15_000,c)
    assert x[native]==-60_000 and x["lag1_x"]==1.
    assert np.isnan(cursor.at(a,c)["lag1_x"])
    assert cursor.at(a+5999,c)["lag1_x"]==3.
    assert cursor.at(a+10000,c) is None
    assert np.isnan(cursor.at(a+15000,c)["lag1_x"])
    coverage=inputs.bars.decision_clock_coverage(a-60_000,a+20_000)[c]
    assert coverage["2020"]["clock_ms"]==60_000 and coverage["2020"]["v1_clock_in_v2"]
    assert coverage["2021"]["clock_ms"]==5000 and not coverage["2021"]["v1_clock_in_v2"]
    assert not coverage["2021"]["full_utc_days"] and coverage["2021"]["partial_utc_days"]
    try:
        FoldInputs(parts,["x"],clock_by_coin_year={c:{2020:5000}},**opts)
    except ValueError:
        pass
    else:
        raise AssertionError("contradictory clock metadata accepted")
    keyframe=pd.DataFrame({"coin":[c,c],"decision_ms":[a-60000,a]})
    bindings={f"{c}:2020":{"source":"study","version":"v1","study_sha":"b"*40},
              f"{c}:2021":{"source":"brain","version":"v2","study_sha":"a"*40}}
    origins={(r["version"],r["source"],r["study_sha"]):r for r in bindings.values()}
    called=[]
    def raw(identity,origin,keys,features):
        called.append((identity,features))
        return keys.assign(**{k:1. if origin["source"]=="study" else 2. for k in features})
    rebuilt=_route(keyframe,["x",native],bindings,origins,raw)
    assert len(called)==2 and len(called[0][1])==1
    assert np.isnan(rebuilt[native].iloc[0]) and rebuilt[native].iloc[1]==2 and rebuilt.x.tolist()==[1,2]
    with tempfile.TemporaryDirectory() as temp:
        day=a//86_400_000
        for ver,ms,score in (("v1",60000,1.),("trial2",5000,3.)):
            path=Path(temp)/"results"/ver/"2021Q1"
            path.mkdir(parents=True)
            reg={c:{"2021":{"clock_ms":ms,"full_utc_days":[day,day+2] if ver=="v1" else [day,day+1,day+2],
                            "partial_utc_days":[day+1] if ver=="v1" else []}}}
            mf=dict(version=ver,quarter="2021Q1",status="COMPLETE",roles={c:"training"},
                    oos_start_ms=a,oos_end_ms=a+86_400_000*90,decision_clock_coverage=reg)
            (path/"quarter_manifest.json").write_text(json.dumps(mf))
            sums=dict(n=1,net=score,fees=.5,fund=.1)
            stats={"selected_by_coin_day":{f"training:{c}:{day}":sums},"training":{"selected":sums}}
            (path/"pc_stats.json").write_text(json.dumps(stats))
        report=compare_versions(Path(temp),"v1","trial2")
        x=report["summary"]["training:true_5s"]
        assert x["matched_coin_days"]==2 and x["difference_in_mean_net_bp"]==2
        assert x["difference_in_sum_trade_bp_per_coin_day"]==1
    print("PASS actual 60s/5s sparse/dense/native lags and expiry, original prefix routing, missing structural fine frame, matched true-5s full-day economics with zero-trade dates")


if __name__=="__main__":
    check()
