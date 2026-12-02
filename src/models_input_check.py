"""Observed synthetic tests of the exact quarter-loader contract."""
from contextlib import contextmanager
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd

from fold_inputs import FoldInputs
from models import gather, stable_hash
from evaluate_scores import Scores


def run():
    a=1_609_459_200_000
    c="SYNTHETICUSDT"
    step=60_000
    parts=[]
    assets={}
    reads=[]
    def part(kind,frame,name="",**metadata):
        key=kind+name
        assets[key]=frame.to_parquet(index=False,row_group_size=4)
        parts.append({"kind":kind,"coin":c,"start_ms":a,"end_ms":a+20*step-1,"path":key,**metadata})
    @contextmanager
    def resolver(p):
        reads.append(p["path"])
        with io.BytesIO(assets[p["path"]]) as f:
            yield f
    e=pd.DataFrame(dict(coin=c,decision_ms=a+np.arange(20)*step,atr_bp=20.,
                        foo=np.arange(20,dtype=float),label_end_ms=a+(np.arange(20)+1)*step))
    part("events",e)
    part("dense",e[["decision_ms","foo","atr_bp"]].assign(pullback_state=1))
    name="F_3m__synthetic__level"
    native=pd.DataFrame({"decision_ms":a+np.array([0,3,9])*step,name:[1.,4.,10.]})
    part("native",native,name="3m",timeframe="3m",first_close_ms=a)
    times=a+np.arange(20)*step
    m=pd.DataFrame(dict(ts_ms=times,open=100.,high=110.,low=90.,close=101.,
                        mark_open=100.,mark_high=120.,mark_low=80.,mark_close=102.))
    part("bars",m)
    s0=np.r_[np.arange(60),np.arange(60,119)]
    s=pd.DataFrame(dict(ts_ms=a+1000*s0,open=100.,high=102.,low=99.,close=101.))
    part("seconds",s)
    part("funding",pd.DataFrame(dict(funding_ms=[a+1_500,a+step],rate=[.0001,-.0002],mark=[101.,np.nan])))
    inp=FoldInputs(parts,["foo","atr_bp",name],ticks={c:.01},roles={c:"training"},resolve=resolver)
    orig=pd.concat(list(inp.events(["coin","decision_ms","foo","lag1_foo",name,"lag1_"+name]))).sort_values("decision_ms")
    assert orig.lag1_foo.iloc[1:].tolist()==orig.foo.iloc[:-1].tolist()
    assert pd.isna(orig.lag1_foo.iloc[0])
    assert orig[name].iloc[:6].tolist()==[1,1,1,4,4,4]
    assert orig["lag1_"+name].iloc[3]==1
    assert orig[name].iloc[6:9].isna().all()
    selected,n=gather(inp.events,["foo"],[c],a,a+20*step,a+16*step,7,312)
    x=e[e.label_end_ms<=a+16*step].copy()
    x["h"]=stable_hash(x,312)
    ref=x.nsmallest(7,"h").sort_values("decision_ms")
    assert n==len(x) and selected.foo.tolist()==ref.foo.tolist()
    inp.bars.set_features(["foo","lag1_foo","pullback_state",name,"lag1_"+name])
    stream=list(inp.bars(a,a+2*step))
    assert len(stream)==61 and len(stream[-1][0])==1
    assert stream[-1][0][c].span_ms==60_000
    assert stream[0][0][c].mark_high is None and stream[0][0][c].mark_open==100.
    assert stream[59][0][c].mark_high==120. and stream[59][0][c].mark_start_ms==a
    assert stream[1][1][c]==[(a+1500,.0001,101.)]
    assert stream[-1][1][c]==(-.0002,100.)
    assert stream[-1][2][0]["foo"]==1. and stream[-1][2][0]["lag1_foo"]==0.
    assert stream[-1][2][0][name]==1. and stream[-1][2][0]["lag1_"+name]==1.
    diag=dict(inp.bars.last_diagnostics[c])
    assert diag["intrabar_funding"]==1 and diag["funding_minute_open_proxy"]==1
    inspector=Scores.__new__(Scores)
    inspector.first,inspector.last,inspector.audit_n=a,a+20*step,3
    inspector.audit=e.iloc[:3][["coin","decision_ms"]].assign(sample_hash=[1,2,3])
    def corrupted(keys,cols):
        x=e.merge(keys,on=["coin","decision_ms"])[["coin","decision_ms",*cols]].copy()
        x.loc[x.decision_ms==a+step,"foo"]+=1
        return x
    audit=inspector.truncate_check(corrupted,["foo"],inp.events)
    assert audit["status"]=="FAIL" and audit["mismatches"]==1 and audit["checked"]==3
    assert [r["status"] for r in audit["rows"]]==["MATCH","MISMATCH","MATCH"]
    res=dict(status="PASS",fixture="synthetic",seekable_member_opens=len(reads),events=len(orig),
             sample_matches_reference=len(selected),price_clock_steps=len(stream),coverage=diag,
             planted_prefix_mismatches=audit["mismatches"])
    Path(__file__).with_name("model_input_integration.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
    print(json.dumps(res))


if __name__=="__main__":
    run()
