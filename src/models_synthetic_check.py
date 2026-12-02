"""Synthetic integration and regression fixtures; never loads market data."""
from pathlib import Path
import json
import tempfile
import warnings
import argparse
from time import perf_counter
import numpy as np
import pandas as pd

from evaluate_quarter import evaluate_quarter
from metrics import trade_sample, reliability_from_rows, calibration, daily_bound, matched_variants
from model_targets import HORIZONS,build_targets,reference_targets
from models import quarter_window
from simulator import Bar


def fixtures():
    rng=np.random.default_rng(312)
    coins=["SIM1USDT","SIM2USDT","SIMXUSDT"]
    roles=dict(zip(coins,["training","training","transfer"]))
    start,end=quarter_window("2021Q2")
    earliest=start-120*86_400_000
    data=[]
    clock=[]
    for day in range(125):
        base=earliest+day*86_400_000
        prices={c:100+coins.index(c) for c in coins}
        prev={c:0 for c in coins}
        for minute in range(24):
            when=base+minute*60_000
            bars={}
            rows=[]
            for coin in coins:
                val=rng.normal()
                old=prev[coin]
                o=prices[coin]
                close=o*(1+np.sign(val)*.002)
                bars[coin]=Bar(when,60000,o,max(o,close)*1.001,min(o,close)*.999,
                         close,o,max(o,close)*1.001,min(o,close)*.999,close)
                prices[coin]=close
                y=int(val+.3*rng.normal()>0)
                row=dict(coin=coin,decision_ms=when,label_end_ms=when+14_400_000,
                    synthetic_state=val,lag1_synthetic_state=old,atr_bp=22.+abs(val),lag1_atr_bp=22.+abs(old),
                    y_long=y,y_short=1-y,net_long_bp=60. if y else -28.,net_short_bp=-28. if y else 60.,
                    exit_long_y=1-y,exit_short_y=y,pullback_state=int(np.sign(val)))
                for h in (1,5,15,60,240):
                    row[f"up_bp_{h}m"]=35.+np.log1p(h)*max(val,0)
                    row[f"down_bp_{h}m"]=35.+np.log1p(h)*max(-val,0)
                    for direction in ("long","short"):
                        row[f"y_{direction}_{h}m"]=row[f"y_{direction}"]
                        row[f"net_{direction}_bp_{h}m"]=row[f"net_{direction}_bp"]*(1.8 if h==60 else 1.)
                prev[coin]=val
                rows.append(row)
                data.append(row)
            clock.append((bars,{},pd.DataFrame(rows)))
    frame=pd.DataFrame(data)
    def bars_for(a,b):
        for bars,fund,closed in clock:
            t=next(iter(bars.values())).ts_ms
            if a<=t and t+60_000<=b:
                yield bars,fund,closed
    def truncate(keys,cols):
        return frame.merge(keys,on=["coin","decision_ms"],validate="one_to_one")[["coin","decision_ms",*cols]]
    return frame,bars_for,roles,truncate


def check_targets():
    n=245
    times=np.arange(n)*60_000
    bars=pd.DataFrame(dict(ts_ms=times,span_ms=60000,open=100.,high=100.,low=100.,close=100.))
    e=pd.DataFrame(dict(coin=["S","S"],decision_ms=[0,60_000],atr_bp=[20.,20.]))
    f=pd.DataFrame(dict(ts_ms=[60_000],rate=[.0001],mark=[100.]))
    out=build_targets(e,bars,f,tick=.01)
    assert 15.9 < -out.net_long_bp.iloc[1] < 16.1
    assert .999 < out.net_long_bp.iloc[1]-out.net_long_bp.iloc[0] < 1.001
    assert out["up_bp_240m"].eq(0).all()
    assert build_targets(e,bars.drop(index=2),f,tick=.01).y_long.isna().all()
    # Explicit, deterministic stop-first when both unobserved extremes cross.
    bars.loc[1,["high","low"]]=[105.,95.]
    z=build_targets(e,bars,f,tick=.01)
    assert z.y_long.iloc[0]==0 and z.y_short.iloc[0]==0
    rng=np.random.default_rng(312)
    n=460
    o=100*np.exp(np.r_[0,np.cumsum(rng.normal(0,.002,n-1))])
    c=o*np.exp(rng.normal(0,.002,n))
    varied=pd.DataFrame(dict(ts_ms=np.arange(n)*60_000,span_ms=60_000,open=o,close=c,
        high=np.maximum(o,c)*1.002,low=np.minimum(o,c)*.998))
    ev=pd.DataFrame(dict(coin="S",decision_ms=np.arange(200)*60_000,atr_bp=rng.uniform(15,100,200)))
    forward=build_targets(ev,varied,f,horizon="all",tick=.01)
    for h in HORIZONS:
        ref=reference_targets(ev,varied,f,horizon=h,tick=.01)
        for side in ("long","short"):
            assert np.allclose(forward[f"net_{side}_bp_{h}m"],ref[f"net_{side}_bp"],atol=1e-10,equal_nan=True)
    n=32_768
    j=np.arange(n)
    y=100*np.exp(.02*np.sin(j/91))
    bulk=pd.DataFrame(dict(ts_ms=j*60_000,span_ms=60_000,open=y,high=y*1.001,low=y*.999,close=y))
    intent=pd.DataFrame(dict(coin="S",decision_ms=j[:-240]*60_000,atr_bp=24.))
    timer=perf_counter()
    scored=build_targets(intent,bulk,None,horizon="all",tick=.01)
    secs=perf_counter()-timer
    assert scored.label_end_ms.notna().all()
    return dict(events=len(intent),all_target_horizons=5,seconds=round(secs,4))


def parquet_inputs(frame,clock,roles,ticks,folder,trunc):
    from fold_inputs import FoldInputs
    src=Path(folder)/"members"
    src.mkdir()
    native_name="F_1m__synthetic__level"
    parts=[]
    all_bars=[]
    start,end=quarter_window("2021Q2")
    for bars,_,_ in clock(start-120*86_400_000,end):
        for coin,b in bars.items():
            all_bars.append(dict(coin=coin,ts_ms=b.ts_ms,open=b.open,high=b.high,low=b.low,close=b.close,
                mark_open=b.mark_open,mark_high=b.mark_high,mark_low=b.mark_low,mark_close=b.mark_close))
    bars=pd.DataFrame(all_bars)
    for coin in roles:
        rows=frame[frame.coin==coin].copy()
        dense=rows[["decision_ms","atr_bp","lag1_atr_bp","pullback_state"]]
        native=rows[["decision_ms","synthetic_state"]].rename(columns={"synthetic_state":native_name})
        ev=rows.drop(columns=["synthetic_state","lag1_synthetic_state"])
        for kind,data in (("bars",bars[bars.coin==coin]),("dense",dense),("native",native),("events",ev)):
            path=src/(coin+"_"+kind+".parquet")
            data.to_parquet(path,row_group_size=256,index=False)
            t=data.ts_ms if kind=="bars" else data.decision_ms
            p=dict(kind=kind,coin=coin,start_ms=int(t.min()),end_ms=int(t.max()),path=str(path))
            if kind=="native":
                p.update(timeframe="1m",first_close_ms=p["start_ms"])
            parts.append(p)
    def prefix(keys,cols):
        original=["synthetic_state" if c==native_name else c for c in cols]
        return trunc(keys,original).rename(columns={"synthetic_state":native_name})
    return FoldInputs(parts,[native_name,"atr_bp"],ticks=ticks,roles=roles,truncate=prefix)


def run(regime=False,choose_horizon=False,parquet=False,unlock=False):
    warnings.filterwarnings("ignore",message="X does not have valid feature names")
    label_benchmark=check_targets()
    frame,clock,roles,trunc=fixtures()
    ticks={c:.01 for c in roles}
    with tempfile.TemporaryDirectory(prefix="model_fixture_",dir=Path(__file__).parent) as tmp:
        provisional=[]
        start_time=perf_counter()
        def capture(path):
            preview=json.loads(path.read_text(encoding="utf-8"))
            assert preview["status"]=="RAW_PREFIX_AUDIT_PENDING" and not preview["discovery_gate_evaluated"]
            assert not (Path(tmp)/"pc_stats.json").exists()
            provisional.append((preview,perf_counter()-start_time))
        opts=dict(sim_commit="SYNTHETIC",has_pullback=True,regime_split=regime,horizon_selection=choose_horizon,
                  on_provisional=capture,forced_variant=None if unlock else 1)
        if parquet:
            inp=parquet_inputs(frame,clock,roles,ticks,tmp,trunc)
            result=inp.run("2021Q2",tmp,**opts)
        else:
            result=evaluate_quarter(frame,["synthetic_state","atr_bp"],clock,"2021Q2",roles,tmp,
                                    ticks=ticks,truncate_features=trunc,**opts)
        assert result["status"]=="COMPLETE" and result["truncation"]["mismatches"]==0,result
        path=Path(tmp)
        assert all((path/name).is_file() for name in ("pc_stats.json","pc_sample.parquet"))
        trades=pd.read_parquet(path/"trades.parquet")
        selected=trades[(trades.role=="training")&(trades.branch=="selected")].reset_index(drop=True)
        summary=next(r for r in provisional[0][0]["branches"] if r["role"]=="training" and r["branch"]=="selected")
        assert summary["trades"]==len(selected)
        assert abs(summary["sum_net_bp"]-selected.net_bp.sum())<1e-8
        assert abs(summary["sum_funding_bp"]-selected.funding_bp.sum())<1e-8
        assert abs(summary["sum_fees_bp"]-selected.fees_bp.sum())<1e-8
        assert np.isfinite(selected.expected_value_bp).all() and all(json.loads(e) for e in selected.feature_evidence)
        assert len(selected)>0 and trades[trades.role=="transfer"].coin.eq("SIMXUSDT").all()
        assert selected.coin.isin(["SIM1USDT","SIM2USDT"]).all()
        assert selected.exit_ms.min()>=result["oos_start_ms"] and selected.exit_ms.max()<result["oos_end_ms"]
        ev=matched_variants({i:trades[(trades.role=="training")&(trades.branch==f"v{i}")] for i in range(1,8)})
        assert ev.trades.nunique()==1
        assert len(trade_sample(selected,40,20261202))==min(40,len(selected))
        rel=calibration(reliability_from_rows([.1,.9],[0,1]))[1]
        assert abs(rel-.1)<1e-10
        bd=daily_bound(selected,result["oos_start_ms"],result["oos_end_ms"],50,20261202,reps=64)
        assert bd["alpha_used"]==.001
        report=dict(status="PASS",fixture="synthetic",train_events=sum(x["n_oos_events"] for x in result["coverage"].values() if x["role"]=="training"),
                    transfer_events=sum(x["n_oos_events"] for x in result["coverage"].values() if x["role"]=="transfer"),
                    selected_train_trades=len(selected),exit_variants=len(ev),matched_entries=int(ev.trades.iloc[0]),
                    quarter=result["quarter"],raw_feature_replays=result["truncation"]["checked"],
                    tested_branches=sorted(trades.branch.unique()),registry_rows=result["registry_rows"])
        report["synthetic_wall_seconds_before_prefix"]=round(provisional[0][1],3)
        report["synthetic_wall_seconds_total"]=round(perf_counter()-start_time,3)
        report["vector_label_benchmark"]=label_benchmark
        if choose_horizon:
            assert result["horizon_selection"]["winner_m"]==60
            report["horizon_winner_m"]=60
        dest=Path(__file__).with_name("model_synthetic_exits.json" if unlock else "model_synthetic_parquet.json" if parquet else "model_synthetic_regime.json" if regime else "model_synthetic_horizon.json" if choose_horizon else "model_synthetic_integration.json")
        dest.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--regime",action="store_true")
    parser.add_argument("--horizon",action="store_true")
    parser.add_argument("--parquet",action="store_true")
    parser.add_argument("--unlock-exits",action="store_true")
    args=parser.parse_args()
    run(args.regime,args.horizon,args.parquet,args.unlock_exits)
