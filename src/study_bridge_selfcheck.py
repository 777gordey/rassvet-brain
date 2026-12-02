"""Use the actual pinned upstream package with a deterministic synthetic market only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import tarfile
import time
import numpy as np
import pandas as pd

from matrix_bridge import _build,_checker
from study_bridge_market import Package,Market,as_time,MIN
from study_bridge_projection import audited


ROOT=Path(__file__).resolve().parents[1]
PIN="7b8bbc6fca856c33d16d05e809d1ad7394ce1c1b"


class FixtureMarket(Market):
    def __init__(self,plan,work):
        self.plan,self.work=plan,Path(work)
        self.pkg=Package(plan["study_sha"],self.work)
        self.fit_coins=["BTCUSDT"]
        self.cache=None
        self.mode="brain"
        self.execution={}
        self.unverified=set()
        self.source_digests={}
        self.raw_input_parity={}
        begin=int(pd.Timestamp("2019-12-31T12:00Z").timestamp()*1000)
        count=1500
        rng=np.random.default_rng(905)
        x=95*np.exp(np.cumsum(rng.normal(0,.002,count)))
        o=np.r_[x[0],x[:-1]]
        ts=begin+np.arange(count)*MIN
        self.bars=pd.DataFrame(dict(ts_ms=ts,open=o,high=np.maximum(o,x)*1.0008,low=np.minimum(o,x)*.9994,close=x,
                               volume=1+rng.random(count)*10,trades=rng.integers(10,100,count),mark_open=o,mark_close=x))
        self.bars["quote_volume"]=self.bars.volume*x
        self.bars["taker_buy_base"]=self.bars.volume*.54
        self.bars["taker_buy_quote"]=self.bars.quote_volume*.54
        self.funding=pd.DataFrame(dict(funding_ms=[int(ts[5]+37),int(ts[400]+19)],rate=[.00001,-.00003]))

    def raw(self,coin,first,last,kind="bars",cols=None):
        f=self.bars if kind=="bars" else self.funding
        t="ts_ms" if kind=="bars" else "funding_ms"
        out=f[f[t].between(first,last-1)]
        if cols is not None:
            out=out[list(dict.fromkeys([t,*[c for c in cols if c in f]]))]
        return out.copy()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pin",default=PIN)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="study_bridge_test_") as name:
        work=Path(name)
        plan={"study_sha":args.pin,"prices":[],"roles":{"BTCUSDT":"training"},"ticks":{"BTCUSDT":.01},
              "version":"v1","source":"brain"}
        m=FixtureMarket(plan,work)
        raw={}
        def capture(tag,file):
            with tarfile.open(file) as tf:
                for mem in tf:
                    import io
                    blob=tf.extractfile(mem).read()
                    raw[mem.name]=pd.read_parquet(io.BytesIO(blob))
        begin=time.monotonic()
        lst=_build({"coin":"BTCUSDT","year":2019},plan,"test",work,capture,m)
        compute_seconds=time.monotonic()-begin
        members=[r for r in lst if r.get("member")]
        summary=lst[-1]
        assert summary["events"]>0 and summary["source"]=="brain"
        native=[r for r in members if r["kind"]=="native" and r["timeframe"]=="1m"]
        ev=pd.concat([raw[r["member"]] for r in members if r["kind"]=="events"])
        cutoff=int(pd.Timestamp("2020-01-01",tz="UTC").timestamp()*1000)
        assert (ev.label_end_ms>cutoff).any(),"year-end labels incorrectly censored despite available next-year bars"
        assert {"net_long_bp_15m","net_long_bp_60m","net_short_bp_240m"}.issubset(ev)
        expected=pd.concat([raw[r["member"]] for r in native]).set_index("decision_ms")
        # Compare *every* stored feature against the untouched vendor API on two
        # sample rows, across the basic and all nonlinear/structural families.
        original_market=m.minute_history("BTCUSDT",cutoff-1)
        idx=pd.to_datetime(expected.index[[len(expected)//3,2*len(expected)//3]],unit="ms",utc=True)
        vendor=m.pkg.features.feature_frame(original_market,"1m",context=m.context("BTCUSDT",2019,cutoff-1),sample_index=idx)
        np.testing.assert_array_equal(vendor.to_numpy(),expected.loc[idx.as_unit("ms").asi8,vendor.columns].to_numpy())
        # Two exact decision-time truncations. The large real-data audit remains separate.
        keys=ev[["coin","decision_ms"]].iloc[[len(ev)//3,2*len(ev)//3]].copy()
        features=["F_1m__ATR_REL__n14","F_1m__SMA__n10","atr_bp","layer_missing"]
        begin=time.monotonic()
        actual=_checker(m,work)(keys,features).set_index("decision_ms")
        prefix_seconds=time.monotonic()-begin
        for col in features[:2]:
            np.testing.assert_array_equal(actual[col].to_numpy(),expected.loc[actual.index,col].to_numpy())
        np.testing.assert_array_equal(actual.atr_bp.to_numpy(),ev.set_index("decision_ms").loc[actual.index,"atr_bp"].to_numpy())
        assert actual.layer_missing.eq(1).all()
        for r in members:
            assert r["study_sha"]==args.pin and r["size"]>0 and r["offset"]%512==0 and r["end_ms"]<cutoff
        print(json.dumps({"synthetic":True,"feature_commit":args.pin,"native_frames":summary["timeframes"],
                          "native_1m_features":len(native[0]["feature_cols"]),"event_rows":len(ev),
                          "next_year_labels":int((ev.label_end_ms>cutoff).sum()),"independent_prefix_rows":len(actual),
                          "prefix_mismatches":0,"archive_members":len(members),
                          "build_wall_s":round(compute_seconds,3),"prefix_wall_s":round(prefix_seconds,3),
                          "verified_spooling":audited(m.pkg.features),"all_vendor_cells_compared":int(vendor.size)}))


if __name__=="__main__":
    main()
