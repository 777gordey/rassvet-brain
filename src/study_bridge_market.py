"""Adapt sealed execution-price packs to the pinned STUDY close-boundary contract."""
from __future__ import annotations

import importlib
from functools import lru_cache
from pathlib import Path
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from assets import package_at
from ranges import RangeCache
from sealed import guard,SEAL


MIN=60_000
DAY=86_400_000
TFS=("1m","3m","5m","15m","30m","1h","2h","4h","12h","1d","1w","1M")
FINE=("1s","5s","15s","30s")
RAW=["ts_ms","open","high","low","close","volume","quote_volume","trades","taker_buy_base","taker_buy_quote","mark_open","mark_high","mark_low","mark_close"]


def year_bounds(y):
    a=int(pd.Timestamp(f"{y}-01-01",tz="UTC").timestamp()*1000)
    b=min(SEAL+1,int(pd.Timestamp(f"{y+1}-01-01",tz="UTC").timestamp()*1000))
    guard(a,b-1)
    return a,b


def ms(index):
    return pd.DatetimeIndex(index).as_unit("ms").asi8


def as_time(t):
    return pd.Timestamp(int(t),unit="ms",tz="UTC")


class Package:
    def __init__(self,sha,root):
        if not re.fullmatch(r"[a-f0-9]{40}",sha):
            raise ValueError("Full immutable feature commit required")
        dest=package_at(sha,root)
        mods=[]
        for name in ("study_features","study_events","study_layers"):
            mod=importlib.import_module(name)
            if Path(mod.__file__).resolve().parent.name!=dest.name:
                raise RuntimeError(f"Different {name} already imported in this worker")
            mods.append(mod)
        self.features,self.events,self.layers=mods
        self.sha=sha


def _read_range(cache,part,clock,first,last,columns=None):
    """Limit both network parquet column chunks and decoded rows to the requested range."""
    guard(part["start_ms"],part["end_ms"])
    guard(first,last-1)
    with cache.resolve(part) as opened:
        guard(first,last-1)
        pf=pq.ParquetFile(opened)
        if clock not in pf.schema_arrow.names:
            raise ValueError(f"{part.get('member')}: absent clock {clock}")
        pos=pf.schema.names.index(clock)
        rgs=[]
        for i in range(pf.num_row_groups):
            st=pf.metadata.row_group(i).column(pos).statistics
            if st is not None and st.has_min_max:
                lo,hi=int(st.min),int(st.max)
                guard(lo,hi)
                if lo<part["start_ms"] or hi>part["end_ms"]:
                    raise ValueError("Price/funding parquet clock outside authorized release period")
                if hi<first or lo>=last:
                    continue
            rgs.append(i)
        cols=None if columns is None else list(dict.fromkeys([clock,*[k for k in columns if k in pf.schema_arrow.names]]))
        guard(first,last-1)
        f=pf.read_row_groups(rgs,columns=cols).to_pandas()
    if not f.empty:
        guard(int(f[clock].min()),int(f[clock].max()))
        f=f[f[clock].between(first,last-1)].copy()
    return f


class Market:
    def __init__(self,plan,work,package=None,range_cache=None):
        self.plan=plan
        self.work=Path(work)
        self.work.mkdir(parents=True,exist_ok=True)
        self.pkg=package or Package(plan["study_sha"],self.work)
        self.cache=range_cache or RangeCache(self.work/"ranges",max_disk=1_000_000_000)
        self.prices={}
        for r in plan["prices"]:
            sym=r.get("coin",r.get("symbol"))
            if str(r.get("status","OK")).upper()!="OK" or int(r.get("rows",1))<=0:
                continue
            year=int(r.get("year",as_time(r["start_ms"]).year))
            guard(r["start_ms"],r["end_ms"])
            key=(sym,year)
            if key in self.prices:
                raise ValueError(f"Ambiguous duplicate price pack {key}")
            self.prices[key]=r
        self.fit_coins=sorted(c for c,r in plan.get("roles",{}).items() if (r.get("role") if isinstance(r,dict) else r)=="training")

    def markers(self,c):
        m=self.plan.get("layer_markers",{}).get(c,{})
        return {m["layer"]:m} if isinstance(m,dict) and m.get("layer") in {"L1","L2","L3","L4"} else m

    def member(self,c,y,kind,first,last,cols=None):
        item=self.prices.get((c,y))
        name,clock=("bars.parquet","ts_ms") if kind=="bars" else ("funding.parquet","funding_ms")
        if not item:
            return pd.DataFrame(columns=[clock,*[v for v in (cols or []) if v!=clock]])
        part=dict(item,member=name)
        if item.get("member")!=name:
            part.pop("offset",None)
            part.pop("size",None)
        return _read_range(self.cache,part,clock,first,last,cols)

    def raw(self,c,first,last,kind="bars",cols=None):
        if first>=last:
            return pd.DataFrame()
        guard(first,last-1)
        parts=[]
        for sym,y in sorted(self.prices):
            if sym!=c:
                continue
            item=self.prices[(c,y)]
            a,b=max(first,item["start_ms"]),min(last,item["end_ms"]+1)
            if a<b:
                f=self.member(c,y,kind,a,b,cols)
                if len(f):
                    parts.append(f)
        clock="ts_ms" if kind=="bars" else "funding_ms"
        if not parts:
            return pd.DataFrame(columns=[clock,*[v for v in (cols or []) if v!=clock]])
        f=pd.concat(parts,ignore_index=True).sort_values(clock)
        if f[clock].duplicated().any():
            raise ValueError(f"Duplicate {kind} timestamps for {c}")
        return f

    def context(self,c,y,cutoff):
        # Match upstream's reader contract: native year denotes provider archive year,
        # whose final minute becomes visible on January 1 at 00:00 of the next year.
        def reader(sym,year,columns):
            a,b=year_bounds(year)
            b=min(b,cutoff-MIN+1)
            if a>=b:
                return pd.DataFrame(columns=columns,index=pd.DatetimeIndex([],tz="UTC"))
            f=self.raw(sym,a,b,cols=columns)
            idx=pd.to_datetime(f.pop("ts_ms")+MIN,unit="ms",utc=True)
            f.index=pd.DatetimeIndex(idx,name="timestamp")
            return f
        return self.pkg.layers.peer_context(c,y,self.fit_coins,reader)

    def minute_history(self,c,cutoff):
        """Only fully closed minutes at or before cutoff, starting at observed listing."""
        if cutoff>SEAL+1:
            raise ValueError("Unsealed feature cutoff")
        guard(0,min(cutoff,SEAL))
        b=max(0,cutoff-MIN+1)
        f=self.raw(c,0,b,cols=RAW)
        if f.empty:
            raise ValueError(f"{c}: no closed minute price data under cutoff")
        f=f.rename(columns={"taker_buy_base":"taker_buy_volume"})
        idx=pd.to_datetime(f.pop("ts_ms")+MIN,unit="ms",utc=True)
        f.index=pd.DatetimeIndex(idx,name="timestamp")
        if "mark_close" in f:
            f["mark_price"]=f.mark_close
        tick=self.plan.get("ticks",{}).get(c)
        if tick is not None:
            tick=tick["tick"] if isinstance(tick,dict) else tick
            ready=int(self.plan.get("tick_available_ms",{}).get(c,0))
            f["tick_size"]=np.where(ms(f.index)>=ready,tick,np.nan)
        required={"open","high","low","close","volume"}
        if not required.issubset(f):
            raise ValueError("STUDY input lacks OHLCV")
        funding=self.raw(c,0,min(cutoff+1,SEAL+1),"funding",["rate","mark"])
        f["funding_missing"]=np.uint8(1)
        f["funding_rate"]=0.
        if len(funding):
            obs=funding.set_index(pd.to_datetime(funding.funding_ms,unit="ms",utc=True)).rate
            # Match the producer's knowledge clock: posted settlements are visible at
            # the first minute close following the actual settlement timestamp.
            stamp=obs.index.ceil("min")
            f["funding_settlement"]=obs.set_axis(stamp).groupby(level=0).sum().reindex(f.index,fill_value=0)
            rate=obs.set_axis(stamp).groupby(level=0).last().reindex(f.index,method="ffill",tolerance=pd.Timedelta("24h"))
            f["funding_rate"]=rate.fillna(0.)
            f["funding_change"]=obs.diff().set_axis(stamp).groupby(level=0).last().reindex(f.index,method="ffill",tolerance=pd.Timedelta("24h"))
            f["funding_missing"]=rate.isna().astype("uint8")
        markers=self.markers(c)
        # Use economic archive year, not the next year's first availability boundary.
        years=(f.index-pd.Timedelta(milliseconds=1)).year
        out=[]
        for year,g in f.groupby(years,sort=False):
            out.append(self.pkg.layers.enrich_minutes(markers,c,int(year),g))
        return pd.concat(out)

    def seconds_days(self,c,year,minute):
        yield from self.pkg.layers.load_layers(self.markers(c),c,year,minute)


def atr(package,minute):
    values=[]
    for _,g in minute.groupby(package.features._groups(minute,"1m"),sort=False):
        prev=g.close.shift()
        tr=pd.concat([g.high-g.low,(g.high-prev).abs(),(g.low-prev).abs()],axis=1).max(axis=1)
        smooth=package.features._smooth(tr,14,wilder=True)
        values.append((smooth/g.close*10000).astype("float32"))
    return pd.concat(values) if values else pd.Series(index=minute.index,dtype="float32")


def state_series(package,bars,tf):
    """Use raw causal starts before the upstream study scorer's future-resolution filter."""
    events=package.events
    flags=pd.DataFrame(index=bars.index)
    flags["cusum"]=False
    flags["swing"]=False
    flags["pullback_state"]=0
    flags["event_type"]=""
    for _,g in bars.groupby(package.features._groups(bars,tf),sort=False):
        state_votes=pd.Series(0,index=g.index,dtype="int16")
        cs=events.cusum_events(g)
        if not cs.empty:
            flags.loc[cs.timestamp,"cusum"]=True
            flags.loc[cs.timestamp,"event_type"]="cusum"
        index=ms(g.index)
        for cut in events.ZIGZAG:
            starts,_,direction,_,kind,_,_=events.swings(g.close.to_numpy(float),g.volume.to_numpy(float),index,cut)
            if not len(starts):
                continue
            times=g.index.take(starts)
            flags.loc[times,"swing"]=True
            for idx,name in ((0,"turn"),(1,"pullback_onset"),(2,"pullback_bounce")):
                hit=kind==idx
                if not hit.any():
                    continue
                t=times[hit]
                flags.loc[t,"event_type"]=name
                # Onset is adverse to the prevailing trend; a bounce/turn points
                # in its direction. Simultaneous registered cuts each cast one vote.
                state_votes.loc[t]+=direction[hit]*(-1 if idx==1 else 1)
        flags.loc[g.index,"pullback_state"]=np.sign(state_votes).astype("int8")
    return flags
