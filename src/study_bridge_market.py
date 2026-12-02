"""Adapt sealed execution-price packs to the pinned STUDY close-boundary contract."""
from __future__ import annotations

import importlib
from contextlib import contextmanager
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import re
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from assets import package_at,stream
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
            if not Path(mod.__file__).is_file():
                mod=importlib.reload(mod)
            mods.append(mod)
        self.features,self.events,self.layers=mods
        from data_transport import install
        install(self.layers)
        self.sha=sha


def matrix_funding(base, funding, year):
    """Reproduce matrix.inputs' second pass over older producer minute editions."""
    if "funding_settlement" in base and base.funding_settlement.notna().any():
        return "present_in_producer_minutes"
    if funding.empty:
        return "missing_settlement_source"
    times=pd.to_datetime(funding.funding_ms,unit="ms",utc=True)
    window=times.dt.year.between(year-1,year+1)
    observations=funding.loc[window].set_index(pd.DatetimeIndex(times[window])).rate.sort_index()
    observations=observations[~observations.index.duplicated(keep="last")]
    if observations.empty:
        return "missing_settlement_source"
    visible=observations.index.ceil("min")
    base["funding_settlement"]=observations.groupby(visible).sum().reindex(base.index,fill_value=0)
    change=observations.diff().set_axis(visible).groupby(level=0).last()
    base["funding_change"]=change.reindex(base.index,method="ffill",tolerance=pd.Timedelta("24h"))
    return "matrix_inputs_fallback_from_sealed_funding"


# night2-prices-r2 stored the entire first funding month for these two listings.
# Confirmed with exact tar header, parquet footer and timestamp-column byte ranges.
# (tar SHA256, declared first ms, physical first ms, physical count, pre-start count)
FUNDING_RECEIPTS={
    "SOLUSDT":("98463bb10e3ed4fea0f988e3aca866933a01ec4b604ef5e2f5e5e347885ff737",1600041600000,1600012800004,328,1),
    "ZECUSDT":("4380c80da585f5d1caf4a121b025401a45fba32323ab8608bab9836ca03e2d04",1580860800000,1580803200001,995,2),
}


def raw_price_resolver(cache):
    """Expose the strictly declared funding interval of the two audited immutable releases."""
    clipped={}

    @contextmanager
    def resolve(part):
        symbol=part.get("coin")
        known=FUNDING_RECEIPTS.get(symbol)
        expected_url=f"https://github.com/777gordey/rassvet-brain/releases/download/night2-prices-r2/{symbol}_2020.tar"
        if part.get("member")!="funding.parquet" or not known or part.get("url")!=expected_url:
            with cache.resolve(part) as opened:
                yield opened
            return
        sha,start,physical_first,count,excluded=known
        lo,hi=guard(part["start_ms"],part["end_ms"])
        if (part.get("sha256"),lo,hi)!=(sha,start,1609459199999):
            raise ValueError(f"{symbol} historical funding receipt identity mismatch")
        if symbol not in clipped:
            with cache.resolve(part) as opened:
                pf=pq.ParquetFile(opened)
                col=pf.schema.names.index("funding_ms")
                stats=[pf.metadata.row_group(i).column(col).statistics for i in range(pf.num_row_groups)]
                if not stats or not all(s and s.has_min_max for s in stats) or pf.metadata.num_rows!=count:
                    raise ValueError(f"{symbol} historical funding footer differs from audited release")
                first,last=guard(min(int(s.min) for s in stats),max(int(s.max) for s in stats))
                if first!=physical_first or last!=1609430400010 or last>hi:
                    raise ValueError(f"{symbol} historical funding footer clock differs from audited release")
                table=pf.read()
            clock=table.column("funding_ms")
            t=clock.to_numpy()
            if clock.null_count or not len(t) or not np.all(np.diff(t)>0):
                raise ValueError(f"{symbol} invalid historical funding clock")
            guard(int(t[0]),int(t[-1]))
            if (int(t[0]),int(t[-1]),int(np.sum(t<lo)))!=(first,last,excluded):
                raise ValueError(f"{symbol} historical funding rows differ from audited release")
            table=table.filter(pc.greater_equal(clock,lo))
            dest=BytesIO()
            pq.write_table(table,dest)
            clipped[symbol]=dest.getvalue()
        guard(lo,hi)
        with BytesIO(clipped[symbol]) as bounded:
            yield bounded
    return resolve


def _read_range(resolve,part,clock,first,last,columns=None):
    """Limit both network parquet column chunks and decoded rows to the requested range."""
    guard(part["start_ms"],part["end_ms"])
    guard(first,last-1)
    with resolve(part) as opened:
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
        self.price_resolve=raw_price_resolver(self.cache)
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
        self.mode=plan.get("source",plan.get("source_mode","brain"))
        raw=plan.get("study_minutes",[])
        if isinstance(raw,dict):
            raw=[x for group in raw.values() for x in (group if isinstance(group,list) else [group])]
        self.study_minutes={(r.get("coin",r.get("symbol")),int(r["year"])):r for r in raw if isinstance(r,dict)}
        self.unverified=set()
        self.source_digests={}
        self.execution={}
        self.raw_input_parity={}
        self.matrix_funding_inputs={}

    def compare_base(self,c,year,ours,src):
        ix=ours.index.intersection(src.index)
        fields={}
        for field in ("open","high","low","close","volume","quote_volume","trades",
                      "taker_buy_volume","mark_price","index_price","tick_size","funding_rate","funding_change"):
            if field not in ours or field not in src:
                fields[field]=dict(own_column=field in ours,supplied_column=field in src)
                continue
            x=ours.loc[ix,field].to_numpy(dtype=float)
            y=src.loc[ix,field].to_numpy(dtype=float)
            a,b=np.isfinite(x),np.isfinite(y)
            both=a&b&(x!=y)
            fields[field]=dict(finite_different=int(both.sum()),own_missing=int((~a&b).sum()),
                               supplied_missing=int((a&~b).sum()),
                               max_abs_delta=float(np.abs(x[both]-y[both]).max()) if both.any() else 0.)
        self.raw_input_parity[f"{c}:{year}"]=dict(common_rows=len(ix),own_only=len(ours.index)-len(ix),
                                                supplied_only=len(src.index)-len(ix),fields=fields)

    def markers(self,c):
        m=self.plan.get("layer_markers",{}).get(c,{})
        return {m["layer"]:m} if isinstance(m,dict) and m.get("layer") in {"L1","L2","L3","L4"} else m

    def producer(self,c,y):
        source=self.plan.get("study_plans",{}).get(f"{c}:{y}",{})
        if source:
            if source.get("feature_commit") and source["feature_commit"]!=self.plan["study_sha"]:
                raise ValueError(f"{c}/{y}: producer plan uses a different feature commit")
            assigned=set(self.fit_coins)
            if set(source.get("peers",[]))-assigned:
                raise ValueError(f"{c}/{y}: producer peers include nontraining instrument")
        return source

    def provider(self,c,y,lo,hi,columns=None):
        """Producer raw OHLCV (right-close timestamp), cryptographically pinned by release digest."""
        ref=self.study_minutes.get((c,y))
        if not ref:
            if (c,y) in self.prices:
                self.unverified.add(f"{c}:{y}:missing_producer_minute_digest")
            return None
        url=ref.get("url",ref.get("browser_download_url",""))
        exact=f"https://github.com/777gordey/rassvet-study/releases/download/events-v1-{c}/minutes_{c}_{y}.parquet"
        sha=(ref.get("sha256") or ref.get("digest") or "").removeprefix("sha256:").lower()
        if url!=exact or not re.fullmatch(r"[a-f0-9]{64}",sha):
            raise ValueError(f"{c}/{y}: unexpected or unauthenticated producer raw member")
        a,b=year_bounds(y)
        p=stream(dict(url=url,sha256=sha,start_ms=a,end_ms=b-1),self.work/"study_minutes")
        self.source_digests[f"{c}:{y}"]=sha
        guard(a,b-1)
        pf=pq.ParquetFile(p)
        clock=next((k for k in ("timestamp","__index_level_0__") if k in pf.schema_arrow.names),None)
        if clock is None:
            raise ValueError("Producer raw minutes lack timestamp column")
        from study_bridge_supplied import _arrow_clock,_as_ms
        unit=_arrow_clock(pf.schema_arrow.field(clock).type,clock,{})
        col=pf.schema.names.index(clock)
        blocks=[]
        for i in range(pf.num_row_groups):
            st=pf.metadata.row_group(i).column(col).statistics
            if st is None or not st.has_min_max:
                raise ValueError("Producer minute row group lacks coverage statistics")
            start,end=_as_ms(st.min,unit),_as_ms(st.max,unit)
            # Availability midnight can belong to the prior economic minute.
            guard(start-1,end-1)
            if start<a or end>b:
                raise ValueError("Producer raw minute outside economic release year")
            if end>=lo and start<hi:
                blocks.append(i)
        keep=None if columns is None else list(dict.fromkeys([clock,*columns]))
        guard(a,b-1)
        f=pf.read_row_groups(blocks,columns=keep).to_pandas(ignore_metadata=True)
        tag=f.pop(clock)
        f.index=pd.DatetimeIndex(pd.to_datetime(tag,utc=True,unit=unit if pd.api.types.is_integer_dtype(tag) else None),name="timestamp")
        if len(f):
            times=ms(f.index)
            guard(times.min()-1,times.max()-1)
            f=f.loc[(times>=lo)&(times<hi)]
        return f

    def member(self,c,y,kind,first,last,cols=None):
        item=self.prices.get((c,y))
        name,clock=("bars.parquet","ts_ms") if kind=="bars" else ("funding.parquet","funding_ms")
        if not item:
            return pd.DataFrame(columns=[clock,*[v for v in (cols or []) if v!=clock]])
        part=dict(item,member=name)
        if item.get("member")!=name:
            part.pop("offset",None)
            part.pop("size",None)
        return _read_range(self.price_resolve,part,clock,first,last,cols)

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
            if self.mode=="study":
                exact=self.provider(sym,year,a,min(b+1,cutoff+1),columns)
                if exact is not None:
                    return exact
            b=min(b,cutoff-MIN+1)
            if a>=b:
                return pd.DataFrame(columns=columns,index=pd.DatetimeIndex([],tz="UTC"))
            f=self.raw(sym,a,b,cols=columns)
            idx=pd.to_datetime(f.pop("ts_ms")+MIN,unit="ms",utc=True)
            f.index=pd.DatetimeIndex(idx,name="timestamp")
            return f
        source=self.producer(c,y) if self.mode=="study" else {}
        if self.mode=="study" and not source:
            self.unverified.add(f"{c}:{y}:missing_producer_peer_plan")
        peers=source.get("peers",self.fit_coins)
        ctx=self.pkg.layers.peer_context(c,y,peers,reader)
        if source and not source.get("ranks_complete"):
            ctx={k:v for k,v in ctx.items() if not k.startswith("rank_") and k!="market_up_share"}
        return ctx

    def minute_history(self,c,cutoff,feature_year=None):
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
        self.execution[c]=f[[v for v in ("open","high","low","close","mark_open") if v in f]]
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
            rate=obs.reindex(f.index,method="ffill",tolerance=pd.Timedelta("24h"))
            f["funding_rate"]=rate.fillna(0.)
            actual=obs.set_axis(stamp).groupby(level=0).sum()
            cadence=actual.index.to_series().diff()
            f["funding_change"]=actual.diff().where(cadence.eq(cadence.shift())).reindex(f.index,method="ffill",tolerance=pd.Timedelta("24h"))
            f["funding_missing"]=rate.isna().astype("uint8")
        markers=self.markers(c)
        # Use economic archive year, not the next year's first availability boundary.
        years=(f.index-pd.Timedelta(milliseconds=1)).year
        if self.mode=="study":
            y=int(feature_year if feature_year is not None else as_time(cutoff).year)
            source=self.producer(c,y)
            if not source:
                self.unverified.add(f"{c}:{y}:missing_producer_layer_plan")
            else:
                markers=source.get("markers",{})
            pieces=[]
            for archive_year,g in f.groupby(years,sort=False):
                aa,bb=year_bounds(int(archive_year))
                exact=self.provider(c,int(archive_year),aa,min(bb+1,cutoff+1))
                fallback=g.drop(columns=["tick_size"],errors="ignore")
                if exact is not None:
                    self.compare_base(c,archive_year,g,exact)
                pieces.append(exact if exact is not None else fallback)
            original=pd.concat(pieces).sort_index()
            if original.index.has_duplicates:
                raise ValueError("Overlapping exact producer minute years")
            funding_source=matrix_funding(original,funding,y)
            self.matrix_funding_inputs[f"{c}:{y}"]=funding_source
            if funding_source=="missing_settlement_source":
                self.unverified.add(f"{c}:{y}:missing_producer_funding_fallback")
            # matrix.publish enriches the full previous history using THIS
            # shard's markers/year, and uses the raw, already produced base.
            return self.pkg.layers.enrich_minutes(markers,c,y,original)
        out=[]
        for year,g in f.groupby(years,sort=False):
            out.append(self.pkg.layers.enrich_minutes(markers,c,int(year),g))
        return pd.concat(out)

    def seconds_days(self,c,year,minute,markers=None):
        yield from self.pkg.layers.load_layers(self.markers(c) if markers is None else markers,c,year,minute)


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
