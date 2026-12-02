"""Sealed quarter inputs from verified, date-bounded Parquet release members.

The resolver may yield a Path or an independently seekable binary handle. It is
responsible for verifying upstream producer/member provenance before returning.
Only selected Parquet columns and overlapping row groups are decoded at a time.
"""
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from heapq import merge
from itertools import groupby
from functools import lru_cache
from datetime import datetime, timezone
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from model_targets import TARGETS
from sealed import guard, SEAL
from simulator import Bar


MIN=60_000
CLOCK={"events":"decision_ms","dense":"decision_ms","bars":"ts_ms","seconds":"ts_ms","funding":"funding_ms"}
MINUTE_COLUMNS=["ts_ms","open","high","low","close","mark_open","mark_high","mark_low","mark_close"]
SECOND_COLUMNS=["ts_ms","open","high","low","close"]


def _tf(name):
    base=name[5:] if name.startswith("lag1_") else name
    return base[2:].split("__",1)[0] if base.startswith("F_") and "__" in base else None


@lru_cache(maxsize=4096)
def _month_start(day):
    t=datetime.fromtimestamp(day*86400,timezone.utc)
    return int(t.replace(day=1).timestamp()*1000)


@lru_cache(maxsize=4096)
def _year(day):
    return datetime.fromtimestamp(day*86400,timezone.utc).year


class DecisionClocks:
    """Actual scanner clock by symbol/year, from immutable matrix member declarations."""
    def __init__(self,store,default,overrides,age_override):
        self.default=default
        self.age_override=age_override
        self.years=defaultdict(dict)
        self.versions=defaultdict(set)
        self.days=defaultdict(lambda:defaultdict(int))
        for coin,years in (overrides or {}).items():
            for year,millis in years.items():
                self._accept(coin,int(year),int(millis))
        for (kind,coin),items in store.parts.items():
            if kind not in ("events","dense"):
                continue
            for p in items:
                first=_year(p["start_ms"]//86_400_000)
                last=_year(p["end_ms"]//86_400_000)
                if "year" in p and not first==last==int(p["year"]):
                    raise ValueError(f"{coin}: scanner member outside declared year")
                for year in range(first,last+1):
                    if "clock_ms" in p:
                        self._accept(coin,year,int(p["clock_ms"]))
                    elif year not in self.years[coin]:
                        self._accept(coin,year,default)
                    if p.get("version"):
                        self.versions[(coin,year)].add(str(p["version"]))
                if kind=="dense":
                    period=self.years[coin][first]
                    a,b=p["start_ms"],p["end_ms"]
                    regular=(a%period==0 and b%period==0 and p.get("rows")==1+(b-a)//period)
                    for day in range(a//86_400_000,b//86_400_000+1):
                        begin=max(a,day*86_400_000)
                        end=min(b,(day+1)*86_400_000-period)
                        self.days[coin][day]+=1+(end-begin)//period if regular and end>=begin else 0
        for key,versions in self.versions.items():
            if len(versions)>1:
                raise ValueError(f"mixed scanner versions for {key}")
            period=self.years[key[0]][key[1]]
            if ("v1" in versions and period!=60_000) or ("v2" in versions and period!=5000):
                raise ValueError(f"{key}: original matrix version and clock disagree")

    def _accept(self,coin,year,period):
        if period not in (5000,60_000) or self.years[coin].get(year,period)!=period:
            raise ValueError(f"{coin}/{year}: scanner period missing or contradictory")
        self.years[coin][year]=period

    def at(self,coin,t):
        return self.years.get(coin,{}).get(_year(int(t)//86_400_000),self.default)

    def many(self,coin,ts):
        years=ts.astype("datetime64[ms]").astype("datetime64[Y]").astype(np.int64)+1970
        unique,inverse=np.unique(years,return_inverse=True)
        return np.array([self.years.get(coin,{}).get(int(year),self.default) for year in unique])[inverse]

    def age(self,coin,t):
        if self.age_override is None:
            return self.at(coin,t)
        custom=self.age_override.get(coin) if isinstance(self.age_override,dict) else self.age_override
        if isinstance(custom,dict):
            year=_year(int(t)//86_400_000)
            custom=custom.get(year,custom.get(str(year)))
        return self.at(coin,t) if custom is None else int(custom)

    def max_age(self,coin):
        values=self.age_override.get(coin) if isinstance(self.age_override,dict) else self.age_override
        if isinstance(values,dict):
            return max([60_000,*map(int,values.values())])
        return max(60_000,int(values or 0))

    def coverage(self,coins,first,last):
        begin,end=_year(first//86_400_000),_year((last-1)//86_400_000)
        result={}
        for coin in sorted(coins):
            result[coin]={}
            for year,ms in self.years.get(coin,{}).items():
                if begin<=year<=end:
                    versions=self.versions.get((coin,year),set())
                    observed={d:n for d,n in self.days[coin].items()
                              if _year(d)==year and first//86_400_000<=d<=(last-1)//86_400_000}
                    result[coin][str(year)]={"clock_ms":ms,"original_matrix_version":next(iter(versions),None),
                                            "v1_clock_in_v2":self.default==5000 and ms==60_000,
                                            "full_utc_days":sorted(d for d,n in observed.items() if n==86_400_000//ms),
                                            "partial_utc_days":sorted(d for d,n in observed.items() if n!=86_400_000//ms)}
        return result


class NativeClock:
    def __init__(self,tf,anchor):
        found=re.fullmatch(r"([1-9][0-9]*)([smhdwM])",tf)
        if not found:
            raise ValueError(f"unrecognized STUDY timeframe {tf}")
        n=int(found[1]); unit=found[2]
        self.month=unit=="M"
        if self.month and n!=1:
            raise ValueError("multi-month index must declare an explicit native close calendar")
        self.width=32*86_400_000 if self.month else n*{"s":1000,"m":MIN,"h":60*MIN,"d":1440*MIN,"w":10080*MIN}[unit]
        self.anchor=anchor%self.width

    def one(self,t):
        return _month_start(t//86_400_000) if self.month else ((t-self.anchor)//self.width)*self.width+self.anchor

    def many(self,ts):
        if self.month:
            days,inverse=np.unique(ts//86_400_000,return_inverse=True)
            return np.array([_month_start(int(d)) for d in days])[inverse]
        return ((ts-self.anchor)//self.width)*self.width+self.anchor


def _norm(t):
    n=int(t)
    return n//1000 if n>100_000_000_000_000 else n


@contextmanager
def local(part):
    guard(part["start_ms"],part["end_ms"])
    p=Path(part["path"])
    with p.open("rb") as f:
        yield f


def _finite(x):
    return float(x) if x is not None and math.isfinite(float(x)) else None


class TableStore:
    def __init__(self,parts,resolve,check_stats=True):
        self.parts=defaultdict(list)
        self.resolve=resolve or local
        self.check_stats=check_stats
        self.physical_columns={}
        for item in parts:
            p=dict(item)
            kind,coin=p["kind"],p["coin"]
            if kind=="native":
                kind="native:"+p["timeframe"]
            if (kind not in CLOCK and not kind.startswith("native:")) or not coin:
                raise ValueError("unrecognized table kind or empty symbol")
            lo,hi=guard(p["start_ms"],p["end_ms"])
            p.update(start_ms=lo,end_ms=hi)
            self.parts[(kind,coin)].append(p)
        for (kind,c),items in self.parts.items():
            items.sort(key=lambda i:(i["start_ms"],i["end_ms"]))
            if any(a["end_ms"]>=b["start_ms"] for a,b in zip(items,items[1:])):
                raise ValueError(f"overlapping {kind} input partitions for {c}")

    def overlapping(self,kind,coin,first,last):
        return (p for p in self.parts.get((kind,coin),[]) if p["start_ms"]<last and p["end_ms"]>=first)

    def read(self,kind,coin,first,last,cols,*,required=(),batch_size=8192,missing_ok=True,
             times=None,locations=None):
        if first>=last:
            return
        guard(first,last-1)
        cols=list(dict.fromkeys(cols))
        clock="decision_ms" if kind.startswith("native:") else CLOCK[kind]
        if clock not in cols:
            cols.insert(0,clock)
        for part in self.overlapping(kind,coin,first,last):
            aliases=part.get("columns_map",{})
            constants=part.get("constants",{})
            first_part,last_part=part["start_ms"],part["end_ms"]
            part_id=f"{kind}:{coin}:{first_part}"
            if locations is not None and part_id not in locations:
                continue
            guard(first_part,last_part)
            with self.resolve(part) as opened:
                guard(first_part,last_part)
                pf=pq.ParquetFile(opened)
                p_names=set(pf.schema_arrow.names)
                amap={c:aliases.get(c,c) for c in cols}
                if amap[clock] not in p_names:
                    raise ValueError(f"{kind} missing clock {clock} in {coin}")
                absent={c for c in cols if amap[c] not in p_names and c not in constants and c!="coin"}
                bad=absent.intersection(required)
                if bad or (absent and not missing_ok):
                    raise ValueError(f"{kind} {coin} missing required {sorted(bad or absent)}")
                physical=list(dict.fromkeys(v for k,v in amap.items() if v in p_names))
                serial=pf.schema.names.index(amap[clock])
                groups=[]
                for i in range(pf.num_row_groups):
                    if locations is not None and i not in locations[part_id]:
                        continue
                    st=pf.metadata.row_group(i).column(serial).statistics
                    if st is not None and st.has_min_max:
                        a,b=_norm(st.min),_norm(st.max)
                        if self.check_stats:
                            duration=MIN if kind=="bars" else 1000 if kind=="seconds" else 1
                            guard(a,b+duration-1)
                            if a<first_part or b>last_part:
                                raise ValueError(f"{coin} {kind} row-group outside its declared period")
                        if b<first or a>=last:
                            continue
                        if times is not None:
                            j=times.searchsorted(a)
                            if j==len(times) or times[j]>b:
                                continue
                    groups.append(i)
                if not groups:
                    continue
                prev=None
                locate="__rg" in cols or "__part" in cols
                streams=((i,[i]) for i in groups) if locate else [(-1,groups)]
                stream=((i,batch) for i,rs in streams for batch in pf.iter_batches(
                    batch_size=batch_size,row_groups=rs,columns=physical,use_threads=False))
                for rg,batch in stream:
                    guard(first_part,last_part)
                    physical_frame=batch.to_pandas()
                    if physical_frame.empty:
                        continue
                    # Check the whole physical batch before narrowing the rows.
                    # A sparse screening lookup may need only one event and may
                    # request thousands of unavailable native columns.
                    values=pd.to_numeric(physical_frame[amap[clock]],errors="raise").to_numpy(np.int64)
                    values=np.where(values>100_000_000_000_000,values//1000,values)
                    guard(values.min(),values.max())
                    if values.min()<first_part or values.max()>last_part:
                        raise ValueError(f"row outside sealed {kind} partition")
                    if kind!="events" and ((np.diff(values)<=0).any() or (prev is not None and values[0]<=prev)):
                        raise ValueError(f"non-monotone {kind} clock in {coin}")
                    prev=int(values[-1])
                    if "coin" in cols and amap["coin"] in p_names and (physical_frame[amap["coin"]]!=coin).any():
                        raise ValueError("symbol suffix disagrees with parquet rows")
                    mask=(values>=first)&(values<last)
                    if times is not None:
                        mask &= np.isin(values,times)
                    if not mask.any():
                        continue
                    if not mask.all():
                        physical_frame=physical_frame.loc[mask]
                        values=values[mask]
                    out={}
                    for c in cols:
                        if c=="coin" and amap[c] not in p_names:
                            out[c]=coin
                        elif c=="__rg":
                            out[c]=rg
                        elif c=="__part":
                            out[c]=part_id
                        elif amap[c] in p_names:
                            out[c]=physical_frame[amap[c]].to_numpy(copy=False)
                        elif kind=="events" and _tf(c) is not None and ("native:"+_tf(c),coin) in self.parts:
                            # The native frame supplies this column once at its
                            # true close. Do not construct a dummy wide array.
                            continue
                        else:
                            out[c]=constants.get(c,np.nan)
                    f=pd.DataFrame(out,index=range(len(physical_frame)))
                    f[clock]=values
                    if not f.empty:
                        f.attrs["stored_columns"]={c for c in cols if amap[c] in p_names or c in constants}
                        yield f

    def records(self,kind,coin,first,last,columns,required):
        # A chronological merge parks one iterator per coin and native clock.
        # Keep a compact array batch behind each cursor and materialize only the
        # current record. Eager dict lists multiply across all parked cursors.
        for frame in self.read(kind,coin,first,last,columns,required=required,batch_size=1024):
            names=tuple(frame.columns)
            for row in frame.itertuples(index=False,name=None):
                yield dict(zip(names,row))


class EventSource:
    def __init__(self,owner,first=0,last=SEAL+1,coins=None):
        self.owner,self.first,self.last=owner,first,last
        self.coins=sorted(owner.roles) if coins is None else sorted(coins)
        self.available_columns=set(["coin","decision_ms","atr_bp","pullback_state",*TARGETS,*owner.features])
        self.available_columns.update("lag1_"+f for f in [*owner.features,"atr_bp"])

    def filtered(self,first,last,roles,cap,seed):
        return EventSource(self.owner,max(first,self.first),min(last,self.last),set(roles)&set(self.coins))

    def __call__(self,columns):
        yield from self._read(columns)

    def _read(self,columns,times=None,locations=None):
        want=list(dict.fromkeys(columns))
        partcols=list(dict.fromkeys([*want,*([self.owner.event_filter[0]] if self.owner.event_filter else [])]))
        for coin in self.coins:
            physical=[self.owner.target_map.get(c,c) for c in partcols]
            physical=list(dict.fromkeys(["decision_ms",*physical]))
            mandatory={"decision_ms",*(self.owner.target_map.get(c,c) for c in partcols if c in TARGETS)}
            if self.owner.event_filter:
                mandatory.add(self.owner.event_filter[0])
            for f in self.owner.store.read("events",coin,self.first,self.last,physical,required=mandatory,
                                           times=times,locations=locations):
                mapped=f.copy(deep=False)
                for canon,src in self.owner.target_map.items():
                    if canon in partcols:
                        mapped[canon]=f[src]
                if self.owner.event_filter:
                    key,values=self.owner.event_filter
                    mapped=mapped[mapped[key].isin(values)]
                if mapped.empty:
                    continue
                stored=f.attrs.get("stored_columns",set())
                projected=[c for c in want if c not in stored and self.owner.has_native(coin,_tf(c))]
                if projected:
                    mapped=self.owner.native_at(coin,mapped,projected)
                lagcols=[c for c in want if c.startswith("lag1_") and c not in projected and c not in stored]
                if lagcols and self.owner.store.parts.get(("dense",coin)):
                    mapped=self._fill_lag(coin,mapped,lagcols)
                yield mapped[want]

    def _fill_lag(self,coin,frame,cols):
        # Exact closed scanner clock. Looking up the preceding sparse event would
        # delay by an outcome-dependent duration and invalidate the leak attack.
        src=[s[5:] for s in cols]
        ts=frame.decision_ms.to_numpy(np.int64)
        compare=ts-self.owner.decision_clocks.many(coin,ts)
        a,b=max(0,int(compare.min())),int(compare.max())+1
        dense=self.owner.store.read("dense",coin,a,b,["decision_ms",*src],times=np.unique(compare))
        blocks=[d for d in dense]
        if not blocks:
            return frame
        prior=pd.concat(blocks,ignore_index=True).set_index("decision_ms")
        if prior.index.has_duplicates:
            raise ValueError("duplicate lag source timestamp")
        out=frame.copy()
        for name,c in zip(src,cols):
            missing=out[c].isna().to_numpy()
            if missing.any():
                out.loc[missing,c]=prior[name].reindex(compare[missing]).to_numpy()
        return out

    def lookup(self,keys,cols):
        parts=[]
        for coin,k in keys.groupby("coin",sort=False,observed=True):
            t=k.decision_ms
            src=self.filtered(int(t.min()),int(t.max())+1,[coin],None,0)
            loc=None
            if {"__part","__rg"}.issubset(k.columns):
                loc={p:set(g["__rg"]) for p,g in k.groupby("__part",observed=True)}
            for hit in src._read(["coin","decision_ms",*cols],np.sort(t.to_numpy()),loc):
                parts.append(hit)
        return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=["coin","decision_ms",*cols])

    def sample_training(self,cols,coins,first,last,label_cutoff,cap,seed):
        return self.sample_where(cols,coins,first,last,label_cutoff,cap,seed)

    def sample_where(self,cols,coins,first,last,label_cutoff,cap,seed,field=None,boundary=None,high=None):
        from models import stable_hash
        meta=["coin","decision_ms","__part","__rg"]
        if field:
            meta.append(field)
        if label_cutoff is not None:
            meta.append("label_end_ms")
        src=self.filtered(first,last,coins,None,seed)
        keys=[]
        seen,n=0,0
        for f in src(meta):
            if field:
                raised=f[field]>boundary
                f=f.loc[raised if high else ~raised]
            if label_cutoff is not None:
                f=f.loc[f.label_end_ms<=label_cutoff]
            if not len(f):
                continue
            seen+=len(f)
            f=f[["coin","decision_ms","__part","__rg"]].copy()
            f["h"]=stable_hash(f,seed)
            f=f.nsmallest(cap,"h")
            keys.append(f)
            n+=len(f)
            if n>cap*1.5:
                keys=[pd.concat(keys,ignore_index=True).nsmallest(cap,"h")]
                n=len(keys[0])
        cols=list(dict.fromkeys(cols))
        if not keys:
            return pd.DataFrame(columns=cols),seen
        wanted=pd.concat(keys,ignore_index=True).nsmallest(cap,"h")
        result=src.lookup(wanted,cols)
        if len(result)!=len(wanted) or result.duplicated(["coin","decision_ms"]).any():
            raise ValueError("sampled feature row group no longer matches index pass")
        return result[cols].sort_values(["decision_ms","coin"],ignore_index=True),seen

    def earliest(self,coins,last):
        # Read actual listing/event timestamps, never use an assumed month start.
        minima=[]
        for coin in set(coins)&set(self.coins):
            for part in self.owner.store.overlapping("events",coin,self.first,min(self.last,last)):
                a=max(self.first,part["start_ms"])
                b=min(last,self.last,part["end_ms"]+1)
                seen=None
                for frame in self.filtered(a,b,[coin],None,0)(["coin","decision_ms"]):
                    t=int(frame.decision_ms.min())
                    seen=t if seen is None else min(t,seen)
                if seen is not None:
                    minima.append(seen)
                    break
        if not minima:
            raise ValueError("no prior training events")
        return min(minima)


class DenseCursor:
    def __init__(self,owner,coin,a,b,cols):
        self.clock=owner.decision_clocks
        self.lookback=60_000+self.clock.max_age(coin)
        groups=defaultdict(list)
        self.want=set()
        for col in cols:
            tf=_tf(col)
            if owner.has_native(coin,tf):
                groups[tf].append(col)
            else:
                self.want.add(col)
        self.natives=[NativeCursor(owner,coin,tf,group,a,b) for tf,group in groups.items()]
        self.base=list(dict.fromkeys(c[5:] if c.startswith("lag1_") else c for c in self.want))
        cols=list(dict.fromkeys(["decision_ms",*self.base,*[c for c in self.want if c.startswith("lag1_")]]))
        self.it=owner.store.records("dense",coin,max(0,a-self.lookback),b,cols,required=["decision_ms"])
        self.next=next(self.it,None)
        self.history=deque()
        self.last_closed=None
        self.last_values={}

    def at(self,t,coin):
        while self.next is not None and self.next["decision_ms"]<=t:
            self.history.append(self.next)
            self.next=next(self.it,None)
        oldest=t-self.lookback
        while self.history and self.history[0]["decision_ms"]<=oldest:
            self.history.popleft()
        if not self.history:
            return None
        row=self.history[-1]
        closed=row["decision_ms"]
        if t-closed>=self.clock.age(coin,closed):
            return None
        if self.last_closed==closed:
            return dict(self.last_values,decision_ms=t)
        rec={"coin":coin,"decision_ms":t}
        prior=None
        for c in self.want:
            if not c.startswith("lag1_"):
                rec[c]=row.get(c,np.nan)
            else:
                v=row.get(c,np.nan)
                if not pd.notna(v):
                    if prior is None:
                        expected=closed-self.clock.at(coin,closed)
                        prior=next((x for x in reversed(self.history) if x["decision_ms"]==expected),{})
                    v=prior.get(c[5:],np.nan)
                rec[c]=v
        for native in self.natives:
            native.update(closed,rec)
        self.last_closed=closed
        self.last_values=rec
        return rec


class NativeCursor:
    def __init__(self,owner,coin,tf,cols,a,b):
        self.clock=owner.native_clock(coin,tf)
        self.scanner=owner.decision_clocks
        self.coin=coin
        self.cols=[(c,c[5:] if c.startswith("lag1_") else c,c.startswith("lag1_")) for c in cols]
        fields=list(dict.fromkeys(["decision_ms",*[base for _,base,_ in self.cols]]))
        self.it=owner.store.records("native:"+tf,coin,max(0,a-60_000-self.clock.width),b,fields,["decision_ms"])
        self.next=next(self.it,None)
        self.history={}

    def update(self,t,dest):
        now=self.clock.one(t)
        lag=self.clock.one(t-self.scanner.at(self.coin,t))
        while self.next is not None and self.next["decision_ms"]<=t:
            self.history[self.next["decision_ms"]]=self.next
            self.next=next(self.it,None)
        earliest=self.clock.one(t-60_000)
        while self.history and next(iter(self.history))<earliest:
            self.history.pop(next(iter(self.history)))
        for name,base,delayed in self.cols:
            dest[name]=self.history.get(lag if delayed else now,{}).get(base,np.nan)


class BarsSource:
    def __init__(self,owner):
        self.owner=owner
        self.cols=[]
        self.allowed=set(owner.roles)
        self.last_diagnostics={}

    def decision_clock_coverage(self,first,last):
        return self.owner.decision_clocks.coverage(self.owner.roles,first,last)

    def set_features(self,cols):
        self.cols=tuple(dict.fromkeys(cols))

    def set_roles(self,coins):
        self.allowed=set(coins)&set(self.owner.roles)

    def _coin(self,c,a,b,counts):
        s=self.owner.store
        minute=s.records("bars",c,a,b,MINUTE_COLUMNS,required=SECOND_COLUMNS)
        second=s.records("seconds",c,a,b,SECOND_COLUMNS,required=SECOND_COLUMNS)
        complete=list()  # A single minute's at most 60 verified observations.
        sm=next(second,None)
        mi=next(minute,None)
        funds=s.records("funding",c,a,b,["funding_ms","rate","mark"],required=["funding_ms","rate"])
        fund=next(funds,None)
        dense=DenseCursor(self.owner,c,a,b,self.cols) if self.cols else None
        while mi is not None or sm is not None:
            mints=mi["ts_ms"] if mi is not None else b+MIN
            sects=(sm["ts_ms"]//MIN)*MIN if sm is not None else b+MIN
            start=min(mints,sects)
            if start%MIN:
                raise ValueError(f"{c}: unaligned 1m price")
            raw=mi if mints==start else None
            if raw is not None:
                mi=next(minute,None)
            complete.clear()
            while sm is not None and sm["ts_ms"]<start+MIN:
                complete.append(sm)
                sm=next(second,None)
            if any(x["ts_ms"]%1000!=0 for x in complete):
                raise ValueError(f"{c}: unaligned second price")
            full=(len(complete)==60 and complete[0]["ts_ms"]==start and complete[-1]["ts_ms"]==start+59000)
            if full:
                use=complete
                span=1000
                counts["full_second_minutes"]+=1
            elif raw is not None and start>=a and start+MIN<=b:
                use=[raw]
                span=MIN
                counts["minute_fallback_minutes"]+=1
                counts["partial_second_minutes"]+=int(bool(complete))
            else:
                # Individual real observations can cover part of a minute for
                # which there is no complete 1m fallback. Disclose every gap.
                use=complete
                span=1000
                counts["seconds_in_uncovered_partial_minutes"]+=len(complete)
            mo,mh,ml,mc=(_finite((raw or {}).get("mark_"+n)) for n in ("open","high","low","close"))
            for x in use:
                t=x["ts_ms"]
                if t<a or t+span>b:
                    continue
                first=t==start
                last=t+span==start+MIN
                bar=Bar(t,span,x["open"],x["high"],x["low"],x["close"],
                        mo if first else None,mh if last else None,ml if last else None,
                        mc if last else None,start if last and raw is not None else None)
                fr=[]
                while fund is not None and fund["funding_ms"]<t+span:
                    at=fund["funding_ms"]
                    if at<t:
                        counts["funding_without_trade_bar"]+=1
                    else:
                        mark=_finite(fund.get("mark"))
                        if mark is None:
                            mark=mo
                            counts["funding_minute_open_proxy"]+=int(mark is not None)
                        else:
                            counts["funding_exact_mark"]+=1
                        if mark is None or mark<=0:
                            counts["funding_missing_mark"]+=1
                        else:
                            fr.append((at,float(fund["rate"]),mark))
                            counts["intrabar_funding"]+=int(at!=t)
                    fund=next(funds,None)
                states=dense.at(t,c) if dense is not None else None
                counts["bars"]+=1
                counts["missing_causal_features"]+=int(dense is not None and states is None)
                yield t,c,bar,fr,states
        while fund is not None:
            counts["funding_without_trade_bar"]+=1
            fund=next(funds,None)

    def __call__(self,a,b):
        guard(a,b-1)
        diagnostics={c:Counter() for c in self.allowed}
        self.last_diagnostics=diagnostics
        chains=[self._coin(c,a,b,diagnostics[c]) for c in sorted(self.allowed)]
        for t,rows in groupby(merge(*chains,key=lambda r:(r[0],r[1])),key=lambda r:r[0]):
            bars,fr,states={},{},[]
            for _,c,bar,rate,known in rows:
                if c in bars:
                    raise ValueError(f"duplicate execution-clock bar for {c} at {t}")
                bars[c]=bar
                if rate:
                    fr[c]=rate[0][1:] if len(rate)==1 and rate[0][0]==t else rate
                if known is not None:
                    states.append(known)
            yield bars,fr,states


class FoldInputs:
    def __init__(self,parts,feature_cols,*,ticks,roles,resolve=None,truncate=None,
                 step_ms=60_000,event_filter=None,target_map=None,dense_step_ms=None,clock_by_coin_year=None):
        if step_ms not in (5000,60000):
            raise ValueError("research scanner requires 1m or 5s decision clock")
        self.store=TableStore(parts,resolve)
        self.features=list(dict.fromkeys(feature_cols))
        self.ticks=ticks
        self.roles={c:r for c,r in roles.items() if r in ("training","transfer")}
        self.truncate=truncate
        self.step_ms=step_ms
        self.event_filter=event_filter
        self.target_map=target_map or {}
        self.decision_clocks=DecisionClocks(self.store,step_ms,clock_by_coin_year,dense_step_ms)
        self.clocks={}
        self.events=EventSource(self)
        self.bars=BarsSource(self)

    def has_native(self,coin,tf):
        return tf is not None and bool(self.store.parts.get(("native:"+tf,coin)))

    def native_clock(self,coin,tf):
        key=(coin,tf)
        if key not in self.clocks:
            kind="native:"+tf
            parts=self.store.parts[(kind,coin)]
            # Use the actual frame's alignment (including exchange-defined weeks
            # and multi-day frames), not a calendar guessed from the coin name.
            anchor=parts[0].get("first_close_ms",None)
            if anchor is None:
                for p in parts:
                    blocks=self.store.read(kind,coin,p["start_ms"],p["end_ms"]+1,["decision_ms"],batch_size=1)
                    block=next(blocks,None)
                    blocks.close()
                    if block is not None:
                        anchor=int(block.decision_ms.iloc[0])
                        break
            self.clocks[key]=NativeClock(tf,0 if anchor is None else anchor)
        return self.clocks[key]

    def native_at(self,coin,events,cols):
        groups=defaultdict(list)
        for col in cols:
            groups[_tf(col)].append(col)
        values={}
        ts=events.decision_ms.to_numpy(np.int64)
        for tf,group in groups.items():
            clock=self.native_clock(coin,tf)
            cur,lag=clock.many(ts),clock.many(ts-self.decision_clocks.many(coin,ts))
            select=np.unique(np.r_[cur,lag]) if any(c.startswith("lag1_") for c in group) else np.unique(cur)
            fields=list(dict.fromkeys(["decision_ms",*[c[5:] if c.startswith("lag1_") else c for c in group]]))
            found=list(self.store.read("native:"+tf,coin,max(0,int(select.min())),int(select.max())+1,
                                       fields,times=select))
            if not found:
                values.update({c:np.full(len(ts),np.nan,dtype=np.float32) for c in group})
                continue
            native=pd.concat(found,ignore_index=True).set_index("decision_ms")
            if native.index.has_duplicates:
                raise ValueError("duplicate verified native close")
            for name in group:
                delayed=name.startswith("lag1_")
                base=name[5:] if delayed else name
                values[name]=native[base].reindex(lag if delayed else cur).to_numpy(np.float32)
        return pd.concat([events.drop(columns=list(values),errors="ignore"),pd.DataFrame(values,index=events.index)],axis=1)

    def run(self,quarter,outdir,*,sim_commit,on_provisional=None,**opts):
        from evaluate_quarter import evaluate_quarter
        return evaluate_quarter(self.events,self.features,self.bars,quarter,self.roles,outdir,
                                ticks=self.ticks,sim_commit=sim_commit,truncate_features=self.truncate,
                                on_provisional=on_provisional,**opts)
