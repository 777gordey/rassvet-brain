"""Build BRAIN feature matrices using one immutable upstream STUDY implementation.

No rank table, STUDY target column, or retrospective event resolution enters features.
The source mode is chosen once by the PC coordinator for every coin in a version.
"""
from __future__ import annotations

from collections import defaultdict
import gc
import os
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

from model_targets import build_targets
from sealed import guard,SEAL
from study_bridge_market import Market,MIN,DAY,TFS,FINE,year_bounds,ms,as_time,atr,state_series
from study_bridge_pack import Bundles
from study_bridge_supplied import Supplied
from study_bridge_projection import audited,needs_context,projected,spooled


FOUR_HOURS=240*MIN
SCANNER_FEATURES=("atr_bp","layer_missing","l1_missing","l2_missing","l3_missing","l4_missing",
                  "funding_missing","is_cusum","is_swing","is_event","pullback_state")


def _tick(plan,coin):
    tick=plan["ticks"][coin]
    tick=tick["tick"] if isinstance(tick,dict) else tick
    ready=int(plan.get("tick_available_ms",{}).get(coin,0))
    guard(0,ready)
    if not 0<float(tick)<np.inf:
        raise ValueError(f"{coin}: exchange or empirically validated tick grid required")
    return float(tick),ready


def _role(plan,coin):
    r=plan["roles"][coin]
    return r["role"] if isinstance(r,dict) else r


def _markers_present(market,coin):
    markers=market.markers(coin)
    marker=markers.get("L3",markers.get(coin+"_L3",{}))
    return str(marker.get("status","")).upper()=="OK"


class Seconds:
    """Verified native days, kept as projected parquet; bounded current-day + forward halo."""
    def __init__(self,market,coin,minute,work,first,stop,producer_features=False):
        self.files={}
        self.groups={}
        self.first=first
        self.stop=stop
        self.work=Path(work)/"second_days"
        self.work.mkdir(parents=True,exist_ok=True)
        self.producer_features=producer_features
        if not producer_features and not _markers_present(market,coin):
            return
        for year in range(as_time(first).year,as_time(stop-1).year+1):
            a,b=year_bounds(year)
            lo,hi=max(a,first),min(b,stop)
            if lo>=hi:
                continue
            # Include the observed close immediately preceding a verified day.
            m=minute.loc[as_time(max(0,lo-MIN)):as_time(hi)]
            marks=market.producer(coin,year).get("markers",{}) if producer_features else None
            for block in market.seconds_days(coin,year,m,marks):
                if block.empty:
                    continue
                t=ms(block.index)-1000
                guard(t.min(),t.max()+999)
                block=block.loc[(t>=lo)&(t<hi)].copy()
                if block.empty:
                    continue
                t=ms(block.index)-1000
                day=int(t[0]//DAY)
                if t[-1]//DAY!=day or day in self.files:
                    raise ValueError("Overlapping DATA L3 verified-day partitions")
                path=self.work/f"{coin}_{day}.parquet"
                block.to_parquet(path,compression="zstd",index=True)
                self.files[day]=(path,int(t.min()),int(t.max()+999))

    def frame(self,day):
        if day not in self.files:
            return pd.DataFrame()
        p,a,b=self.files[day]
        guard(a,b)
        return pd.read_parquet(p)

    def real(self,day):
        f=self.frame(day)
        if f.empty:
            return f
        if "no_trade_second" in f:
            f=f[f.no_trade_second==0]
        raw=f[["open","high","low","close"]].copy()
        raw.insert(0,"ts_ms",ms(raw.index)-1000)
        raw["span_ms"]=1000
        return raw.reset_index(drop=True)

    def native(self,pkg,tf,upper,lower=None):
        parts=[]
        for day in sorted(self.files):
            if day*DAY>=upper:
                break
            if lower is not None and (day+1)*DAY<lower:
                continue
            f=self.frame(day)
            f=f[f.index<=as_time(upper)]
            if lower is not None:
                f=f[f.index>=as_time(lower)]
            if not f.empty:
                parts.append(pkg.features.closed_bars(f,tf,base_freq="1s"))
        if not parts:
            return pd.DataFrame(index=pd.DatetimeIndex([],tz="UTC"))
        return pd.concat(parts).sort_index()


def _native(pkg,minute,seconds,tf,cutoff):
    if tf in FINE:
        return seconds.native(pkg,tf,cutoff)
    return pkg.features.closed_bars(minute.loc[:as_time(cutoff)],tf,base_freq="1m")


def _context(pkg,ctx,tf,cutoff):
    # Feature helpers perform their own closed-time alignment. Truncate external
    # context too, including BTC/ETH and every historical peer-rank coordinate.
    return {k:(v.loc[:as_time(cutoff)] if hasattr(v,"loc") else v) for k,v in ctx.items()}


def _native_parts(market,minute,seconds,coin,year,version,a,b,ctx,supplied,bundles):
    frames=TFS if version=="v1" else TFS+FINE
    if not hasattr(market.pkg.features,"feature_metadata"):
        raise ValueError("Pinned package lacks deterministic feature metadata")
    total=[]
    for tf in frames:
        base=_native(market.pkg,minute,seconds,tf,b-1)
        if base.empty:
            continue
        index=base.index[(ms(base.index)>=a)&(ms(base.index)<b)]
        if not len(index):
            continue
        # sample_index thins only OUTPUT. Every indicator still sees continuous
        # historical bars since listing, including the previous calendar year.
        ncols=max(1,len(market.pkg.features.feature_metadata(tf)))
        spill_bytes=min(2_000_000_000,int(shutil.disk_usage(market.work).free*.32)) if audited(market.pkg.features) else 80_000_000
        chunk=max(1,spill_bytes//(4*ncols))
        output_chunk=max(1,80_000_000//(4*ncols))
        if os.environ.get("BRAIN_MATRIX_RETRY_BATCH")=="1":
            # The entire same native kernel and same selected rows are retained.
            # Only physical Parquet output partitions become smaller on retry.
            output_chunk=max(1,output_chunk//4)
        # STUDY v2 runs its fine-clock feature kernel separately on each verified
        # DATA day. Replicate those resets for supplied features; BRAIN's own
        # fine-clock branch preserves contiguous history across verified days.
        markers=(index-pd.Timedelta(milliseconds=1)).normalize() if (tf in FINE and supplied is not None) else np.zeros(len(index))
        for value in pd.unique(markers):
            part=index[markers==value]
            for i in range(0,len(part),chunk):
                wanted=part[i:i+chunk]
                hi=int(ms(wanted)[-1])
                history=base.loc[:wanted[-1]]
                if tf in FINE and supplied is not None:
                    history=history.loc[history.index>value]
                with spooled(market.pkg.features,history,tf,_context(market.pkg,ctx,tf,hi),wanted,market.work) as full:
                    if full.columns.has_duplicates or not all(k.startswith(f"F_{tf}__") for k in full):
                        raise ValueError("Nonfeature or duplicate column emitted by pinned feature package")
                    features=full.columns.tolist()
                    for j in range(0,len(full),output_chunk):
                        raw=full.iloc[j:j+output_chunk].copy(deep=supplied is not None)
                        if supplied is not None:
                            raw=supplied.overlay(raw,tf)
                        raw.insert(0,"decision_ms",ms(raw.index))
                        bundles.add(raw.reset_index(drop=True),"native",tf,feature_cols=features)
                        del raw
                gc.collect()
        total.append(tf)
    return total


def _with_flags(minute,state,decision,step):
    frame=state.reindex(decision).copy()
    frame["atr_bp"]=minute.atr_bp.reindex(decision,method="ffill",tolerance=pd.Timedelta(milliseconds=MIN-1)).to_numpy()
    for col in ("l1_missing","l2_missing","l3_missing","l4_missing","funding_missing","layer_missing"):
        frame[col]=minute[col].reindex(decision,method="ffill",tolerance=pd.Timedelta(milliseconds=MIN-1)).fillna(1).astype("int8").to_numpy()
    frame["decision_ms"]=ms(decision)
    frame["is_cusum"]=frame.cusum.astype("int8")
    frame["is_swing"]=frame.swing.astype("int8")
    frame["is_event"]=(frame.cusum|frame.swing).astype("int8")
    return frame.reset_index(drop=True)


def _label_prices(minute,seconds,first,last):
    # Use the same mixed resolution as the execution simulator. A full real
    # second minute wins; otherwise the complete official 1m bar is used.
    target=minute.loc[(ms(minute.index)-MIN>=first)&(ms(minute.index)-MIN<last),["open","high","low","close"]].copy()
    target["ts_ms"]=ms(target.index)-MIN
    target["span_ms"]=MIN
    target=target.reset_index(drop=True)
    fragments=[]
    for day in range(first//DAY,(last-1)//DAY+1):
        real=seconds.real(day)
        if not real.empty:
            fragments.append(real)
    if fragments:
        sub=pd.concat(fragments,ignore_index=True)
        sub=sub[sub.ts_ms.between(first,last-1)]
        grp=sub.ts_ms//MIN
        counts=grp.value_counts()
        full=set(counts.index[counts==60])
        known=set(target.ts_ms//MIN)
        use=sub[grp.isin(full) | ~grp.isin(known)]
        target=pd.concat([target[~(target.ts_ms//MIN).isin(full)],use],ignore_index=True)
    return target.sort_values("ts_ms")


def _funding_labels(market,coin,minute,first,last):
    f=market.raw(coin,first,last,"funding",["rate","mark"])
    if f.empty:
        return pd.DataFrame(columns=["ts_ms","rate","mark"]),0,0
    idx=(f.funding_ms//MIN)*MIN
    # The opening mark of the minute in which funding occurred is available then.
    known=minute.mark_open.set_axis(ms(minute.index)-MIN) if "mark_open" in minute else pd.Series(dtype=float)
    proxy=known.reindex(idx.values).to_numpy()
    if "mark" not in f:
        f["mark"]=np.nan
    missing=~np.isfinite(pd.to_numeric(f.mark,errors="coerce")) | (f.mark<=0)
    use_proxy=missing&np.isfinite(proxy)&(proxy>0)
    f.loc[use_proxy,"mark"]=proxy[use_proxy]
    g=f.loc[np.isfinite(f.mark)&(f.mark>0),["funding_ms","rate","mark"]].copy()
    return g.rename(columns={"funding_ms":"ts_ms"}),int(use_proxy.sum()),len(f)-len(g)


def _event_parts(market,minute,seconds,feature_seconds,coin,year,version,a,b,tick,grid_ms,supplied,bundles,diag):
    step=MIN if version=="v1" else 5000
    tf="1m" if version=="v1" else "5s"
    base=_native(market.pkg,minute,feature_seconds,tf,b-1)
    if base.empty:
        raise ValueError(f"{coin}/{year}: no actual {tf} scanner clock")
    if version=="v2" and supplied is not None:
        day_index=(base.index-pd.Timedelta(milliseconds=1)).normalize()
        state=pd.concat([state_series(market.pkg,g,tf) for _,g in base.groupby(day_index,sort=False)])
    else:
        state=state_series(market.pkg,base,tf)
    all_times=base.index[(ms(base.index)>=a)&(ms(base.index)<b)]
    ready=all_times[ms(all_times)>=grid_ms]
    diag["scanner_excluded_before_grid"]=len(all_times)-len(ready)
    diag["n_scanner_closes"]=len(ready)
    generated=0
    for day in sorted(set(ms(ready)//DAY)):
        d0=int(day*DAY)
        window=ready[(ms(ready)>=d0)&(ms(ready)<d0+DAY)]
        dense=_with_flags(minute,state,window,step)
        dense.insert(0,"coin",coin)
        bundles.add(dense,"dense",tf,clock_ms=step,has_pullback=True,feature_cols=list(SCANNER_FEATURES))
        canonical=window if version=="v2" else window[dense.is_event.astype(bool).values]
        if supplied is not None:
            observed=supplied.events(tf,d0,min(d0+DAY,b))
            observed=observed.intersection(window)
            if version=="v1":
                extra=observed.difference(canonical)
                if len(extra):
                    supplied.stats["supplied_extra_event_times"]+=len(extra)
                    raise ValueError("Supplied v1 activity includes noncausal/nonreproducible event timestamps")
                # Sources can omit endpoints whose next 4h outcome is unresolved.
                diag["supplied_causal_times_missing_before_label_filter"]+=len(canonical.difference(observed))
            # v2 is intentionally evaluated at every true closed 5s bar; STUDY
            # event rows identify subtypes but never limit that decision grid.
        selected=dense[dense.decision_ms.isin(ms(canonical))].copy()
        if selected.empty:
            continue
        first=int(selected.decision_ms.min())
        last=min(SEAL+1,int(selected.decision_ms.max())+FOUR_HOURS+MIN)
        execution=market.execution.get(coin,minute)
        bars=_label_prices(execution,seconds,first,last)
        funding,p,m=_funding_labels(market,coin,execution,first,last)
        diag["label_funding_proxy_lookups"]+=p
        diag["label_funding_missing_lookups"]+=m
        labels=build_targets(selected,bars,funding,horizon="all",tick=tick)
        if supplied is not None and version=="v1":
            unseen=~labels.decision_ms.isin(ms(observed)) & labels.label_end_ms.notna()
            supplied.stats["supplied_missing_causal_times"]+=int(unseen.sum())
            if unseen.any():
                raise ValueError("Supplied v1 omits label-observable, causal event times; using its filtered cohort would leak future availability")
            labels=labels[labels.decision_ms.isin(ms(observed))]
        finite=labels.label_end_ms.dropna()
        if len(finite):
            # Label end is exclusive and is compared to train / validation cutoffs downstream.
            guard(int(finite.min())-1,int(finite.max())-1)
        diag["incomplete_future_label_rows"]+=int(labels.label_end_ms.isna().sum())
        bundles.add(labels,"events",tf,clock_ms=step,has_pullback=True,feature_cols=list(SCANNER_FEATURES),
                    columns=labels.columns.tolist())
        generated+=len(labels)
    return generated


def build_unit(unit,plan,tag,workdir,upload):
    """Return bounded member manifests. upload(tag, Path) publishes an immutable release asset."""
    market=Market(plan,workdir)
    return _build(unit,plan,tag,workdir,upload,market)


def _build(unit,plan,tag,workdir,upload,market):
    coin=unit["coin"]; year=int(unit["year"])
    version=unit.get("version",plan.get("matrix_version",plan.get("version","v1")))
    source=unit.get("source",plan.get("source",plan.get("source_mode")))
    source="brain" if source=="own" else source
    if source not in ("brain","study") or version not in ("v1","v2"):
        raise ValueError(f"Unknown matrix source or clock: {source}/{version}")
    if _role(plan,coin) not in ("training","transfer"):
        raise ValueError("Excluded coin in matrix work")
    market.mode=source
    tick,grid=_tick(plan,coin)
    a,b=year_bounds(year)
    budget=min(SEAL+1,b+FOUR_HOURS+MIN)
    minute=market.minute_history(coin,budget,feature_year=year)
    minute["atr_bp"]=atr(market.pkg,minute)
    ctx=market.context(coin,year,b-1)
    # The DATA L3 series is optional for v1. Missing v2 data never masquerades
    # as a true five-second decision clock.
    since=a if version=="v1" else max(0,int(ms(minute.index)[0])-MIN)
    seconds=Seconds(market,coin,minute,workdir,since,min(SEAL+1,b+FOUR_HOURS+MIN))
    if version=="v2" and not seconds.files:
        raise ValueError(f"{coin}/{year}: no verified DATA L3 for a 5s decision clock")
    supplied=Supplied(market,coin,year,version) if source=="study" else None
    feature_seconds=seconds
    if version=="v2" and source=="study":
        feature_seconds=Seconds(market,coin,minute,Path(workdir)/"feature_l3",a,b,producer_features=True)
        if not feature_seconds.files:
            raise ValueError(f"{coin}/{year}: supplied v2 feature inputs lack their verified producer L3 days")
    bundles=Bundles(coin,year,version,source,market.pkg.sha,tag,Path(workdir)/"members",upload)
    diag=defaultdict(int)
    try:
        times=_native_parts(market,minute,feature_seconds,coin,year,version,a,b,ctx,supplied,bundles)
        ev=_event_parts(market,minute,seconds,feature_seconds,coin,year,version,a,b,tick,grid,supplied,bundles,diag)
        for day in sorted(seconds.files):
            if not a<=day*DAY<b:
                continue
            real=seconds.real(day)
            if len(real):
                bundles.add(real,"seconds","1s",clock_ms=1000)
        bundles.flush()
    finally:
        bundles.close()
    if not times:
        raise ValueError("No complete native feature frame")
    for row in bundles.result:
        row.update(role=_role(plan,coin))
    from data_transport import LAYER_GAPS
    trace=dict(data_partition_gaps=[g for g in LAYER_GAPS if g["symbol"]==coin],status="OK",kind="matrix_summary",coin=coin,year=year,version=version,source=source,
               study_sha=market.pkg.sha,events=ev,timeframes=times,l3_days=len(seconds.files),
               first_available_minute_ms=int(ms(minute.index)[0]),tick=tick,tick_available_ms=grid,
               unverified_source_inputs=sorted(market.unverified),producer_minute_sha256=market.source_digests,
               raw_input_overlap=market.raw_input_parity,
               matrix_funding_inputs=getattr(market,"matrix_funding_inputs",{}),
               **dict(diag),**(supplied.diagnostics() if supplied else {}))
    return [*bundles.result,trace]


def _expiry(pkg,tf,known):
    return known+pd.DateOffset(months=1) if tf=="1M" else known+pd.Timedelta(seconds=pkg.features.FIXED[tf])


def _checker(market,workdir):
    """Rebuild each sampled vector with raw inputs cut at its own decision boundary.

    Identical coarse-timeframe closes within a symbol/year can reuse the same
    strictly truncated computation. Never read a stored feature or ranking here.
    """
    def check(keys,features):
        if keys.duplicated(["coin","decision_ms"]).any():
            raise ValueError("Duplicate raw-prefix audit key")
        grouped=defaultdict(list)
        simple=set()
        for col in features:
            if col.startswith("F_") and "__" in col:
                tf=col.split("__",1)[0][2:]
                if tf not in TFS+FINE:
                    raise ValueError(f"Unknown native audit timeframe {tf}")
                grouped[tf].append(col)
            else:
                simple.add(col)
        allowed={"atr_bp","layer_missing","l1_missing","l2_missing","l3_missing","l4_missing","funding_missing",
                 "is_event","is_cusum","is_swing","pullback_state"}
        if simple-allowed:
            raise ValueError(f"Unknown or unauthorized raw audit field {sorted(simple-allowed)}")
        results=[]
        for coin,rows in keys.groupby("coin",sort=False):
            byyear=pd.to_datetime(rows.decision_ms,unit="ms",utc=True).dt.year
            for year,yr in rows.groupby(byyear,sort=True):
                last=int(yr.decision_ms.max())
                guard(int(yr.decision_ms.min()),last)
                minute=market.minute_history(coin,last,feature_year=int(year))
                fine_needed=any(tf in FINE for tf in grouped) or market.plan.get("matrix_version","v1")=="v2"
                sec=None
                if fine_needed:
                    source_v2=market.mode=="study" and market.plan.get("matrix_version","v1")=="v2"
                    start=year_bounds(int(year))[0] if source_v2 else max(0,int(ms(minute.index)[0])-MIN)
                    sec=Seconds(market,coin,minute,Path(workdir)/f"audit_{coin}_{year}",
                                start,min(SEAL+1,last+1),producer_features=source_v2)
                memo={}
                for t in yr.decision_ms.sort_values():
                    when=as_time(t)
                    past=minute.loc[:when]
                    row={"coin":coin,"decision_ms":int(t)}
                    if past.empty:
                        results.append({**row,**dict.fromkeys(features,np.nan)})
                        continue
                    # Supplied peer ranks are contemporaneous, but the independent
                    # calculation also clips their RAW inputs before constructing them.
                    context=None
                    for tf,cols in grouped.items():
                        native=_native(market.pkg,past,sec,tf,int(t))
                        if native.empty:
                            row.update(dict.fromkeys(cols,np.nan))
                            continue
                        known=native.index[-1]
                        if tf in FINE and market.mode=="study":
                            native=native.loc[native.index>(known-pd.Timedelta(milliseconds=1)).normalize()]
                        if _expiry(market.pkg,tf,known)<=when:
                            row.update(dict.fromkeys(cols,np.nan))
                            continue
                        key=(tf,int(known.value//1_000_000))
                        if key not in memo:
                            use_context=needs_context(market.pkg.features,cols)
                            if use_context and context is None:
                                context=market.context(coin,year,int(t))
                            ctx=_context(market.pkg,context,tf,key[1]) if use_context else {}
                            memo[key]=projected(market.pkg.features,native.loc[:known],tf,ctx,known,cols)
                        row.update(memo[key])
                    last_known=past.index[-1]
                    fresh=when<last_known+pd.Timedelta(minutes=1)
                    for col in simple:
                        if col=="atr_bp":
                            key=("atr_bp",int(last_known.value//1_000_000))
                            if key not in memo:
                                memo[key]=atr(market.pkg,past).iloc[-1]
                            row[col]=memo[key] if fresh else np.nan
                        elif col.endswith("_missing"):
                            row[col]=past.iloc[-1].get(col,1) if fresh else 1
                    states=simple.intersection({"is_event","is_cusum","is_swing","pullback_state"})
                    if states:
                        tf="5s" if market.plan.get("matrix_version","v1")=="v2" else "1m"
                        bars=_native(market.pkg,past,sec,tf,int(t))
                        if tf in FINE and market.mode=="study":
                            bars=bars.loc[bars.index>(when-pd.Timedelta(milliseconds=1)).normalize()]
                        if not bars.empty and bars.index[-1]==when:
                            f=state_series(market.pkg,bars,tf).iloc[-1]
                            row.update({"is_cusum":int(f.cusum),"is_swing":int(f.swing),"is_event":int(f.cusum or f.swing),
                                        "pullback_state":int(f.pullback_state)})
                        else:
                            row.update(dict.fromkeys(states,np.nan))
                    results.append(row)
        return pd.DataFrame(results,columns=["coin","decision_ms",*features])
    return check


def prefix_checker(plan,cache,workdir):
    """Constructor expected by the quarter loader."""
    market=Market(plan,workdir,range_cache=cache)
    return _checker(market,workdir)
