"""Write small sufficient statistics next to full runner release data."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import os
import numpy as np
import pandas as pd

from summary_io import read_json, dump, quarter_period, normal_roles, digest
from summary_measure import BRANCHES, DAY, METRIC_COLS, SAMPLE_FIELDS, SEED, readfold, clean_trades, sums


def compact_quarter(outdir):
    dest=Path(outdir)
    m=read_json(dest/"quarter_manifest.json",{})
    if m.get("status")!="COMPLETE":
        raise ValueError("Only completed folds can be compacted")
    q,version=m["quarter"],m["version"]
    a,b=quarter_period(q)
    if (m["oos_start_ms"],m["oos_end_ms"])!=(a,b):
        raise ValueError("Manifest period differs from bounded quarter")
    roles=normal_roles(m["roles"])
    rec=q,dest,m,a,b
    inventories={(r["role"],r["branch"]):r for r in m["branches"]}
    stats=dict(quarter=q,version=version,training={},transfer={},paired={},unmatched_totals={},
               coins={},years={},strata={},days={},selected_by_coin_day={},regimes=[],excursions=[],equity={},
               available_branches=sorted(b for r,b in inventories if r=="training"))
    common=None
    sample=pd.DataFrame(columns=SAMPLE_FIELDS+["entry_ms","exit_ms","regime","expected_value_bp","feature_evidence","hash","year"])
    slim=METRIC_COLS+["entry_price","maker_notional","turnover_notional","sim_commit","regime"]
    for role,branch in sorted(inventories):
        if role=="transfer" and branch!="selected":
            continue
        is_selected=role=="training" and branch=="selected"
        if is_selected:
            import pyarrow.parquet as pq
            from summary_io import guard
            guard(a,b-1)
            schema=pq.read_schema(dest/"trades.parquet").names
            extras=[k for k in ("expected_value_bp","feature_evidence") if k in schema]
            columns=list(dict.fromkeys(SAMPLE_FIELDS+slim+extras))
        else:
            columns=slim+(["decision_ts_utc"] if branch=="selected" else [])
        frame=readfold(rec,"trades",filters=[("role","=",role),("branch","=",branch)],columns=columns)
        clean_trades(frame,rec,roles,role)
        declared=inventories[(role,branch)].get("counts",{}).get("completed",0)
        if len(frame)!=declared:
            raise ValueError(f"{q} {role}/{branch} ledger count {len(frame)} differs from manifest {declared}")
        stats[role][branch]=sums(frame)
        if branch=="selected" and len(frame):
            decision_day=pd.DatetimeIndex(pd.to_datetime(frame.decision_ts_utc,utc=True)).as_unit("ms").asi8//DAY
            for (coin,day),g in frame.groupby(["coin",decision_day]):
                agg=sums(g)
                stats["selected_by_coin_day"][f"{role}:{coin}:{day}"]={k:agg[k] for k in ("n","net","fees","fund")}
        if role=="training" and branch in {f"v{x}" for x in range(1,8)}:
            ids=set(frame.trade_id)
            common=ids if common is None else common.intersection(ids)
            stats["unmatched_totals"][branch]=len(frame)
        if role=="training" and branch in ("selected","reenter"):
            for reg,g in frame.groupby("regime",dropna=False):
                stats["regimes"].append(dict(branch=branch,regime=str(reg),values=sums(g)))
        if is_selected and len(frame):
            year=pd.to_datetime(frame.entry_ms,utc=True,unit="ms").dt.year
            frame["year"]=year
            for k,sub in frame.groupby("coin"):
                stats["coins"][k]=sums(sub)
            for k,sub in frame.groupby("year"):
                stats["years"][str(k)]=sums(sub)
            for k,sub in frame.groupby(frame.exit_ms//DAY):
                stats["days"][str(k)]=dict(n=len(sub),net=float(sub.net_bp.sum()))
            frame["hash"]=frame.trade_id.map(lambda x:sha256(f"{SEED}:{x}".encode()).hexdigest())
            sample_parts=[]
            for (coin,yr),g in frame.groupby(["coin","year"]):
                stats["strata"][f"{coin}:{yr}"]=len(g)
                sample_parts.append(g.sort_values(["hash","trade_id"]).head(2000))
            sample=pd.concat(sample_parts,ignore_index=True).reindex(columns=sample.columns)
    aligned_entries=None
    for i in range(1,8):
        branch=f"v{i}"
        if ("training",branch) not in inventories:
            raise ValueError(f"{q} missing paired exit variant {i}")
        f=readfold(rec,"trades",filters=[("role","=","training"),("branch","=",branch)],columns=slim)
        paired=f[f.trade_id.isin(common or set())]
        entries=paired.set_index("trade_id")[["coin","side","entry_ms","entry_price"]].sort_index()
        if aligned_entries is None:
            aligned_entries=entries
        elif not entries.equals(aligned_entries):
            raise ValueError(f"{q} exit variant {i} has mismatched entry clocks/quotes on common IDs")
        stats["paired"][branch]=sums(paired)
    for branch in ("selected","monitor"):
        if ("training",branch) not in inventories:
            continue
        e=readfold(rec,"equity",filters=[("role","=","training"),("branch","=",branch)],columns=["ts_ms","equity"])
        if e.empty:
            continue
        e=e.sort_values("ts_ms",kind="stable")
        if e.ts_ms.min()<a or e.ts_ms.max()>=b or not np.isfinite(e.equity).all():
            raise ValueError("Invalid equity timestamps/values")
        vals=e.equity.to_numpy(dtype=float)
        base=float(inventories[("training",branch)].get("initial_equity",1.0))
        frac=vals/base
        indices=np.unique(np.r_[0,np.linspace(0,len(e)-1,min(len(e),600),dtype=int),np.argmin(vals),np.argmax(vals),len(e)-1])
        stats["equity"][branch]=dict(local_dd=float(inventories[("training",branch)]["max_dd"]),min=float(frac.min()),
                                      max=float(frac.max()),final=float(frac[-1]),points=[
                                          [int(e.ts_ms.iloc[idx]),float(frac[idx])] for idx in indices])
    for field in ("calibration","importance"):
        df=readfold(rec,field)
        if field=="calibration":
            df=df[df.role=="training"]
        stats[field]=df.to_dict("records")
    exc=readfold(rec,"excursions",filters=[("role","=","training")])
    for side in ("up","down"):
        for horizon in (1,5,15,60,240):
            f1=f"{side}_bp_{horizon}m"
            f2=f"{side}_{horizon}_p50"
            if f1 not in exc or f2 not in exc:
                continue
            p=exc[[f1,f2]].dropna()
            rho=p.iloc[:,0].rank().corr(p.iloc[:,1].rank()) if len(p)>1 else np.nan
            stats["excursions"].append(dict(quarter=q,direction=side,horizon_min=horizon,
                                             n=len(p),p50_spearman=None if not np.isfinite(rho) else float(rho)))
    path=dest/"pc_sample.parquet"
    tmp=dest/"pc_sample.partial.parquet"
    sample.to_parquet(tmp,index=False,compression="zstd")
    os.replace(tmp,path)
    stats["sample_sha256"]=digest(path)
    stats["manifest_sha256"]=digest(dest/"quarter_manifest.json")
    dump(dest/"pc_stats.json",stats)
    return [dest/"pc_stats.json",path]
