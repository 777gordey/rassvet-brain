"""Build sealed per-coin/year futures bars on the runner; validate archive and daily continuity."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import calendar
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import tarfile
import time
import numpy as np
import pandas as pd
from sealed import guard, archive, guarded_open, period, GUARD, SEAL, START_NOV

LAST=date(2025,11,14)
def read_layer(sym,layer,key,log):
    a,b=period(key)
    raw=archive(sym,layer,key)
    if raw is None:
        log.append(dict(coin=sym,layer=layer,period=key,status="MISSING",sha256="",rows=0))
        return pd.DataFrame()
    payload,digest=raw
    guard(a,b)
    frame=pd.read_csv(io.BytesIO(payload),header=None,dtype=str)
    numeric=pd.to_numeric(frame.iloc[:,0],errors="coerce")
    if len(frame) and not pd.notna(numeric.iloc[0]):
        frame=frame.iloc[1:].copy()
    if frame.empty:return pd.DataFrame()
    ts=pd.to_numeric(frame.iloc[:,0],errors="raise").to_numpy(dtype=np.int64)
    ts=np.where(ts>10**14,ts//1000,ts)
    guard(ts.min(),ts.max())
    if ts.min()<a or ts.max()>b or pd.Index(ts).has_duplicates:raise ValueError(f"{sym} {layer} {key}: timestamps outside archive period or duplicate")
    if layer=="fundingRate":
        out=pd.DataFrame({"funding_ms":ts,"rate":pd.to_numeric(frame.iloc[:,2]).to_numpy()})
    else:
        vals={k:pd.to_numeric(frame.iloc[:,i]).to_numpy() for k,i in (("open",1),("high",2),("low",3),("close",4))}
        if layer=="klines":
            for k,i in (("volume",5),("quote_volume",7),("trades",8),("taker_buy_base",9),("taker_buy_quote",10)):
                vals[k]=pd.to_numeric(frame.iloc[:,i]).to_numpy()
        if layer=="markPriceKlines":vals={"mark_"+k:v for k,v in vals.items()}
        out=pd.DataFrame(dict(ts_ms=ts,**vals))
    log.append(dict(coin=sym,layer=layer,period=key,status="OK",sha256=digest,rows=len(out)))
    return out.sort_values(out.columns[0])

def prices(sym,layer,month,first,last,log):
    if last==LAST:
        pieces=[read_layer(sym,layer,d.isoformat(),log) for d in pd.date_range(first,last).date]
        return pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame()
    part=read_layer(sym,layer,month,log)
    if not part.empty:return part
    return pd.concat([read_layer(sym,layer,d.isoformat(),log) for d in pd.date_range(first,last).date],ignore_index=True)

def pack(sym,year,first_date,dest,novfile):
    first=max(first_date,date(year,1,1))
    last=min(LAST,date(year,12,31))
    if first>last:return None
    begin=int(datetime.combine(first,datetime.min.time(),timezone.utc).timestamp()*1000)
    end=int(datetime.combine(last+timedelta(days=1),datetime.min.time(),timezone.utc).timestamp()*1000)-1
    guard(begin,end)
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    logs=[]; daily=[]; frames=[]; funds=[]
    for month in pd.period_range(first,last,freq="M"):
        key=str(month)
        lo=max(first,month.start_time.date());hi=min(last,month.end_time.date())
        bars=prices(sym,"klines",key,lo,hi,logs)
        marks=prices(sym,"markPriceKlines",key,lo,hi,logs)
        if not bars.empty:
            bars=bars.loc[bars.ts_ms.between(begin,end)].copy()
            if not marks.empty: bars=bars.merge(marks,on="ts_ms",how="left",validate="one_to_one")
            for c in ("mark_open","mark_high","mark_low","mark_close"):
                if c not in bars:bars[c]=np.nan
            counts=bars.groupby(bars.ts_ms//86400000).agg(n=("ts_ms","size"),nmark=("mark_close","count"))
            for day in pd.date_range(lo,hi):
                ix=int(day.timestamp())//86400
                n,m=(map(int,counts.loc[ix]) if ix in counts.index else (0,0))
                daily.append(dict(coin=sym,day=str(day.date()),bar_rows=n,mark_rows=m,one_minute_slots=1440,gap_slots=1440-n))
            frames.append(bars)
        else:
            for day in pd.date_range(lo,hi):daily.append(dict(coin=sym,day=str(day.date()),bar_rows=0,mark_rows=0,one_minute_slots=1440,gap_slots=1440))
        if key=="2025-11":
            with guarded_open(novfile,START_NOV,SEAL) as stream:
                f=pd.read_csv(stream)
            f=f[f.coin==sym].copy()
            if len(f):guard(f.funding_ms.min(),f.funding_ms.max())
            logs.append(dict(coin=sym,layer="fundingRate REST",period="2025-11-01..14",status="OK" if len(f) else "MISSING",sha256="",rows=len(f)))
        else:
            f=read_layer(sym,"fundingRate",key,logs)
        if not f.empty:funds.append(f[["funding_ms","rate"]])
    full=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    funding=pd.concat(funds,ignore_index=True) if funds else pd.DataFrame(columns=["funding_ms","rate"])
    label=f"{sym}_{year}"
    output=dest/label
    output.mkdir(exist_ok=True)
    if not full.empty:
        if full.ts_ms.duplicated().any():raise ValueError("duplicate price bars")
        full.sort_values("ts_ms").to_parquet(output/"bars.parquet",index=False,compression="zstd")
    funding.to_parquet(output/"funding.parquet",index=False)
    pd.DataFrame(logs).to_csv(output/"archives.csv",index=False)
    pd.DataFrame(daily).to_csv(output/"days.csv",index=False)
    info=dict(coin=sym,year=year,start_ms=begin,end_ms=end,rows=len(full),funding_rows=len(funding),status="OK" if len(full) else "UNAVAILABLE",**GUARD)
    (output/"pack.json").write_text(json.dumps(info))
    pkg=dest/(label+".tar")
    with tarfile.open(pkg,"w") as tar:
        for path in output.iterdir():
            guard(begin,end)
            tar.add(path,arcname=path.name)
    info.update(asset=pkg.name,sha256=hashlib.file_digest(pkg.open("rb"),"sha256").hexdigest())
    return pkg,info
