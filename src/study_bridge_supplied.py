"""Use only causal event identities and feature columns from supplied STUDY matrices."""
from __future__ import annotations

from urllib.parse import urlsplit
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sealed import guard
from study_bridge_market import year_bounds,ms


def _arrow_clock(field,tag,row):
    if pa.types.is_timestamp(field):
        return field.unit
    unit=row.get("timestamp_unit","ms" if tag=="decision_ms" else None)
    if pa.types.is_integer(field) and unit in {"s","ms","us","ns"}:
        return unit
    raise ValueError(f"Undeclared STUDY timestamp encoding {tag}/{field}")


def _as_ms(value,unit):
    """Arrow footer min/max may be Python datetime, pd.Timestamp, or physical integer."""
    if isinstance(value,pa.Scalar):
        value=value.as_py()
    if isinstance(value,(int,np.integer)):
        if unit=="s":
            return int(value)*1000
        return int(value)//{"ms":1,"us":1000,"ns":1_000_000}[unit]
    return pd.Timestamp(value).value//1_000_000


class Supplied:
    def __init__(self,market,coin,year,version):
        self.market=market
        self.coin,self.year,self.version=coin,year,version
        self.stats=dict(supplied_features_checked=0,supplied_feature_cells_different=0,
                        supplied_extra_event_times=0,supplied_missing_causal_times=0)
        obj=market.plan.get("study_manifests",{}).get(coin,[])
        if isinstance(obj,dict):
            obj=obj.get("rows",obj.get(str(year),obj.get(year,[])))
        self.rows=[]
        a,b=year_bounds(year)
        for r in obj:
            if str(r.get("year"))!=str(year) or r.get("version")!=version:
                continue
            if r.get("kind") not in ("features","events"):
                continue
            if r.get("symbol",r.get("coin"))!=coin or r.get("feature_commit",r.get("study_sha"))!=market.plan["study_sha"]:
                raise ValueError("STUDY symbol or feature commit differs from pinned plan")
            url=r.get("asset_url",r.get("url",""))
            u=urlsplit(url)
            if u.scheme!="https" or u.hostname!="github.com" or not u.path.startswith("/777gordey/rassvet-study/releases/download/"):
                raise ValueError("Unexpected STUDY asset origin")
            # The first previous-feature sample may be in the preceding year.
            # Keep its short, typed source availability interval in the manifest.
            self.rows.append(dict(r,url=url,member=r["member"],offset=int(r.get("byte_offset",r.get("offset"))),
                                  size=int(r.get("byte_length",r.get("size"))),start_ms=max(0,a-366*86400000),
                                  end_ms=b-1))
        if not self.rows:
            raise ValueError(f"{coin}/{year}/{version}: no supplied pinned causal event or feature members")

    def _read(self,row,lo,hi,kind,columns=None):
        if lo>=hi:
            return pd.DataFrame()
        guard(lo,hi-1)
        with self.market.cache.resolve(row) as file:
            guard(lo,hi-1)
            pf=pq.ParquetFile(file)
            names=pf.schema_arrow.names
            tag=next((k for k in ("timestamp","decision_ms","__index_level_0__") if k in names),None)
            if tag is None:
                raise ValueError("Supplied table lacks bar availability timestamp")
            unit=_arrow_clock(pf.schema_arrow.field(tag).type,tag,row)
            pos=pf.schema.names.index(tag)
            groups=[]
            for i in range(pf.num_row_groups):
                st=pf.metadata.row_group(i).column(pos).statistics
                if st and st.has_min_max:
                    a,b=_as_ms(st.min,unit),_as_ms(st.max,unit)
                    guard(a,b)
                    if b<lo or a>=hi:
                        continue
                groups.append(i)
            if not groups:
                return pd.DataFrame()
            wanted=(["event_type"] if kind=="events" else [k for k in names if k.startswith("F_") and
                   (columns is None or k in columns)])
            guard(lo,hi-1)
            f=pf.read_row_groups(groups,columns=[tag,*wanted]).to_pandas(ignore_metadata=True)
            ix=f.pop(tag)
            f.index=pd.DatetimeIndex(pd.to_datetime(ix,utc=True,unit=unit if pd.api.types.is_integer_dtype(ix) else None))
            if len(f):
                t=ms(f.index)
                guard(t.min(),t.max())
                f=f.loc[(t>=lo)&(t<hi)]
            return f

    def events(self,tf,lo,hi):
        parts=[self._read(r,lo,hi,"events") for r in self.rows if r["kind"]=="events" and r["timeframe"]==tf]
        parts=[p for p in parts if len(p)]
        if not parts:
            return pd.DatetimeIndex([],tz="UTC")
        observed=pd.concat(parts)
        if not observed.event_type.isin(["cusum","turn","pullback_onset","pullback_bounce"]).all():
            raise ValueError("Undefined supplied event type")
        return observed.index.unique().sort_values()

    def overlay(self,computed,tf):
        if computed.empty:
            return computed
        idx=ms(computed.index)
        present=pd.Series(False,index=computed.index)
        for row in self.rows:
            if row["kind"]!="features" or row["timeframe"]!=tf:
                continue
            actual=self._read(row,int(idx.min()),int(idx.max())+1,"features",set(computed.columns))
            if actual.empty:
                continue
            if actual.index.has_duplicates:
                raise ValueError("Duplicate supplied feature timestamps within member")
            common=computed.index.intersection(actual.index)
            if not len(common):
                continue
            if present.loc[common].any():
                raise ValueError("Duplicate supplied native observation across feature members")
            present.loc[common]=True
            cols=actual.columns.intersection(computed.columns)
            left=computed.loc[common,cols].to_numpy(dtype=np.float32)
            right=actual.loc[common,cols].to_numpy(dtype=np.float32)
            mismatch=~((left==right)|(np.isnan(left)&np.isnan(right)))
            self.stats["supplied_features_checked"]+=int(right.size)
            self.stats["supplied_feature_cells_different"]+=int(mismatch.sum())
            # Sparse supplier values are authoritative; dense missing timestamps use
            # the same package and are independently recomputable from sealed bars.
            computed.loc[common,cols]=right
        return computed
