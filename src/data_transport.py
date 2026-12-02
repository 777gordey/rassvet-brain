"""Adapters for signed DATA assets and point-in-time cross-sectional inputs.

Asset discovery is restricted to URLs and digests supplied by a READY marker.
No release listing or mutable branch is used to infer availability.
"""
import calendar
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from sealed import guard as seal_check, GUARD as COUNTS
# Transport-only adaptation of public DATA contract 7333f0e; features, labels
# and their knowledge times remain supplied by the single frozen STUDY commit.
LAYER_GAPS=[]
def guard(value):
    first,_=seal_check(value)
    return pd.Timestamp(first,unit="ms",tz="UTC")



_NAME=re.compile(
    r"(?P<symbol>[0-9A-Za-z]+)_(?P<layer>L[1234])_"
    r"(?P<lo>\d{4}-\d{2}-\d{2})_(?P<hi>\d{4}-\d{2}-\d{2})_"
    r"(?P<run>\d+)_(?P<attempt>\d+)_(?P<month>\d{6})_(?P<freq>data|1s|5s|15s|30s|1m)\.parquet"
)


def _list(obj):
    if obj is None:
        return []
    if isinstance(obj,str):
        return json.loads(obj) if obj.startswith("[") else [obj]
    return list(obj)


@dataclass(frozen=True)
class Asset:
    url: str
    digest: str
    first: pd.Timestamp
    end: pd.Timestamp
    frequency: str
    layer: str
    symbol: str = ""
    next_sibling: str = ""


class SourceOverlap(ValueError):
    """Two signed inputs could compete for the same observations."""


def _assets(markers,symbol,layer,year,freq):
    marker=markers.get(layer) or markers.get(f"{symbol}_{layer}") or {}
    if marker.get("status","").upper()!="OK":
        return []
    if marker.get("symbol")!=symbol or marker.get("layer")!=layer:
        raise ValueError(f"{symbol} {layer}: mismatched READY identity")
    urls=_list(marker.get("asset_urls"))
    hashes=marker.get("sha256s",marker.get("sha256"))
    if isinstance(hashes,dict):
        digests=[hashes.get(url,hashes.get(url.rsplit("/",1)[-1])) for url in urls]
    else:
        hashes=_list(hashes)
        if len(hashes)!=len(urls):
            raise ValueError(f"{symbol} {layer}: missing per-asset digests")
        digests=hashes
    out=[]
    seen_urls={}
    seen_content={}
    for url,digest in zip(urls,digests):
        split=urlsplit(url)
        prefix=f"/gordey1gog-a11y/rassvet-data/releases/download/data-v1-{symbol}/"
        if split.scheme!="https" or split.netloc!="github.com" or not split.path.startswith(prefix) or split.query or split.fragment:
            raise ValueError("Invalid DATA release URL in marker")
        name=unquote(split.path[len(prefix):])
        m=_NAME.fullmatch(name)
        if m is None or m["symbol"]!=symbol or m["layer"]!=layer:
            raise ValueError(f"Unverified DATA file period or layer: {name}")
        if m["freq"]!=freq or int(m["month"][:4])!=year:
            continue
        y,month=int(m["month"][:4]),int(m["month"][4:])
        lo=max(date(y,month,1),date.fromisoformat(m["lo"]))
        unit_lo,unit_hi=date.fromisoformat(m["lo"]),date.fromisoformat(m["hi"])
        guard(pd.Timestamp(unit_hi,tz="UTC")+pd.Timedelta(days=1)-pd.Timedelta(milliseconds=1))
        if (unit_lo>unit_hi or date(y,month,calendar.monthrange(y,month)[1])<unit_lo
                or date(y,month,1)>unit_hi):
            raise ValueError("Asset month lies outside marked period")
        # Two producer generations coexist: historical files rotate every
        # month; later L1/L2/L4 rotate only at the declared unit end. The
        # suffix identifies the first observed month, never the annual end.
        hi=(min(date(y,month,calendar.monthrange(y,month)[1]),unit_hi) if layer=="L3"
            else unit_hi)
        first=pd.Timestamp(lo,tz="UTC")
        end=pd.Timestamp(hi,tz="UTC")+pd.Timedelta(days=1)-pd.Timedelta(milliseconds=1)
        guard(end)
        if not isinstance(digest,str) or not re.fullmatch(r"[a-fA-F0-9]{64}",digest):
            raise ValueError(f"Invalid digest for {name}")
        digest=digest.lower()
        if url in seen_urls and seen_urls[url]!=digest:
            raise SourceOverlap("same READY URL has different SHA-256 pins")
        seen_urls[url]=digest
        identity=(symbol,layer,freq,unit_lo,unit_hi,first,hi)
        if digest in seen_content:
            if seen_content[digest]!=identity:
                raise SourceOverlap("identical signed bytes have conflicting declared periods")
            k="identical_asset_references_collapsed"
            COUNTS[k]=COUNTS.get(k,0)+1
            continue
        seen_content[digest]=identity
        out.append(Asset(url,digest,first,end,freq,layer,symbol))
    out.sort(key=lambda x:x.first)
    for i,(a,b) in enumerate(zip(out,out[1:])):
        if a.first==b.first:
            raise SourceOverlap(f"distinct signed sources have the same start: {a.digest} and {b.digest}")
        if a.end>=b.first:
            # A sibling bounds the earlier file; its actual footer must prove
            # disjointness. A missing sibling is never evidence of missing rows.
            out[i]=replace(a,end=b.first-pd.Timedelta(milliseconds=1),next_sibling=b.digest)
    return out


@contextmanager
def _opened(asset):
    if os.environ.get("GITHUB_ACTIONS")!="true":
        raise RuntimeError("Heavy DATA assets are read on GitHub Actions runners only")
    with tempfile.TemporaryDirectory(prefix="study-data-") as work:
        path=Path(work)/"input.parquet"
        for attempt in range(5):
            try:
                guard(asset.end)
                h=hashlib.sha256()
                size=0
                with requests.get(asset.url,stream=True,timeout=(15,120)) as response:
                    response.raise_for_status()
                    with path.open("wb") as file:
                        for chunk in response.iter_content(2**20):
                            size+=len(chunk)
                            if size>1_900_000_000:
                                raise ValueError("DATA asset exceeded size contract")
                            h.update(chunk)
                            file.write(chunk)
                if h.hexdigest()!=asset.digest:
                    raise ValueError("DATA asset SHA256 mismatch")
                break
            except (requests.RequestException, OSError, ValueError):
                if attempt==4:
                    raise
                time.sleep(2**attempt)
        guard(asset.end)
        with pq.ParquetFile(path) as file:
            yield file


def _batches(asset,lower=None,upper=None,*,opener=None,count=True):
    with (opener or _opened)(asset) as file:
        if "ts" not in file.schema.names:
            raise ValueError("DATA timestamp field ts missing")
        col=file.schema.names.index("ts")
        bounds=[]
        for group in range(file.num_row_groups):
            stats=file.metadata.row_group(group).column(col).statistics
            if not stats or not stats.has_min_max:
                raise ValueError("DATA rowgroup has no timestamp range")
            latest=guard(int(stats.max))
            earliest=guard(int(stats.min))
            if earliest<asset.first or earliest>latest or latest>asset.end+pd.Timedelta(milliseconds=1):
                if asset.next_sibling and latest>asset.end:
                    raise SourceOverlap(f"signed time ranges overlap: {asset.digest} and {asset.next_sibling}")
                raise ValueError("footer timestamp outside declared asset unit or mislabeled epoch")
            if bounds and earliest<=bounds[-1][1]:
                raise SourceOverlap("overlapping or unordered row-group ranges in "+asset.digest)
            bounds.append((earliest,latest))
        # Every footer is checked before the first data page, even when the
        # requested prefix excludes a later offending row group.
        for group,(earliest,latest) in enumerate(bounds):
            if (lower is not None and latest<lower) or (upper is not None and earliest>upper):
                continue
            guard(latest)
            block=file.read_row_group(group).to_pandas()
            if block.empty:
                continue
            raw_ts=block["ts"]
            if raw_ts.isna().any() or (raw_ts.gt(10**14).any() and not raw_ts.gt(10**14).all()):
                raise ValueError("null/mixed timestamp units in DATA row group")
            ts=pd.to_datetime(raw_ts,unit="us" if raw_ts.iloc[0]>10**14 else "ms",utc=True)
            guard(ts.max())
            if ts.min()!=earliest or ts.max()!=latest:
                raise ValueError("DATA rowgroup timestamp mismatch")
            block["ts"]=ts
            if asset.symbol and "symbol" in block:
                exact=block.symbol.eq(asset.symbol)
                excluded=int((~exact).sum())
                if excluded:
                    key="other_contract_rows_excluded"
                    if count:COUNTS[key]=COUNTS.get(key,0)+excluded
                if not exact.any():
                    raise ValueError("no rows match the signed asset's exact symbol")
                block=block.loc[exact]
            if block.ts.duplicated().any():
                canonical=block.drop_duplicates()
                if canonical.ts.duplicated().any():
                    raise ValueError("conflicting payloads at the same timestamp for the same instrument")
                k="identical_source_rows_collapsed"
                if count:COUNTS[k]=COUNTS.get(k,0)+len(block)-len(canonical)
                block=canonical
            ts=block.pop("ts")
            if not ts.is_monotonic_increasing:
                raise ValueError("non-monotone DATA timestamps for signed instrument")
            block.index=pd.DatetimeIndex(ts,name="timestamp")
            keep=(block.index>=asset.first)&(block.index<=asset.end)
            if count:COUNTS["boundary_rows_dropped"]+=int((~keep).sum())
            if keep.any(): yield block.loc[keep]


def _gap(symbol,year,layer,reason,asset=None):
    item=dict(symbol=symbol,year=year,layer=layer,reason=str(reason)[:240])
    if asset is not None:item.update(sha256=asset.digest,url=asset.url)
    if item not in LAYER_GAPS:LAYER_GAPS.append(item)

def checked_assets(markers,symbol,layer,year,freq):
    try:
        return _assets(markers,symbol,layer,year,freq)
    except SourceOverlap as exc:
        _gap(symbol,year,layer,exc)
        return []

def checked_batches(asset,lower=None,upper=None):
    # A rejected optional partition must yield no preceding groups from it.
    # Prove the full relevant partition first, then replay immutable local bytes.
    from contextlib import contextmanager
    @contextmanager
    def same_file(_):
        yield current
    with _opened(asset) as current:
        try:
            for _ in _batches(asset,lower,upper,opener=same_file):
                pass
        except ValueError as exc:
            optional_issue=isinstance(exc,SourceOverlap) or str(exc) in {
                "conflicting payloads at the same timestamp for the same instrument",
                "non-monotone DATA timestamps for signed instrument",
                "no rows match the signed asset's exact symbol",
                "footer timestamp outside declared asset unit or mislabeled epoch",
            }
            if not optional_issue:raise
            _gap(asset.symbol,asset.first.year,asset.layer,exc,asset)
            return
        yield from _batches(asset,lower,upper,opener=same_file,count=False)

def install(layers):
    layers._assets=checked_assets
    layers._batches=checked_batches
