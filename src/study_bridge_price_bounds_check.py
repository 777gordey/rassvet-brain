"""Sparse, pre-seal release audit. Read tar headers, parquet footers and funding clock only."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
from urllib.parse import urlparse

import pyarrow.parquet as pq
import pyarrow as pa
import numpy as np
import requests

from sealed import guard


class Ranges:
    def __init__(self,url):
        parsed=urlparse(url)
        if parsed.scheme!="https" or parsed.hostname!="github.com" or not parsed.path.startswith("/777gordey/rassvet-brain/releases/download/night2-prices"):
            raise ValueError("unexpected historical price release")
        self.url=url
        self.session=requests.Session()
        self.bytes=0

    def read(self,lo,n):
        if n<1 or self.bytes+n>128_000:
            raise ValueError("footer audit byte cap")
        resp=self.session.get(self.url,headers={"Range":f"bytes={lo}-{lo+n-1}","Accept-Encoding":"identity"},timeout=30,stream=True)
        with resp:
            if resp.status_code!=206 or not re.fullmatch(fr"bytes {lo}-{lo+n-1}/\d+",resp.headers.get("Content-Range","")):
                raise ValueError(f"server refused exact limited byte range ({resp.status_code})")
            self.url=resp.url
            data=resp.raw.read(n+1)
            if len(data)!=n:
                raise ValueError("short or oversized range")
            self.bytes+=n
            return data


def audit(part):
    a,b=guard(part["start_ms"],part["end_ms"])
    remote=Ranges(part["url"])
    offset=0
    result={"coin":part["coin"],"year":part["year"],"declared_ms":[a,b]}
    for _ in range(24):
        header=remote.read(offset,512)
        if not any(header):
            break
        info=tarfile.TarInfo.frombuf(header,"utf-8","strict")
        start=offset+512
        offset=start+(info.size+511)//512*512
        if info.name not in {"funding.parquet","bars.parquet"}:
            continue
        tail=remote.read(start+info.size-8,8)
        if tail[-4:]!=b"PAR1":
            raise ValueError("wrong parquet footer")
        footer_size=int.from_bytes(tail[:4],"little")
        footer=remote.read(start+info.size-8-footer_size,footer_size)
        meta=pq.read_metadata(BytesIO(b"PAR1"+footer+tail))
        clock="funding_ms" if info.name=="funding.parquet" else "ts_ms"
        col=meta.schema.names.index(clock)
        groups=[meta.row_group(i).column(col) for i in range(meta.num_row_groups)]
        if not groups or not all(g.statistics and g.statistics.has_min_max for g in groups):
            raise ValueError("missing clock statistics")
        lo=min(int(g.statistics.min) for g in groups)
        hi=max(int(g.statistics.max) for g in groups)
        guard(lo,hi)
        item=dict(min_ms=lo,max_ms=hi,n=meta.num_rows)
        if info.name=="funding.parquet":
            # Fetch just the timestamp chunk; other physical columns remain outside this probe.
            if info.size>95_000:
                raise ValueError("funding member beyond diagnostic cap")
            buf=bytearray(info.size)
            buf[:4]=b"PAR1"
            buf[-8-footer_size:]=footer+tail
            for g in groups:
                page=min(x for x in (g.dictionary_page_offset,g.data_page_offset) if x is not None)
                chunk=remote.read(start+page,g.total_compressed_size)
                buf[page:page+len(chunk)]=chunk
            t=pq.read_table(BytesIO(buf),columns=[clock])[clock].to_numpy()
            item.update(rows_before=int((t<a).sum()),rows_after=int((t>b).sum()),
                        first_eligible_ms=int(t[t>=a].min()) if (t>=a).any() else None)
        result[info.name]=item
        if "bars.parquet" in result and "funding.parquet" in result:
            break
    result["bytes_requested"]=remote.bytes
    return result


def synthetic():
    from fold_inputs import TableStore
    from study_bridge_market import FUNDING_RECEIPTS,_read_range,raw_price_resolver
    from sealed import SEAL
    class Fixture:
        def __init__(self,table):
            sink=BytesIO()
            pq.write_table(table,sink,row_group_size=317)
            self.blob=sink.getvalue()
            self.opens=0

        @contextmanager
        def resolve(self,part):
            self.opens+=1
            with BytesIO(self.blob) as buf:
                yield buf

    for coin,(sha,lo,earliest,n,drop) in FUNDING_RECEIPTS.items():
        hi=1609459199999
        url=f"https://github.com/777gordey/rassvet-brain/releases/download/night2-prices-r2/{coin}_2020.tar"
        ref=dict(coin=coin,kind="funding",member="funding.parquet",year=2020,start_ms=lo,end_ms=hi,url=url,sha256=sha)
        t=np.r_[np.linspace(earliest,lo-1,drop,dtype=np.int64),np.linspace(lo+2,1609430400010,n-drop,dtype=np.int64)]
        fixture=pa.table({"funding_ms":t,"rate":np.arange(n,dtype=float)})
        cache=Fixture(fixture)
        resolve=raw_price_resolver(cache)
        from_matrix=_read_range(resolve,ref,"funding_ms",lo,hi+1,["rate"])
        store=TableStore([ref],resolve)
        from_fold=list(store.records("funding",coin,lo,hi+1,["funding_ms","rate"],["funding_ms","rate"]))
        assert from_matrix.funding_ms.tolist()==[g["funding_ms"] for g in from_fold]==t[drop:].tolist()
        assert from_matrix.rate.tolist()==[g["rate"] for g in from_fold]==list(range(drop,n))
        assert cache.opens==1
        for where,new in (("after_end",hi+1),("after_seal",SEAL+1),("unrecognized_receipt",None)):
            testref=dict(ref)
            changed=t.copy()
            if new is not None:
                changed[-1]=new
            else:
                testref["sha256"]="0"*64
            testresolve=raw_price_resolver(Fixture(pa.table({"funding_ms":changed,"rate":np.arange(n,dtype=float)})))
            try:
                _read_range(testresolve,testref,"funding_ms",lo,hi+1,["rate"])
            except ValueError:
                continue
            raise AssertionError(f"{coin}: accepted {where}")
    print("PASS two immutable receipt shapes, matrix/fold clocks and rates identical, six out-of-period/digest challenges rejected.")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("index",type=Path,nargs="?")
    args=ap.parse_args()
    if args.index is None:
        synthetic()
    else:
        for p in json.loads(args.index.read_text(encoding="utf-8")):
            if (p["coin"],p["year"]) in (("SOLUSDT",2020),("ZECUSDT",2020)):
                print(json.dumps(audit(p)))
