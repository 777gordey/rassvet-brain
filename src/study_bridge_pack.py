"""Publish immutable tar members; upload occurs only through the BRAIN runner."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import tarfile
from urllib.parse import quote

from sealed import guard


class Bundles:
    def __init__(self,coin,year,version,source,sha,tag,dest,upload):
        if not re.fullmatch(r"[A-Z0-9]+USDT",coin):
            raise ValueError("Invalid symbol")
        if not all(re.fullmatch(r"[A-Za-z0-9_.-]+",str(v)) for v in (version,tag,source)):
            raise ValueError("Invalid bundle identity")
        self.dest=Path(dest)
        self.dest.mkdir(parents=True,exist_ok=True)
        self.base=f"brainmatrix_{coin}_{year}_{version}_{source}_{sha[:12]}"
        self.coin,self.year,self.version,self.source,self.sha=coin,year,version,source,sha
        self.tag,self.upload=tag,upload
        self.result=[]
        self.seq=0
        self.part=0
        self.handle=None
        self.rows=[]
        self.path=None

    def _open(self):
        self.path=self.dest/(self.base+f"_{self.seq:03}.tar")
        self.handle=tarfile.open(self.path,"w",format=tarfile.USTAR_FORMAT)
        self.seq+=1

    def add(self,df,kind,tf,**extra):
        if df.empty:
            return
        clock="ts_ms" if kind=="seconds" else "decision_ms"
        c=df[clock]
        a,b=guard(int(c.min()),int(c.max()))
        if not c.is_monotonic_increasing or c.duplicated().any():
            raise ValueError(f"{kind}/{tf} duplicate or unordered timestamps")
        if shutil.disk_usage(self.dest).free < max(200_000_000,int(df.memory_usage(deep=True).sum())//2):
            if self.handle is not None:
                self.flush()
        name=f"{kind}_{tf}_{a}_{b}_{self.part:05}.parquet"
        path=self.dest/name
        df.to_parquet(path,engine="pyarrow",index=False,compression="zstd",row_group_size=2048)
        size=path.stat().st_size
        if size>1_800_000_000:
            if len(df)<2:
                raise ValueError("Single sealed output row exceeds asset cap")
            path.unlink()  # Own transient parquet, never an input or a release.
            i=len(df)//2
            self.add(df.iloc[:i],kind,tf,**extra)
            self.add(df.iloc[i:],kind,tf,**extra)
            return
        self.part+=1
        if self.handle is not None and self.handle.offset+size+20480>1_880_000_000:
            self.flush()
        if self.handle is None:
            self._open()
        info=tarfile.TarInfo(name)
        info.size=size
        off=self.handle.offset+512
        guard(a,b)
        with path.open("rb") as stream:
            sha=hashlib.file_digest(stream,"sha256").hexdigest()
            stream.seek(0)
            self.handle.addfile(info,stream)
        path.unlink()
        self.rows.append(dict(coin=self.coin,year=self.year,kind=kind,timeframe=tf,start_ms=a,end_ms=b,rows=len(df),
                              version=self.version,source=self.source,study_sha=self.sha,member=name,offset=off,size=size,
                              member_sha256=sha,**extra))

    def flush(self):
        if self.handle is None:
            return
        self.handle.close()
        self.handle=None
        if self.path.stat().st_size>1_900_000_000:
            raise ValueError("Padded release asset exceeds 1.9 GB")
        with self.path.open("rb") as stream:
            digest=hashlib.file_digest(stream,"sha256").hexdigest()
        self.upload(self.tag,self.path)
        url=f"https://github.com/777gordey/rassvet-brain/releases/download/{quote(self.tag,safe='')}/{self.path.name}"
        for r in self.rows:
            r.update(url=url,sha256=digest,status="OK")
        self.result.extend(self.rows)
        self.rows=[]
        self.path.unlink()

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle=None
