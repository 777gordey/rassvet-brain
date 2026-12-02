"""Seekable sealed release members; read only requested parquet column chunks on runners."""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import io
import os
from pathlib import Path
import re
import tarfile
import time
from urllib.parse import urlparse
import requests
from sealed import guard
class RangeCache:
    def __init__(self,root,max_disk=4_000_000_000):
        self.root=Path(root);self.root.mkdir(exist_ok=True,parents=True)
        self.max_disk=max_disk;self.used=sum(p.stat().st_size for p in self.root.glob("*.chunk"))
        self.session=requests.Session()
        self.redirects={}
        self.bundles={}
        self.sizes={}
        self.last_trim=0
    def _checked_url(self,url):
        parsed=urlparse(url)
        if parsed.scheme!="https" or parsed.hostname!="github.com" or not parsed.path.startswith(("/777gordey/rassvet-","/gordey1gog-a11y/rassvet-")) or "/releases/download/" not in parsed.path:
            raise ValueError("unapproved release origin")
    def fetch(self,url,start,end,a,b):
        guard(a,b);self._checked_url(url)
        key=hashlib.sha256(f"{url}|{start}|{end}".encode()).hexdigest()
        path=self.root/(key+".chunk")
        if path.exists():
            guard(a,b)
            os.utime(path,None)
            return path.read_bytes()
        for attempt in range(5):
            try:
                guard(a,b)
                actual=self.redirects.get(url,url)
                with self.session.get(actual,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},stream=True,timeout=(12,60)) as resp:
                    if resp.status_code in (401,403) and actual!=url:
                        self.redirects.pop(url,None);continue
                    resp.raise_for_status()
                    if resp.status_code!=206: raise OSError("release server did not honor byte range")
                    content=resp.headers.get("Content-Range","")
                    match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",content)
                    if not match or int(match[1])!=start or int(match[2])!=end:raise IOError("unmatched content-range")
                    data=resp.content
                    if len(data)!=end-start+1:raise IOError("short range read")
                    self.redirects[url]=resp.url
                    self.sizes[url]=int(match[3])
                if self.used+len(data)>self.max_disk:
                    for old in sorted(self.root.glob("*.chunk"),key=lambda p:p.stat().st_mtime):
                        self.used-=old.stat().st_size;old.unlink()
                        if self.used<self.max_disk*.8:break
                if len(data)<self.max_disk:
                    path.write_bytes(data);self.used+=len(data)
                return data
            except (OSError,requests.RequestException):
                if attempt==4:raise
                time.sleep(2**attempt)
    def size(self,url,a,b):
        guard(a,b)
        if url not in self.sizes:self.fetch(url,0,0,a,b)
        if url not in self.sizes:
            self._checked_url(url);guard(a,b)
            r=self.session.head(url,allow_redirects=True,timeout=40);r.raise_for_status()
            self.sizes[url]=int(r.headers["Content-Length"])
        return self.sizes[url]
    def members(self,ref):
        url=ref["url"];a,b=guard(ref["start_ms"],ref["end_ms"])
        if url not in self.bundles:
            size=self.size(url,a,b)
            with Slice(self,url,a,b,0,size,65536) as f,tarfile.open(fileobj=f,mode="r:") as tar:
                self.bundles[url]={m.name:(m.offset_data,m.size) for m in tar if m.isfile()}
        return self.bundles[url]
    @contextmanager
    def resolve(self,part):
        marks=part.get("observed_funding_marks",{})
        if part.get("member")=="funding.parquet" and marks:
            import pyarrow.parquet as pq
            import pyarrow as pa
            import pandas as pd
            import json
            a,b=guard(part["start_ms"],part["end_ms"])
            ident=hashlib.sha256((part["url"]+json.dumps(marks,sort_keys=True)).encode()).hexdigest()
            dest=self.root/(ident+"_funding.parquet")
            if not dest.exists():
                raw=dict(part);raw.pop("observed_funding_marks")
                with self.resolve(raw) as stream:
                    guard(a,b)
                    frame=pq.read_table(stream).to_pandas()
                if len(frame):guard(frame.funding_ms.min(),frame.funding_ms.max())
                explicit=frame.funding_ms.astype(str).map(marks)
                frame["mark"]=explicit.combine_first(frame["mark"]) if "mark" in frame else explicit
                frame.to_parquet(dest,index=False)
            guard(a,b)
            with dest.open("rb") as f:yield f
            return
        a,b=guard(part["start_ms"],part["end_ms"]);url=part["url"]
        if part.get("member"):
            if "offset" in part:offset,size=int(part["offset"]),int(part["size"])
            else:offset,size=self.members(part)[part["member"]]
        else:offset,size=0,int(part["size"]) if part.get("size") else self.size(url,a,b)
        if os.getenv("BRAIN_IO_MODE")=="whole_asset_cache" and self.size(url,a,b)<min(self.max_disk,900_000_000):
            from assets import stream
            original=stream(dict(part,url=url,sha256=part.get("asset_sha256") or part.get("sha256")),self.root/"whole")
            guard(a,b)
            with original.open("rb") as f,LocalSlice(f,offset,size,a,b) as obj:yield obj
            return
        with Slice(self,url,a,b,offset,size) as f:yield f
class LocalSlice(io.RawIOBase):
    def __init__(self,f,offset,length,a,b):
        self.f=f;self.offset=offset;self.length=length;self.a,self.b=guard(a,b);self.pos=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=(0 if whence==0 else self.pos if whence==1 else self.length)+offset
        if self.pos<0:raise ValueError("negative seek")
        return self.pos
    def read(self,n=-1):
        guard(self.a,self.b);self.f.seek(self.offset+self.pos)
        n=self.length-self.pos if n<0 else min(n,self.length-self.pos)
        buf=self.f.read(max(0,n));self.pos+=len(buf);return buf
    def readinto(self,b):
        buf=self.read(len(b));b[:len(buf)]=buf;return len(buf)
class Slice(io.RawIOBase):
    def __init__(self,cache,url,a,b,offset,length,block=1024**2):
        self.cache=cache;self.url=url;self.a,self.b=guard(a,b)
        self.offset=offset;self.length=length;self.pos=0;self.block=block
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=(0 if whence==0 else self.pos if whence==1 else self.length)+offset
        if self.pos<0:raise ValueError("negative seek")
        return self.pos
    def read(self,n=-1):
        guard(self.a,self.b)
        remaining=self.length-self.pos
        n=remaining if n is None or n<0 else min(remaining,n)
        if n<=0:return b""
        pieces=[]
        while n:
            lo=self.pos//self.block*self.block
            hi=min(self.length,lo+self.block)-1
            buf=self.cache.fetch(self.url,self.offset+lo,self.offset+hi,self.a,self.b)
            take=min(n,hi-self.pos+1)
            pieces.append(buf[self.pos-lo:self.pos-lo+take]);self.pos+=take;n-=take
        return b"".join(pieces)
    def readinto(self,b):
        data=self.read(len(b));b[:len(data)]=data;return len(data)
