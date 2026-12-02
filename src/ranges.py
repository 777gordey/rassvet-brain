"""Seekable sealed release members; read only requested parquet column chunks on runners."""
from contextlib import contextmanager
import hashlib
import http.client
import io
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import time
from urllib.parse import urlparse
import requests
from sealed import guard

class InvalidRange(OSError):
    """Unusable response headers or bytes; no part of this response can be accepted."""


class RangeCache:
    def __init__(self,root,max_disk=4_000_000_000):
        self.root=Path(root);self.root.mkdir(exist_ok=True,parents=True)
        self.max_disk=max_disk;self.used=sum(p.stat().st_size for p in self.root.glob("*.chunk"))+sum(p.stat().st_size for p in self.root.glob("*.asset"))
        self.session=requests.Session()
        self.redirects={}
        self.bundles={}
        self.sizes={}
        self.asset_hashes={}
        self.etags={}
    def _checked_url(self,url):
        parsed=urlparse(url)
        if parsed.scheme!="https" or parsed.hostname!="github.com" or not parsed.path.startswith(("/777gordey/rassvet-","/gordey1gog-a11y/rassvet-")) or "/releases/download/" not in parsed.path:
            raise ValueError("unapproved release origin")
    def _fresh(self,url):
        return url+("&" if "?" in url else "?")+f"brain_range_refresh={time.time_ns()}"

    def _room(self,n):
        if self.used+n>self.max_disk:
            paths=[*self.root.glob("*.chunk"),*self.root.glob("*.asset")]
            for old in sorted(paths,key=lambda p:p.stat().st_mtime):
                length=old.stat().st_size
                try:
                    old.unlink()
                except PermissionError:
                    continue
                self.used-=length
                if self.used+n<=self.max_disk:break
        return self.used+n<=self.max_disk

    def _whole(self,url,a,b):
        """Only runner releases with a registered SHA may fall back to a whole asset."""
        sha=self.asset_hashes.get(url)
        if not sha or os.environ.get("GITHUB_ACTIONS")!="true":
            return None
        guard(a,b)
        dest=self.root/(sha+".asset")
        if dest.exists():
            os.utime(dest,None)
            return dest
        limit=min(1_900_000_000,self.max_disk)
        if self.sizes.get(url,0)>limit:
            return None
        with self.session.get(self._fresh(url),headers={"Accept-Encoding":"identity","Cache-Control":"no-cache"},
                              stream=True,timeout=(12,60)) as resp:
            if resp.status_code!=200 or resp.headers.get("Content-Encoding","identity").lower()!="identity":
                raise InvalidRange(f"full fallback status {resp.status_code} or encoding")
            length=int(resp.headers.get("Content-Length","0"))
            if length<=0 or length>limit or not self._room(length) or shutil.disk_usage(self.root).free<length+200_000_000:
                return None
            if url in self.sizes and length!=self.sizes[url]:
                raise InvalidRange("full fallback length differs from range metadata")
            temp=None
            try:
                with tempfile.NamedTemporaryFile(dir=self.root,suffix=".partial",delete=False) as out:
                    temp=Path(out.name)
                    h=hashlib.sha256()
                    count=0
                    for block in resp.iter_content(256*1024):
                        guard(a,b);count+=len(block)
                        if count>length:raise InvalidRange("oversize full fallback")
                        out.write(block);h.update(block)
                if count!=length or h.hexdigest()!=sha:
                    raise InvalidRange("short or SHA-mismatched full fallback")
                os.replace(temp,dest);self.used+=length;self.sizes[url]=length
                return dest
            finally:
                if temp:temp.unlink(missing_ok=True)

    def _append_range(self,url,actual,start,end,a,b,buf):
        guard(a,b)
        headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity","Cache-Control":"no-cache"}
        with self.session.get(actual,headers=headers,stream=True,timeout=(12,60)) as resp:
            if resp.status_code!=206:
                raise InvalidRange(f"release range returned HTTP {resp.status_code}")
            match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",resp.headers.get("Content-Range",""))
            if not match or (int(match[1]),int(match[2]))!=(start,end) or int(match[3])<=end:
                raise InvalidRange("unmatched Content-Range")
            size=int(match[3]); length=end-start+1
            if url in self.sizes and self.sizes[url]!=size:
                raise InvalidRange("asset length changed between range requests")
            if resp.headers.get("Content-Encoding","identity").lower()!="identity":
                raise InvalidRange("encoded byte range")
            declared=resp.headers.get("Content-Length")
            if declared is not None and declared!=str(length):
                raise InvalidRange("range Content-Length mismatch")
            tag=resp.headers.get("ETag")
            if tag and url in self.etags and tag!=self.etags[url]:
                raise InvalidRange("asset ETag changed between range requests")
            if tag:self.etags[url]=tag
            self.sizes[url]=size
            n=0
            for block in resp.iter_content(64*1024):
                guard(a,b)
                n+=len(block)
                if n>length:raise InvalidRange("oversized partial response")
                buf.extend(block)
            if n!=length:raise OSError("short bounded range")
            self.redirects[url]=resp.url

    def fetch(self,url,start,end,a,b):
        guard(a,b);self._checked_url(url)
        if not 0<=start<=end:raise ValueError("invalid requested offsets")
        need=end-start+1
        sha=self.asset_hashes.get(url)
        whole=self.root/(sha+".asset") if sha else None
        if whole and whole.exists():
            with whole.open("rb") as f:
                f.seek(start);data=f.read(need)
            if len(data)!=need:raise InvalidRange("short local authenticated range")
            return data
        key=hashlib.sha256(f"{url}|{start}|{end}".encode()).hexdigest()
        path=self.root/(key+".chunk")
        if path.exists():
            guard(a,b)
            if path.stat().st_size==need:
                os.utime(path,None)
                return path.read_bytes()
            self.used-=path.stat().st_size;path.unlink()
        data=bytearray()
        failures=0; fallback_tried=False
        while len(data)<need:
            prior=len(data)
            actual=self._fresh(url) if failures else self.redirects.get(url,url)
            lo=start+prior
            hi=min(end,lo+256*1024-1) if failures>=2 else end
            try:
                self._append_range(url,actual,lo,hi,a,b,data)
            except (OSError,requests.RequestException,http.client.IncompleteRead) as exc:
                if isinstance(exc,InvalidRange) or len(data)-prior==hi-lo+1:del data[prior:]
                self.redirects.pop(url,None)
                failures+=1
                if failures>=2 and not fallback_tried and isinstance(exc,InvalidRange):
                    fallback_tried=True
                    try:
                        asset=self._whole(url,a,b)
                        if asset:
                            return self.fetch(url,start,end,a,b)
                    except (OSError,requests.RequestException,http.client.IncompleteRead):
                        pass
                if failures>=5:
                    detail=str(exc) if isinstance(exc,InvalidRange) else type(exc).__name__
                    raise OSError(f"release byte range {start}-{end} failed five times ({detail})") from None
                time.sleep(min(2**(failures-1),8))
        if need<self.max_disk and self._room(need):
            tmp=None
            try:
                with tempfile.NamedTemporaryFile(dir=self.root,suffix=".partial",delete=False) as f:
                    tmp=Path(f.name);f.write(data)
                os.replace(tmp,path);self.used+=need
            finally:
                if tmp:tmp.unlink(missing_ok=True)
        return bytes(data)
    def size(self,url,a,b):
        guard(a,b)
        self._checked_url(url)
        if url not in self.sizes:
            try:
                with self.session.head(self._fresh(url),allow_redirects=True,
                        headers={"Accept-Encoding":"identity","Cache-Control":"no-cache"},timeout=(12,40)) as r:
                    if r.status_code==200 and r.headers.get("Content-Length","").isdigit() and int(r.headers["Content-Length"])>0:
                        self.sizes[url]=int(r.headers["Content-Length"])
            except requests.RequestException:
                pass
        if url not in self.sizes:
            # A cached [0,0] byte contains no object-size proof.
            self.fetch(url,0,0,a,b)
            if url not in self.sizes:
                self._append_range(url,self._fresh(url),0,0,a,b,bytearray())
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
        a,b=guard(part["start_ms"],part["end_ms"]);url=part["url"]
        self._checked_url(url)
        sha=(part.get("asset_sha256") or part.get("sha256") or "").removeprefix("sha256:").lower()
        if sha:
            if not re.fullmatch(r"[a-f0-9]{64}",sha) or (url in self.asset_hashes and self.asset_hashes[url]!=sha):
                raise ValueError("invalid or conflicting registered asset digest")
            self.asset_hashes[url]=sha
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
        if part.get("member"):
            if "offset" in part:offset,size=int(part["offset"]),int(part["size"])
            else:offset,size=self.members(part)[part["member"]]
        else:offset,size=0,int(part["size"]) if part.get("size") else self.size(url,a,b)
        if os.getenv("BRAIN_IO_MODE")=="whole_asset_cache" and os.getenv("GITHUB_ACTIONS")=="true" and sha and self.size(url,a,b)<min(self.max_disk,900_000_000):
            try:
                original=self._whole(url,a,b)
            except (OSError,requests.RequestException,http.client.IncompleteRead):
                original=None
            if original:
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
