"""Bounded input assets and runner-local size-bounded cache."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import time
from urllib.parse import urlparse
import urllib.request
import zipfile
import tempfile
from sealed import guard, guarded_open

def stream(ref, cache):
    a,b=guard(ref["start_ms"],ref["end_ms"])
    url=ref["url"]
    u=urlparse(url)
    if u.scheme!="https" or u.hostname!="github.com" or not u.path.startswith(("/777gordey/rassvet-","/gordey1gog-a11y/rassvet-")) or "/releases/download/" not in u.path:
        raise ValueError(f"unrecognised release asset origin {u.hostname}")
    digest=(ref.get("sha256") or "").removeprefix("sha256:").lower()
    cache=Path(cache);cache.mkdir(exist_ok=True,parents=True)
    name=Path(u.path).name
    path=cache/(hashlib.sha256(url.encode()).hexdigest()[:14]+"_"+name)
    if path.exists():
        guard(a,b)
        return path
    for attempt in range(5):
        partial=path.with_suffix(path.suffix+".part")
        try:
            guard(a,b)
            req=urllib.request.Request(url,headers={"User-Agent":"historical-research/1"})
            hasher=hashlib.sha256()
            with urllib.request.urlopen(req,timeout=60) as response,partial.open("wb") as file:
                total=int(response.headers.get("Content-Length",0))
                if total>1_900_000_000 or shutil.disk_usage(cache).free < total+600_000_000:
                    raise IOError("runner disk or asset size budget")
                count=0
                while data:=response.read(1<<20):
                    file.write(data);hasher.update(data);count+=len(data)
                if total and count!=total: raise IOError("short download")
            if digest and digest!=hasher.hexdigest(): raise IOError("release checksum mismatch")
            os.replace(partial,path);return path
        except (OSError,ValueError):
            if attempt==4:raise
            time.sleep(2**attempt)
def unpack_bars(ref,cache,parts=("bars.parquet","funding.parquet")):
    p=stream(ref,cache)
    folder=Path(cache)/(p.name+".files");folder.mkdir(exist_ok=True)
    guard(ref["start_ms"],ref["end_ms"])
    with tarfile.open(p) as arc:
        for name in parts:
            dest=folder/name
            if dest.exists():continue
            mem=arc.getmember(name)
            if not mem.isfile() or mem.size>1_900_000_000:raise ValueError("unexpected data member")
            guard(ref["start_ms"],ref["end_ms"])
            with arc.extractfile(mem) as src,dest.open("wb") as out:shutil.copyfileobj(src,out)
    return folder
def package_at(sha,root):
    import re
    import sys
    if not re.fullmatch(r"[a-f0-9]{40}",sha):raise ValueError("full STUDY commit required")
    root=Path(root); dest=root/("study_"+sha)
    if not dest.exists():
        dest.mkdir(parents=True)
        url="https://codeload.github.com/777gordey/rassvet-study/zip/"+sha
        path=root/"study_source.zip"
        with urllib.request.urlopen(url,timeout=60) as r,path.open("wb") as f:shutil.copyfileobj(r,f)
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                parts=Path(info.filename).parts[1:]
                if not parts or ".." in parts or info.is_dir():continue
                if Path(parts[-1]).suffix not in (".py",".json"):continue
                out=dest.joinpath(*parts);out.parent.mkdir(exist_ok=True,parents=True)
                with z.open(info) as r,out.open("wb") as f:shutil.copyfileobj(r,f)
    sys.path.insert(0,str(dest))
    return dest
