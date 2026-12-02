"""Loopback-only integration for GitHub release range recovery and cached byte integrity."""
from contextlib import contextmanager
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import os
from pathlib import Path
import re
import tempfile
import threading
import tarfile
from unittest.mock import patch
from urllib.parse import urlsplit

import requests
from ranges import RangeCache
from sealed import SEAL

URL="https://github.com/777gordey/rassvet-brain/releases/download/synthetic/unit.tar"
BODY=bytes(range(251))*1600
SHA=hashlib.sha256(BODY).hexdigest()


class Fixture(BaseHTTPRequestHandler):
    def log_message(self,*args):pass

    def do_GET(self):
        state=self.server.state
        path=urlsplit(self.path).path
        requested=self.headers.get("Range")
        state["calls"].append((path,requested))
        if path=="/obsolete":
            self.send_response(403);self.end_headers();return
        if not requested:
            self.send_response(200);self.send_header("Content-Length",str(len(BODY)));self.end_headers()
            self.wfile.write(BODY);return
        lo,hi=map(int,re.fullmatch(r"bytes=(\d+)-(\d+)",requested).groups())
        ordinal=sum(t[1] is not None for t in state["calls"])
        mode=state["mode"]
        if mode=="ignores":
            self.send_response(200);self.send_header("Content-Length",str(len(BODY)));self.end_headers()
            return
        wrong=mode=="always_wrong" or (mode=="wrong_then_ok" and ordinal==1)
        self.send_response(206)
        self.send_header("Content-Range",f"bytes {lo+(1 if wrong else 0)}-{hi}/{len(BODY)}")
        self.send_header("Content-Length",str(hi-lo+1))
        self.send_header("ETag",'"immutable"')
        self.end_headers()
        if mode=="truncate" and ordinal==1:
            self.wfile.write(BODY[lo:lo+131072])
            self.wfile.flush();self.close_connection=True;return
        if not wrong:self.wfile.write(BODY[lo:hi+1])


class LocalSession(requests.Session):
    def __init__(self,address):
        super().__init__()
        self.address=address
        self.trust_env=False

    def get(self,url,**kwargs):
        # All public URLs are test identities. Even incorrect ones never leave the loopback server.
        if not url.startswith(self.address):
            parsed=urlsplit(url)
            url=self.address+"/release"+("?"+parsed.query if parsed.query else "")
        return super().get(url,**kwargs)


def main():
    srv=ThreadingHTTPServer(("127.0.0.1",0),Fixture)
    thread=threading.Thread(target=srv.serve_forever,daemon=True);thread.start()
    address=f"http://127.0.0.1:{srv.server_port}"
    try:
        with tempfile.TemporaryDirectory() as work,patch("ranges.time.sleep",return_value=None):
            for mode in ("truncate","stale","wrong_then_ok","always_wrong","ignores","whole","bad_sha","sealed"):
                directory=Path(work)/mode
                cache=RangeCache(directory,2_000_000)
                cache.session=LocalSession(address)
                srv.state={"mode":"ignores" if mode in {"whole","bad_sha"} else mode,"calls":[]}
                if mode=="stale":cache.redirects[URL]=address+"/obsolete"
                a,b=(SEAL,SEAL+1) if mode=="sealed" else (1600000000000,1600000059999)
                sha="0"*64 if mode=="bad_sha" else SHA
                ref=dict(url=URL,start_ms=a,end_ms=b,sha256=sha,member="data",offset=13,size=len(BODY)-40)
                with patch.dict(os.environ,{"GITHUB_ACTIONS":"true" if mode in {"whole","bad_sha"} else "false","BRAIN_IO_MODE":"stream"}):
                    try:
                        with cache.resolve(ref) as f:
                            f.seek(25)
                            actual=f.read(310000)
                        assert mode not in {"always_wrong","ignores","bad_sha","sealed"}
                        assert actual==BODY[38:310038]
                    except (OSError,ValueError):
                        if mode not in {"always_wrong","ignores","bad_sha","sealed"}:raise
                        assert not list(directory.glob("*.asset")) and not list(directory.glob("*.chunk"))
                    calls=srv.state["calls"]
                    if mode=="truncate":
                        assert calls[1][1].startswith("bytes=131085-"),calls
                    if mode=="stale":assert calls[0][0]=="/obsolete" and calls[1][0]=="/release"
                    if mode=="wrong_then_ok":assert calls[1][1]==calls[0][1]
                    if mode in {"ignores","always_wrong"}:assert all(r is not None for _,r in calls) and len(calls)==5
                    if mode=="whole":assert sum(r is None for _,r in calls)==1 and len(list(directory.glob("*.asset")))==1
                    if mode=="sealed":assert not calls
                assert not list(directory.glob("*.partial"))
                cache.session.close()
        print("PASS 8 loopback cases: exact mid-stream resume, stale redirect, recover/reject wrong ranges, no whole PC fetch, verified runner fallback, wrong SHA rejected, seal before I/O.")
    finally:
        srv.shutdown();srv.server_close();thread.join()


def real_headers():
    # These are 2020 immutable release tar headers. No parquet payload or rate is read.
    url="https://github.com/777gordey/rassvet-brain/releases/download/night2-prices-r2/SOLUSDT_2020.tar"
    a,b=1600041600000,1609459199999
    with tempfile.TemporaryDirectory() as work,patch.dict(os.environ,{"GITHUB_ACTIONS":"false"}):
        cache=RangeCache(work,64*1024)
        total=offset=0
        read=[]
        for _ in range(3):
            hdr=cache.fetch(url,offset,offset+511,a,b)
            # TarInfo validates the stored header checksum. Independently request exactly
            # the same header; even a server ignoring Range cannot download a whole file.
            with requests.get(url,headers={"Range":f"bytes={offset}-{offset+511}","Accept-Encoding":"identity"},
                              stream=True,timeout=(12,30)) as response:
                assert response.status_code==206
                assert response.headers["Content-Range"].startswith(f"bytes {offset}-{offset+511}/")
                assert response.raw.read(513)==hdr
            total+=1024
            info=tarfile.TarInfo.frombuf(hdr,"utf-8","strict")
            read.append((offset,info.name,hashlib.sha256(hdr).hexdigest()))
            if info.isfile():
                assert info.name in {"bars.parquet","funding.parquet","archives.csv","days.csv","pack.json"}
                break
            offset+=512+(info.size+511)//512*512
        else:
            raise AssertionError("bounded historical tar header not located")
        print(f"PASS SOLUSDT 2020 two independent byte paths; verified {read}; payload bytes transferred {total}; price/funding parquet payload bytes 0.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--real-headers",action="store_true")
    if parser.parse_args().real_headers:
        real_headers()
    else:
        main()
