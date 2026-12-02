"""Shared research-boundary validator. File periods precede open; rows are verified as well."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import calendar
import hashlib
import io
import re
import time
import urllib.error
import urllib.request
import zipfile

SEAL = 1763164799999
START_NOV = 1761955200000
GUARD = {"guard_blocked": 0, "boundary_rows_dropped": 0}
def guard(start, end=None):
    if end is None:
        end=start
    def ms(x):
        if isinstance(x, datetime):
            if x.tzinfo is None:
                raise ValueError("naive timestamp")
            return int(x.timestamp()*1000)
        x=int(x)
        return x//1000 if x>100000000000000 else x
    a,b=ms(start),ms(end)
    if a<0 or a>b or b>SEAL:
        GUARD["guard_blocked"]+=1
        raise ValueError(f"sealed or malformed period {a}..{b}")
    return a,b

def period(key):
    if not re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])(?:-\d\d)?",key):
        raise ValueError(f"invalid period {key}")
    d=datetime.fromisoformat(key if len(key)==10 else key+"-01").replace(tzinfo=timezone.utc)
    n=1 if len(key)==10 else calendar.monthrange(d.year,d.month)[1]
    return guard(d, int((d+timedelta(days=n)).timestamp()*1000)-1)

def get_bytes(url, start, end, *, attempts=5, absent_ok=False):
    for i in range(attempts):
        guard(start,end)
        try:
            request=urllib.request.Request(url,headers={"User-Agent":"historical-research/1.0"})
            with urllib.request.urlopen(request,timeout=45) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if absent_ok and exc.code==404:
                return None
            if i+1==attempts: raise
        except (OSError,TimeoutError):
            if i+1==attempts: raise
        time.sleep((1,2,4,8,12)[i])
    raise RuntimeError("request exhausted")

def archive(symbol, layer, key):
    start,end=period(key)
    if not re.fullmatch(r"[A-Z0-9]+USDT",symbol): raise ValueError(symbol)
    cadence="daily" if len(key)==10 else "monthly"
    if layer in {"klines","markPriceKlines"}:
        suffix=f"{layer}/{symbol}/1m/{symbol}-1m-{key}.zip"
    elif layer=="fundingRate" and cadence=="monthly":
        suffix=f"fundingRate/{symbol}/{symbol}-fundingRate-{key}.zip"
    else:
        raise ValueError(layer)
    url=f"https://data.binance.vision/data/futures/um/{cadence}/{suffix}"
    check=get_bytes(url+".CHECKSUM",start,end,absent_ok=True)
    if check is None: return None
    digest=check.decode("ascii").split()[0].lower()
    for attempt in range(5):
        body=get_bytes(url,start,end)
        if hashlib.sha256(body).hexdigest()==digest: break
        if attempt==4: raise IOError(f"checksum mismatch {suffix}")
        time.sleep(2**attempt)
    guard(start,end)
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        names=[n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names)!=1: raise ValueError(f"unexpected archive layout {suffix}")
        guard(start,end)
        return z.read(names[0]),digest

def guarded_open(path,start,end,mode="rb"):
    guard(start,end)
    return Path(path).open(mode)
