"""Immutable job inputs, outputs only as assets of an existing release."""
from pathlib import Path
from datetime import date
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from sealed import GUARD, guard, SEAL, START_NOV, get_bytes

REPO="777gordey/rassvet-brain"
def upload(tag,path):
    path=Path(path)
    if path.stat().st_size>1_900_000_000:raise ValueError("release asset over 1.9GB")
    for i in range(5):
        p=subprocess.run(["gh","release","upload",tag,str(path),"--repo",REPO],capture_output=True,text=True)
        if p.returncode==0:return
        if "already_exists" in p.stderr or "already exists" in p.stderr:
            # A resumed job reuses only an exact checksum match.
            import requests
            r=requests.get(f"https://api.github.com/repos/{REPO}/releases/tags/{tag}",timeout=30)
            r.raise_for_status()
            match=next((x for x in r.json()["assets"] if x["name"]==path.name),None)
            if match and match.get("digest")=="sha256:"+hashlib.file_digest(path.open("rb"),"sha256").hexdigest():return
            raise RuntimeError("immutable asset conflict: "+path.name)
        if i<4:time.sleep(2**i)
    raise RuntimeError("release upload failed "+path.name+": "+p.stderr[:500])
def main():
    parser=argparse.ArgumentParser()
    for name in ("tag","job","stage","plan"):parser.add_argument("--"+name,required=True)
    a=parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9._-]+",a.tag+a.job+a.stage):raise ValueError("unsafe dispatch ID")
    # plan contains bounded URLs/period metadata, never shell commands.
    plan=json.loads(Path(a.plan).read_text())
    if a.job.isdigit(): a.job=list(plan["groups"])[int(a.job)]
    rows=[]; dest=Path("result");dest.mkdir(exist_ok=True)
    if a.stage=="prices":
        from price_pack import pack
        nov=Path("funding_20251101_14.csv")
        nov.write_bytes(get_bytes(plan["funding_url"],START_NOV,SEAL))
        for unit in plan["groups"][a.job]:
            sym,year,first=unit
            for i in range(5):
                try:
                    with tempfile.TemporaryDirectory() as work:
                        result=pack(sym,year,date.fromisoformat(first),work,nov)
                        if result is None:break
                        pkg,info=result;upload(a.tag,pkg);rows.append(info); break
                except Exception as e:
                    rows.append(dict(coin=sym,year=year,attempt=i+1,error=str(e)[:800],status="FAILED_ATTEMPT" if i<4 else "FAILED"))
                    if i<4:time.sleep(2**i)
    elif a.stage=="transport":
        from transport_probe import run
        rows=[run(unit,plan) for unit in plan["groups"][a.job]]
    elif a.stage=="quality":
        from quality import quality
        rows=quality(plan["groups"][a.job],plan,a.tag,a.job,upload)
    elif a.stage=="preflight":
        import pyarrow.parquet as pq
        from ranges import RangeCache
        cache=RangeCache(Path("range_smoke"))
        ref=dict(plan["bounded_ref"],member="bars.parquet")
        with cache.resolve(ref) as f:
            guard(ref["start_ms"],ref["end_ms"])
            file=pq.ParquetFile(f)
            block=next(file.iter_batches(batch_size=3,columns=["ts_ms","open","close"]))
            guard(min(block.column(0).to_pylist()),max(block.column(0).to_pylist()))
        env=dict(os.environ,PYTHONPATH=str(Path.cwd())+os.pathsep+str(Path("src").resolve()))
        for script,args in (("simulator_selfcheck.py",[]),("evaluate_instrument.py",["src/simulator_check_population.json","src/model_instrument_independent.json"]),("models_input_check.py",[]),("models_synthetic_check.py",[])):
            subprocess.run([sys.executable,"src/"+script,*args],env=env,check=True)
        for file in ("simulator_instrument.json","model_instrument_independent.json","model_input_integration.json","model_synthetic_integration.json"):
            upload(a.tag,Path("src")/file)
        rows=[dict(status="OK",kind="preflight",remote_range_rows=len(block),synthetic_checks=4)]
    elif a.stage=="metadata":
        from tick_probe import tick_probe
        for sym in plan["groups"][a.job]:
            ref=min((p for p in plan["prices"] if p["coin"]==sym),key=lambda p:p["start_ms"])
            try:rows.append(tick_probe(sym,ref))
            except Exception as exc:rows.append({"coin":sym,"status":"FAILED","error":str(exc)[:700]})
    else:
        from runner import run_units
        rows=run_units(a.stage,a.job,plan,a.tag)
    manifest=dest/f"manifest_{a.stage}_{a.job}.json"
    manifest.write_text(json.dumps({"units":rows,**GUARD},allow_nan=False))
    upload(a.tag,manifest)
    if any(v.get("status")=="FAILED" for v in rows):sys.exit(1)
if __name__=="__main__":main()
