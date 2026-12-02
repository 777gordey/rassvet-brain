"""Worker execution for matrix preparation and chronological quarter replay."""
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
from sealed import guard, get_bytes, SEAL
from job import REPO, upload

def _safe_error(exc):
    s=re.sub(r"(https?://[^\s?'\"<>]+)\?[^\s'\"<>]+",r"\1?[redacted]",str(exc))
    s=re.sub(r"(?i)(authorization|access_token|token|password|signature)(\s*[:=]\s*)[^\s,;]+",r"\1\2[redacted]",s)
    return s[:800]

def _attempt_evidence(stage,tag,job,unit,attempt,status,**extra):
    coord=(f"{unit['coin']}_{unit['year']}" if stage=="matrices" else unit["quarter"])
    row=dict(kind="matrix_attempt" if stage=="matrices" else "fold_attempt",status=status,attempt=attempt,unit=unit,dispatch_tag=tag,
             code_revision=os.environ.get("GITHUB_SHA"),**extra)
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/f"unit_{stage}_{job}_{coord}_{attempt:02}_{status}.json.gz"
        payload=json.dumps([row],ensure_ascii=False,separators=(",",":")).encode()
        path.write_bytes(gzip.compress(payload,mtime=0))
        upload(tag,path)
    return row

def compact_result(quarter,version,path,tag):
    """Ship detailed ledgers remotely; the PC fetches only the compact archive."""
    mf=json.loads((path/"quarter_manifest.json").read_text())
    out=[]
    small=[p for p in path.iterdir() if p.name.startswith("pc_") or p.name in ("quarter_manifest.json","model_fit_registry.jsonl")]
    heavy=[p for p in path.iterdir() if p.is_file() and p not in small]
    for category,files in (("compact",small),("ledger",heavy)):
        groups=[];group=[];size=0
        for f in files:
            fs=f.stat().st_size
            if fs>1_850_000_000:
                # The full ledgers remain independently reconstructible; do not drop large files.
                with f.open("rb") as stream:
                    for part in range((fs+799_999_999)//800_000_000):
                        dest=path.parent/f"{version}_{quarter}_{f.name}.part{part:03d}"
                        with dest.open("wb") as target:
                            left=800_000_000
                            while left and (buf:=stream.read(min(left,1<<20))):
                                target.write(buf);left-=len(buf)
                        upload(tag,dest)
                        out.append(dict(status="OK",kind=category+"_part",quarter=quarter,version=version,asset=dest.name,size=dest.stat().st_size,original=f.name,part=part))
                continue
            if group and size+fs>1_650_000_000:
                groups.append(group);group=[];size=0
            group.append(f);size+=fs
        if group:groups.append(group)
        for i,group in enumerate(groups):
            dest=path.parent/f"{category}_{version}_{quarter}_{i:02}.tar.gz"
            with tarfile.open(dest,"w:gz",compresslevel=1) as tar:
                for f in group:tar.add(f,arcname=f.name)
            upload(tag,dest)
            out.append(dict(status="OK",kind=category,quarter=quarter,version=version,asset=dest.name,size=dest.stat().st_size,
                      sha256=hashlib.file_digest(dest.open("rb"),"sha256").hexdigest(),quarter_status=mf.get("status"),reason=mf.get("reason")))
    return out
def run_units(stage,job,plan,tag):
    if "index_asset" in plan:
        ref=plan["index_asset"]
        data=get_bytes(ref["url"],ref["start_ms"],ref["end_ms"])
        if hashlib.sha256(data).hexdigest()!=ref["sha256"]:raise ValueError("matrix registry index SHA mismatch")
        plan["parts"]=json.loads(gzip.decompress(data))
    import signal
    deadline=datetime(2026,12,2,20,30,tzinfo=timezone.utc).timestamp()
    def deadline_reached(signum,frame):raise TimeoutError("research cutoff 20:30 UTC")
    if hasattr(signal,"SIGALRM"):signal.signal(signal.SIGALRM,deadline_reached)
    result=[];group=plan["groups"][job]
    for unit in group:
        if time.time()>=deadline:
            result.append(dict(status="DEADLINE",unit=unit));continue
        begin=int(unit.get("attempt_start",1))
        count=int(unit.get("attempt_limit",6-begin))
        if not (1<=begin<=5 and 1<=count<=6-begin):
            raise ValueError("retry exceeds the registered per-unit budget")
        for attempt in range(begin-1,begin+count-1):
            try:
                if hasattr(signal,"alarm"):signal.alarm(max(1,int(deadline-time.time())))
                os.environ["BRAIN_IO_MODE"]="stream" if attempt<2 else "whole_asset_cache"
                os.environ["BRAIN_MATRIX_RETRY_BATCH"]="1" if stage=="matrices" and attempt>=2 else "0"
                with tempfile.TemporaryDirectory() as tmp:
                    work=Path(tmp)
                    if stage in ("matrices","folds"):
                        result.append(_attempt_evidence(stage,tag,job,unit,attempt+1,"STARTED",
                            io_mode=os.environ["BRAIN_IO_MODE"],small_output_batches=stage=="matrices" and attempt>=2))
                    if stage=="matrices":
                        from matrix_bridge import build_unit
                        rows=build_unit(unit,plan,tag,work,upload)
                        for row in rows:
                            if row.get("kind")=="matrix_summary":
                                row.update(attempt=attempt+1,code_revision=os.environ.get("GITHUB_SHA"))
                    elif stage=="folds":
                        rows=fold(unit,plan,tag,work)
                        rows=[dict(r,attempt=attempt+1,code_revision=os.environ.get("GITHUB_SHA")) for r in rows]
                    else:raise ValueError("unsupported stage")
                    if stage in ("matrices","folds"):
                        name=f"unit_{stage}_{job}_{unit.get('coin',unit.get('quarter','unit'))}_{unit.get('year','fold')}.json.gz"
                        receipt=work/name
                        receipt.write_bytes(gzip.compress(json.dumps(rows,allow_nan=False,separators=(",",":")).encode(),mtime=0))
                        upload(tag,receipt)
                    result.extend(rows)
                    break
            except Exception as exc:
                result.extend(getattr(exc,"receipts",[]))
                import traceback
                err=_safe_error(exc)
                frames=[(Path(x.filename).name,x.lineno,x.name) for x in traceback.extract_tb(exc.__traceback__)[-10:]]
                print(f"{type(exc).__name__}: {err}; frames={frames}",flush=True)
                terminal=attempt==begin+count-2 or isinstance(exc,(ValueError,TypeError,KeyError,ImportError)) or isinstance(exc.__cause__,(ValueError,TypeError,KeyError,ImportError))
                status="FAILED" if terminal else "FAILED_ATTEMPT"
                issue=dict(status=status,attempt=attempt+1,unit=unit,error=err,error_type=type(exc).__name__,
                           code_revision=os.environ.get("GITHUB_SHA"),dispatch_tag=tag)
                result.append(issue)
                if stage in ("matrices","folds"):
                    try:
                        _attempt_evidence(stage,tag,job,unit,attempt+1,status,error=err,error_type=type(exc).__name__)
                    except Exception as receipt_error:
                        print(f"Matrix attempt evidence upload failed: {_safe_error(receipt_error)}",flush=True)
                if terminal:break
                if time.time()>=deadline:break
                if attempt<4:time.sleep(2**attempt)
            finally:
                if hasattr(signal,"alarm"):signal.alarm(0)
    return result
def fold(unit,plan,tag,work):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from fold_inputs import FoldInputs
    from ranges import RangeCache
    from fold_adapter import make_inputs
    quarter=unit["quarter"];version=plan["version"]
    if not plan.get("instrument_verified") or plan.get("prereg_commit")!="7e7821d":raise ValueError("instrument or prereg missing")
    bundle,features,extras=make_inputs(plan,quarter,work)
    out=work/"quarter"
    kwargs=dict(sim_commit=os.environ["GITHUB_SHA"],version=version,seed=20261202,
                audit_n=int(unit.get("audit_n",50)),primary=int(plan.get("horizon",15)),forced_variant=None if plan.get("unlock_exits") else 1,
                has_pullback=bool(extras.get("has_pullback")),horizon_selection=bool(extras.get("horizon_selection")),regime_split=bool(plan.get("regime_split")))
    def provisional(path):
        upload(tag,Path(path))
        registry=out/"model_fit_registry.jsonl"
        if registry.is_file():
            snapshot=work/("REGISTRY_CHECKPOINT_"+version+"_"+quarter+".jsonl")
            shutil.copyfile(registry,snapshot)
            upload(tag,snapshot)
    try:
        bundle.run(quarter,out,on_provisional=provisional,**kwargs)
        if time.time()>datetime(2026,12,2,20,30,tzinfo=timezone.utc).timestamp():
            raise TimeoutError("quarter incomplete at cutoff")
    except Exception as exc:
        files=[p for p in (out/"quarter_manifest.json",out/"model_fit_registry.jsonl") if p.exists()]
        if not files:raise
        uniq=str(time.time_ns())
        asset=work/("failed_"+version+"_"+quarter+"_"+uniq+".tar.gz")
        with tarfile.open(asset,"w:gz") as tar:
            for file in files:tar.add(file,arcname="failed_"+uniq+"_"+file.name)
        upload(tag,asset)
        error=RuntimeError(str(exc))
        error.receipts=[dict(kind="failed_registry",status="RECORDED",quarter=quarter,version=version,asset=asset.name,size=asset.stat().st_size,sha256=hashlib.file_digest(asset.open("rb"),"sha256").hexdigest())]
        raise error from exc
    return compact_result(quarter,version,out,tag)
