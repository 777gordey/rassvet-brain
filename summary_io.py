"""Local accounting for immutable quarter assets and idempotent registry merges."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

try:
    from sealed import SEAL,GUARD,guard
except ModuleNotFoundError:
    from src.sealed import SEAL,GUARD,guard


ROOT = Path(__file__).resolve().parent
QUARTER = re.compile(r"(20\d\d)Q([1-4])\Z")
VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,40}\Z")
REG_FIELDS = "record_id,version,fold,role,family,parameters,metric,value,verdict,reason".split(",")


def read_json(path, default=None):
    p = Path(path)
    if not p.is_file():
        return default
    with p.open(encoding="utf-8-sig") as file:
        return json.load(file)


def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if isinstance(content,str):
        content=content.encode("utf-8")
    if path.exists() and path.read_bytes()==content:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",suffix=".tmp",delete=False) as file:
        file.write(content)
        name=file.name
    os.replace(name,path)


def dump(path, obj):
    atomic(path,json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+"\n")


def csv_rows(path, fields, rows):
    s=io.StringIO(newline="")
    w=csv.DictWriter(s,fieldnames=fields,extrasaction="ignore",lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic(path,s.getvalue())


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def quarter_period(q):
    match=QUARTER.fullmatch(q)
    if not match:
        raise ValueError(f"Unknown quarter label {q}")
    year,num=map(int,match.groups())
    start=datetime(year,3*num-2,1,tzinfo=timezone.utc)
    nxt=datetime(year+(num==4),1 if num==4 else 3*num+1,1,tzinfo=timezone.utc)
    a=int(start.timestamp()*1000)
    b=min(SEAL+1,int(nxt.timestamp()*1000))
    guard(a,b-1)
    return a,b


def instruments(root):
    a=read_json(root/"src/simulator_instrument.json",{})
    b=read_json(root/"src/model_instrument_independent.json",{})
    ok=bool(a.get("oracle_pass") and a.get("random_pass")
            and a.get("oracle_net_bp",-1)>0 and b.get("status")=="PASS"
            and b.get("sample_size")==50 and b.get("max_abs_net_bp",float("inf"))<=.01)
    return dict(passed=ok,oracle=a,independent={k:b[k] for k in ("status","sample_size","max_abs_net_bp","source_sha256") if k in b})


def normal_roles(mapping):
    return {str(k):str(v.get("role") if isinstance(v,dict) else v)
            for k,v in (mapping or {}).items() if (v.get("role") if isinstance(v,dict) else v) in ("training","transfer")}


def check_manifests(root,version,quarters):
    if not VERSION.fullmatch(version):
        raise ValueError("Invalid version label")
    results=[]
    issues=[]
    skips=[]
    covered=set()
    for q in sorted(set(quarters)):
        base=root/"results"/version/q
        try:
            a,b=quarter_period(q)
            manifest=read_json(base/"quarter_manifest.json",{})
            if not manifest:
                issues.append(f"{q}: missing manifest")
                continue
            if str(manifest.get("quarter"))!=q or str(manifest.get("version"))!=version:
                issues.append(f"{q}: manifest identifier mismatch")
                continue
            if manifest.get("status")=="INSUFFICIENT_PAST":
                if manifest.get("reason") and not results:
                    skips.append(dict(quarter=q,reason=manifest["reason"]))
                    continue
                issues.append(f"{q}: unsupported insufficient-history claim")
                continue
            if manifest.get("status")!="COMPLETE":
                issues.append(f"{q}: {manifest.get('status','missing status')} {manifest.get('reason','')}")
                continue
            if int(manifest["oos_start_ms"])!=a or int(manifest["oos_end_ms"])!=b:
                issues.append(f"{q}: mismatch in exact sealed quarter boundaries")
                continue
            guard(a,b-1)
            results.append((q,base,manifest,a,b))
            for coin,rec in manifest.get("coverage",{}).items():
                if int(rec.get("n_oos_events",0))>0 and int(rec.get("n_price_bars",0))>0:
                    covered.add(coin)
        except (ValueError,TypeError,KeyError,OSError) as exc:
            issues.append(f"{q}: {exc}")
    if not quarters:
        issues.append("Expected fold calendar unavailable")
    return results,sorted(covered),skips,issues


def update_registry(root,version,quarters):
    target=root/"FEATURE_REGISTRY_BRAIN.csv"
    if target.is_file():
        with target.open(encoding="utf-8-sig",newline="") as f:
            rd=csv.DictReader(f)
            if rd.fieldnames!=REG_FIELDS:
                raise ValueError("Unrecognized existing registry schema")
            rows={r["record_id"]:r for r in rd}
    else:
        rows={}
    keys_path=root/"CONFIG_TRIALS_BRAIN.json"
    config_ids=set(read_json(keys_path,{}).get("ids",[]))
    for q in quarters:
        a,b=quarter_period(q)
        folder=root/"results"/version/q
        paths=sorted([*folder.glob("failed_*_model_fit_registry.jsonl"),*folder.glob("checkpoint_*_model_fit_registry.jsonl")])
        main=folder/"model_fit_registry.jsonl"
        if main.is_file():
            paths.append(main)
        for path in paths:
            guard(a,b-1)
            with path.open(encoding="utf-8") as file:
                for idx,line in enumerate(file,1):
                    if not line.strip():
                        continue
                    r=json.loads(line)
                    config=str(r.get("id",""))
                    if not config:
                        raise ValueError(f"{q} registry row {idx} missing config identity")
                    if r.get("counts_as_config") is True:
                        material=r.get("config_key")
                        if not material and "parameters" in r:
                            canonical=json.dumps([version,r.get("stage"),r["parameters"]],sort_keys=True,separators=(",",":"))
                            material=hashlib.sha256(canonical.encode()).hexdigest()
                        config_ids.add(str(material or config))
                    family=r.get("stage","")
                    key=f"{version}|{q}|{path.name}|{family}|{config}|{r.get('regime','')}|{r.get('role','training')}|{idx}"
                    origin=("Failed attempt" if path.name.startswith("failed_") else
                            "Pre-audit checkpoint" if path.name.startswith("checkpoint_") else "Completed attempt")
                    row=dict(record_id=key,version=version,fold=q,role=r.get("role","training"),family=family,
                             parameters=json.dumps({k:r[k] for k in ("id","config_key","model","variant","param","parameters","regime","counts_as_config") if k in r},sort_keys=True),
                             metric="net_bp",value=r.get("net_bp"),verdict=r.get("verdict","UNSURE"),
                             reason=f"{origin} {path.name}. "+r.get("reason",""))
                    clean={k:"" if v is None else str(v) for k,v in row.items()}
                    if key in rows and clean!=rows[key]:
                        raise ValueError(f"{q}: registry conflict at row {idx}")
                    rows[key]=clean
        observed=root/"results"/version/q/"pc_stats.json"
        if observed.is_file():
            guard(a,b-1)
            compact=read_json(observed)
            have_training_selection=(root/"summaries"/version/"TRAIN_SELECTION.json").is_file()
            for role in (("training","transfer") if have_training_selection else ("training",)):
                for branch,stat in compact.get(role,{}).items():
                    rid=f"{version}|{q}|measured|{role}|{branch}"
                    n=int(stat["n"])
                    avg="" if not n else str(float(stat["net"])/n)
                    row=dict(record_id=rid,version=version,fold=q,role=role,family="OOS replay",
                             parameters=json.dumps({"branch":branch,"counts_as_config":False},sort_keys=True),
                             metric="net_bp_per_trade",value=avg,verdict="UNSURE",
                             reason=f"Observed {n} closed trades; gate applied once to final selection.")
                    if rid in rows and rows[rid]!=row:
                        raise ValueError(f"{q}: changed measured result for {role}/{branch}")
                    rows[rid]=row
    csv_rows(target,REG_FIELDS,rows.values())
    dump(keys_path,dict(ids=sorted(config_ids),configs_tried=len(config_ids)))
    return len(config_ids)
