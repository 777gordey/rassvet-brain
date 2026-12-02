"""Rebuild v2 audit keys using each unit's immutable original prefix calculation."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import re
import numpy as np
import pandas as pd


def _compute(plan,keys,features,path,cache_root,cache_limit):
    from matrix_bridge import prefix_checker
    from ranges import RangeCache
    check=prefix_checker(plan,RangeCache(cache_root,max_disk=cache_limit),path)
    return check(keys,features)


def _route(keys,features,bindings,origins,run):
    if keys.duplicated(["coin","decision_ms"]).any():
        raise ValueError("duplicate mixed raw-prefix decision")
    years=pd.to_datetime(keys.decision_ms,unit="ms",utc=True).dt.year
    groups={}
    for (coin,year),sub in keys.groupby([keys.coin,years],sort=True):
        k=f"{coin}:{year}"
        if k not in bindings:
            raise ValueError(f"{k}: raw audit has no assigned original matrix")
        row=bindings[k]
        identity=(row["version"],row["source"],row["study_sha"])
        if identity not in origins:
            raise ValueError(f"{k}: raw audit lacks matching immutable producer plan")
        groups.setdefault(identity,[]).append(sub)
    output=[]
    for identity,blocks in groups.items():
        version=identity[0]
        subset=pd.concat(blocks,ignore_index=True)
        # v1 matrix producer always omits all four fine native frames.
        unavailable={f for f in features if version=="v1" and re.match(r"^F_(?:1s|5s|15s|30s)__",f)}
        actual=[f for f in features if f not in unavailable]
        rebuilt=run(identity,origins[identity],subset,actual) if actual else subset[["coin","decision_ms"]].copy()
        if not rebuilt[["coin","decision_ms"]].sort_values(["coin","decision_ms"]).reset_index(drop=True).equals(
            subset[["coin","decision_ms"]].sort_values(["coin","decision_ms"]).reset_index(drop=True)):
            raise ValueError("raw-prefix origin did not return all assigned keys")
        if unavailable:
            rebuilt=pd.concat([rebuilt,pd.DataFrame(np.nan,index=rebuilt.index,columns=sorted(unavailable))],axis=1)
        output.append(rebuilt)
    return pd.concat(output,ignore_index=True)[["coin","decision_ms",*features]] if output else keys.assign(**dict.fromkeys(features,np.nan))


def bind_prefix(plan,cache,workdir):
    from matrix_bridge import prefix_checker
    bindings=plan.get("unit_binding",{})
    if not bindings:
        return prefix_checker(plan,cache,workdir)
    origins={}
    prune={"parts","unit_binding","clock_by_coin_year","fallback_plan","index_asset"}
    for raw,default in ((plan,"v2"),(plan.get("fallback_plan"),"v1")):
        if not raw:
            continue
        ver=raw.get("matrix_version",default)
        source=raw.get("source_mode",raw.get("source"))
        identifier=(ver,source,raw["study_sha"])
        if identifier in origins or ver not in ("v1","v2") or source not in ("study","brain"):
            raise ValueError("invalid or duplicate raw audit origin")
        origins[identifier]=dict({k:v for k,v in raw.items() if k not in prune},matrix_version=ver,source=source)
    needed={(v["version"],v["source"],v["study_sha"]) for v in bindings.values()}
    if not needed<=origins.keys():
        raise ValueError("missing immutable origin plan for mixed decision clock")
    isolate=len({i[2] for i in needed})>1
    checks={}
    def run(identity,origin,keys,features):
        dest=Path(workdir)/f"prefix_{identity[0]}_{identity[2][:12]}"
        if isolate:
            # Vendor modules have process-global names. A fresh process per SHA
            # prevents imports or indicator caches from leaking across producers.
            with ProcessPoolExecutor(max_workers=1,mp_context=get_context("spawn")) as pool:
                return pool.submit(_compute,origin,keys,features,dest,cache.root,cache.max_disk).result()
        if identity not in checks:
            checks[identity]=prefix_checker(origin,cache,dest)
        return checks[identity](keys,features)
    return lambda keys,features:_route(keys,features,bindings,origins,run)
