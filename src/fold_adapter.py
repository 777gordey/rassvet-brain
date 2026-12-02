from datetime import datetime, timezone
from pathlib import Path
import re
from fold_inputs import FoldInputs
from ranges import RangeCache

def make_inputs(plan,quarter,workdir):
    roles=plan["roles"];prices=plan["prices"];parts=list(plan["parts"])
    if not parts:raise ValueError("empty upstream matrix index")
    features=set();has_pullback=False
    for p in parts:
        features.update(p.get("feature_cols",p.get("features",[])))
        if p.get("has_pullback") or "pullback_state" in p.get("columns",[]):has_pullback=True
    for p in prices:
        if p["coin"] not in roles:continue
        for kind,name in (("bars","bars.parquet"),("funding","funding.parquet")):
            parts.append(dict(p,kind=kind,member=name))
    if not plan.get("depth_flow"):
        features={c for c in features if not re.search(r"(?:depth|orderflow|order_flow|imbalance|cum_delta|cvd|large_trade|large_buy|large_sell)",c,re.I)}
    features=sorted(features)
    if not features:raise ValueError("missing explicit point-in-time model features")
    cache=RangeCache(Path(workdir)/"range_cache")
    from matrix_bridge import prefix_checker
    check=prefix_checker(plan,cache,workdir)
    step=5000 if plan.get("matrix_version")=="v2" else 60000
    ticks={s:float(t) for s,t in plan["ticks"].items()}
    kwargs={}
    if plan.get("select_horizon"):kwargs["horizon_selection"]=True
    bundle=FoldInputs(parts,features,ticks=ticks,roles=roles,resolve=cache.resolve,truncate=check,step_ms=step)
    return bundle,features,dict(has_pullback=has_pullback,**kwargs)
