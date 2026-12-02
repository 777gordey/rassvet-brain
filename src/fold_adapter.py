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
        if p.get("has_pullback") or "pullback_state" in p.get("columns",[]) or (p.get("kind")=="dense" and p.get("member","").startswith("dense_")):has_pullback=True
    for p in prices:
        if p["coin"] not in roles:continue
        for kind,name in (("bars","bars.parquet"),("funding","funding.parquet")):
            parts.append(dict(p,kind=kind,member=name))
    if not plan.get("depth_flow"):
        # Depth of price pullbacks is an H2 state. Reserve only order-book and trade-flow families for C3.
        reserved=r"(?:^|_)(?:FLOW|ORDERFLOW|BOOK|CVD|DELTA_DIVERGENCE|DEPTH_IMBALANCE|TRADE_IMBALANCE|LARGE_TRADE|LARGE_BUY|LARGE_SELL|TAKER_BUY|AGGRESSOR)(?:_|$)"
        features={c for c in features if not re.search(reserved,c.upper())}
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
