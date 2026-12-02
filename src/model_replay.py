"""Chronological, shared-margin replay for past tuning and held-out comparisons."""
from collections import defaultdict
from dataclasses import dataclass, field, replace
from itertools import islice
import json

import numpy as np
import pandas as pd

from simulator import Portfolio, Signal
from models import SEAL_EXCLUSIVE


PARAMS = {
    1:[None], 2:[.5], 3:[1.5,2.,3.], 4:[.1,.15,.25,.35,.5],
    5:[.6,.75,.9], 6:[None], 7:[5,15,60,240],
}


@dataclass
class Policy:
    name: str
    variant: int
    setting: dict
    kind: str = "lgb"
    group: str = "base"
    limit_fraction: float = 1.
    taker_only: bool = False
    monitor: tuple | None = None
    reenter: bool = False


@dataclass
class Account:
    policy: Policy
    role: str
    sim: Portfolio
    waiting: dict = field(default_factory=dict)
    last_rows: dict = field(default_factory=dict)
    counts: dict = field(default_factory=lambda:defaultdict(int))


def past_policies():
    return [Policy(f"tune_{v}_{value}",v,dict(low=value,high=value))
            for v,values in PARAMS.items() for value in values]


def tune_from_past(accounts):
    results = []
    for a in accounts:
        p = a.policy
        t = pd.DataFrame(a.sim.trades)
        for r in ("low","high","all"):
            part = t if r=="all" or t.empty else t[t.regime==r]
            avg = float(part.net_bp.mean()) if len(part) else None
            results.append(dict(policy=p.name,variant=p.variant,param=p.setting["low"],regime=r,n=len(part),net_bp=avg))
    df = pd.DataFrame(results)
    configs = {}
    for v in PARAMS:
        sub = df[df.variant==v]
        vals = {}
        for r in ("low","high"):
            # Only give-back and predictive-limit q are regime-specific by spec.
            rg = r if v in (4,5) else "all"
            candidates = sub[(sub.regime==rg)&(sub.n>0)]
            if candidates.empty:
                candidates = sub[(sub.regime=="all")&(sub.n>0)]
            if candidates.empty:
                vals[r] = PARAMS[v][0]
            else:
                chosen = candidates.sort_values(["net_bp","n","param"],ascending=[False,False,True]).iloc[0].param
                vals[r] = None if pd.isna(chosen) else float(chosen)
        configs[v] = vals
    return configs,df


def choose_selected(accounts,forced_variant=None):
    if forced_variant is not None:
        return int(forced_variant)
    ranked = []
    for a in accounts:
        t = a.sim.trades
        if t:
            ranked.append((float(np.mean([r["net_bp"] for r in t])), len(t), -a.policy.variant))
    # No fills on past data: no substantive choice supported; hold original v1.
    return -max(ranked)[2] if ranked else 1


def monitor_thresholds(account):
    t = pd.DataFrame(account.sim.trades)
    if len(t)<200:
        return None
    rolling = t.sort_values(["exit_ms","trade_id"]).net_bp.rolling(200).mean().dropna()
    return float(rolling.quantile(.25)),float(rolling.quantile(.10))


def signal(row,p,fold,seed,version):
    prefix = p.group+"_"
    kind = p.kind
    side = int(row[prefix+kind+"_side"])
    if not side:
        return None
    name = "long" if side==1 else "short"
    direct,other = ("up","down") if side==1 else ("down","up")
    h = fold.primary
    prob = float(row[prefix+kind+"_"+name+"_p"])
    conf = np.clip(2*prob-1,0.,1.)
    def q(d,pct):
        return float(row[f"{prefix}{d}_{h}_p{pct}"])
    regime = row[prefix+"regime"]
    setting = p.setting[regime]
    coin = row["coin"]
    when = int(row["decision_ms"])
    atr = float(row[prefix+"atr_bp"])
    if not np.isfinite(atr) or atr<=0:
        return None
    # Stops/targets use past-conditioned excursion heads. A range inconsistent
    # with a strictly positive price is an inadmissible order, counted upstream.
    stop,target = max(16.,q(other,50)),max(16.,q(direct,50))
    enforces_lower_price=stop if side==1 else (q(direct,50)*setting if p.variant==5 else target)
    if not (np.isfinite(stop) and np.isfinite(target) and 0<enforces_lower_price<10000):
        return None
    observation={}
    for n,c in enumerate(fold.cols[:3]):
        value=row.get(prefix+f"observed_{n}")
        observation[c]=float(value) if value is not None and np.isfinite(value) else None
    return Signal(f"{version}:{coin}:{when}:{side}",coin,when,side,prob,stop,target,
          int((setting if p.variant==7 else h)*60_000),p.variant,
          margin_fraction=float(.01+.49*conf),leverage=float(2+48*conf),
          pred_p10=q(direct,10),pred_p50=q(direct,50),pred_p90=q(direct,90),atr_bp=atr,
          atr_mult=setting if p.variant==3 else None,giveback_f=setting if p.variant==4 else None,
          q=setting if p.variant==5 else None,exit_threshold=float(row[prefix+"exit_"+name+"_threshold"]),regime=regime,
          expected_value_bp=float(row[prefix+kind+"_"+name+"_ev"]),
          feature_evidence=json.dumps(observation,separators=(",",":"),allow_nan=False))


def account_list(policies,roles,ticks,seed,commit,keep_equity):
    acc=[]
    for r in sorted(set(roles.values()).intersection(["training","transfer"])):
        per_role = {c:ticks[c] for c in roles if roles[c]==r}
        for p in policies:
            obj = Portfolio(1.,per_role,commit,queue_fill_fraction=p.limit_fraction,
                queue_seed=seed,taker_only=p.taker_only,monitor=p.monitor,
                keep_equity_curve=(keep_equity and p.name in ("selected","monitor","reenter")))
            acc.append(Account(p,r,obj))
    return acc


def clock_blocks(bars_for,first,last,folds,exit_groups,coins):
    allowed=set(coins)
    if hasattr(bars_for,"set_roles"):
        bars_for.set_roles(allowed)
    if hasattr(bars_for,"set_features"):
        needed={"atr_bp","pullback_state"}
        if exit_groups:
            for group,fold in folds.items():
                if group not in exit_groups:
                    continue
                needed.update(("lag1_"+c if group=="lag" else c) for c in [*fold.cols,"atr_bp"])
        bars_for.set_features(sorted(needed))
    source = iter(bars_for(first,last))
    while True:
        batch = list(islice(source,256))
        if not batch:
            break
        frames = []
        scoped=[]
        for record in batch:
            if len(record)!=3:
                raise ValueError("clock batches require bars, funding and causal feature frame")
            bars,funding,closed = record
            if not bars:
                raise ValueError("empty bar batch")
            when = next(iter(bars.values())).ts_ms
            if when<first or when>=last or any(b.end_ms>=last for b in bars.values()):
                raise ValueError("bar clock exceeds evaluation interval")
            bars={c:v for c,v in bars.items() if c in allowed}
            if not bars:
                continue
            scoped.append((bars,{c:v for c,v in (funding or {}).items() if c in allowed}))
            if closed is not None and len(closed):
                if isinstance(closed,pd.DataFrame):
                    closed=closed.loc[closed.coin.isin(allowed)]
                    if (closed.decision_ms!=when).any() or closed.coin.duplicated().any():
                        raise ValueError("closed-clock feature availability mismatch")
                    frames.append(closed)
                else:
                    closed=[r for r in closed if r["coin"] in allowed]
                    if any(r["decision_ms"]!=when for r in closed):
                        raise ValueError("feature row unavailable at execution clock")
                    frames.extend(closed)
        exits = {}
        pullbacks = {}
        if frames:
            f = (pd.concat(frames,ignore_index=True) if isinstance(frames[0],pd.DataFrame)
                 else pd.DataFrame.from_records(frames))
            if "pullback_state" in f:
                for t,c,v in zip(f.decision_ms,f.coin,f.pullback_state):
                    if np.isfinite(v):
                        pullbacks.setdefault(t,{})[c]=int(np.sign(v))
            if exit_groups:
                for group,fold in folds.items():
                    if group not in exit_groups:
                        continue
                    names = {c:("lag1_"+c if group=="lag" else c) for c in [*fold.cols,"atr_bp"]}
                    if not set(names.values()).issubset(f.columns):
                        continue
                    x = f[list(dict.fromkeys(["coin","decision_ms",*names.values()]))].copy()
                    x = x.rename(columns={v:k for k,v in names.items()})
                    if group=="lag":
                        x=x[x[fold.cols].notna().any(axis=1)]
                    if x.empty:
                        continue
                    pr = fold.exit_scores(x)
                    for t,c,pl,ps in zip(x.decision_ms,x.coin,pr.long,pr.short):
                        dest = exits.setdefault((group,t),{})
                        dest[c,1]=float(pl)
                        dest[c,-1]=float(ps)
        for bars,funding in scoped:
            t = next(iter(bars.values())).ts_ms
            yield t,bars,funding or {},{g:exits.get((g,t),{}) for g in folds},pullbacks.get(t,{})


def replay(*,rows,bars_for,first,last,folds,roles,ticks,policies,seed,version,commit,keep_equity=False,sink=None,market_out=None):
    accounts=account_list(policies,roles,ticks,seed,commit,keep_equity)
    by_role=defaultdict(list)
    for a in accounts:
        by_role[a.role].append(a)
    it=iter(rows())
    nxt=next(it,None)
    missed = 0
    last_by_coin={}
    bar_count=defaultdict(int)
    bench={}
    bench_charge=0.
    exit_groups={p.group for p in policies if p.variant==6}
    for t,bars,fund,probs,pulls in clock_blocks(bars_for,first,last,folds,exit_groups,roles):
        rows_now=[]
        while nxt is not None and nxt["decision_ms"]<=t:
            if nxt["decision_ms"]<t or nxt["coin"] not in bars:
                # In a true halt or missing bar, the order must wait. A prior
                # event is eligible at the first AVAILABLE bar, not a stale close.
                missed += 1
            rows_now.append(nxt)
            nxt=next(it,None)
        for c,b in bars.items():
            last_by_coin[c]=b.end_ms
            bar_count[c]+=1
            if c in ("BTC","BTCUSDT"):
                if not bench:
                    bench={"symbol":c,"first_ms":b.ts_ms,"first_open":b.open}
                if c in fund:
                    records=fund[c]
                    if len(records)==2 and np.isscalar(records[0]):
                        records=[(b.ts_ms,*records)]
                    bench_charge+=sum(rate*mark for ts,rate,mark in records if ts>bench["first_ms"])
                bench.update(last_ms=b.end_ms,last_close=b.close)
        for role,accs in by_role.items():
            places = {c:b for c,b in bars.items() if roles.get(c)==role}
            frates = {c:x for c,x in fund.items() if roles.get(c)==role}
            rrows = [r for r in rows_now if roles.get(r["coin"])==role]
            if not places:
                # A position or an order must never silently vanish during a halt.
                for a in accs:
                    a.counts["events_with_no_role_bar"]+=len(rrows)
                    for r in rrows:
                        a.last_rows[(r["coin"],r["decision_ms"])]=r
                continue
            for a in accs:
                p=a.policy
                fold=folds[p.group]
                queue=list(a.last_rows.values())+rrows if a.last_rows else rrows
                a.last_rows.clear()
                orders=[]
                for row in queue:
                    sg=signal(row,p,fold,seed,version)
                    if sg is not None:
                        orders.append(sg)
                close={}
                if p.variant==6:
                    for pos in a.sim.positions.values():
                        c,s=pos.signal.coin,pos.signal.side
                        if c in places:
                            a.counts["exit_clock_steps"]+=1
                            if (c,s) not in probs[p.group]:
                                a.counts["missing_exit_prob"]+=1
                if p.reenter:
                    hold=next((other for other in accs if other.policy.name=="selected"),None)
                    for k,pos in a.sim.positions.items():
                        c,s=pos.signal.coin,pos.signal.side
                        if c not in places:
                            continue
                        a.counts["pullback_steps"]+=1
                        if c not in pulls:
                            a.counts["missing_pullback_state"]+=1
                        if s*pulls.get(c,0)<0:
                            close[k]="PULLBACK"
                            a.waiting[k]=(pos.signal,pos.ts+pos.signal.max_hold_ms)
                    for k,(old,expires) in list(a.waiting.items()):
                        if t>=expires or (hold and k.split("~r",1)[0] not in hold.sim.positions):
                            del a.waiting[k]
                        # Re-entry follows its version's event/decision clock.
                        elif old.coin in places and any(row["coin"]==old.coin for row in rrows) and old.side*pulls.get(old.coin,0)>0:
                            new=replace(old,trade_id=f"{k}~r{t}",decision_ms=t,max_hold_ms=expires-t)
                            orders.append(new)
                            del a.waiting[k]
                # Flat instruments have no cashflows or outstanding orders. Their
                # bars cannot change this account. Keep the full clock in coverage
                # and the benchmark while advancing only exposed symbols here.
                active={s.coin for s in orders}
                active.update(pos.signal.coin for pos in a.sim.positions.values())
                active.update(c for c,orderbook in a.sim.orders.items() if orderbook)
                relevant={c:places[c] for c in active if c in places}
                if relevant or orders or any(c in active for c in frates):
                    if not relevant:
                        ref=next(iter(places))
                        relevant={ref:places[ref]}
                    a.sim.step(relevant,orders,{c:v for c,v in frates.items() if c in active},probs[p.group],close)
                if p.reenter:
                    # A stop/liquidation may take priority over a discretionary close.
                    for k in close:
                        if k in a.waiting and not any(x["trade_id"]==k and x["exit_reason"]=="PULLBACK"
                                for x in reversed(a.sim.trades[-len(close)-len(orders)-8:])):
                            a.waiting.pop(k,None)
                if sink and (len(a.sim.trades)>=2048 or len(a.sim.equity_curve)>=8192):
                    sink(a)
    remaining = int(nxt is not None)+sum(1 for _ in it) if nxt is not None else 0
    for a in accounts:
        for c in sorted(a.sim.ticks,key=lambda c:(last_by_coin.get(c,0),c)):
            if c in a.sim.last or c in a.sim.open_bars:
                actual=(a.sim.open_bars.get(c) or a.sim.last[c]).end_ms
                reason=("SEAL" if actual==SEAL_EXCLUSIVE-1 else ("FOLD_END" if actual==last-1 else "DATA_END"))
                a.sim.finish(c,reason)
        a.counts["rows_after_last_clock"]=remaining
        a.counts["events_with_delayed_clock"]=missed
        if sink:
            sink(a)
    if market_out is not None:
        if bench:
            entry=bench["first_open"]*1.0002
            exit_price=bench["last_close"]*.9998
            bench["funding_per_unit"]=bench_charge
            bench["net_bp"]=10000*(exit_price-entry-.0006*(entry+exit_price)-bench_charge)/entry
        market_out.update(bar_counts=dict(bar_count),btc_benchmark=bench)
    return accounts
