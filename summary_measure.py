"""Fold-level aggregation. Each parquet read is bounded by its verified research quarter."""
from __future__ import annotations

import numpy as np
import pandas as pd

from summary_io import atomic,guard


DAY=86400000
SEED=20261202
SAMPLE_FIELDS=("trade_id coin side decision_ts_utc entry_ts_utc exit_ts_utc entry_price exit_price size leverage "
               "fees_bp funding_bp slippage_bp net_bp exit_reason exit_variant order_type_entry order_type_exit "
               "limit_price stop_price tp_price liquidated prob_entry pred_p10 pred_p50 pred_p90 fill_rule_version sim_commit").split()
METRIC_COLS="trade_id coin side entry_ms exit_ms net_bp fees_bp slippage_bp funding_bp order_type_entry order_type_exit size".split()
BRANCHES=("selected","v1","v2","v3","v4","v5","v6","v7","haircut50","taker_only","lag1","shuffle","monitor","reenter","logit")


def scalar(value):
    if pd.isna(value):
        return None
    return value.item() if isinstance(value,np.generic) else value


def write_frame(path,frame):
    atomic(path,frame.to_csv(index=False,lineterminator="\n"))


def readfold(rec,name,**kwargs):
    _,base,_,a,b=rec
    guard(a,b-1)
    return pd.read_parquet(base/(name+".parquet"),**kwargs)


def clean_trades(df,rec,roles,role,ids_seen=None):
    if df.empty:
        return
    q,_,manifest,a,b=rec
    if (df.trade_id.duplicated().any() or df.trade_id.isna().any()
        or not df.coin.map(roles).eq(role).all() or (df.exit_ms<df.entry_ms).any()
        or (df.entry_ms<a).any() or (df.exit_ms>=b).any()
        or not np.isfinite(df[["net_bp","fees_bp","slippage_bp","funding_bp"]].to_numpy(dtype=float)).all()):
        raise ValueError(f"{q}: invalid IDs, coverage, cost fields or out-of-period trades for {role}")
    guard(int(df.entry_ms.min()),int(df.exit_ms.max()))
    if ids_seen is not None:
        ids=set(df.trade_id)
        if ids&ids_seen:
            raise ValueError(f"{q}: duplicate selected trade IDs across folds")
        ids_seen.update(ids)
    if "sim_commit" in df and not df.sim_commit.eq(manifest.get("sim_commit")).all():
        raise ValueError(f"{q}: simulator commit disagrees with ledger")


def sums(df):
    if df.empty:
        return dict(n=0,net=0.,wins=0,wins_bp=0.,loss_bp=0.,hold=0.,fees=0.,slip=0.,fund=0.,maker=0.,turnover=0.)
    wins=df.net_bp>0
    maker=(df.maker_notional.sum() if "maker_notional" in df else
           ((df.order_type_entry=="limit").sum()+(df.order_type_exit=="limit").sum()))
    turnover=df.turnover_notional.sum() if "turnover_notional" in df else 2*len(df)
    return dict(n=len(df),net=float(df.net_bp.sum()),wins=int(wins.sum()),
                wins_bp=float(df.net_bp[wins].sum()),loss_bp=float(df.net_bp[~wins].sum()),
                hold=float((df.exit_ms-df.entry_ms).sum()/60000),fees=float(df.fees_bp.sum()),
                slip=float(df.slippage_bp.sum()),fund=float(df.funding_bp.sum()),
                maker=float(maker),turnover=float(turnover))


def pooled(rows):
    result=sums(pd.DataFrame())
    for r in rows:
        for k in result:
            result[k]+=r[k]
    n=result["n"]
    def div(k,d):
        return result[k]/d if d else None
    return dict(trades=n,net_bp=div("net",n),win_rate=div("wins",n),
                avg_win_bp=div("wins_bp",result["wins"]),avg_loss_bp=div("loss_bp",n-result["wins"]),
                avg_hold=div("hold",n),fee_drag_bp=div("fees",n),slippage_drag_bp=div("slip",n),
                funding_drag_bp=div("fund",n),maker_share=div("maker",result["turnover"]))


