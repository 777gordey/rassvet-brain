"""Out-of-sample metrics. Empty inputs are missing evidence, never zero returns."""
from hashlib import sha256
from statistics import NormalDist
import numpy as np
import pandas as pd


DAY = 86_400_000


def reliability_from_rows(p, y):
    p = np.asarray(p,float)
    y = np.asarray(y,float)
    good = np.isfinite(p)&np.isfinite(y)
    p, y = p[good], y[good]
    if np.any((p<0)|(p>1)) or not np.isin(y,[0.,1.]).all():
        raise ValueError("invalid probabilities or binary truth")
    bucket = np.minimum((p*10).astype(int),9)
    return pd.DataFrame(dict(bin=np.arange(10),n=np.bincount(bucket,minlength=10),
        sum_p=np.bincount(bucket,weights=p,minlength=10),
        hits=np.bincount(bucket,weights=y,minlength=10)))


def calibration(table):
    data = table.groupby("bin",as_index=False)[["n","sum_p","hits"]].sum()
    den = data.n.where(data.n>0)
    data["predicted"] = data.sum_p/den
    data["observed"] = data.hits/den
    ece = float((data.sum_p-data.hits).abs().sum()/data.n.sum()) if data.n.sum() else None
    return data,ece


def daily_bound(trades,start_ms,end_ms,configs,seed,reps=2000):
    if configs <= 0 or reps < 2:
        raise ValueError("registry config count and bootstrap repeats required")
    ds = pd.RangeIndex(start_ms//DAY,(end_ms-1)//DAY+1)
    if trades.empty or len(ds)<2:
        return dict(se_bp=None,ci95_low=None,ci_adj_low=None,alpha_used=.05/configs)
    agg = trades.groupby(trades.exit_ms//DAY).net_bp.agg(["sum","count"])
    if not agg.index.isin(ds).all():
        raise ValueError("trades outside stated OOS window")
    daily = agg.reindex(ds,fill_value=0)
    sums,counts = daily["sum"].to_numpy(),daily["count"].to_numpy()
    rng = np.random.default_rng(seed)
    means = []
    for step in range(0,reps,32):
        days = rng.integers(len(ds),size=(min(32,reps-step),len(ds)))
        n = counts[days].sum(axis=1)
        ok = n>0
        means.extend(sums[days[ok]].sum(axis=1)/n[ok])
    if len(means)<2:
        return dict(se_bp=None,ci95_low=None,ci_adj_low=None,alpha_used=.05/configs)
    se = float(np.std(means,ddof=1))
    alpha = .05/configs
    avg = float(trades.net_bp.mean())
    return dict(se_bp=se,ci95_low=float(np.quantile(means,.05)),
        ci_adj_low=(float(np.quantile(means,alpha)) if alpha>=.001 else
                    avg - NormalDist().inv_cdf(1-alpha)*se),alpha_used=alpha)


def summary(trades):
    if trades.empty:
        return dict(trades=0,net_bp=None,win_rate=None,avg_hold=None,avg_win_bp=None,
                    avg_loss_bp=None,fee_drag_bp=None,funding_drag_bp=None,slippage_drag_bp=None,maker_share=None)
    n = trades.net_bp
    maker = (trades.order_type_entry=="limit").astype(float)
    if "exit_legs" in trades and "size" in trades:
        maker_exit = [sum(x["qty"] for x in legs if x["kind"]=="limit")/size
                      for legs,size in zip(trades.exit_legs,trades["size"])]
    else:
        maker_exit = (trades.order_type_exit=="limit").astype(float)
    def avg(a):
        return float(a.mean()) if len(a) else None
    return dict(trades=len(n),net_bp=avg(n),win_rate=float((n>0).mean()),
                avg_hold=float((trades.exit_ms-trades.entry_ms).mean()/60_000),
                avg_win_bp=avg(n[n>0]),avg_loss_bp=avg(n[n<=0]),fee_drag_bp=avg(trades.fees_bp),
                funding_drag_bp=avg(trades.funding_bp),slippage_drag_bp=avg(trades.slippage_bp),
                maker_share=float((maker+maker_exit).mean()/2))


def matched_variants(frames):
    if set(frames)!=set(range(1,8)):
        raise ValueError("all seven exit variants required")
    keys = [set(df.trade_id) if not df.empty else set() for df in frames.values()]
    common = set.intersection(*keys)
    rows = []
    for v, f in frames.items():
        if not f.empty and f.trade_id.duplicated().any():
            raise ValueError("duplicate trade id within variant")
        subset = f[f.trade_id.isin(common)] if not f.empty else f
        rows.append(dict(exit_variant=v,filled_before_matching=len(f),**summary(subset)))
    return pd.DataFrame(rows)


def trade_sample(trades,k,seed):
    """Outcome-blind allocation by coin/year with a proportional residual after minima."""
    if trades.empty or not k:
        return trades.iloc[:0].copy()
    if trades.trade_id.duplicated().any():
        raise ValueError("trade ID collision in final sample")
    k = min(k,len(trades))
    year = pd.to_datetime(trades.entry_ms,unit="ms",utc=True).dt.year
    grouping = trades.groupby([trades.coin,year],observed=True,sort=True)
    n = grouping.size()
    low = n.clip(upper=20)
    if int(low.sum())>k:
        raise ValueError("sample quota lower than sum of coin/year minima")
    if k==len(trades):
        return trades.sort_values("trade_id")
    room = n-low
    quota = room*(k-low.sum())/room.sum()
    adds = quota.astype(int)
    residual = int(k-low.sum()-adds.sum())
    extra = (quota-adds).sort_values(ascending=False,kind="stable").index[:residual]
    adds.loc[extra] += 1
    take = low+adds
    parts = []
    for key, frame in grouping:
        # 2**256 modulus preserves all bits; sorting a uniform hash obtains
        # exact sample quotas without ever using outcome order.
        score = frame.trade_id.map(lambda i:sha256(f"{seed}:{i}".encode()).hexdigest())
        chosen = score.sort_values(kind="stable").index[:int(take.loc[key])]
        parts.append(trades.loc[chosen])
    return pd.concat(parts,ignore_index=True).sort_values(["coin","entry_ms"])


def leak_verdict(base_bp,lag_bp,recomputed,mismatches):
    if mismatches is not None and mismatches>0:
        return "LEAK"
    if base_bp is not None and base_bp>0 and lag_bp is not None and lag_bp<.2*base_bp:
        return "LEAK"
    if recomputed is None or recomputed<1000 or lag_bp is None or mismatches is None:
        return "UNTESTED"
    return "PASS" if base_bp is not None and base_bp>0 else "NONPOSITIVE_BASELINE"
