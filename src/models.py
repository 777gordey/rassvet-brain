"""Fold-isolated fitting, target selection, calibration and scoring."""
from dataclasses import dataclass
from hashlib import blake2b

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from model_targets import HORIZONS, LEVELS, MAX_HORIZON_MS, TARGETS
from sealed import SEAL, guard


KEY = ["coin", "decision_ms"]
SIDES = ("long", "short")
SEAL_EXCLUSIVE = SEAL+1
FIT_CAP = 300_000
SCREEN_CAP = 5_000
BASE_SEED = 20261202


class InsufficientHistory(ValueError):
    def __init__(self,message,**details):
        super().__init__(message)
        self.details=details


def batches(source, columns):
    columns = list(dict.fromkeys(columns))
    if isinstance(source, pd.DataFrame):
        iterator = (source.iloc[start:start+32_768].loc[:,columns]
                    for start in range(0,len(source),32_768))
    else:
        iterator = source(columns)
    for frame in iterator:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("events(columns) must yield pandas frames")
        if not frame.empty:
            guard(frame.decision_ms.min(),frame.decision_ms.max())
        yield frame


def stable_hash(frame, seed=BASE_SEED):
    # SplitMix64; deterministic across parquet partitions, sort order and process counts.
    coins = frame.coin.astype("category")
    keys = np.array([int.from_bytes(blake2b(str(c).encode(),digest_size=8).digest(),"little")
                     for c in coins.cat.categories], dtype=np.uint64)
    x = frame.decision_ms.to_numpy(np.uint64) ^ keys[coins.cat.codes] ^ np.uint64(seed)
    with np.errstate(over="ignore"):
        x += np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def gather(source, columns, roles, first, last, label_cutoff=None, cap=None, seed=BASE_SEED):
    columns = list(dict.fromkeys([*KEY,*columns] + (["label_end_ms"] if label_cutoff is not None else [])))
    if cap and hasattr(source,"sample_training"):
        return source.sample_training(columns,roles,first,last,label_cutoff,cap,seed)
    result = []
    seen = 0
    kept = 0
    projected=source
    if hasattr(source,"filtered"):
        # Source may prune only metadata-safe partitions. Outcome-blind cap
        # remains local after label-end eligibility is applied.
        projected=source.filtered(first,last,roles,None,seed)
    for frame in batches(projected, columns):
        mask = frame.coin.isin(roles) & frame.decision_ms.between(first,last-1)
        if label_cutoff is not None:
            mask &= frame.label_end_ms.notna() & (frame.label_end_ms <= label_cutoff)
        part = frame.loc[mask,columns].copy()
        if part.empty:
            continue
        seen += len(part)
        if cap:
            part["_sample_hash"] = stable_hash(part,seed)
            part = part.nsmallest(cap,"_sample_hash")
        result.append(part)
        kept += len(part)
        if cap and kept > cap * 1.5:
            result = [pd.concat(result,ignore_index=True).nsmallest(cap,"_sample_hash")]
            kept = len(result[0])
    if not result:
        return pd.DataFrame(columns=columns), seen
    result = pd.concat(result,ignore_index=True)
    if cap:
        result = result.nsmallest(cap,"_sample_hash").drop(columns="_sample_hash")
    if result.duplicated(KEY).any():
        raise ValueError("duplicate event coin and decision time")
    return result.sort_values(["decision_ms","coin"],ignore_index=True), seen


def quarter_window(quarter):
    period = pd.Period(quarter,freq="Q")
    def ms(t):
        return int(t.tz_localize("UTC").timestamp() * 1000)
    return ms(period.start_time), min(ms((period+1).start_time),SEAL_EXCLUSIVE)


def first_training_ms(source, coins, oos_start):
    if hasattr(source,"earliest"):
        return source.earliest(coins,oos_start)
    earliest = None
    for f in batches(source, KEY):
        t = f.loc[f.coin.isin(coins) & (f.decision_ms < oos_start),"decision_ms"]
        if not t.empty:
            e = int(t.min())
            earliest = e if earliest is None else min(earliest,e)
    if earliest is None:
        raise ValueError("no prior training events")
    return earliest


def select_features(frame, candidates):
    forbidden = set(TARGETS) | {"coin","decision_ms","role","exit_reason","entry_price","exit_price"}
    if forbidden.intersection(candidates) or any(c.startswith(("lag1_","pred_","fwd_","target_","future_","label_","y_")) for c in candidates):
        raise ValueError("target or metadata in supplied feature whitelist")
    y = frame[["net_long_bp","net_short_bp"]].to_numpy(dtype=float)
    scores = []
    names=sorted(set(candidates))
    for i in range(0,len(names),64):
        labels=names[i:i+64]
        x=frame[labels].to_numpy(dtype=float)
        best=np.zeros(len(labels))
        viable=np.zeros(len(labels),dtype=bool)
        for side in range(2):
            v=y[:,side,None]
            use=np.isfinite(x)&np.isfinite(v)
            n=use.sum(axis=0).clip(min=1)
            xm=np.where(use,x,0.).sum(axis=0)/n
            ym=np.where(use,v,0.).sum(axis=0)/n
            dx,dy=np.where(use,x-xm,0.),np.where(use,v-ym,0.)
            denom=np.sqrt((dx*dx).sum(axis=0)*(dy*dy).sum(axis=0))
            good=(n>1)&(denom>0)
            rho=np.divide((dx*dy).sum(axis=0),denom,out=np.zeros_like(denom),where=good)
            viable|=good
            best=np.maximum(best,np.abs(rho))
        scores.extend((c,float(r)) for c,r,valid in zip(labels,best,viable) if valid)
    scores.sort(key=lambda i:(-i[1],i[0]))
    if not scores:
        raise ValueError("no varying, measurable fit-fold features")
    return [s[0] for s in scores[:32]], scores


class Encoder:
    def __init__(self, fit, cols):
        self.cols = list(cols)
        x = fit[self.cols].replace([np.inf,-np.inf],np.nan)
        self.mu = x.mean().fillna(0).to_numpy(np.float32)
        self.sd = x.std(ddof=0).replace(0,np.nan).fillna(1).to_numpy(np.float32)
        self.stats = {}
        self.coins = sorted(fit.coin.unique())
        for coin, rows in fit.groupby("coin",sort=False,observed=True).indices.items():
            group = x.iloc[rows]
            loc = group.mean().to_numpy(np.float32)
            scale = group.std(ddof=0).to_numpy(np.float32)
            self.stats[coin] = (np.where(np.isfinite(loc),loc,self.mu),
                                np.where(np.isfinite(scale)&(scale>0),scale,self.sd))

    def __call__(self, frame):
        n = len(self.cols)
        out = np.zeros((len(frame), n+len(self.coins)), dtype=np.float32)
        x = frame[self.cols].to_numpy(dtype=np.float32)
        for coin, rows in frame.groupby("coin",sort=False,observed=True).indices.items():
            loc, scale = self.stats.get(coin,(self.mu,self.sd))
            z = (x[rows] - loc) / scale
            z[~np.isfinite(z)] = 0
            out[rows,:n] = np.clip(z,-20,20)
            if coin in self.stats:
                out[rows,n+self.coins.index(coin)] = 1
        return out


class Constant:
    def __init__(self,value):
        self.value = float(value)

    def predict(self,x):
        return np.full(len(x),self.value)


def lgb_params(seed):
    return dict(n_estimators=48, num_leaves=15, learning_rate=.05, min_child_samples=32,
                random_state=seed,n_jobs=2,deterministic=True,force_col_wise=True,verbosity=-1)


def classifier(x,y,kind,seed):
    if len(np.unique(y)) == 1:
        return Constant(y[0])
    model = (LGBMClassifier(**lgb_params(seed)) if kind == "lgb" else
             LogisticRegression(C=1.,max_iter=250,solver="lbfgs"))
    return model.fit(x,y)


def prob(model,x):
    if isinstance(model,Constant):
        return model.predict(x)
    if hasattr(model,"booster_"):
        return model.booster_.predict(x,num_threads=2)
    return model.predict_proba(x)[:,1]


def quantile_prediction(model,x):
    return model.booster_.predict(x,num_threads=2) if hasattr(model,"booster_") else model.predict(x)


def shuffle_targets(frame,seed):
    out = frame.copy()
    rng = np.random.default_rng(seed)
    month = pd.to_datetime(frame.decision_ms,unit="ms",utc=True).dt.strftime("%Y-%m")
    cs = [c for c in TARGETS if c != "label_end_ms" and c in frame]
    for idx in frame.groupby([frame.coin,month],sort=True).indices.values():
        out.iloc[idx,out.columns.get_indexer(cs)] = frame.iloc[rng.permutation(idx)][cs].to_numpy()
    return out


@dataclass
class ExitScores:
    long: np.ndarray
    short: np.ndarray


class Fold:
    def __init__(self, fit, cal, tune, cols, seed, primary=15,control=False):
        if min(map(len,[fit,cal,tune])) == 0:
            raise InsufficientHistory("empty fit/calibration/tuning after purge and embargo",
                                      block_rows=[len(f) for f in (fit,cal,tune)])
        if any(f["y_"+s].nunique()!=2 for f in (fit,cal,tune) for s in SIDES):
            raise InsufficientHistory("both classes required per side across fit/calibration/tuning",
                class_counts={f"{k}_{s}":{str(a):int(b) for a,b in f["y_"+s].value_counts().items()}
                              for k,f in zip(("fit","cal","tune"),(fit,cal,tune)) for s in SIDES})
        self.cols, self.primary = list(cols),primary
        self.kinds=("lgb",) if control else ("logit","lgb")
        self.horizons=(primary,) if control else HORIZONS
        self.encoder = Encoder(fit,cols)
        x, xc, xt = (self.encoder(frame) for frame in (fit,cal,tune))
        self.entry, self.exit, self.calibrators, self.thresholds, self.payoffs = {},{},{},{},{}
        self.exit_thresholds = {}
        self.calibration_log = []
        self.exit_tuning_log=[]
        self.regime_boundary = float(fit.atr_bp.median())
        for side in SIDES:
            y = fit["y_"+side].to_numpy(int)
            exit_y = fit["exit_"+side+"_y"].to_numpy(int)
            self.exit[side] = classifier(x,exit_y,"lgb",seed)
            ep = prob(self.exit[side],xt)
            actual = tune["exit_"+side+"_y"].to_numpy(bool)
            eth = np.unique(np.quantile(ep,[0,.5,.75,.9]))
            # Choose threshold with largest balanced accuracy on earlier timestamps.
            def score(v):
                by_class=[]
                if actual.any():
                    by_class.append((ep[actual]>=v).mean())
                if (~actual).any():
                    by_class.append((ep[~actual]<v).mean())
                return float(np.mean(by_class))
            self.exit_thresholds[side] = float(max(eth,key=lambda v:(score(v),v)))
            for cut in eth:
                self.exit_tuning_log.append(dict(side=side,threshold=float(cut),
                    balanced_accuracy=score(cut),n=len(actual),selected=float(cut)==self.exit_thresholds[side]))
            for kind in self.kinds:
                key = (kind,side)
                self.entry[key] = classifier(x,y,kind,seed)
                raw = prob(self.entry[key],xc)
                cy = cal["y_"+side].to_numpy(int)
                iso = (IsotonicRegression(out_of_bounds="clip").fit(raw,cy) if len(np.unique(raw))>1
                       else Constant(np.mean(cy)))
                self.calibrators[key] = iso
                tp = iso.predict(prob(self.entry[key],xt))
                rets = tune["net_"+side+"_bp"].to_numpy()
                gain,loss = rets[rets>0], rets[rets<=0]
                avg_w, avg_l = (float(gain.mean()) if len(gain) else 0.,
                                float(loss.mean()) if len(loss) else 0.)
                self.payoffs[key] = (avg_w,avg_l)
                tested = np.unique(np.quantile(tp,[0,.5,.75,.9]))
                ev = tp*avg_w + (1-tp)*avg_l
                choices = []
                for t in tested:
                    accepted = (tp>=t)&(ev>0)
                    n = int(accepted.sum())
                    avg = float(rets[accepted].mean()) if n else None
                    self.calibration_log.append(dict(kind=kind,side=side,threshold=float(t),n=n,net_bp=avg))
                    if n:
                        choices.append((avg,n,-t))
                self.thresholds[key] = float(-max(choices)[2]) if choices else 2.
        self.qmodels = {}
        for direction in ("up","down"):
            for h in self.horizons:
                y = fit[f"{direction}_bp_{h}m"].to_numpy(np.float32)
                for q in LEVELS:
                    if np.all(y == y[0]):
                        model = Constant(y[0])
                    else:
                        model = LGBMRegressor(objective="quantile",alpha=q,**lgb_params(seed)).fit(x,y)
                    self.qmodels[direction,h,q] = model

    def exit_scores(self,frame):
        x = self.encoder(frame)
        return ExitScores(*(prob(self.exit[s],x) for s in SIDES))

    def score(self,frame,all_horizons=True,include_exit_prob=True,kinds=None):
        x = self.encoder(frame)
        out = frame[[c for c in [*KEY,"atr_bp","pullback_state",*TARGETS] if c in frame]].copy()
        out["regime"] = np.where(frame.atr_bp > self.regime_boundary,"high","low")
        for direction in ("up","down"):
            for h in (self.horizons if all_horizons else (self.primary,)):
                v = np.maximum(0,np.sort(np.column_stack([quantile_prediction(self.qmodels[direction,h,q],x) for q in LEVELS]),axis=1))
                for k, q in enumerate(LEVELS):
                    out[f"{direction}_{h}_p{int(100*q)}"] = v[:,k]
        for side in SIDES:
            if include_exit_prob:
                out["exit_"+side+"_prob"] = prob(self.exit[side],x)
            out["exit_"+side+"_threshold"]=self.exit_thresholds[side]
        for kind in (self.kinds if kinds is None else kinds):
            e = []
            for side,direction,other in (("long","up","down"),("short","down","up")):
                key = (kind,side)
                p = self.calibrators[key].predict(prob(self.entry[key],x))
                w,l = self.payoffs[key]
                ev = p*w+(1-p)*l
                out[f"{kind}_{side}_p"] = p
                out[f"{kind}_{side}_ev"] = ev
                viable = (p>=self.thresholds[key]) & (ev>0) & (out[f"{direction}_{self.primary}_p50"]>16.)
                e.append(np.where(viable,ev,-np.inf))
            out[kind+"_side"] = np.select([e[0]>e[1],e[1]>e[0]],[1,-1],default=0)
        return out


def fit_predict_fold(source,feature_cols,roles,quarter,seed=BASE_SEED,primary=15,include_shuffle=True,
                     first_ms=None):
    """Fits on train-role coins only; returns fit heads and independent calendar windows.

    Calibration and validation labels end at least four hours before next split.
    Unseen-coin rows are never materialized by any training pass.
    """
    coins = [c for c,v in roles.items() if v=="training"]
    start,end = quarter_window(quarter)
    first = first_training_ms(source,coins,start) if first_ms is None else first_ms
    fit_end = first + int((start-first)*.70)
    cal_end = first + int((start-first)*.85)
    screened,ns = gather(source,[*feature_cols,"net_long_bp","net_short_bp"],coins,first,fit_end,
                         fit_end-MAX_HORIZON_MS,SCREEN_CAP,seed)
    if screened.empty:
        raise InsufficientHistory("no prior fit rows after purge and embargo",first_training_ms=first,
                                  fit_cutoff_ms=fit_end-MAX_HORIZON_MS,screened=0)
    cols,rank = select_features(screened,feature_cols)
    want = [*cols,"atr_bp",*TARGETS]
    parts = []
    counts = []
    for a,b in ((first,fit_end),(fit_end,cal_end),(cal_end,start)):
        f,n = gather(source,want,coins,a,b,b-MAX_HORIZON_MS,FIT_CAP,seed)
        f = f.dropna(subset=list(TARGETS)).reset_index(drop=True)
        parts.append(f)
        counts.append([n,len(f)])
    fold = Fold(*parts,cols,seed,primary)
    shuffled = None
    if include_shuffle:
        # Re-screen using shuffled targets too; otherwise the null benefits from
        # feature selection performed using the real labels.
        s_screen, _ = gather(source,[*feature_cols,"net_long_bp","net_short_bp"],coins,first,fit_end,
                             fit_end-MAX_HORIZON_MS,SCREEN_CAP,seed)
        shuffle_cols,_ = select_features(shuffle_targets(s_screen,seed),feature_cols)
        shparts = []
        needed=[c for c in TARGETS if not c.startswith(("up_bp_","down_bp_")) or c.endswith(f"_{primary}m")]
        for j,(a,b) in enumerate(((first,fit_end),(fit_end,cal_end),(cal_end,start))):
            f,_ = gather(source,[*shuffle_cols,"atr_bp",*TARGETS],coins,a,b,b-MAX_HORIZON_MS,FIT_CAP,seed)
            # Keep the real fit's full target eligibility test before projecting
            # unused auxiliary labels out of the shuffled control.
            retained=list(dict.fromkeys([*KEY,*shuffle_cols,"atr_bp",*needed]))
            f=f.dropna(subset=list(TARGETS))[retained].reset_index(drop=True)
            shparts.append(shuffle_targets(f,seed+j))
        shuffled = Fold(*shparts,shuffle_cols,seed,primary,control=True)
    meta = dict(quarter=str(quarter),oos_start_ms=start,oos_end_ms=end,first_ms=first,
                fit_end_ms=fit_end,cal_end_ms=cal_end,purge_embargo_ms=MAX_HORIZON_MS,
                row_counts_fit_cal_tune=counts,screened=[ns,len(screened)],feature_rank=rank,
                seed=seed,primary=primary,selected=cols)
    meta["sampled_rows_by_training_coin"]={
        block:{coin:int(n) for coin,n in part.coin.value_counts().reindex(coins,fill_value=0).items()}
        for block,part in zip(("fit","calibration","tuning"),parts)}
    if shuffled is not None:
        meta["shuffle_selected"]=shuffled.cols
        meta["shuffle_design"]="permute target tuples within coin and UTC calendar month independently inside each past block; seeds seed,seed+1,seed+2"
    return fold,shuffled,meta


class RegimeInput:
    def __init__(self,source,boundary,group):
        self.source,self.boundary,self.group=source,boundary,group

    def __call__(self,cols):
        for f in batches(self.source,[*cols,"atr_bp"]):
            high=f.atr_bp>self.boundary
            yield f.loc[high if self.group=="high" else ~high,cols]

    def filtered(self,first,last,roles,cap,seed):
        base=(self.source.filtered(first,last,roles,cap,seed)
              if hasattr(self.source,"filtered") else self.source)
        return RegimeInput(base,self.boundary,self.group)

    def sample_training(self,cols,roles,first,last,label_cutoff,cap,seed):
        if hasattr(self.source,"sample_where"):
            return self.source.sample_where(cols,roles,first,last,label_cutoff,cap,seed,
                                            "atr_bp",self.boundary,self.group=="high")
        # The in-memory/synthetic fallback follows the same selection ordering.
        def masked(columns):
            yield from self(columns)
        return gather(masked,cols,roles,first,last,label_cutoff,cap,seed)


class RegimeFold:
    """Two complete model sets; dispatch is decided by a fit-only global ATR split."""
    def __init__(self,low,high,boundary):
        self.groups={"low":low,"high":high}
        self.regime_boundary=boundary
        self.cols=list(dict.fromkeys([*low.cols,*high.cols]))
        self.primary=low.primary
        self.calibration_log=[dict(**r,regime=g) for g,f in self.groups.items() for r in f.calibration_log]
        self.exit_tuning_log=[dict(**r,regime=g) for g,f in self.groups.items() for r in f.exit_tuning_log]
        self.thresholds={f"{g}:{k}":v for g,f in self.groups.items() for k,v in f.thresholds.items()}
        self.exit_thresholds={f"{g}:{k}":v for g,f in self.groups.items() for k,v in f.exit_thresholds.items()}

    def score(self,frame,all_horizons=True,include_exit_prob=True,kinds=None):
        out=[]
        high=frame.atr_bp>self.regime_boundary
        for g,f in self.groups.items():
            part=frame.loc[high if g=="high" else ~high]
            if not part.empty:
                v=f.score(part,all_horizons,include_exit_prob,kinds)
                v["regime"]=g
                out.append(v)
        return pd.concat(out).reindex(frame.index)

    def exit_scores(self,frame):
        levels=np.where(frame.atr_bp.to_numpy()>self.regime_boundary,"high","low")
        pl,ps=np.empty(len(frame)),np.empty(len(frame))
        for g,f in self.groups.items():
            idx=np.flatnonzero(levels==g)
            if len(idx):
                pred=f.exit_scores(frame.iloc[idx])
                pl[idx],ps[idx]=pred.long,pred.short
        return ExitScores(pl,ps)


def fit_regime_folds(source,feature_cols,roles,quarter,seed=BASE_SEED,primary=15,include_shuffle=True):
    start,end=quarter_window(quarter)
    coins=[c for c,r in roles.items() if r=="training"]
    first=first_training_ms(source,coins,start)
    cut=first+int((start-first)*.70)
    atr,_=gather(source,["atr_bp"],coins,first,cut,cut-MAX_HORIZON_MS,FIT_CAP,seed)
    boundary=float(atr.atr_bp.median())
    if not np.isfinite(boundary):
        raise ValueError("regime split has no fit-period volatility")
    allfits={}
    for group in ("low","high"):
        sub=RegimeInput(source,boundary,group)
        allfits[group]=fit_predict_fold(sub,feature_cols,roles,quarter,seed,primary,include_shuffle,first)
    lo,hi=allfits["low"],allfits["high"]
    model=RegimeFold(lo[0],hi[0],boundary)
    shuffled=RegimeFold(lo[1],hi[1],boundary) if include_shuffle else None
    meta=dict(lo[2],regime_split=True,fit_regime_boundary=boundary,selected=model.cols,
              regimes={"low":lo[2],"high":hi[2]},feature_rank=[
                  (c,max([score for f in (lo[2],hi[2]) for name,score in f["feature_rank"] if name==c]))
                  for c in sorted(set(dict(lo[2]["feature_rank"]))|set(dict(hi[2]["feature_rank"])))])
    return model,shuffled,meta
