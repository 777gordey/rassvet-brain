"""C5 compares only earlier training-role events and freezes one label horizon."""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from model_targets import HORIZONS,MAX_HORIZON_MS
from models import (Constant,Encoder,FIT_CAP,SCREEN_CAP,InsufficientHistory,batches,classifier,first_training_ms,
                    gather,prob,quarter_window,select_features)

HEAD=("y_long","y_short","net_long_bp","net_short_bp")


class HorizonSource:
    def __init__(self,source,horizon,aliases=None):
        self.source=source
        self.horizon=horizon
        self.map=aliases if aliases is not None else ({c:f"{c}_{horizon}m" for c in HEAD} if horizon!=15 else {})
        self.available_columns=(set(source.columns) if isinstance(source,pd.DataFrame)
                                else getattr(source,"available_columns",None))

    def physical(self,cols):
        return list(dict.fromkeys(self.map.get(c,c) for c in cols))

    def canonical(self,part,cols):
        f=part.copy(deep=False)
        for c in cols:
            if c in self.map:
                f[c]=part[self.map[c]]
        return f[cols]

    def __call__(self,cols):
        for f in batches(self.source,self.physical(cols)):
            yield self.canonical(f,cols)

    def filtered(self,first,last,roles,cap,seed):
        projected=self.source.filtered(first,last,roles,cap,seed) if hasattr(self.source,"filtered") else self.source
        return HorizonSource(projected,self.horizon,self.map)

    def sample_training(self,cols,roles,first,last,label_cutoff,cap,seed):
        frame,total=gather(self.source,self.physical(cols),roles,first,last,label_cutoff,cap,seed)
        return self.canonical(frame,cols),total

    def earliest(self,coins,last):
        return first_training_ms(self.source,coins,last)

    def sample_where(self,cols,roles,first,last,label_cutoff,cap,seed,field,boundary,high):
        if hasattr(self.source,"sample_where"):
            f,n=self.source.sample_where(self.physical(cols),roles,first,last,label_cutoff,cap,seed,field,boundary,high)
            return self.canonical(f,cols),n
        def masked(columns):
            for f in self(list(dict.fromkeys([*columns,field]))):
                over=f[field]>boundary
                yield f.loc[over if high else ~over,columns]
        return gather(masked,cols,roles,first,last,label_cutoff,cap,seed)


def choose_horizon(source,features,roles,quarter,seed,registry,horizon_maps=None):
    start,_=quarter_window(quarter)
    coins=[c for c,r in roles.items() if r=="training"]
    first=first_training_ms(source,coins,start)
    up=first+int((start-first)*.70)
    mid=first+int((start-first)*.85)
    rankings=[]
    reports=[]
    for h in HORIZONS:
        mapped=HorizonSource(source,h,None if horizon_maps is None else horizon_maps[h])
        screen,_=gather(mapped,[*features,"net_long_bp","net_short_bp"],coins,first,up,up-MAX_HORIZON_MS,SCREEN_CAP,seed)
        if screen.empty:
            raise InsufficientHistory("no prior fit rows after purge and embargo",first_training_ms=first,fit_cutoff_ms=up-MAX_HORIZON_MS)
        if screen[["net_long_bp","net_short_bp"]].isna().all().any():
            raise ValueError(f"C5 {h}m has no eligible fit-period net targets")
        selected,_=select_features(screen,features)
        parts=[]
        for a,b in ((first,up),(up,mid),(mid,start)):
            sample,_=gather(mapped,[*selected,*HEAD],coins,a,b,b-MAX_HORIZON_MS,FIT_CAP,seed)
            parts.append(sample.dropna(subset=list(HEAD)))
        fit,cal,tune=parts
        if any(f[y].nunique()!=2 for f in parts for y in ("y_long","y_short")):
            registry.add("past_horizon",dict(horizon_m=h),n=0,reason="class support missing for fit/calibration/tuning")
            reports.append(dict(horizon_m=h,n=0,net_bp=None,reason="insufficient class support"))
            continue
        enc=Encoder(fit,selected)
        x,xc,xt=(enc(f) for f in parts)
        evs=[]
        for name in ("long","short"):
            mod=classifier(x,fit["y_"+name].to_numpy(int),"logit",seed)
            raw=prob(mod,xc)
            ys=cal["y_"+name].to_numpy(int)
            iso=IsotonicRegression(out_of_bounds="clip").fit(raw,ys) if len(np.unique(raw))>1 else Constant(ys.mean())
            p=iso.predict(prob(mod,xt))
            realized=tune["net_"+name+"_bp"].to_numpy()
            avgw=realized[realized>0].mean()
            avgl=realized[realized<=0].mean()
            ev=avgw*p+avgl*(1-p)
            candidates=[]
            for cut in np.unique(np.quantile(p,[0.,.5,.75,.9])):
                chosen=(p>=cut)&(ev>0)
                n=int(chosen.sum())
                bp=float(realized[chosen].mean()) if n else None
                registry.add("past_horizon_threshold",dict(horizon_m=h,side=name,threshold=float(cut)),n=n,net=bp,
                             reason="C5 purged earlier training-role triple-barrier calibration")
                if bp is not None:
                    candidates.append((bp,n,-float(cut)))
            threshold=-max(candidates)[2] if candidates else 2.
            evs.append(np.where((p>=threshold)&(ev>0),ev,-np.inf))
        take_l=evs[0]>evs[1]
        take_s=evs[1]>evs[0]
        pnl=np.r_[tune.net_long_bp.to_numpy()[take_l],tune.net_short_bp.to_numpy()[take_s]]
        n=len(pnl)
        bp=float(pnl.mean()) if n else None
        reports.append(dict(horizon_m=h,n=n,net_bp=bp,fit_features=selected))
        registry.add("past_horizon",dict(horizon_m=h),n=n,net=bp,
                     reason="preceding calendar tuning return for one L2 policy on training coins")
        if n:
            rankings.append((bp,n,int(h==15),-h))
    winner=-max(rankings)[-1] if rankings else 15
    result=HorizonSource(source,winner,None if horizon_maps is None else horizon_maps[winner])
    return result,winner,dict(winner_m=winner,trials=reports,selector="earlier calibrated L2, then freeze complete LightGBM fold",
                              no_eligible_intent=not rankings)
