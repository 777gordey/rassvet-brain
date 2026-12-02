"""Bounded vector range and first-cross queries for closed-window barrier labels."""
import numpy as np
import pandas as pd
from sealed import guard


class Blocks:
    def __init__(self,high,low,max_window):
        self.hi,self.lo=[high],[low]
        span=1
        while span*2<=max_window:
            x,y=self.hi[-1],self.lo[-1]
            self.hi.append(np.maximum(x[:-span],x[span:]))
            self.lo.append(np.minimum(y[:-span],y[span:]))
            span*=2

    def extrema(self,i,j):
        power=np.floor(np.log2(j-i+1)).astype(int)
        hi,lo=np.empty(len(i)),np.empty(len(i))
        for k in np.unique(power):
            use=power==k
            left,right=i[use],j[use]+1-(1<<k)
            hi[use]=np.maximum(self.hi[k][left],self.hi[k][right])
            lo[use]=np.minimum(self.lo[k][left],self.lo[k][right])
        return hi,lo

    def crossing(self,i,j,level,up):
        # Skip the largest still-admissible block without a price crossing.
        pos=i.copy()
        books=self.hi if up else self.lo
        for k in range(len(books)-1,-1,-1):
            width=1<<k
            allowed=pos+width<=j+1
            at=np.minimum(pos,len(books[k])-1)
            safe=books[k][at]<level if up else books[k][at]>level
            pos+=width*(allowed&safe)
        return pos


def build(events,bars,funding,horizon,tick,horizons,targets):
    if (len(events) and events.coin.nunique()!=1) or not 0<tick<np.inf:
        raise ValueError("one coin and true positive price tick required")
    all_h=horizon=="all"
    chosen=horizons if all_h else (horizon,)
    if any(h not in horizons for h in chosen):
        raise ValueError("unregistered triple-barrier horizon")
    primary=15 if all_h else horizon
    labels=list(targets)
    if all_h:
        labels.extend(f"{c}_{h}m" for h in horizons for c in ("y_long","y_short","net_long_bp","net_short_bp"))
    vals={c:np.full(len(events),np.nan) for c in labels}
    out=events.drop(columns=[c for c in events if c in vals])
    if bars.empty or events.empty:
        return pd.concat([out,pd.DataFrame(vals,index=out.index)],axis=1)
    ts=bars.ts_ms.to_numpy(np.int64)
    end=ts+bars.span_ms.to_numpy(np.int64)
    guard(ts.min(),end.max()-1)
    guard(events.decision_ms.min(),events.decision_ms.max())
    prices=bars[["open","high","low","close"]].to_numpy(dtype=float)
    o,hi,lo,close=prices.T
    if (np.diff(ts)<=0).any() or (end<=ts).any() or (end[:-1]>ts[1:]).any():
        raise ValueError("overlapping or unordered label prices")
    if not np.isfinite(prices).all() or (lo<=0).any() or (lo>np.minimum(o,close)).any() or (hi<np.maximum(o,close)).any():
        raise ValueError("invalid label price")
    ft,fp=np.empty(0,dtype=np.int64),np.array([0.])
    if funding is not None and not funding.empty:
        f=funding.sort_values("ts_ms")
        if f.ts_ms.duplicated().any() or not np.isfinite(f[["rate","mark"]]).all().all():
            raise ValueError("invalid funding input")
        ft,fp=f.ts_ms.to_numpy(np.int64),np.r_[0.,(f.rate*f.mark).cumsum()]
        guard(ft[0],ft[-1])
    d=events.decision_ms.to_numpy(np.int64)
    atr=events.atr_bp.to_numpy(float)
    starts=np.searchsorted(ts,d)
    deadlines=d[:,None]+np.array(horizons,dtype=np.int64)[None,:]*60_000
    stops=np.searchsorted(end,deadlines)
    safe_start=np.minimum(starts,len(ts)-1)
    safe_stops=np.minimum(stops,len(ts)-1)
    discontinuities=np.r_[0,np.cumsum(end[:-1]!=ts[1:])]
    ok=(starts<len(ts))&(stops[:,-1]<len(ts))&(ts[safe_start]==d)&np.isfinite(atr)
    ok &= (end[safe_stops]==deadlines).all(axis=1)&(discontinuities[safe_start]==discontinuities[safe_stops[:,-1]])
    eligible=np.flatnonzero(ok)
    chunks=starts[eligible]//65_536
    for group in np.unique(chunks):
        idx=eligible[chunks==group]
        first,last=starts[idx],stops[idx]
        offset,limit=int(first.min()),int(last[:,-1].max())+1
        books=Blocks(hi[offset:limit],lo[offset:limit],int(np.max(last[:,-1]-first+1)))
        p=o[first]
        when=d[idx]
        widths=np.maximum(16.,atr[idx])*.0001
        longstop=last[:,-1]
        next_long=np.minimum(longstop+1,len(ts)-1)
        next_known=(longstop+1<len(ts))&(ts[next_long]==end[longstop])
        vals["label_end_ms"][idx]=np.where(next_known,end[longstop],end[longstop]-1)
        vals["exit_long_y"][idx]=close[last[:,0]]<p
        vals["exit_short_y"][idx]=close[last[:,0]]>p
        for col,h in enumerate(horizons):
            upper,lower=books.extrema(first-offset,last[:,col]-offset)
            vals[f"up_bp_{h}m"][idx]=1e4*(upper/p-1)
            vals[f"down_bp_{h}m"][idx]=1e4*(1-lower/p)
        for s,side in ((1,"long"),(-1,"short")):
            entry=p*(1+s*.0002)
            upper=tick*np.ceil(np.nextafter(entry*(1+widths)/tick,-np.inf))
            lower=tick*np.floor(np.nextafter(entry*(1-widths)/tick,np.inf))
            hup=offset+books.crossing(first-offset,last[:,-1]-offset,upper,True)
            hdown=offset+books.crossing(first-offset,last[:,-1]-offset,lower,False)
            st,tg=(hdown,hup) if s==1 else (hup,hdown)
            stop_price,target_price=(lower,upper) if s==1 else (upper,lower)
            for h in chosen:
                j=last[:,horizons.index(h)]
                k=np.minimum(st,tg)
                hit=k<=j
                hitbar=np.minimum(k,len(ts)-1)
                opened=o[hitbar]
                target_at_open=s*(opened-target_price)>=0
                stop_first=(st<tg)|((st==tg)&~target_at_open)
                barrier=np.where(stop_first,stop_price,target_price)
                gap=np.where(stop_first,s*(opened-barrier)<=0,s*(opened-barrier)>=0)
                nextbar=np.minimum(j+1,len(ts)-1)
                contiguous=(j+1<len(ts))&(ts[nextbar]==end[j])
                terminal=np.where(contiguous,o[nextbar],close[j])
                raw=np.where(hit,np.where(gap,opened,barrier),terminal)
                exit_ms=np.where(hit,np.where(gap,ts[hitbar],end[hitbar]-1),np.where(contiguous,end[j],end[j]-1))
                exit_price=raw*(1-s*.0002)
                funding_per_unit=fp[np.searchsorted(ft,exit_ms,"right")]-fp[np.searchsorted(ft,when,"right")]
                net=1e4*(s*(exit_price-entry)-.0006*(entry+exit_price)-s*funding_per_unit)/entry
                if h==primary:
                    vals["y_"+side][idx]=net>0
                    vals["net_"+side+"_bp"][idx]=net
                if all_h:
                    vals[f"y_{side}_{h}m"][idx]=net>0
                    vals[f"net_{side}_bp_{h}m"][idx]=net
    return pd.concat([out,pd.DataFrame(vals,index=out.index)],axis=1)
