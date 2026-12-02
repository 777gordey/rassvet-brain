"""Bounded event projection, held-out diagnostics, and sorted local replay streams."""
from collections import Counter
from pathlib import Path
import time

import duckdb
import numpy as np
import pandas as pd

from metrics import reliability_from_rows
from model_targets import HORIZONS, TARGETS
from models import batches, stable_hash


class Scores:
    def __init__(self,tmp,source,folds,first,last,roles,seed,with_labels,lag=True,
                 has_pullback=False,guard=None,audit_n=1000):
        self.tmp=Path(tmp)
        self.tmp.mkdir(parents=True,exist_ok=True)
        self.first,self.last,self.guard=first,last,guard
        self.coins=Counter()
        self.cal=[]
        self.excursion=pd.DataFrame(columns=["coin","decision_ms","role","sample_hash",
                *[f"{d}_bp_{h}m" for d in ("up","down") for h in HORIZONS],
                *[f"{d}_{h}_p50" for d in ("up","down") for h in HORIZONS]])
        self.audit=pd.DataFrame()
        self.paths=[]
        self.lag_reason=None
        self.missing_lag_rows=0
        self.eligible=0
        self.audit_n=audit_n
        wanted=list(dict.fromkeys([c for f in folds.values() for c in f.cols]+["atr_bp"]))
        cols=["coin","decision_ms",*wanted]
        if has_pullback:
            cols.append("pullback_state")
        if with_labels:
            cols.extend(TARGETS)
        if lag:
            cols.extend("lag1_"+c for c in dict.fromkeys([*folds["base"].cols,"atr_bp"]))
        # A schema probe may be supported for avoiding a retry of the full scan.
        avail=set(source.columns) if isinstance(source,pd.DataFrame) else getattr(source,"available_columns",None)
        if avail is not None and lag:
            missing=[c for c in cols if c.startswith("lag1_") and c not in avail]
            if missing:
                self.lag_reason="missing closed-clock lag columns: "+", ".join(missing)
                cols=[c for c in cols if not c.startswith("lag1_")]
                lag=False
        projected=source.filtered(first,last,roles,None,seed) if hasattr(source,"filtered") else source
        for i,b in enumerate(batches(projected,cols)):
            mask=b.coin.isin(roles)&b.decision_ms.between(first,last-1)
            frame=b.loc[mask].reset_index(drop=True)
            if frame.empty:
                continue
            self.coins.update(frame.coin.value_counts().to_dict())
            output=frame[["coin","decision_ms"]].copy()
            groups=dict(folds)
            if lag:
                groups["lag"]=folds["base"]
            for group,fold in groups.items():
                if group=="lag":
                    names=["coin","decision_ms",*["lag1_"+c for c in dict.fromkeys([*fold.cols,"atr_bp"])]]
                    f=frame[names].rename(columns={s:s[5:] for s in names if s.startswith("lag1_")})
                    valid=f[fold.cols].notna().any(axis=1)&f.atr_bp.notna()
                    self.missing_lag_rows+=int((~valid).sum())
                    f=f.loc[valid]
                else:
                    f=frame
                if not f.empty:
                    sc=fold.score(f,all_horizons=with_labels and group=="base",include_exit_prob=False,
                                  kinds=("logit","lgb") if group=="base" else ("lgb",))
                else:
                    sc=pd.DataFrame(index=f.index)
                need=["regime","atr_bp","lgb_side","logit_side","exit_long_threshold","exit_short_threshold",
                      *[f"{k}_{s}_{suffix}" for k in ("logit","lgb") for s in ("long","short") for suffix in ("p","ev")],
                      *[f"{d}_{fold.primary}_p{q}" for d in ("up","down") for q in (10,50,90)]]
                result=sc.reindex(index=output.index,columns=need)
                for k in ("lgb_side","logit_side"):
                    result[k]=result[k].fillna(0).astype("int8")
                for n,col in enumerate(fold.cols[:3]):
                    result[f"observed_{n}"]=f[col].reindex(output.index)
                # WAIT must retain its event timestamp for the re-entry clock.
                # The execution engine never consumes its unused order payload.
                inactive=(result.lgb_side==0)&(result.logit_side==0)
                payload=[c for c in result.columns if c not in ("lgb_side","logit_side")]
                if inactive.any():
                    for col in payload:
                        result[col]=result[col].where(~inactive)
                output=pd.concat([output,result.add_prefix(group+"_")],axis=1)
                if group=="base" and with_labels:
                    self.diagnose(sc,frame,roles,seed,last)
            dest=self.tmp/f"events_{i:06}.parquet"
            output.to_parquet(dest,index=False,compression="zstd")
            self.paths.append(str(dest))

    def diagnose(self,scores,raw,roles,seed,last):
        # Labels available after the evaluation interval are excluded; their
        # decisions and realized portfolio trades are still replayed normally.
        label_ok=scores.label_end_ms.notna()&(scores.label_end_ms<=last)
        f=scores.loc[label_ok]
        self.eligible+=len(f)
        if not f.empty:
            role_series=f.coin.map(roles)
            for role in role_series.unique():
                part=f.loc[role_series==role]
                for kind in ("logit","lgb","selected"):
                    for side,sign in (("long",1),("short",-1)):
                        z=part[part.lgb_side==sign] if kind=="selected" else part
                        k="lgb" if kind=="selected" else kind
                        tbl=reliability_from_rows(z[f"{k}_{side}_p"],z[f"y_{side}"])
                        self.cal.append(tbl.assign(role=role,kind=kind,side=side))
            ecols=[f"{d}_{h}_p50" for d in ("up","down") for h in HORIZONS]
            truth=[f"{d}_bp_{h}m" for d in ("up","down") for h in HORIZONS]
            ex=f[["coin","decision_ms",*ecols,*truth]].copy()
            ex["role"]=role_series
            ex["sample_hash"]=stable_hash(ex,seed)
            pool=ex if self.excursion.empty else pd.concat([self.excursion,ex],ignore_index=True)
            self.excursion=pool.nsmallest(100_000,"sample_hash")
            if len(self.cal)>100:
                self.cal=[pd.concat(self.cal,ignore_index=True).groupby(["role","kind","side","bin"],as_index=False)[["n","sum_p","hits"]].sum()]
        # Keep audit feature vectors from all OOS decisions, including events
        # without an available forward label. Sampling never depends on outcome.
        if self.audit_n:
            audit=raw[["coin","decision_ms"]].copy()
            audit["sample_hash"]=stable_hash(audit,seed)
            self.audit=pd.concat([self.audit,audit],ignore_index=True).nsmallest(self.audit_n,"sample_hash")

    def rows(self):
        if not self.paths:
            return
        if self.guard:
            self.guard(self.first,self.last-1)
        con=duckdb.connect(":memory:")
        try:
            con.execute("SET memory_limit='600MB'")
            spill=str(self.tmp/"sort_buffers")
            con.execute("SET temp_directory=?",[spill])
            relation=con.sql("SELECT * FROM read_parquet(?) ORDER BY decision_ms,coin",params=[self.paths])
            reader=(relation.to_arrow_reader(4096) if hasattr(relation,"to_arrow_reader")
                    else relation.fetch_record_batch(4096))
            prev=None
            for chunk in reader:
                for row in chunk.to_pylist():
                    key=row["decision_ms"],row["coin"]
                    if key==prev:
                        raise ValueError(f"duplicate scored event at {key}")
                    prev=key
                    yield row
        finally:
            con.close()

    def truncate_check(self,fn,columns,source):
        cols=list(dict.fromkeys([*columns,"atr_bp"]))
        keys=["coin","decision_ms"]
        if fn is None:
            return dict(status="UNTESTED",requested=self.audit_n,checked=0,mismatches=None,reason="no independent raw-prefix replay supplied")
        if self.audit.empty:
            return dict(status="UNTESTED",requested=self.audit_n,checked=0,mismatches=None,reason="no OOS audit keys")
        lookup=self.audit[keys]
        if hasattr(source,"lookup"):
            original=source.lookup(lookup,cols)
        else:
            parts=[]
            projected=(source.filtered(self.first,self.last,lookup.coin.unique(),None,0)
                       if hasattr(source,"filtered") else source)
            for f in batches(projected,[*keys,*cols]):
                hit=f.merge(lookup,on=keys,how="inner",validate="many_to_one")
                if not hit.empty:
                    parts.append(hit)
            original=pd.concat(parts,ignore_index=True)
        if original.duplicated(keys).any() or len(original)!=len(lookup):
            raise ValueError("audit source cannot uniquely retrieve every original feature vector")
        expected=original.set_index(keys)[cols].sort_index()
        checks=[]
        failures=[]
        for coin,group in self.audit[keys].groupby("coin",sort=True):
            for attempt in range(1,6):
                try:
                    if attempt<=2:
                        chunk=fn(group.copy(),cols)
                    else:
                        # Isolate a bad snapshot or member instead of repeating
                        # the same multi-row read for all five attempts.
                        pieces=[]
                        span=max(1,len(group)//2**(attempt-2))
                        for k in range(0,len(group),span):
                            pieces.append(fn(group.iloc[k:k+span].copy(),cols))
                        chunk=pd.concat(pieces,ignore_index=True)
                    checks.append(chunk)
                    break
                except Exception as exc:
                    failures.append(dict(coin=coin,attempt=attempt,error=f"{type(exc).__name__}: {exc}"[:500]))
                    if attempt<5:
                        time.sleep(min(2**(attempt-1),4))
        actual=pd.concat(checks,ignore_index=True) if checks else pd.DataFrame(columns=[*keys,*cols])
        if actual.duplicated(keys).any():
            return dict(status="FAIL",requested=self.audit_n,checked=0,mismatches=len(actual),reason="duplicate replay keys")
        actual=actual.set_index(keys).sort_index()
        absent=expected.index.difference(actual.index)
        shared=expected.index.intersection(actual.index)
        unequal=pd.DataFrame(False,index=shared,columns=cols)
        for c in cols:
            a=expected.loc[shared,c]
            b=actual.loc[shared,c].astype(a.dtype)
            unequal[c]=~(a.eq(b)|(a.isna()&b.isna()))
        bad=len(absent)+int(unequal.any(axis=1).sum())
        different=unequal.any(axis=1)
        failed_coins={r["coin"] for r in failures if r["attempt"]==5}
        unavailable_error=sum(coin in failed_coins for coin,_ in absent)
        # A missing computed event is a mismatch. A tool/asset failure is a
        # separate incomplete test and cannot supply a clean result.
        bad-=unavailable_error
        rows=[]
        for row in self.audit.sort_values("sample_hash").itertuples(index=False):
            k=(row.coin,int(row.decision_ms))
            state="MISMATCH" if k in shared and bool(different.loc[k]) else "MATCH" if k in shared else (
                "UNTESTED" if row.coin in failed_coins else "MISSING_REPLAY_EVENT")
            rows.append(dict(coin=row.coin,decision_ms=int(row.decision_ms),hash=str(row.sample_hash),status=state))
        return dict(status="FAIL" if bad else ("PASS" if len(shared)==self.audit_n else "PARTIAL"),
                    requested=self.audit_n,checked=len(shared),mismatches=bad,unavailable=len(absent),features_checked=len(cols),features=cols,
                    rows=rows,failures=failures,
                    by_feature={k:int(v) for k,v in unequal.sum().items() if v})
