"""Fit, tune and replay one chronological quarter. Does no network I/O.

The orchestrator supplies pre-sealed, repeatable feature and execution streams.
Only a COMPLETE manifest makes that quarter eligible for aggregation.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from evaluate_scores import Scores
from model_replay import Policy, account_list, choose_selected, monitor_thresholds, past_policies, replay, tune_from_past
from models import BASE_SEED, MAX_HORIZON_MS, fit_predict_fold, fit_regime_folds, quarter_window
from sealed import guard


STR,F64,I64,BOOL=pa.string(),pa.float64(),pa.int64(),pa.bool_()
EXIT_LEG=pa.struct([(x,I64 if x=="ts_ms" else STR if x in ("kind","reason") else F64)
                    for x in ("ts_ms","raw","price","qty","fee","kind","reason","gross_cash","stop_price","tp_price")])
FUND_LEG=pa.struct([(x,I64 if x=="ts_ms" else F64) for x in ("ts_ms","rate","mark","qty","cash")])
TRADE_SCHEMA=pa.schema([
    *[(c,STR) for c in ("coin","trade_id","side","entry_ts_utc","exit_ts_utc","decision_ts_utc",
        "exit_reason","order_type_entry","order_type_exit","fill_rule_version","sim_commit","regime","role","branch","quarter","version","feature_evidence")],
    *[(c,I64) for c in ("entry_ms","exit_ms","decision_ms","exit_variant")],
    *[(c,F64) for c in ("entry_price","exit_price","size","leverage","fees_bp","funding_bp","slippage_bp","net_bp",
        "limit_price","stop_price","tp_price","prob_entry","pred_p10","pred_p50","pred_p90","entry_price_raw",
        "exit_price_raw","entry_fee_cash","fee_cash","funding_cash","pnl_cash","margin","liquidated_margin",
        "maker_notional","turnover_notional","expected_value_bp")],
    *[(c,BOOL) for c in ("liquidated","mark_observed","mark_path_unresolved","funding_order_unresolved")],
    ("exit_legs",pa.list_(EXIT_LEG)),("funding_legs",pa.list_(FUND_LEG)),
])
EQUITY_SCHEMA=pa.schema([("role",STR),("branch",STR),("quarter",STR),("ts_ms",I64),("equity",F64)])


def atomic_json(path,value):
    dest=Path(path)
    tmp=dest.with_suffix(dest.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=_json_value),encoding="utf-8")
    os.replace(tmp,dest)


def _json_value(x):
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def compact(out):
    root=str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0,root)
    from summary_compact import compact_quarter
    files=compact_quarter(out)
    if not all(Path(f).is_file() for f in files):
        raise RuntimeError("compact artifact missing")


class Ledger:
    def __init__(self,dest,quarter,version):
        self.dest,self.q,self.v=dest,quarter,version
        self.trades=pq.ParquetWriter(dest/"trades.parquet.tmp",TRADE_SCHEMA,compression="zstd")
        self.equity=pq.ParquetWriter(dest/"equity.parquet.tmp",EQUITY_SCHEMA,compression="zstd")
        self.totals={}

    def flush(self,a):
        meta={"role":a.role,"quarter":self.q,"branch":a.policy.name}
        if a.sim.trades:
            items=a.sim.trades
            k=(a.role,a.policy.name)
            sums=self.totals.setdefault(k,dict(trades=0,wins=0,losses=0,flat=0,sum_net_bp=0.,
                sum_fees_bp=0.,sum_funding_bp=0.,sum_slippage_bp=0.,sum_win_bp=0.,sum_loss_bp=0.,
                fees_quote=0.,funding_quote=0.,net_quote=0.))
            returns=[t["net_bp"] for t in items]
            gains=[x for x in returns if x>0]
            losses=[x for x in returns if x<0]
            sums["trades"]+=len(items)
            sums["wins"]+=len(gains)
            sums["losses"]+=len(losses)
            sums["flat"]+=len(items)-len(gains)-len(losses)
            for dest,source in (("sum_net_bp","net_bp"),("sum_fees_bp","fees_bp"),("sum_funding_bp","funding_bp"),
                                 ("sum_slippage_bp","slippage_bp"),("fees_quote","fee_cash"),
                                 ("funding_quote","funding_cash"),("net_quote","pnl_cash")):
                sums[dest]+=math.fsum(t[source] for t in items)
            sums["sum_win_bp"]+=math.fsum(gains)
            sums["sum_loss_bp"]+=math.fsum(losses)
            for t in a.sim.trades:
                t.update(meta,version=self.v)
            self.trades.write_table(pa.Table.from_pylist(a.sim.trades,schema=TRADE_SCHEMA))
            a.sim.trades.clear()
        if a.sim.equity_curve:
            t=[dict(**meta,ts_ms=ts,equity=x) for ts,x in a.sim.equity_curve]
            self.equity.write_table(pa.Table.from_pylist(t,schema=EQUITY_SCHEMA))
            a.sim.equity_curve.clear()

    def close(self,success):
        self.trades.close()
        self.equity.close()
        if success:
            for f in ("trades","equity"):
                os.replace(self.dest/(f+".parquet.tmp"),self.dest/(f+".parquet"))

    def diagnostic(self,accounts):
        branches=[]
        for a in accounts:
            empty=dict(trades=0,wins=0,losses=0,flat=0,sum_net_bp=0.,sum_fees_bp=0.,sum_funding_bp=0.,
                       sum_slippage_bp=0.,sum_win_bp=0.,sum_loss_bp=0.,fees_quote=0.,funding_quote=0.,net_quote=0.)
            x=self.totals.get((a.role,a.policy.name),empty)
            if x["trades"]!=a.sim.counts["completed"]:
                raise ValueError("provisional closed-trade count differs from finalized ledger")
            n=x["trades"]
            branches.append(dict(role=a.role,branch=a.policy.name,**x,
                mean_net_bp=x["sum_net_bp"]/n if n else None,
                avg_win_bp=x["sum_win_bp"]/x["wins"] if x["wins"] else None,
                avg_loss_bp=x["sum_loss_bp"]/x["losses"] if x["losses"] else None,
                drawdown_fraction=float(a.sim.max_drawdown),final_equity=float(a.sim.equity)))
        return branches


class Registry:
    def __init__(self,path,quarter,version):
        self.file=path.open("a",encoding="utf-8")
        self.q,self.v=quarter,version
        self.n=0

    def add(self,stage,config,*,n=0,net=None,verdict="UNSURE",reason="",count=True):
        # A quarter's past fit may choose a different threshold. Each materially
        # distinct test is counted in this conservative ledger, even across folds.
        buf=json.dumps([self.v,self.q,stage,config],sort_keys=True,default=_json_value,allow_nan=False)
        key=hashlib.sha256(buf.encode()).hexdigest()
        common=json.dumps([self.v,stage,config],sort_keys=True,default=_json_value,allow_nan=False)
        row=dict(id=key,config_key=hashlib.sha256(common.encode()).hexdigest(),quarter=self.q,version=self.v,stage=stage,parameters=config,n=n,net_bp=net,
                 verdict=verdict,reason=reason,counts_as_config=count)
        self.file.write(json.dumps(row,default=_json_value,allow_nan=False)+"\n")
        self.file.flush()
        self.n+=1


def importance(fold,quarter):
    if hasattr(fold,"groups"):
        return pd.concat([importance(f,quarter).assign(regime=r) for r,f in fold.groups.items()],ignore_index=True)
    rows=[]
    for side in ("long","short"):
        model=fold.entry["lgb",side]
        if hasattr(model,"booster_"):
            gain=model.booster_.feature_importance(importance_type="gain")
            for col,value in zip([*fold.cols,*["coin="+c for c in fold.encoder.coins]],gain):
                rows.append(dict(feature=col,gain=float(value),side=side,quarter=quarter))
    return pd.DataFrame(rows,columns=["feature","gain","side","quarter"])


def tune(rows,bars_for,first,last,fold,roles,ticks,seed,version,commit,registry,forced):
    common=dict(rows=rows,bars_for=bars_for,first=first,last=last,folds={"base":fold},
                roles={c:v for c,v in roles.items() if v=="training"},ticks=ticks,seed=seed,
                version=version,commit=commit)
    pp=past_policies()
    runs=replay(policies=pp,**common)
    settings,params=tune_from_past(runs)
    for r in params.itertuples(index=False):
        val=None if pd.isna(r.param) else r.param
        net=None if pd.isna(r.net_bp) else r.net_bp
        registry.add("past_exit",dict(variant=r.variant,param=val,regime=r.regime),
            n=r.n,net=net,count=r.regime=="all",reason="earlier training-role validation")
    # Each constant-parameter account already replayed the same event IDs, ticks,
    # costs and past clock. Only a genuinely new low/high combination needs
    # another traversal of the remote 1s/1m inputs.
    by_setting={(a.policy.variant,a.policy.setting["low"]):a for a in runs}
    check=[]
    missing=[]
    variants=range(1,8) if forced is None else (int(forced),)
    for candidate in variants:
        chosen=settings[candidate]
        old=by_setting.get((candidate,chosen["low"]))
        if chosen["low"]==chosen["high"] and old is not None:
            check.append(old)
        else:
            missing.append(Policy(f"v{candidate}",candidate,chosen))
    if missing:
        check.extend(replay(policies=missing,**common))
    del runs,by_setting
    v=choose_selected(check,forced)
    best=next(a for a in check if a.policy.variant==v)
    threshold=monitor_thresholds(best)
    hours=None
    if threshold is not None:
        pr=[Policy("past_monitor_"+str(h),v,settings[v],monitor=(*threshold,h)) for h in (1,4)]
        monitored=replay(policies=pr,**common)
        ranks=[]
        for a in monitored:
            pnl=[t["net_bp"] for t in a.sim.trades]
            avg=float(np.mean(pnl)) if pnl else None
            h=a.policy.monitor[2]
            registry.add("past_monitor",dict(pause_hours=h,thresholds=threshold),
                         n=len(pnl),net=avg,reason="past 200-closed-trade regime")
            if avg is not None:
                ranks.append((avg,-h))
        if ranks:
            hours=-max(ranks)[1]
    return v,settings,threshold,hours,params


def evaluate_quarter(events,feature_cols,bars_for,quarter,roles,output_dir,*,ticks,sim_commit,
                     version="v1",seed=BASE_SEED,primary=15,forced_variant=1,
                     lag=True,truncate_features=None,has_pullback=False,include_shuffle=True,regime_split=False,audit_n=1000,
                     horizon_selection=False,horizon_maps=None,on_provisional=None):
    """Run only after PREREG commit and independent instrument gates on orchestrator.

    roles maps symbols to training/transfer/excluded. ticks maps symbols to actual
    exchange tick. bars_for(start_ms,end_exclusive) yields ({coin:Bar}, {coin:
    (rate,mark)}, known_at_open_dataframe_or_None). truncate_features(keys,features)
    independently recomputes each row after truncating raw data at decision time.
    """
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    quarter=str(quarter)
    start,end=quarter_window(quarter)
    if not start<end:
        raise ValueError("empty or sealed quarter")
    guard(start,end-1)
    roles={c:v for c,v in roles.items() if v in ("training","transfer")}
    if not set(roles)<=set(ticks):
        raise ValueError("tick metadata absent for roles "+str(set(roles)-set(ticks)))
    mf=out/"quarter_manifest.json"
    if mf.exists():
        prev=json.loads(mf.read_text(encoding="utf-8"))
        if prev.get("status") in ("COMPLETE","INSUFFICIENT_PAST"):
            if prev.get("version")!=version or prev.get("quarter")!=quarter or prev.get("sim_commit")!=sim_commit:
                raise ValueError("existing quarter manifest identity differs")
            if prev["status"]=="COMPLETE" and not all((out/f).is_file() for f in ("pc_stats.json","pc_sample.parquet")):
                compact(out)
            return prev
    doc=dict(status="RUNNING",quarter=quarter,version=version,sim_commit=sim_commit,roles=roles,
             oos_start_ms=start,oos_end_ms=end,seed=seed,features_supplied=len(feature_cols))
    if hasattr(bars_for,"decision_clock_coverage"):
        doc["decision_clock_coverage"]=bars_for.decision_clock_coverage(start,end)
    atomic_json(mf,doc)
    registry=Registry(out/"model_fit_registry.jsonl",quarter,version)
    try:
        try:
            if horizon_selection:
                from model_horizon import choose_horizon
                events,primary,doc["horizon_selection"]=choose_horizon(events,feature_cols,roles,quarter,seed,registry,horizon_maps)
            fit_fn=fit_regime_folds if regime_split else fit_predict_fold
            fold,shuffle,fit=fit_fn(events,feature_cols,roles,quarter,seed,primary,include_shuffle)
        except ValueError as exc:
            missing_past=("no prior training events","empty fit/calibration/tuning after purge and embargo",
                          "no prior fit rows after purge and embargo","both classes required per side across fit/calibration/tuning")
            if str(exc) not in missing_past:
                raise
            doc.update(status="INSUFFICIENT_PAST",reason=str(exc),chronology=dict(quarter_start_ms=start,
                       split="expanding past 70/15/15 with 4h purge and embargo",**getattr(exc,"details",{})))
            atomic_json(mf,doc)
            return doc
        doc["fit"]=fit
        for row in fold.calibration_log:
            registry.add("past_entry",dict(model=row["kind"],side=row["side"],threshold=row["threshold"],regime=row.get("regime","pooled")),
                         n=row["n"],net=row["net_bp"],reason="calibrated probability and positive expected value")
        for r in fold.exit_tuning_log:
            registry.add("past_learned_exit",dict(side=r["side"],threshold=r["threshold"],regime=r.get("regime","pooled")),
                         n=r["n"],verdict="KEEP" if r["selected"] else "KILL",
                         reason=f"earlier balanced accuracy {r['balanced_accuracy']:.9g}")
        if shuffle is not None:
            for r in shuffle.calibration_log:
                registry.add("shuffle_past_entry",dict(model=r["kind"],side=r["side"],threshold=r["threshold"],regime=r.get("regime","pooled")),
                             n=r["n"],net=r["net_bp"],count=False,reason="past fit of negative control")
        for f,score in fit["feature_rank"]:
            registry.add("feature_screen",dict(feature=f,train_abs_correlation=score),count=False,
                verdict="KEEP" if f in fold.cols else "KILL",reason="within fit only, rank by net long/short relation")
        for d in ("up","down"):
            for h in (1,5,15,60,240):
                for q in (.1,.5,.9):
                    registry.add("excursion_head",dict(direction=d,horizon_m=h,quantile=q),count=False,reason="joint head family for one policy")
        t1=start-MAX_HORIZON_MS
        t0=max(fit["cal_end_ms"],t1-14*86_400_000)
        if t0>=t1:
            raise ValueError("no prior exit tuning interval")
        with tempfile.TemporaryDirectory(prefix="model_scores_",dir=out) as tmp:
            trainroles={c:v for c,v in roles.items() if v=="training"}
            early=Scores(Path(tmp)/"past",events,{"base":fold},t0,t1,trainroles,seed,False,lag=False,
                         has_pullback=has_pullback,guard=guard)
            v,settings,threshold,hours,params=tune(early.rows,bars_for,t0,t1,fold,roles,ticks,seed,version,sim_commit,
                                                  registry,forced_variant)
            params.to_parquet(out/"params.parquet",index=False)
            folds={"base":fold}
            if shuffle is not None:
                folds["shuffle"]=shuffle
            obs=Scores(Path(tmp)/"oos",events,folds,start,end,roles,seed,True,lag=lag,
                       has_pullback=has_pullback,guard=guard,audit_n=audit_n)
            policies=[Policy(f"v{i}",i,settings[i]) for i in range(1,8)]
            policies.extend([Policy("selected",v,settings[v]),Policy("haircut50",v,settings[v],limit_fraction=.5),
                Policy("taker_only",v,settings[v],taker_only=True),Policy("logit",v,settings[v],kind="logit")])
            if shuffle is not None:
                policies.append(Policy("shuffle",v,settings[v],group="shuffle"))
            if lag and obs.lag_reason is None:
                policies.append(Policy("lag1",v,settings[v],group="lag"))
                folds["lag"]=fold
            if threshold is not None and hours is not None:
                policies.append(Policy("monitor",v,settings[v],monitor=(*threshold,hours)))
            if has_pullback:
                policies.append(Policy("reenter",v,settings[v],reenter=True))
            market={}
            ledger=Ledger(out,quarter,version)
            try:
                results=replay(rows=obs.rows,bars_for=bars_for,first=start,last=end,folds=folds,roles=roles,
                               ticks=ticks,policies=policies,seed=seed,version=version,commit=sim_commit,
                               keep_equity=True,sink=ledger.flush,market_out=market)
            except BaseException:
                ledger.close(False)
                raise
            ledger.close(True)
            doc["branches"]=[]
            for a in results:
                details=dict(role=a.role,branch=a.policy.name,max_dd=float(a.sim.max_drawdown),
                        final_equity=float(a.sim.equity),counts={**dict(a.sim.counts),**dict(a.counts)})
                doc["branches"].append(details)
                if a.role=="training":
                    registry.add("oos_replay",dict(branch=a.policy.name,variant=a.policy.variant,
                        settings=a.policy.setting,mode=a.policy.kind,group=a.policy.group),
                        n=a.sim.counts["completed"],reason="fixed before held-out replay",
                        count=a.policy.name.startswith("v") or a.policy.name in ("selected","monitor","logit","reenter"))
            doc["coverage"]={c:dict(role=r,n_oos_events=int(obs.coins[c]),n_price_bars=int(market["bar_counts"].get(c,0))) for c,r in roles.items()}
            if hasattr(bars_for,"last_diagnostics"):
                doc["input_diagnostics"]={c:dict(v) for c,v in bars_for.last_diagnostics.items()}
            problems=[]
            for c,v in doc["coverage"].items():
                if v["n_oos_events"] and not v["n_price_bars"]:
                    problems.append(dict(coin=c,issue="event matrix has no execution clock",count=v["n_oos_events"]))
                diagnostics=doc.get("input_diagnostics",{}).get(c,{})
                for field in ("funding_missing_mark","funding_without_trade_bar"):
                    if diagnostics.get(field):
                        problems.append(dict(coin=c,issue=field,count=diagnostics[field]))
            for item in doc["branches"]:
                for field in ("missing_exit_prob","missing_pullback_state","rows_after_last_clock"):
                    if item["counts"].get(field):
                        problems.append(dict(role=item["role"],branch=item["branch"],issue=field,count=item["counts"][field]))
            doc["severe_coverage_mismatch"]=bool(problems)
            doc["coverage_issues"]=problems
            doc["btc_benchmark"]=market["btc_benchmark"]
            doc["config"]=dict(variant=v,settings=settings,entry_kind="lgb",monitor_thresholds=threshold,monitor_pause_hours=hours,
                               tune_start_ms=t0,tune_end_ms=t1,calibrated_probability_thresholds={str(k):x for k,x in fold.thresholds.items()},
                               exit_thresholds=fold.exit_thresholds,regime_boundary_atr_bp=fold.regime_boundary,
                               monitor_initialization="fresh per fold; becomes actionable after 200 OOS closed trades")
            if on_provisional is not None:
                provisional=out/f"PROVISIONAL_ECONOMICS_{version}_{quarter}.json"
                atomic_json(provisional,dict(record_type="provisional_fold_economics",status="RAW_PREFIX_AUDIT_PENDING",
                    complete_oos_result=False,discovery_gate_evaluated=False,version=version,quarter=quarter,
                    oos_start_ms=start,oos_end_ms=end,sim_commit=sim_commit,seed=seed,selected_variant=v,
                    initial_equity=1.,branches=ledger.diagnostic(results),coverage=doc["coverage"],
                    coverage_issues=problems,units="bp per executed entry notional; positive fees and funding are debits; quote cash starts from 1.0"))
                try:
                    on_provisional(provisional)
                    doc["provisional_diagnostic"]=dict(file=provisional.name,callback_status="SUCCEEDED")
                except Exception as exc:
                    # Durable economic ledgers already exist. Diagnostic transport
                    # failure must not discard them or suppress the raw-prefix audit.
                    doc["provisional_diagnostic"]=dict(file=provisional.name,callback_status="FAILED",
                                                        reason=f"{type(exc).__name__}: {exc}"[:700])
            available=(set(events.columns) if isinstance(events,pd.DataFrame) else getattr(events,"available_columns",None))
            state_inputs=(["pullback_state"] if has_pullback else [])
            if available is not None and "is_event" in available:
                state_inputs.append("is_event")
            audit_cols=list(dict.fromkeys([*fold.cols,"atr_bp",*state_inputs]))
            try:
                doc["truncation"]=obs.truncate_check(truncate_features,audit_cols,events)
            except Exception as exc:
                doc["truncation"]=dict(status="UNTESTED",requested=audit_n,checked=0,mismatches=None,
                    features=audit_cols,reason=f"{type(exc).__name__}: {exc}"[:700])
            doc["lag"]=dict(reason=obs.lag_reason,missing_closed_clock_rows=obs.missing_lag_rows)
            doc["pullback_available"]=has_pullback
            doc["calibration_scored_events"]=obs.eligible
            tbl=pd.concat(obs.cal,ignore_index=True) if obs.cal else pd.DataFrame(columns=["role","kind","side","bin","n","sum_p","hits"])
            tbl.groupby(["role","kind","side","bin"],as_index=False)[["n","sum_p","hits"]].sum().to_parquet(out/"calibration.parquet",index=False)
            obs.excursion.to_parquet(out/"excursions.parquet",index=False)
            importance(fold,quarter).to_parquet(out/"importance.parquet",index=False)
        doc.update(status="COMPLETE",registry_rows=registry.n)
        atomic_json(mf,doc)
        compact(out)
        return doc
    except BaseException as e:
        if doc.get("status")!="COMPLETE":
            registry.add("failed_attempt",dict(stage="quarter_execution",error_type=type(e).__name__),
                         reason=str(e),count=False)
            doc.update(status="FAILED",reason=f"{type(e).__name__}: {e}")
            atomic_json(mf,doc)
        raise
    finally:
        registry.file.close()
