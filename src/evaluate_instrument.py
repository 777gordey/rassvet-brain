"""Independent single-contract reference. Does not import the portfolio under test."""
import argparse
from collections import Counter
from decimal import Decimal as D, ROUND_FLOOR, ROUND_CEILING
import hashlib
import json
from pathlib import Path
import random


def independent(f, tick=D(".01")):
    s = f["signal"]
    side, var, lev = s["side"],s["exit_variant"],D(str(s["leverage"]))
    slip = D(".0002")
    def n(v):
        return D(str(v))
    def rounded(v, direction):
        return (v/tick).to_integral_value(rounding=ROUND_CEILING if direction==1 else ROUND_FLOOR)*tick
    entry, stop, target, peak = (None,)*4
    qty = D(0)
    fees = gross = funding = slipcash = D(0)
    legs = []
    entry_ts = None
    def fill_exit(raw,t,kind,reason,amount):
        nonlocal qty,fees,gross,slipcash
        fill = raw if kind in ("limit","liquidation") else raw*(1-side*slip)
        fees += fill*amount*(D(".0002") if kind=="limit" else D(".0006"))
        gross += (-entry/lev if kind=="liquidation" else side*(fill-entry))*amount
        slipcash += abs(fill-raw)*amount
        qty -= amount
        legs.append((t,reason))
    for j,b in enumerate(f["bars"]):
        t = b["ts_ms"]
        end = t+b["span_ms"]-1
        o,h,l,c = map(n,[b[k] for k in ("open","high","low","close")])
        rate = f["funding"].get(str(j))
        if rate and qty:
            funding += qty*side*n(rate[0])*n(rate[1])
        if entry is not None and not qty:
            break
        just_open = False
        intrabar = False
        if entry is None and t>=s["decision_ms"]:
            order = s["order_type"]
            if order=="market":
                raw = o
            elif order=="limit":
                raw = n(s["limit_price"])
                if (l > raw-tick if side==1 else h < raw+tick):
                    continue
                intrabar = (o > raw-tick if side==1 else o < raw+tick)
            else:
                trig = n(s["entry_stop_price"])
                if (h<trig if side==1 else l>trig):
                    continue
                intrabar = (o<trig if side==1 else o>trig)
                raw = trig if intrabar else o
            entry = raw if order=="limit" else raw*(1+side*slip)
            fees = entry*(D(".0002") if order=="limit" else D(".0006"))
            slipcash = abs(entry-raw)
            peak = entry
            qty = D(1)
            entry_ts = end if intrabar else t
            stop = rounded(entry*(1-side*n(s["stop_bp"])/10000),-side)
            width = n(s["pred_p50"])*n(s["q"]) if var==5 else n(s["target_bp"])
            target = rounded(entry*(1+side*width/10000),side)
            initial_stop = stop
            liq = entry*(1-D(side)/lev)/(1-side*D(".005"))
            just_open = True
        if entry is None:
            continue
        for at_open in (True,False):
            now = t if at_open else end
            if at_open and intrabar:
                continue
            if not qty:
                break
            mark = n(b["mark_open"]) if at_open else n(b["mark_low"] if side==1 else b["mark_high"])
            if (at_open or not intrabar) and side*(mark-liq)<=0:
                fill_exit(mark if at_open else liq,now,"liquidation","LIQUIDATION",qty)
                break
            if not at_open:
                markc = n(b["mark_close"])
                if side*(markc-liq)<=0:
                    fill_exit(markc,now,"liquidation","LIQUIDATION",qty)
                    break
            if at_open and just_open:
                continue
            adverse = o if at_open else (l if side==1 else h)
            fav = o if at_open else (h if side==1 else l)
            if side*(adverse-stop)<=0:
                reason = "BREAKEVEN" if qty<1 else ("TRAIL" if stop!=initial_stop else "STOP")
                fill_exit(o if at_open else stop,now,"stop",reason,qty)
                break
            if not intrabar and side*(fav-target)>=(tick if var==5 else D(0)):
                if var==5:
                    fill_exit(target,now,"limit","LIMIT_TARGET",qty)
                elif var in (1,2) and qty==1:
                    amount = D(".5") if var==2 else D(1)
                    fill_exit(o if at_open else target,now,"market","PARTIAL_TP" if var==2 else "TP",amount)
                    if qty:
                        stop = rounded(entry,-side)
                        if not at_open and side*(adverse-stop)<=0:
                            fill_exit(stop,now,"stop","BREAKEVEN",qty)
            if qty and at_open:
                if t-entry_ts>=s["max_hold_ms"]:
                    fill_exit(o,t,"market","TIME",qty)
                elif var==6 and f["exit_prob"][j]>=s["exit_threshold"]:
                    fill_exit(o,t,"market","LEARNED",qty)
        if qty and not intrabar and var in (3,4):
            fav = h if side==1 else l
            if side*(fav-peak)>0:
                peak = fav
            proposal = (peak-side*entry*n(s["atr_bp"])*n(s["atr_mult"])/10000 if var==3 else
                        entry+(peak-entry)*(1-n(s["giveback_f"])))
            if var==3 or peak!=entry:
                proposal = rounded(proposal,-side)
                if side*(proposal-stop)>0:
                    stop=proposal
    if qty:
        fill_exit(c,end,"market","FOLD_END",qty)
    if entry is None:
        return None
    return dict(net_bp=float(10000*(gross-fees-funding)/entry),fees_bp=float(10000*fees/entry),
                slippage_bp=float(10000*slipcash/entry),funding_bp=float(10000*funding/entry),
                entry_ms=entry_ts,exit_ms=legs[-1][0],exit_reason=legs[-1][1])


def run(path, dest, seed=20261202):
    population = json.loads(path.read_text(encoding="utf-8-sig"))
    sample = random.Random(seed).sample(sorted(population,key=lambda r:r["signal"]["trade_id"]),50)
    errors = []
    rows = []
    reasons = Counter()
    for f in sample:
        exp = independent(f)
        act = f["ledger"]
        reasons[exp["exit_reason"]] += 1
        diffs = {k:abs(exp[k]-act[k]) for k in ("net_bp","fees_bp","funding_bp","slippage_bp")}
        exact = all(exp[k]==act[k] for k in ("entry_ms","exit_ms","exit_reason"))
        row = dict(id=f["signal"]["trade_id"],expected=exp["net_bp"],actual=act["net_bp"],deltas_bp=diffs,matching_reason_and_times=exact)
        rows.append(row)
        if max(diffs.values())>.01 or not exact:
            errors.append(dict(**row,expected_event=exp["exit_reason"],actual_event=act["exit_reason"]))
    result = dict(status="PASS" if not errors else "FAIL",sample_size=50,population=len(population),
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seed=seed,exit_reasons=dict(reasons),
        max_abs_net_bp=max(r["deltas_bp"]["net_bp"] for r in rows),errors=errors,rows=rows)
    dest.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result["status"],len(rows),"max",result["max_abs_net_bp"],"failures",len(errors))
    for r in errors[:3]:
        print(r)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("fixture",type=Path)
    cli.add_argument("result",type=Path)
    args=cli.parse_args()
    raise SystemExit(0 if run(args.fixture,args.result)["status"]=="PASS" else 1)
