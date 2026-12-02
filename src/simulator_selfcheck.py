"""Synthetic instrument checks. No external market data, credentials, or network access."""
import json
import math
import random
import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from simulator import Bar, Portfolio, Signal, SEAL_MS, TAKER


ORIGIN = 1577836800000
MINUTE = 60000
COIN = "FIXTUREUSDT"


def bar(i, o, h, l, c, *, mark=True):
    marks = (o,h,l,c) if mark else (None,None,None,None)
    return Bar(ORIGIN+i*MINUTE, MINUTE, o,h,l,c,*marks)


def sig(key="example",side=1,**kw):
    fields = dict(trade_id=key,coin=COIN,decision_ms=ORIGIN,side=side,prob_entry=.6,
                  stop_bp=500,target_bp=500,max_hold_ms=MINUTE,margin_fraction=.04,leverage=2)
    fields.update(kw)
    return Signal(**fields)


def run(s,bars,fund=None,**kwargs):
    port=Portfolio(10000,{COIN:.01},"fixture",**kwargs)
    for i,b in enumerate(bars):
        ev=(fund or {}).get(i)
        port.step({COIN:b},[s] if not i else [],funding={COIN: ev} if ev else None)
    port.finish(reason="FOLD_END")
    return port


def synthetic_instruments():
    rng=random.Random(20261202)
    oracle=[]
    random_trades=[]
    for i in range(1600):
        # The oracle alone receives an intentionally planted, future directional bit.
        direction=rng.choice((-1,1))
        guessed=rng.choice((-1,1))
        price=100*math.exp(rng.uniform(-.3,.3))
        dest=price*(1+direction*.004)
        bars=[bar(0,price,max(price,dest),min(price,dest),dest),bar(1,dest,dest,dest,dest)]
        for sample,side in ((oracle,direction),(random_trades,guessed)):
            sample.append(run(sig(str(i),side),bars).trades[0]["net_bp"])
    return dict(n_oracle=len(oracle),oracle_net_bp=mean(oracle),n_random=len(random_trades),
                random_net_bp=mean(random_trades),oracle_min_required_bp=0,random_deviation_max_bp=4,
                seed=20261202,source="independent synthetic direction and independent Bernoulli entry")


def recalculation_population():
    rng=random.Random(9741)
    universe=[]
    for i in range(210):
        variant=1+i%7
        side=rng.choice((-1,1))
        base=round(rng.uniform(80,125),2)
        path=[]
        close=base
        for j in range(7):
            op=close
            close=round(op*(1+rng.uniform(-.009,.009)),4)
            high=round(max(op,close)*(1+rng.uniform(.0002,.004)),4)
            low=round(min(op,close)*(1-rng.uniform(.0002,.004)),4)
            path.append(bar(j,op,high,low,close))
        if i%13==0:
            path[1]=replace(path[1],mark_low=base*.9,mark_high=base*1.1)
        funding={2:(rng.uniform(-.00025,.00025),path[2].mark_open)}
        extras=dict(exit_variant=variant,atr_bp=24.,atr_mult=2.,giveback_f=.25,q=.75,
                    pred_p10=20.,pred_p50=55.,pred_p90=140.,exit_threshold=.65,leverage=50 if i%13==0 else 4,
                    stop_bp=90,target_bp=55,max_hold_ms=4*MINUTE)
        if i%3==0:
            extras.update(order_type="limit",limit_price=round(base-side*.02,2))
        if i%3==1:
            extras.update(order_type="stop",entry_stop_price=round(base+side*.03,2))
        s=sig(f"fixture-{i:03}",side,**extras)
        p=Portfolio(10000,{COIN:.01},"fixture",keep_equity_curve=False)
        probs=[rng.uniform(.1,.9) for _ in path]
        for j,b in enumerate(path):
            p.step({COIN:b},signals=[s] if not j else [],funding={COIN:funding[j]} if j in funding else {},
                   exit_prob={(COIN,side):probs[j]})
        p.finish(reason="FOLD_END")
        if p.trades:
            result=p.trades[0]
            assert abs((p.wallet-10000)-result["pnl_cash"])<1e-8
            snapshot={k:v for k,v in asdict(s).items() if k not in ("expected_value_bp","feature_evidence") or v is not None}
            universe.append(dict(signal=snapshot,bars=[asdict(b) for b in path],funding=funding,
                                 exit_prob=probs,ledger=result))
    return universe


class Mechanics(unittest.TestCase):
    def test_same_bar_stop_and_gap(self):
        p=run(sig(stop_bp=100,target_bp=100),[bar(0,100,103,97,100)])
        self.assertEqual(p.trades[0]["exit_reason"],"STOP")
        self.assertEqual(p.trades[0]["exit_price_raw"],p.trades[0]["stop_price"])
        p=run(sig(stop_bp=100,target_bp=100),[bar(0,100,100,100,100),bar(1,95,96,94,95)])
        self.assertEqual(p.trades[0]["exit_price_raw"],95)

    def test_short_gap_and_two_sided_fees(self):
        p=run(sig(side=-1,stop_bp=100),[bar(0,100,100,100,100),bar(1,105,106,104,105)])
        t=p.trades[0]
        self.assertAlmostEqual(t["exit_price"],105*1.0002)
        self.assertAlmostEqual(t["fee_cash"],t["size"]*TAKER*(t["entry_price"]+t["exit_price"]))
        self.assertAlmostEqual(t["pnl_cash"],t["size"]*(t["entry_price"]-t["exit_price"])-t["fee_cash"])
        g=run(sig(target_bp=15000),[bar(0,100,260,100,250)])
        self.assertEqual(g.trades[0]["exit_reason"],"TP")
        sig(side=-1,stop_bp=15000).validate()
        with self.assertRaises(ValueError):
            sig(side=-1,target_bp=15000).validate()

    def test_limit_one_tick_and_haircut(self):
        s=sig(order_type="limit",limit_price=100,expire_ms=ORIGIN+MINUTE)
        self.assertEqual(run(s,[bar(0,101,103,100,102)]).trades,[])
        self.assertEqual(run(s,[bar(0,101,103,99.995,102)]).trades,[])
        path=[bar(0,101,103,99.99,102)]
        p=run(s,path)
        self.assertEqual(p.trades[0]["entry_price"],100)
        self.assertEqual(run(s,path,queue_fill_fraction=0).trades,[])
        self.assertAlmostEqual(run(s,path,taker_only=True).trades[0]["entry_price"],100.02)

    def test_time_stop_entryclock_and_seal(self):
        p=Portfolio(10000,{COIN:.01},"fixture")
        p.step({COIN:bar(0,100,100,100,100)})
        s=sig(decision_ms=ORIGIN+MINUTE)
        p.step({COIN:bar(1,101,101,101,101)},[s])
        p.step({COIN:bar(2,104,104,104,104)})
        t=p.finish(reason="FOLD_END")[0]
        self.assertEqual((t["entry_ms"],t["exit_ms"],t["exit_reason"]),(ORIGIN+MINUTE,ORIGIN+2*MINUTE,"TIME"))
        with self.assertRaises(ValueError):
            run(s,[replace(bar(0,100,100,100,100),ts_ms=SEAL_MS)])
        last=replace(bar(0,100,100,100,100),ts_ms=SEAL_MS-MINUTE+1)
        p=Portfolio(10000,{COIN:.01},"fixture")
        p.step({COIN:last},[replace(s,decision_ms=last.ts_ms)])
        self.assertEqual(p.finish()[0]["exit_reason"],"SEAL")

    def test_funding_liquidation(self):
        s=sig(leverage=50,stop_bp=900,max_hold_ms=4*MINUTE)
        p=run(s,[bar(0,100,100,100,100),replace(bar(1,100,100,100,100),mark_low=96)],
              fund={0:(.001,100),1:(.001,101)})
        t=p.trades[0]
        self.assertEqual(len(t["funding_legs"]),1)
        self.assertAlmostEqual(t["funding_cash"],.001*101*t["size"])
        self.assertEqual(t["exit_reason"],"LIQUIDATION")
        self.assertAlmostEqual(t["pnl_cash"],-t["margin"]-t["fee_cash"]-t["funding_cash"])
        self.assertAlmostEqual(p.wallet,10000+t["pnl_cash"])
        self.assertGreater(p.wallet,0)
        # A non-boundary settlement changes cash at the observed time; it does not
        # manufacture an execution clock or a second opportunity to use the open.
        bar0=bar(0,100,100,100,100)
        bar1=bar(1,100,100,100,100)
        ts=bar0.ts_ms+17
        p=Portfolio(10000,{COIN:.01},"fixture")
        p.step({COIN:bar0},[s],funding={COIN:[(ts,.001,100.)]})
        p.step({COIN:bar1})
        t=p.finish(reason="FOLD_END")[0]
        self.assertEqual(t["funding_legs"][0]["ts_ms"],ts)
        self.assertAlmostEqual(t["funding_cash"],t["size"]*100*.001)
        self.assertTrue(t["funding_order_unresolved"])
        self.assertEqual(p.counts["interior_funding_events"],1)

    def test_partial_and_trailing(self):
        s=sig(exit_variant=2,target_bp=100,stop_bp=500)
        p=run(s,[bar(0,100,104,99,102)])
        self.assertEqual([x["reason"] for x in p.trades[0]["exit_legs"]],["PARTIAL_TP","BREAKEVEN"])
        s=sig(exit_variant=4,giveback_f=.25,max_hold_ms=3*MINUTE)
        p=run(s,[bar(0,100,104,99,104),bar(1,104,104,100,101)])
        self.assertEqual(p.trades[0]["exit_reason"],"TRAIL")
        self.assertAlmostEqual(p.trades[0]["stop_price"],103)

    def test_half_margin_hedge_flip(self):
        p=Portfolio(10000,{COIN:.01},"fixture")
        a=sig("long",max_hold_ms=10*MINUTE)
        b=sig("short",-1,max_hold_ms=10*MINUTE)
        p.step({COIN:bar(0,100,100,100,100)},[a,b])
        self.assertEqual(set(p.positions),{"long","short"})
        s=sig("flip",-1,flip=True,decision_ms=ORIGIN+MINUTE)
        p.step({COIN:bar(1,100,100,100,100)},[s])
        self.assertEqual(set(p.positions),{"short","flip"})
        self.assertEqual(p.trades[0]["exit_reason"],"FLIP")
        p.finish(reason="FOLD_END")
        self.assertAlmostEqual(p.wallet,10000+sum(t["pnl_cash"] for t in p.trades))

    def test_mark_future_extreme_partial_interval(self):
        p=Portfolio(10000,{COIN:.01},"fixture")
        s=sig(leverage=50)
        b=Bar(ORIGIN+59000,1000,100,100,100,100,None,110,90,100,ORIGIN)
        p.step({COIN:b},[replace(s,decision_ms=b.ts_ms)])
        t=p.finish(reason="FOLD_END")[0]
        self.assertFalse(t["liquidated"])
        self.assertTrue(t["mark_path_unresolved"])

    def test_interleaved_seconds_cannot_spend_future_minute_pnl(self):
        p=Portfolio(10000,{COIN:.01,"OTHER":.01},"fixture")
        a=sig("min",leverage=2,margin_fraction=.5)
        b=sig("sec",coin="OTHER",decision_ms=ORIGIN+1000,leverage=2,margin_fraction=.5)
        minute=bar(0,100,120,100,114)
        p.step({COIN:minute,"OTHER":Bar(ORIGIN,1000,100,100,100,100)},[a])
        p.step({"OTHER":Bar(ORIGIN+1000,1000,100,100,100,100)},[b])
        self.assertIn("min",p.positions)
        self.assertLessEqual(p.positions["sec"].margin,5000)
        # A late submission carrying an old timestamp cannot fill retroactively inside
        # the already-open minute, even if its high/low will ultimately cross the order.
        late=sig("delayed",side=-1,order_type="limit",limit_price=110)
        p.step({"OTHER":Bar(ORIGIN+2000,1000,100,100,100,100)},[late])
        p.finish(reason="FOLD_END")
        self.assertNotIn("delayed",[t["trade_id"] for t in p.trades])

    def test_exit_head_and_paired_reentry(self):
        p=Portfolio(10000,{COIN:.01},"fixture")
        s=sig(exit_variant=6,exit_threshold=.7,max_hold_ms=10*MINUTE)
        p.step({COIN:bar(0,100,100,100,100)},[s])
        p.step({COIN:bar(1,101,101,101,101)},exit_prob={(COIN,1):.71})
        b=sig("reopen",decision_ms=ORIGIN+2*MINUTE)
        p.step({COIN:bar(2,101,101,101,101)},[b])
        p.step({COIN:bar(3,101,101,101,101)},close_ids={"reopen":"PULLBACK"})
        self.assertEqual([t["exit_reason"] for t in p.finish(reason="FOLD_END")],["LEARNED","PULLBACK"])


def main():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Mechanics)
    result=unittest.TextTestRunner(verbosity=0).run(suite)
    if not result.wasSuccessful():
        return 1
    stats=synthetic_instruments()
    stats["mechanics_passed"]=result.testsRun
    stats["oracle_pass"]=stats["oracle_net_bp"]>stats["oracle_min_required_bp"]
    stats["random_pass"]=abs(stats["random_net_bp"]+16)<stats["random_deviation_max_bp"]
    fixtures=recalculation_population()
    root=Path(__file__).parent
    # Tests generate deterministic synthetic records only. Closing the file precedes publication.
    for path, data in [(root/"simulator_check_population.json",fixtures),(root/"simulator_instrument.json",stats)]:
        bits=(json.dumps(data,ensure_ascii=True,separators=(",",":"),allow_nan=False)+"\n").encode()
        if path.exists():
            if path.read_bytes()!=bits:
                raise RuntimeError(f"Different prior fixture exists at {path}, preserve it for review")
            continue
        tmp=path.with_suffix(".json.tmp")
        tmp.write_bytes(bits)
        tmp.replace(path)
    print(json.dumps({**stats,"recalculation_population":len(fixtures)}))
    return 0 if stats["oracle_pass"] and stats["random_pass"] else 1


if __name__=="__main__":
    sys.exit(main())
