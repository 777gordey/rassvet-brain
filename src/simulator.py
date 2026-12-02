"""Causal multi-instrument, isolated-margin research execution simulator (no I/O)."""
from __future__ import annotations

import hashlib
import heapq
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Mapping


SEAL_MS = 1763164799999
TAKER = 0.0006
MAKER = 0.0002
SLIP = 0.0002
MAINTENANCE = 0.005
FILL_VERSION = "brain-bar-v1"


def utc(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat(timespec="milliseconds")


def tick_cross(low, high, order_side, limit, tick):
    # Allow sub-ulp rounding in decoded OHLC and in the arithmetic of one tick.
    eps = 4 * math.ulp(limit)
    if order_side == 1:
        return low <= limit - tick + eps
    return high >= limit + tick - eps


def align(price, tick, direction):
    ratio = price / tick
    ratio = round(ratio) if abs(ratio - round(ratio)) <= 4 * math.ulp(ratio) else ratio
    return (math.ceil(ratio) if direction > 0 else math.floor(ratio)) * tick


@dataclass(frozen=True, slots=True)
class Bar:
    ts_ms: int
    span_ms: int
    open: float
    high: float
    low: float
    close: float
    mark_open: float | None = None
    mark_high: float | None = None
    mark_low: float | None = None
    mark_close: float | None = None
    mark_start_ms: int | None = None  # Start of mark_high/mark_low's observation interval.

    @property
    def end_ms(self):
        return self.ts_ms + self.span_ms - 1

    def validate(self):
        if self.ts_ms < 0 or self.span_ms <= 0 or self.end_ms > SEAL_MS:
            raise ValueError(f"Unsealed or invalid execution interval {self.ts_ms}/{self.span_ms}")
        if not (0 < self.low <= min(self.open, self.close) <= max(self.open, self.close) <= self.high < math.inf):
            raise ValueError("Invalid trade OHLC")
        if (self.mark_high is None) != (self.mark_low is None):
            raise ValueError("Supply both mark extremes")
        marks = (self.mark_open, self.mark_high, self.mark_low, self.mark_close)
        if any(m is not None and not 0 < m < math.inf for m in marks):
            raise ValueError("Invalid mark value")
        if self.mark_high is not None and self.mark_low > self.mark_high:
            raise ValueError("Inverted mark interval")
        if self.mark_start_ms is not None and self.mark_start_ms > self.ts_ms:
            raise ValueError("Mark data interval starts in the future")


@dataclass(frozen=True, slots=True)
class Signal:
    trade_id: str
    coin: str
    decision_ms: int
    side: int
    prob_entry: float
    stop_bp: float
    target_bp: float
    max_hold_ms: int
    exit_variant: int = 1
    order_type: str = "market"
    limit_price: float | None = None
    entry_stop_price: float | None = None
    expire_ms: int | None = None  # Exclusive.
    margin_fraction: float | None = None
    leverage: float | None = None
    pred_p10: float | None = None
    pred_p50: float | None = None
    pred_p90: float | None = None
    atr_bp: float | None = None
    atr_mult: float | None = None
    giveback_f: float | None = None
    q: float | None = None
    partial_fraction: float = 0.5
    exit_threshold: float | None = None
    flip: bool = False
    regime: str = ""
    expected_value_bp: float | None = None
    feature_evidence: str | None = None

    def validate(self):
        if not self.trade_id or not self.coin or self.side not in (-1, 1):
            raise ValueError("Signal requires ID, symbol, signed side")
        if not 0 <= self.decision_ms <= SEAL_MS or not 0 <= self.prob_entry <= 1:
            raise ValueError("Invalid signal clock/probability")
        if not (0 < self.stop_bp < math.inf and 0 < self.target_bp < math.inf and self.max_hold_ms > 0):
            raise ValueError("Stop, target, or holding period outside supported domain")
        if self.side==1 and self.stop_bp>=10000:
            raise ValueError("Long stop implies nonpositive trigger")
        if self.exit_variant not in range(1, 8) or self.order_type not in {"market","limit","stop"}:
            raise ValueError("Unknown exit variant or order type")
        if self.order_type == "limit" and not (self.limit_price and self.limit_price > 0):
            raise ValueError("Limit entry requires a price")
        if self.order_type == "stop" and not (self.entry_stop_price and self.entry_stop_price > 0):
            raise ValueError("Stop entry requires a trigger")
        if self.exit_variant == 3 and not (self.atr_bp and self.atr_bp > 0 and self.atr_mult in (1.5, 2, 3)):
            raise ValueError("ATR variant requires a past ATR and frozen multiple")
        if self.exit_variant == 4 and self.giveback_f not in (0.10, 0.15, 0.25, 0.35, 0.50):
            raise ValueError("Give-back variant requires a frozen fraction")
        if self.exit_variant == 5 and not (self.pred_p50 and self.pred_p50 > 0 and self.q in (0.6, 0.75, 0.9)):
            raise ValueError("Limit target requires a positive median excursion and frozen q")
        width=self.pred_p50*self.q if self.exit_variant==5 else self.target_bp
        if not math.isfinite(width) or (self.side==-1 and width>=10000):
            raise ValueError("Target implies a nonfinite or nonpositive price")
        if self.exit_variant == 6 and not (self.exit_threshold is not None and 0 <= self.exit_threshold <= 1):
            raise ValueError("Learned exit threshold required")
        if self.exit_variant == 2 and self.partial_fraction != 0.5:
            raise ValueError("Unregistered partial fraction")
        if self.margin_fraction is not None and not 0.01 <= self.margin_fraction <= 0.5:
            raise ValueError("Margin allocation outside 1–50 percent")
        if self.leverage is not None and not 2 <= self.leverage <= 50:
            raise ValueError("Leverage outside 2–50x")


@dataclass(slots=True)
class Position:
    signal: Signal
    ts: int
    raw: float
    entry: float
    kind: str
    size: float
    qty: float
    leverage: float
    entry_fee: float
    stop: float
    target: float
    peak: float
    fees: float
    funding: float = 0.0
    gross: float = 0.0
    slippage: float = 0.0
    liquidated_margin: float = 0.0
    mark_path_unresolved: bool = False
    had_mark: bool = False
    partial: bool = False
    intrabar: bool = False
    legs: list = field(default_factory=list)
    funding_legs: list = field(default_factory=list)
    funding_order_unresolved: bool = False

    @property
    def margin(self):
        return self.qty * self.entry / self.leverage

    @property
    def liq(self):
        side = self.signal.side
        return self.entry * (1 - side/self.leverage) / (1 - side*MAINTENANCE)


class Portfolio:
    """Supply closed information only. Bars for all coins opening at a time go in one step."""
    def __init__(self, initial_equity, ticks, sim_commit, *, queue_fill_fraction=1.0,
                 queue_seed="brain", taker_only=False, monitor=None, keep_equity_curve=True):
        if not 0 < initial_equity < math.inf or not 0 <= queue_fill_fraction <= 1:
            raise ValueError("Invalid account or queue fraction")
        self.ticks = dict(ticks)
        if any(not 0 < t < math.inf for t in self.ticks.values()):
            raise ValueError("All instruments need positive exchange ticks")
        if monitor is not None and (len(monitor) != 3 or monitor[1] > monitor[0] or monitor[2] <= 0):
            raise ValueError("Monitor requires half threshold >= pause threshold, positive pause hours")
        self.wallet = float(initial_equity)
        self.sim_commit = sim_commit
        self.positions = {}
        self.by_coin = defaultdict(dict)
        self.orders = defaultdict(dict)
        self.seen_ids = set()
        self.prices = {}
        self.open_bars = {}
        self.ends = []
        self.funding_events = []
        self.last = {}
        self.trades = []
        self.counts = Counter()
        self.last_step = -1
        self.peak_equity = self.wallet
        self.max_drawdown = 0.0  # Fraction of the preceding peak.
        self.equity_curve = []
        self.keep_equity_curve = keep_equity_curve
        self.queue_fill_fraction = queue_fill_fraction
        self.queue_seed = str(queue_seed)
        self.taker_only = taker_only
        self.monitor = monitor
        self.recent = deque(maxlen=200)
        self.half_size = False
        self.pause_until = -1

    @property
    def equity(self):
        return self.wallet + sum(p.qty*p.signal.side*(self.prices[p.signal.coin]-p.entry)
                                 for p in self.positions.values())

    def _valuation(self, ts):
        value = self.equity
        self.peak_equity = max(self.peak_equity, value)
        self.max_drawdown = max(self.max_drawdown, 1 - value/self.peak_equity)
        if self.keep_equity_curve:
            if self.equity_curve and self.equity_curve[-1][0] == ts:
                self.equity_curve[-1] = (ts, value)
            elif not self.equity_curve or self.equity_curve[-1][1] != value:
                self.equity_curve.append((ts, value))

    def _queue(self, identifier, leg):
        if self.taker_only or self.queue_fill_fraction == 1:
            return True
        message = f"{self.queue_seed}|{identifier}|{leg}".encode()
        score = int.from_bytes(hashlib.sha256(message).digest()[:8], "big")
        return score < self.queue_fill_fraction * (1 << 64)

    def _entry_ref(self, sig, bar, at_open):
        lo, hi = (bar.open, bar.open) if at_open else (bar.low, bar.high)
        if sig.order_type == "market":
            return (bar.open, "market") if at_open else None
        if sig.order_type == "limit":
            if tick_cross(lo, hi, sig.side, sig.limit_price, self.ticks[sig.coin]):
                if self._queue(sig.trade_id, "entry"):
                    return sig.limit_price, "market" if self.taker_only else "limit"
            return None
        trigger = sig.entry_stop_price
        if (sig.side == 1 and hi >= trigger) or (sig.side == -1 and lo <= trigger):
            return (bar.open if at_open else trigger), "stop"
        return None

    def _open(self, sig, ref, kind, ts, intrabar):
        if ts < self.pause_until:
            self.counts["monitor_skipped"] += 1
            return
        frac = sig.margin_fraction if sig.margin_fraction is not None else .01 + .49*sig.prob_entry
        lev = sig.leverage if sig.leverage is not None else 2 + 48*sig.prob_entry
        if self.half_size:
            frac *= 0.5
        fee_rate = MAKER if kind == "limit" else TAKER
        free = self.wallet - sum(p.margin for p in self.positions.values())
        margin = min(max(0, free)/(1+lev*fee_rate), max(0, self.equity)*frac)
        if margin <= 0:
            self.counts["insufficient_margin"] += 1
            return
        side, tick = sig.side, self.ticks[sig.coin]
        entry = ref if kind == "limit" else ref*(1+side*SLIP)
        size = margin*lev/entry
        fee = size*entry*fee_rate
        stop = align(entry*(1-side*sig.stop_bp/10000), tick, -side)
        target_bp = sig.pred_p50*sig.q if sig.exit_variant == 5 else sig.target_bp
        target = align(entry*(1+side*target_bp/10000), tick, side)
        if stop <= 0 or target <= 0:
            self.counts["nonpositive_tick_barrier"]+=1
            return
        p = Position(sig, ts, ref, entry, kind, size, size, lev, fee, stop, target, entry, fee)
        p.intrabar = intrabar
        p.slippage = size*abs(entry-ref)
        self.wallet -= fee
        self.positions[sig.trade_id] = p
        self.by_coin[sig.coin][sig.trade_id] = p
        self.counts["entry_fills"] += 1

    def _exit(self, p, ref, kind, reason, ts, fraction=1.0):
        side = p.signal.side
        qty = p.qty if fraction == 1.0 else p.qty*fraction
        liquidation = reason == "LIQUIDATION"
        px = ref if kind == "limit" or liquidation else ref*(1-side*SLIP)
        fee = qty*px*(MAKER if kind == "limit" else TAKER)
        gross = qty*side*(px-p.entry)
        if liquidation:
            loss = qty*p.entry/p.leverage
            gross = -loss
            p.liquidated_margin += loss
        p.legs.append(dict(ts_ms=ts,raw=ref,price=px,qty=qty,fee=fee,kind=kind,reason=reason,
                           gross_cash=gross,stop_price=p.stop,tp_price=p.target))
        p.gross += gross
        p.fees += fee
        p.slippage += qty*abs(ref-px)
        p.qty -= qty
        self.wallet += gross-fee
        if fraction != 1.0:
            return
        del self.positions[p.signal.trade_id]
        del self.by_coin[p.signal.coin][p.signal.trade_id]
        self._record(p, reason, ts)

    def _record(self, p, reason, ts):
        sig = p.signal
        notion = p.size*p.entry
        bp = 10000/notion
        net = p.gross - p.fees - p.funding
        r = dict(trade_id=sig.trade_id,coin=sig.coin,side="LONG" if sig.side==1 else "SHORT",
                 decision_ts_utc=utc(sig.decision_ms),entry_ts_utc=utc(p.ts),exit_ts_utc=utc(ts),
                 decision_ms=sig.decision_ms,entry_ms=p.ts,exit_ms=ts,entry_price=p.entry,
                 exit_price=sum(x["qty"]*x["price"] for x in p.legs)/p.size,size=p.size,
                 leverage=p.leverage,fees_bp=p.fees*bp,funding_bp=p.funding*bp,
                 slippage_bp=p.slippage*bp,net_bp=net*bp,exit_reason=reason,
                 exit_variant=sig.exit_variant,order_type_entry=p.kind,order_type_exit=p.legs[-1]["kind"],
                 limit_price=sig.limit_price if sig.order_type=="limit" else (p.target if sig.exit_variant==5 else None),
                 stop_price=p.stop,tp_price=p.target,liquidated=bool(p.liquidated_margin),
                 prob_entry=sig.prob_entry,pred_p10=sig.pred_p10,pred_p50=sig.pred_p50,pred_p90=sig.pred_p90,
                 fill_rule_version=FILL_VERSION,sim_commit=self.sim_commit,regime=sig.regime,
                 entry_price_raw=p.raw,exit_price_raw=sum(x["qty"]*x["raw"] for x in p.legs)/p.size,
                 entry_fee_cash=p.entry_fee,fee_cash=p.fees,funding_cash=p.funding,pnl_cash=net,
                 margin=notion/p.leverage,liquidated_margin=p.liquidated_margin,exit_legs=p.legs,
                 funding_legs=p.funding_legs,mark_observed=p.had_mark,mark_path_unresolved=p.mark_path_unresolved,
                 maker_notional=(notion if p.kind=="limit" else 0)+sum(x["qty"]*x["price"] for x in p.legs if x["kind"]=="limit"),
                 turnover_notional=notion+sum(x["qty"]*x["price"] for x in p.legs))
        if p.funding_order_unresolved:
            r["funding_order_unresolved"]=True
        if sig.expected_value_bp is not None:
            r["expected_value_bp"]=sig.expected_value_bp
        if sig.feature_evidence is not None:
            r["feature_evidence"]=sig.feature_evidence
        self.trades.append(r)
        self.counts["completed"] += 1
        if self.monitor is not None:
            self.recent.append(r["net_bp"])
            if len(self.recent)==200:
                avg = sum(self.recent)/200
                self.half_size = avg < self.monitor[0]
                if avg < self.monitor[1]:
                    self.pause_until = max(self.pause_until, ts+int(self.monitor[2]*3600000))

    def _mark(self, p, adverse, ts, gap):
        if adverse is None:
            return False
        p.had_mark = True
        if p.signal.side*(adverse-p.liq) <= 0:
            self._exit(p,adverse if gap else p.liq,"liquidation","LIQUIDATION",ts)
            return True
        return False

    def _barriers(self, p, bar, at_open, adverse_only=False):
        lo,hi = (bar.open,bar.open) if at_open else (bar.low,bar.high)
        ts = bar.ts_ms if at_open else bar.end_ms
        s = p.signal
        side = s.side
        stop_hit = lo <= p.stop if side == 1 else hi >= p.stop
        if stop_hit:
            reason = "BREAKEVEN" if p.partial else ("TRAIL" if p.stop != self._initial_stop(p) else "STOP")
            self._exit(p,bar.open if at_open else p.stop,"stop",reason,ts)
            return
        if adverse_only:
            return
        hit = hi >= p.target if side==1 else lo <= p.target
        if s.exit_variant == 5:
            if tick_cross(lo,hi,-side,p.target,self.ticks[s.coin]) and self._queue(s.trade_id,"target"):
                self._exit(p,p.target,"market" if self.taker_only else "limit","LIMIT_TARGET",ts)
        elif hit and s.exit_variant in (1,2) and not p.partial:
            frac = s.partial_fraction if s.exit_variant==2 else 1.0
            self._exit(p,bar.open if at_open else p.target,"market","PARTIAL_TP" if frac<1 else "TP",ts,frac)
            if frac < 1:
                p.partial = True
                p.stop = align(p.entry,self.ticks[s.coin],-side)
                if not at_open and (lo <= p.stop if side==1 else hi >= p.stop):
                    self._exit(p,p.stop,"stop","BREAKEVEN",ts)

    def _initial_stop(self,p):
        s = p.signal
        return align(p.entry*(1-s.side*s.stop_bp/10000),self.ticks[s.coin],-s.side)

    def _trail(self, p, bar):
        s=p.signal
        if s.exit_variant not in (3,4):
            return
        favorable = bar.high if s.side==1 else bar.low
        if s.side*(favorable-p.peak)>0:
            p.peak=favorable
        if s.exit_variant==3:
            proposed = p.peak-s.side*p.entry*s.atr_bp*s.atr_mult/10000
        elif s.side*(p.peak-p.entry)>0:
            proposed = p.entry+(p.peak-p.entry)*(1-s.giveback_f)
        else:
            return
        proposed = align(proposed,self.ticks[s.coin],-s.side)
        if s.side*(proposed-p.stop)>0:
            p.stop=proposed

    def _apply_orders(self, coin, bar, at_open):
        ts = bar.ts_ms if at_open else bar.end_ms
        for key,(s,submitted_ms) in list(self.orders[coin].items()):
            if s.expire_ms is not None and ts >= s.expire_ms:
                del self.orders[coin][key]
                self.counts["expired"] += 1
                continue
            if submitted_ms > bar.ts_ms:
                continue
            fill = self._entry_ref(s,bar,at_open)
            if fill is None:
                continue
            # A flip is an atomic *market* change at an observable open.
            if s.flip:
                for p in list(self.by_coin[coin].values()):
                    if p.signal.side != s.side:
                        self._exit(p,bar.open,"market","FLIP",ts)
            del self.orders[coin][key]
            self._open(s,*fill,ts,not at_open)

    def _settle(self, coin, bar):
        self._apply_orders(coin,bar,False)
        for p in list(self.by_coin[coin].values()):
            entire_mark = (bar.mark_start_ms if bar.mark_start_ms is not None else bar.ts_ms) >= p.ts
            adverse = bar.mark_low if p.signal.side==1 else bar.mark_high
            if adverse is not None and entire_mark and not p.intrabar:
                if self._mark(p,adverse,bar.end_ms,False):
                    continue
            elif adverse is None or not entire_mark or p.intrabar:
                p.mark_path_unresolved = True
            if self._mark(p,bar.mark_close,bar.end_ms,True):
                continue
            self._barriers(p,bar,False,adverse_only=p.intrabar)
            if p.signal.trade_id in self.positions:
                if not p.intrabar:
                    self._trail(p,bar)
                p.intrabar = False
        self.prices[coin] = bar.mark_close if bar.mark_close is not None else bar.close
        self.last[coin] = bar

    def _advance(self, through):
        while self.ends or self.funding_events:
            end=min(self.ends[0][0] if self.ends else math.inf,
                    self.funding_events[0][0] if self.funding_events else math.inf)
            if end>through:
                break
            while self.funding_events and self.funding_events[0][0]==end:
                ts,coin,rate,mark=heapq.heappop(self.funding_events)
                self._fund(coin,ts,rate,mark,interior=True)
                self.prices[coin]=mark
            while self.ends and self.ends[0][0] == end:
                _,coin=heapq.heappop(self.ends)
                self._settle(coin,self.open_bars.pop(coin))
            self._valuation(end)

    def _fund(self,coin,ts,rate,mark,interior):
        self.counts["interior_funding_events" if interior else "boundary_funding_events"]+=1
        for p in self.by_coin[coin].values():
            charge=p.signal.side*p.qty*mark*rate
            p.funding+=charge
            p.funding_legs.append(dict(ts_ms=ts,rate=rate,mark=mark,qty=p.qty,cash=charge))
            p.funding_order_unresolved |= interior
            self.wallet-=charge

    def step(self, bars: Mapping[str,Bar], signals=(), funding=None, exit_prob=None, close_ids=None):
        if not bars:
            raise ValueError("Each step requires at least one bar")
        ts = next(iter(bars.values())).ts_ms
        if ts <= self.last_step:
            raise ValueError("Supply one increasing batch per time")
        for coin,bar in bars.items():
            bar.validate()
            if bar.ts_ms != ts or coin not in self.ticks:
                raise ValueError("Mixed timestamps or unknown instrument")
            if coin in self.open_bars and self.open_bars[coin].end_ms >= ts:
                raise ValueError("Overlapping trade bars")
        self._advance(ts-1)
        self.last_step=ts
        for coin,bar in bars.items():
            self.prices[coin]=bar.mark_open if bar.mark_open is not None else bar.open
        for coin,records in (funding or {}).items():
            if coin not in bars:
                raise ValueError("Supply the containing trade bar with each funding event")
            # A legacy pair is one boundary settlement. A list of triples embeds
            # exact settlement times without inventing tradable bars or quotes.
            if len(records)==2 and not isinstance(records[0],(tuple,list)):
                records=[(ts,*records)]
            times=set()
            for when,rate,mark in records:
                if when in times or not ts<=when<=bars[coin].end_ms:
                    raise ValueError("Duplicate or out-of-interval funding timestamp")
                if not math.isfinite(rate) or not 0 < mark < math.inf:
                    raise ValueError("Invalid funding value")
                times.add(when)
                if when==ts:
                    self._fund(coin,when,rate,mark,interior=False)
                else:
                    heapq.heappush(self.funding_events,(when,coin,rate,mark))
        self._valuation(ts)
        for sig in sorted(signals,key=lambda s:(s.coin,s.trade_id)):
            sig.validate()
            if sig.trade_id in self.seen_ids or sig.coin not in self.ticks or sig.decision_ms > ts:
                raise ValueError("Duplicate ID, unknown coin or unavailable decision")
            if sig.flip and sig.order_type != "market":
                raise ValueError("Flip requires a market order")
            if sig.order_type == "limit" and not math.isclose(sig.limit_price/self.ticks[sig.coin],
                round(sig.limit_price/self.ticks[sig.coin]),rel_tol=0,abs_tol=max(1e-8,4*math.ulp(sig.limit_price/self.ticks[sig.coin]))):
                raise ValueError("Limit entry is off tick")
            self.seen_ids.add(sig.trade_id)
            self.orders[sig.coin][sig.trade_id]=(sig,ts)
        for coin,bar in sorted(bars.items()):
            for key,p in list(self.by_coin[coin].items()):
                if self._mark(p,bar.mark_open,ts,True):
                    continue
                self._barriers(p,bar,True)
                if key not in self.positions:
                    continue
                reason=(close_ids or {}).get(key)
                if reason is None and ts-p.ts >= p.signal.max_hold_ms:
                    reason="TIME"
                if reason is None and p.signal.exit_variant==6:
                    probs=exit_prob or {}
                    probability=probs.get(key,probs.get((coin,p.signal.side)))
                    if probability is not None:
                        if not 0 <= probability <= 1:
                            raise ValueError("Invalid exit probability")
                        if probability >= p.signal.exit_threshold:
                            reason="LEARNED"
                if reason:
                    self._exit(p,bar.open,"market",reason,ts)
        for coin,bar in sorted(bars.items()):
            self._apply_orders(coin,bar,True)
            for p in list(self.by_coin[coin].values()):
                if p.ts == ts:
                    self._mark(p,bar.mark_open,ts,True)
            self.open_bars[coin]=bar
            heapq.heappush(self.ends,(bar.end_ms,coin))
        self._valuation(ts)

    def finish(self,coin=None,reason="SEAL"):
        """Finalize one coin or all after the last input; pass FOLD_END for earlier cuts."""
        if reason not in ("SEAL","FOLD_END","DATA_END"):
            raise ValueError("Explicit finish reason required")
        coins = [coin] if coin is not None else sorted(set(self.last)|set(self.open_bars))
        # Settle together in time order; never unlock a later bar before an earlier exit.
        ends = {c:(self.open_bars.get(c) or self.last[c]).end_ms for c in coins}
        for c in sorted(coins,key=lambda name:(ends[name],name)):
            self._advance(ends[c])
            b=self.last[c]
            if reason=="SEAL" and b.end_ms!=SEAL_MS:
                raise ValueError("SEAL exit requires final bar to actually reach research seal")
            for p in list(self.by_coin[c].values()):
                self._exit(p,b.close,"market",reason,b.end_ms)
            self.counts["unfilled_at_end"]+=len(self.orders[c])
            self.orders[c].clear()
            self._valuation(b.end_ms)
        return self.trades
