"""Targets use future prices only in this module. Inputs are guarded upstream."""
import numpy as np
import pandas as pd


HORIZONS = (1, 5, 15, 60, 240)
LEVELS = (.1, .5, .9)
MAX_HORIZON_MS = max(HORIZONS) * 60_000
TARGETS = (
    "label_end_ms", "y_long", "y_short", "net_long_bp", "net_short_bp",
    "exit_long_y", "exit_short_y",
    *(f"{d}_bp_{h}m" for d in ("up", "down") for h in HORIZONS),
)


class RangeTree:
    """Block-free range extrema and first crossing queries on irregular OHLC bars."""

    def __init__(self, high, low):
        self.n = 1 << (len(high) - 1).bit_length()
        self.high = np.full(2 * self.n, -np.inf)
        self.low = np.full(2 * self.n, np.inf)
        self.high[self.n:self.n + len(high)] = high
        self.low[self.n:self.n + len(low)] = low
        level = self.n
        while level > 1:
            start = level // 2
            self.high[start:level] = np.maximum(self.high[level:2*level:2], self.high[level+1:2*level:2])
            self.low[start:level] = np.minimum(self.low[level:2*level:2], self.low[level+1:2*level:2])
            level = start

    def nodes(self, start, end):
        start += self.n
        end += self.n
        left, right = [], []
        while start < end:
            if start % 2:
                left.append(start)
                start += 1
            if end % 2:
                end -= 1
                right.append(end)
            start //= 2
            end //= 2
        return left + right[::-1]

    def first(self, nodes, price, high):
        values = self.high if high else self.low
        def reached(node):
            return values[node] >= price if high else values[node] <= price
        for node in nodes:
            if reached(node):
                while node < self.n:
                    node *= 2
                    if not reached(node):
                        node += 1
                return node - self.n
        return None


def build_targets(events,bars,funding=None,horizon=15,*,tick):
    """Single-coin targets. Use horizon='all' for C5's five registered label sets."""
    from model_barriers import build
    return build(events,bars,funding,horizon,tick,HORIZONS,TARGETS)


def reference_targets(events, bars, funding=None, horizon=15, *, tick):
    """For one coin; discard windows with a missing bar, partial horizon, or gap at entry.

    bars: ts_ms, span_ms, open, high, low, close. funding: ts_ms, rate, mark.
    A rate applies to positions held before its timestamp (entry excluded).
    """
    if events.coin.nunique() != 1 or (not bars.empty and not bars.ts_ms.is_monotonic_increasing):
        raise ValueError("one coin and ordered bars required")
    if horizon not in HORIZONS or not 0 < tick < np.inf:
        raise ValueError("registered horizon and positive exchange tick required")
    out = events.copy()
    targets = np.full((len(out), len(TARGETS)), np.nan)
    if bars.empty:
        out[list(TARGETS)] = targets
        return out
    ts = bars.ts_ms.to_numpy(np.int64)
    end = ts + bars.span_ms.to_numpy(np.int64)
    prices = bars[["open", "high", "low", "close"]].to_numpy(dtype=float)
    o, hi, lo, c = prices.T
    if (np.diff(ts) <= 0).any() or (end <= ts).any() or (end[:-1] > ts[1:]).any():
        raise ValueError("overlapping or unordered price bars")
    if not np.isfinite(prices).all() or (lo <= 0).any() or (lo > np.minimum(o,c)).any() or (hi < np.maximum(o,c)).any():
        raise ValueError("invalid label prices")
    gap = np.r_[0, np.cumsum(end[:-1] != ts[1:])]
    tree = RangeTree(hi, lo)
    if funding is None or funding.empty:
        ft, fp = np.array([], dtype=np.int64), np.zeros(1)
    else:
        f = funding.sort_values("ts_ms")
        if f.ts_ms.duplicated().any() or not np.isfinite(f[["rate","mark"]]).all().all():
            raise ValueError("duplicate or invalid funding")
        ft, fp = f.ts_ms.to_numpy(), np.r_[0, (f.rate * f.mark).cumsum()]
    d = out.decision_ms.to_numpy(np.int64)
    start = np.searchsorted(ts, d)
    ends = np.stack([np.searchsorted(end, d + h * 60_000) for h in HORIZONS], axis=1)
    for rowid, (when, i, stops, atr) in enumerate(zip(d, start, ends, out.atr_bp)):
        if i >= len(ts) or ts[i] != when or stops[-1] >= len(ts) or not np.isfinite(atr):
            continue
        if gap[i] != gap[stops[-1]] or any(end[j] != when + h * 60_000 for j,h in zip(stops,HORIZONS)):
            continue
        p = o[i]
        up, down = [], []
        for j in stops:
            nodes = tree.nodes(i, j+1)
            up.append(1e4 * (max(tree.high[n] for n in nodes) / p - 1))
            down.append(1e4 * (1 - min(tree.low[n] for n in nodes) / p))
        j = stops[HORIZONS.index(horizon)]
        nodes = tree.nodes(i, j+1)
        width = max(16., atr) * .0001
        nets = []
        for sign in (1,-1):
            entry = p * (1 + sign * .0002)
            upper = tick*np.ceil(np.nextafter(entry*(1+width)/tick,-np.inf))
            lower = tick*np.floor(np.nextafter(entry*(1-width)/tick,np.inf))
            hit_high = tree.first(nodes, upper, True)
            hit_low = tree.first(nodes, lower, False)
            stop_hit,target_hit = (hit_low,hit_high) if sign==1 else (hit_high,hit_low)
            if target_hit is not None and stop_hit==target_hit:
                # The open is observed before the range of that bar.
                if (o[target_hit]>=upper if sign==1 else o[target_hit]<=lower):
                    stop_hit=None
            if stop_hit is not None and (target_hit is None or stop_hit <= target_hit):
                k = stop_hit
                ref = min(o[k], lower) if sign == 1 else max(o[k], upper)
                exit_ms = ts[k] if ref==o[k] else end[k]-1
            elif target_hit is not None:
                k = target_hit
                ref = max(o[k],upper) if sign == 1 else min(o[k],lower)
                exit_ms = ts[k] if ref==o[k] else end[k]-1
            else:
                if j+1<len(ts) and ts[j+1]==end[j]:
                    ref,exit_ms=o[j+1],end[j]
                else:
                    ref,exit_ms=c[j],end[j]-1
            # Barrier labels use taker exits, including take-profit. The simulator
            # separately measures the maker-limit policy under the one-tick rule.
            exit_price = ref * (1 - sign * .0002)
            cash_funding = fp[ft.searchsorted(exit_ms,"right")] - fp[ft.searchsorted(when,"right")]
            net = sign * (exit_price-entry) - .0006 * (entry+exit_price) - sign * cash_funding
            nets.append(1e4 * net / entry)
        future = c[stops[0]]
        targets[rowid] = [end[stops[-1]], nets[0]>0,nets[1]>0,*nets, future<p, future>p,*up,*down]
    out[list(TARGETS)] = targets
    return out
