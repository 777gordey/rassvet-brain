from decimal import Decimal
from functools import reduce
from math import gcd
from pathlib import Path
import tempfile
import numpy as np
import pyarrow.parquet as pq
from assets import unpack_bars
from sealed import guard
def tick_probe(coin,price):
    guard(price["start_ms"],price["end_ms"])
    with tempfile.TemporaryDirectory() as work:
        folder=unpack_bars(price,work,parts=("bars.parquet",))
        guard(price["start_ms"],price["end_ms"])
        data=next(pq.ParquetFile(folder/"bars.parquet").iter_batches(batch_size=60,columns=["ts_ms","open","high","low","close"])).to_pandas()
        if len(data)<2:raise ValueError("insufficient historic grid observations: "+coin)
        values=sorted(set(Decimal(str(v)) for c in ("open","low","high","close") for v in data[c].values))
        scale=max(-v.normalize().as_tuple().exponent for v in values)
        unit=Decimal(10)**(-scale)
        iv=[int(v/unit) for v in values]
        grid=reduce(gcd,(b-a for a,b in zip(iv,iv[1:])),0)
        if grid<=0:raise ValueError("single-valued first hour: "+coin)
        return dict(coin=coin,status="OK",tick=float(unit*grid),method="observed price increment GCD over first 60 available 1m bars; exchange filter history unverified",
                    grid_available_ms=int(data.ts_ms.max())+60_000,first_observed_ms=int(data.ts_ms.min()),distinct_prices=len(values))
