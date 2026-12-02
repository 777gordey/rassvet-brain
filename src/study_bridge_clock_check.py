"""Regression for physical integers and Arrow logical s/ms/us/ns timestamp footers."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sealed import GUARD,SEAL
from study_bridge_market import Market, matrix_funding, ms, year_bounds
from study_bridge_supplied import Supplied,_as_ms


class FixtureCache:
    @contextmanager
    def resolve(self,row):
        with Path(row["path"]).open("rb") as f:
            yield f


def producer_overlap(folder):
    a,b=year_bounds(2025)
    settlement=pd.DataFrame({"funding_ms":[a+500,a+61000,a+62400,a+3600003],"rate":[.0001,.0003,.0004,.0002]})
    close=pd.to_datetime([a,a+60000,a+120000,a+3600000,a+3660000,a+2*86400000],unit="ms",utc=True)
    base=pd.DataFrame(index=close)
    assert matrix_funding(base,settlement,2025)=="matrix_inputs_fallback_from_sealed_funding"
    np.testing.assert_allclose(base.funding_change,[np.nan,np.nan,.0001,.0001,-.0002,np.nan],equal_nan=True)
    np.testing.assert_allclose(base.funding_settlement,[0,.0001,.0007,0,.0002,0])
    initial=base.copy()
    assert matrix_funding(base,settlement.iloc[:1],2025)=="present_in_producer_minutes"
    pd.testing.assert_frame_equal(base,initial)
    column="F_1m__test__1"
    path=Path(folder)/"producer.parquet"
    clock=pd.to_datetime([a+60000,a+120000,a+180000,a+300000,b],unit="ms",utc=True)
    actual=pd.Series([1.,1.,np.nan,7.,7.],index=clock,name=column,dtype="float32")
    pq.write_table(pa.table({"timestamp":clock,column:actual.to_numpy()}),path,row_group_size=2)
    market=Market.__new__(Market)
    url="https://github.com/777gordey/rassvet-study/releases/download/events-v1-TEST/minutes_TEST_2025.parquet"
    market.work=Path(folder)
    market.study_minutes={("TEST",2025):dict(url=url,sha256="0"*64)}
    market.source_digests={}
    market.pkg=SimpleNamespace(features=SimpleNamespace(FIXED={"1m":60}))
    market.cache=FixtureCache()
    with patch("study_bridge_market.stream",return_value=path):
        guarded=market.provider("TEST",2025,b,b+1,[column])
        assert list(ms(guarded.index))==[b], "A preceding year's final economic minute was dropped"
        cut=market.provider("TEST",2025,a,a+120000,[column])
        assert list(ms(cut.index))==[a+60000]

    reader=Supplied.__new__(Supplied)
    reader.market=market
    reader.stats=dict(supplied_features_checked=0,supplied_feature_cells_different=0)
    reader.family={}
    reader.clock={}
    reader.rows=[dict(kind="features",timeframe="1m",path=path,start_ms=a,end_ms=b-1)]
    computed=pd.DataFrame({column:[1.,2.,3.,np.nan,7.]},index=clock,dtype="float32")
    # Supplied feature members use strict known-at sealing; the raw boundary
    # minute above belongs to the preceding economic year, so use four points here.
    feature_path=Path(folder)/"features.parquet"
    actual.iloc[:4].to_frame().rename_axis("timestamp").to_parquet(feature_path)
    reader.rows[0]["path"]=feature_path
    output=reader.overlay(computed.iloc[:4].copy(),"1m")
    np.testing.assert_equal(output[column].to_numpy(),actual.iloc[:4].to_numpy())
    stats=reader.diagnostics()
    assert stats["supplied_features_checked"]==4 and stats["supplied_feature_cells_different"]==3
    family=stats["discrepancy_top_families"][0]
    assert (family["own_missing"],family["supplied_missing"],family["both_finite"])==(1,1,1)
    assert family["previous_native_close_exact"]==1 and family["max_abs_delta"]==1.


def main():
    reader=Supplied.__new__(Supplied)
    reader.market=SimpleNamespace(cache=FixtureCache())
    lo,hi=1750845000000,1751327940000
    cases=0
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1],prefix="study_clock_test_") as folder:
        producer_overlap(folder)
        for unit,scale in (("s",.001),("ms",1),("us",1000),("ns",1_000_000)):
            for physical in (False,True):
                integers=[int(x*scale) for x in (lo,hi)]
                assert _as_ms(integers[0],unit)==lo
                col=pa.array(integers,type=pa.int64() if physical else pa.timestamp(unit,tz="UTC"))
                path=Path(folder)/f"{unit}_{physical}.parquet"
                pq.write_table(pa.table({"timestamp":col,"event_type":["cusum","turn"]}),path,row_group_size=1)
                row=dict(path=path,start_ms=lo,end_ms=hi,timestamp_unit=unit)
                observed=reader._read(row,lo,hi+1,"events")
                assert list(ms(observed.index))==[lo,hi],(unit,physical,observed.index)
                observed=reader._read(row,hi,hi+1,"events")
                assert list(ms(observed.index))==[hi]
                cases+=1
        assert GUARD["guard_blocked"]==0
        path=Path(folder)/"rejection.parquet"
        col=pa.array([(SEAL+1)*1_000_000],type=pa.timestamp("ns",tz="UTC"))
        pq.write_table(pa.table({"timestamp":col,"event_type":["turn"]}),path)
        try:
            reader._read(dict(path=path),SEAL-1000,SEAL+1,"events")
        except ValueError as exc:
            assert "sealed" in str(exc)
        else:
            raise AssertionError("A true post-seal timestamp was accepted")
        assert GUARD["guard_blocked"]==1
    print(f"PASS {cases} Arrow clock encodings, producer year boundary and causal cutoff, supplied values and discrepancy attribution, one intentional post-seal rejection.")


if __name__=="__main__":
    main()
