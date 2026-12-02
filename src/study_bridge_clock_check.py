"""Regression for physical integers and Arrow logical s/ms/us/ns timestamp footers."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import tempfile
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sealed import GUARD,SEAL
from study_bridge_market import ms
from study_bridge_supplied import Supplied,_as_ms


class FixtureCache:
    @contextmanager
    def resolve(self,row):
        with Path(row["path"]).open("rb") as f:
            yield f


def main():
    reader=Supplied.__new__(Supplied)
    reader.market=SimpleNamespace(cache=FixtureCache())
    lo,hi=1750845000000,1751327940000
    cases=0
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1],prefix="study_clock_test_") as folder:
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
    print(f"PASS {cases} Arrow clock encodings; zero pre-seal rejects, one intentional post-seal rejection.")


if __name__=="__main__":
    main()
