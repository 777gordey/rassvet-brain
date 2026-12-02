from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import data_transport as d
from sealed import SEAL

def main():
    coin="BTCUSDT";lo="2020-01-01";hi="2020-12-31"
    def url(m):
        return f"https://github.com/gordey1gog-a11y/rassvet-data/releases/download/data-v1-{coin}/{coin}_L1_{lo}_{hi}_12345_1_{m}_data.parquet"
    links=[url("202003"),url("202001")]
    marker=dict(status="OK",symbol=coin,layer="L1",asset_urls=links,sha256s=["a"*64,"b"*64])
    a,b=d._assets({"L1":marker},coin,"L1",2020,"data")
    assert a.end==pd.Timestamp("2020-03-01",tz="UTC")-pd.Timedelta(milliseconds=1)
    assert b.end==pd.Timestamp("2020-12-31T23:59:59.999Z")
    with TemporaryDirectory() as work:
        path=Path(work)/"data.parquet"
        def write(ts,symbol,x):
            pq.write_table(pa.table(dict(ts=ts,symbol=symbol,x=x)),path)
        @contextmanager
        def local(_asset):
            with pq.ParquetFile(path) as f:yield f
        ts=1580515200000
        for scale in [1,1000]:
            write([ts*scale]*3,[coin,coin,"OTHER"],[8,8,7])
            blocks=list(d._batches(a,opener=local))
            assert len(blocks)==1 and blocks[0].x.tolist()==[8] and blocks[0].index[0]==pd.Timestamp(ts,unit="ms",tz="UTC")
        for t,x in [([ts,ts],[8,9]),([SEAL+1],[8])]:
            write(t,[coin]*len(t),x)
            try:list(d._batches(a,opener=local))
            except ValueError:pass
            else:raise AssertionError("invalid input accepted")
    print("PASS signed year and sibling periods, two epoch encodings, exact symbol, identical duplicate, conflicting duplicate, post-seal refusal")
if __name__=="__main__":main()
