"""Check both historical DATA-reader exceptions on checksummed, sealed inputs."""
import importlib
from contextlib import contextmanager
from pathlib import Path
import tempfile
from assets import package_at
import data_transport as transport

def run(unit,plan):
    coin,year,expected=unit["coin"],unit["year"],unit["error"]
    markers=plan["layer_markers"][coin]
    with tempfile.TemporaryDirectory() as work:
        package_at(plan["study_sha"],Path(work))
        original=importlib.import_module("study_layers")
        for layer in ("L1","L2","L4","L3"):
            if layer not in markers:continue
            freq="1m" if layer=="L3" else "data"
            old={x.digest:x for x in original._assets(markers,coin,layer,year,freq)}
            for asset in transport._assets(markers,coin,layer,year,freq):
                if asset.digest not in old:continue
                with transport._opened(asset) as f:
                    @contextmanager
                    def opened(_asset):
                        yield f
                    old_open=original._opened
                    original._opened=opened
                    try:
                        try:
                            for _ in original._batches(old[asset.digest]):pass
                        except ValueError as exc:
                            if str(exc)!=expected:continue
                        else:continue
                    finally:
                        original._opened=old_open
                    total=0;first=None;last=None
                    for block in transport._batches(asset,opener=opened):
                        total+=len(block)
                        a,b=block.index[0],block.index[-1]
                        if last is not None and a<=last:raise ValueError("unreconciled overlapping observations")
                        if first is None:first=a
                        last=b
                        if a<asset.first or b>asset.end:raise ValueError("decoded data outside verified source")
                    if total==0:raise ValueError("test source produced zero verified rows")
                    return dict(status="OK",kind="transport_probe",original_error=expected,coin=coin,year=year,
                        corrected_rows=total,first=str(first),last=str(last),sha256=asset.digest,
                        input_url=asset.url,study_sha=plan["study_sha"],other_contract_rows_excluded=transport.COUNTS.get("other_contract_rows_excluded",0),
                        duplicate_rows_collapsed=transport.COUNTS.get("identical_source_rows_collapsed",0))
    raise ValueError("Could not reproduce expected error on that symbol-year")
