from pathlib import Path
import csv
import gzip
import io
import json
from ranges import RangeCache
from sealed import guard
def quality(group,plan,tag,job,upload):
    cache=RangeCache("audit_cache",350_000_000)
    summaries=[];fail=[]
    dest=Path("result")/f"day_coverage_{job}.csv.gz"
    with gzip.open(dest,"wt",encoding="utf-8",newline="") as sink:
        out=csv.DictWriter(sink,fieldnames=("coin","day","bar_rows","mark_rows","one_minute_slots","gap_slots"))
        out.writeheader()
        for ref in group:
            guard(ref["start_ms"],ref["end_ms"])
            info=dict(coin=ref["coin"],year=ref["year"],days=0,bar_rows=0,mark_rows=0,slots=0,zero_days=0,
                      archives_verified=0,missing_archive_periods=0,missing_funding_periods=0)
            try:
                with cache.resolve(dict(ref,member="days.csv")) as f:
                    for r in csv.DictReader(io.TextIOWrapper(io.BufferedReader(f),encoding="utf-8")):
                        out.writerow(r)
                        info["days"]+=1;info["bar_rows"]+=int(r["bar_rows"]);info["mark_rows"]+=int(r["mark_rows"]);info["slots"]+=int(r["one_minute_slots"])
                        info["zero_days"]+=int(int(r["bar_rows"])==0)
                with cache.resolve(dict(ref,member="archives.csv")) as f:
                    for r in csv.DictReader(io.TextIOWrapper(io.BufferedReader(f),encoding="utf-8")):
                        if r["status"]=="OK" and r["sha256"]:info["archives_verified"]+=1
                        if r["status"]!="OK":
                            info["missing_archive_periods"]+=1
                            info["missing_funding_periods"]+=int("funding" in r["layer"])
                info["status"]="OK";info["missing_trade_slots"]=info["slots"]-info["bar_rows"]
                info["trade_rows_without_mark"]=info["bar_rows"]-info["mark_rows"]
                if info["bar_rows"]!=ref["rows"]:raise ValueError("archive rollup disagrees with price pack")
            except Exception as exc:
                info.update(status="FAILED",reason=str(exc)[:700])
            summaries.append(info)
    upload(tag,dest)
    return summaries
