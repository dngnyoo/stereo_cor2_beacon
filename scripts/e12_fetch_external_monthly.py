"""E12 P6-A: resumable monthly source acquisition, separate from legacy data."""
import argparse
import calendar
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError
import pandas as pd
from cme_pipeline.stages.validation.fetch_cactus_monthly import month_url as cactus_url
from cme_pipeline.stages.validation.fetch_seeds_monthly import month_url as seeds_url, FILES
from cme_pipeline.stages.validation.fetch_mvcc import MONTHLY
from cme_pipeline.stages.validation.parse_cactus_monthly import parse_monthly as cactus_parse
from cme_pipeline.stages.validation.parse_seeds_monthly import parse_monthly as seeds_parse
from cme_pipeline.stages.validation.parse_mvcc import daily_events

def digest(b): return hashlib.sha256(b).hexdigest()
def now(): return datetime.now(timezone.utc).isoformat()
def write_json(p,d):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(d,indent=2)+"\n")
    tmp.replace(p)
def validate(name,asset,b,month):
    if not b.strip(): return "EMPTY_RESPONSE",None
    if b.lstrip().lower().startswith((b"<html",b"<!doctype",b"<?xml")):
        return "MARKUP_RESPONSE",None
    try:
        if name=="cactus":
            t=cactus_parse(b.decode("utf-8-sig"),month)
            return "PARSED",len(t[t.event_type=="CME"])
        if name=="seeds" and asset=="monthly.txt":
            t=seeds_parse(b.decode("utf-8-sig"))
            if not t.timestamp_utc.str.startswith(month[:4]+"-"+month[4:]).all():
                raise ValueError("Month mismatch")
            return "PARSED",len(t)
        if name=="mvcc":
            payload=json.loads(b)
            y,m=int(month[:4]),int(month[4:])
            rows=[r for d in range(1,calendar.monthrange(y,m)[1]+1)
                    for r in daily_events(payload,f"{month}{d:02d}")]
            return "PARSED",len(rows)
        return "RAW_UNVERIFIED",None
    except Exception as e:
        return "PARSE_ERROR: "+str(e),None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--catalog",choices=["cactus","seeds","mvcc"],required=True)
    p.add_argument("--start",default="200701")
    p.add_argument("--end",default="202611")
    p.add_argument("--delay",type=float,default=.5)
    p.add_argument("--timeout",type=float,default=30)
    p.add_argument("--retry-failed",action="store_true")
    a=p.parse_args()
    name=a.catalog
    report=a.out/"reports"/name
    report.mkdir(parents=True,exist_ok=True)
    rows=[]
    for period in pd.period_range(a.start,a.end,freq="M"):
        month=period.strftime("%Y%m")
        date=month+"01"
        if name=="mvcc" and not "200703"<=month<="201409":
            rows.append(dict(catalog=name,month=month,asset="monthly.json",status="OUTSIDE_EXISTING_PARSER_COVERAGE"))
            continue
        rel=Path(month) if name=="mvcc" else Path(month[:4])/month[4:]
        assets=("cmecat.txt",) if name=="cactus" else FILES if name=="seeds" else ("monthly.json",)
        for asset in assets:
            dst=a.out/name/"raw"/rel/asset
            old=a.legacy/name/"raw"/rel/asset
            record=report/f"{month}_{asset}.json"
            url=cactus_url(date) if name=="cactus" else seeds_url(date,asset) if name=="seeds" else MONTHLY
            body=urlencode({"yearMonth":month[:4]+"-"+month[4:]}).encode() if name=="mvcc" else None
            if record.exists():
                r=json.loads(record.read_text())
                if dst.exists():
                    if digest(dst.read_bytes())!=r.get("sha256"): raise ValueError(f"Changed raw file: {dst}")
                    rows.append(r); continue
                if r.get("sha256"): raise ValueError(f"Missing recorded raw file: {dst}")
                if not a.retry_failed: rows.append(r); continue
            if dst.exists(): raise ValueError(f"Unrecorded raw file: {dst}")
            r=dict(catalog=name,month=month,asset=asset,requested_url=url,recorded_at_utc=now(),source="legacy" if old.is_file() else "remote")
            if body: r["post_yearMonth"]=month[:4]+"-"+month[4:]
            try:
                if old.is_file():
                    b=old.read_bytes(); r["legacy_path"]=str(old)
                else:
                    try:
                        with urlopen(Request(url,data=body,headers={"User-Agent":"StereoCOR2-E12-research/1.0"}),timeout=a.timeout) as response:
                            b=response.read(25*1024*1024+1)
                            r["resolved_url"]=response.geturl()
                            r["http_status"]=response.status
                    finally: time.sleep(a.delay)
                if len(b)>25*1024*1024: raise ValueError("Oversized response")
                status,n=validate(name,asset,b,month)
                dst.parent.mkdir(parents=True,exist_ok=True)
                with dst.open("xb") as f: f.write(b)
                r.update(status=status,event_count=n,sha256=digest(b),bytes=len(b),path=str(dst))
            except HTTPError as e:
                r.update(status=f"HTTP_{e.code}",error=str(e))
            except Exception as e:
                if dst.exists(): raise
                r.update(status="ACQUISITION_ERROR",error=str(e))
            write_json(record,r)
            rows.append(r)
            print(month,asset,r["status"],r.get("event_count"),flush=True)
    t=pd.DataFrame(rows)
    dest=report/"monthly_inventory.csv"
    tmp=dest.with_suffix(".tmp")
    t.to_csv(tmp,index=False); tmp.replace(dest)
    print(t.groupby(["asset","status"]).size().to_string())
    print("P6-A MONTHLY INVENTORY",dest)
if __name__=="__main__": main()
