"""P6-D1: resumable per-asset acquisition from frozen monthly event lists."""
import argparse
import hashlib
import json
import time
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request,urlopen
from urllib.error import HTTPError
import pandas as pd
from cme_pipeline.stages.validation.fetch_seeds_monthly import month_url
from cme_pipeline.stages.validation.fetch_mvcc import BASE
from cme_pipeline.stages.validation.parse_mvcc import safe_name,detail_id

def sha(b): return hashlib.sha256(b).hexdigest()
def atomic(path,b):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_bytes(b); tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--external",type=Path,required=True)
    p.add_argument("--legacy",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--catalog",choices=["seeds","mvcc"],required=True)
    p.add_argument("--start",default="20070101")
    p.add_argument("--end",default="20261128")
    p.add_argument("--delay",type=float,default=0.5)
    p.add_argument("--timeout",type=float,default=30)
    p.add_argument("--retry-failed",action="store_true")
    a=p.parse_args()
    if a.delay<0.5 or a.timeout<=0: p.error("delay must be >=0.5 and timeout positive")
    audit=a.external/"normalized_audit_001"
    src=audit/f"{a.catalog}_raw_rows.csv"
    x=pd.read_csv(src,low_memory=False)
    jobs={}; links=[]
    def job(row,day,name,url,legacy,kind):
        key=(day,name)
        val=(url,legacy,kind)
        if key in jobs and jobs[key]!=val: raise ValueError(f"Conflicting source asset {key}")
        jobs[key]=val
        links.append(dict(source_record_id=row["source_record_id"],date=day,asset=name,kind=kind))
    for row in x.to_dict("records"):
        if a.catalog=="seeds":
            stamp=pd.Timestamp(row["timestamp_utc"]); day=stamp.strftime("%Y%m%d")
        else: day=str(row["date"]).replace("-","")
        if not a.start<=day<=a.end: continue
        if a.catalog=="seeds":
            name=f"{day}.{stamp:%H%M%S}.w{int(row['angular_width_deg']):03d}.v{int(round(row['speed_km_s'])):04d}.p{int(row['pa_deg']):03d}.txt"
            url=month_url(day,"monthly.txt").rsplit("/",1)[0]+"/"+quote(name)
            job(row,day,name,url,a.legacy/"seeds/details"/day/name,"detail")
        elif row["measurement_status"]=="CORSET":
            ident=detail_id(row); folder=PurePosixPath(str(row["dataPath"]))
            if folder.parts!=("A",day[:4],day[4:6],day[2:],ident):
                links.append(dict(source_record_id=row["source_record_id"],date=day,asset="",kind="INVALID_SOURCE_FOLDER"))
                continue
            txt=safe_name(row["txtFile"])
            for name,url,kind in [(txt,BASE+"/indivFiles/"+quote(txt),"morphology")]+[(ident+s,BASE+"/"+str(folder)+"/"+quote(ident+s),k) for s,k in [(".corset.ht","edges"),(".info","info")]]:
                job(row,day,name,url,a.legacy/"mvcc/raw"/day[:6]/name,kind)
    dest=a.out/a.catalog
    dest.mkdir(parents=True,exist_ok=True)
    scope=f"{a.start}_{a.end}"
    manifest=dest/f"plan_{scope}.csv"
    plan=pd.DataFrame(links).to_csv(index=False).encode()
    if manifest.exists() and manifest.read_bytes()!=plan: raise ValueError("Plan changed")
    atomic(manifest,plan)
    print("PLANNED",a.catalog,len(jobs),"unique assets",len(links),"source links",flush=True)
    results=[]; consecutive=0
    for i,((day,name),(url,legacy,kind)) in enumerate(sorted(jobs.items()),1):
        raw=dest/"raw"/day/name
        meta=dest/"reports"/day/(name+".json")
        if meta.exists():
            old=json.loads(meta.read_text())
            if old["url"]!=url: raise ValueError("URL changed")
            if raw.exists():
                if sha(raw.read_bytes())!=old["sha256"]: raise ValueError(f"Hash mismatch {raw}")
                results.append(old); continue
            if not a.retry_failed: results.append(old); continue
        if raw.exists(): raise ValueError(f"Unrecorded raw asset {raw}")
        r=dict(date=day,asset=name,kind=kind,url=url,path=str(raw),status="",sha256=None,bytes=0)
        network=False
        try:
            if legacy.is_file():
                b=legacy.read_bytes(); r.update(origin="legacy",legacy_path=str(legacy))
            else:
                network=True; r["origin"]="network"
                with urlopen(Request(url,headers={"User-Agent":"StereoCOR2 research catalog client"}),timeout=a.timeout) as response:
                    b=response.read(25*1024*1024+1); r["resolved_url"]=response.geturl()
                if len(b)>25*1024*1024: raise ValueError("Response exceeds limit")
            r.update(sha256=sha(b),bytes=len(b))
            preview=b.lstrip().lower()
            r["status"]="EMPTY_RESPONSE" if not preview else "MARKUP_RESPONSE" if preview.startswith((b"<html",b"<!doctype",b"<?xml")) else "RAW_ACQUIRED"
            atomic(raw,b)
        except HTTPError as exc: r.update(status=f"HTTP_{exc.code}",error=str(exc))
        except Exception as exc: r.update(status="ACQUISITION_ERROR",error=str(exc))
        atomic(meta,(json.dumps(r,indent=2)+"\n").encode())
        results.append(r)
        if network: time.sleep(a.delay)
        consecutive=consecutive+1 if r["status"] in ("ACQUISITION_ERROR","HTTP_429","HTTP_503","HTTP_403") else 0
        if i%100==0 or consecutive>=10: print(i,len(jobs),r["status"],flush=True)
        if consecutive>=10:
            print("STOPPED: repeated service/network errors; resume after diagnosis",flush=True)
            break
    q=pd.DataFrame(results)
    atomic(dest/f"inventory_{scope}.csv",q.to_csv(index=False).encode())
    print(q.status.value_counts().to_string() if len(q) else "No assets")
    print("P6-D1", "COMPLETED" if len(results)==len(jobs) else "PARTIAL",len(results),len(jobs),flush=True)
if __name__=="__main__": main()
