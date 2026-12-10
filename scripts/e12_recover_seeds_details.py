"""Recover SEEDS capped-speed detail names without changing the original archive."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import quote
import pandas as pd
from cme_pipeline.stages.validation.fetch_seeds_monthly import month_url,fetch_asset
from scripts.e12_fetch_external_details import atomic

SCOPE="20070101_20261128"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--details",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--delay",type=float,default=.5)
    p.add_argument("--timeout",type=float,default=30)
    a=p.parse_args()
    if a.delay<.5 or a.timeout<=0: p.error("delay >= .5 and positive timeout required")
    base=a.details/"seeds"
    ip=base/f"inventory_{SCOPE}.csv"; pp=base/f"plan_{SCOPE}.csv"
    inv=pd.read_csv(ip,dtype={"date":str},low_memory=False)
    plan=pd.read_csv(pp,dtype={"date":str})
    if len(inv)!=45987 or inv.duplicated(["date","asset"]).any(): raise ValueError("Unexpected original inventory")
    bad=inv.status.eq("HTTP_404")
    if not inv.loc[bad,"asset"].str.contains(r"\.v\d{5,}\.").all(): raise ValueError("Unclassified 404")
    inv["original_asset"]=inv.asset
    inv.loc[bad,"asset"]=inv.loc[bad,"asset"].str.replace(r"\.v\d{5,}\.",".v9999.",regex=True)
    plan=plan.rename(columns={"asset":"original_asset"}).merge(inv[["date","original_asset","asset"]],on=["date","original_asset"],validate="many_to_one")
    if plan.source_record_id.duplicated().any(): raise ValueError("Duplicate monthly source link")
    a.out.mkdir(parents=True,exist_ok=True)
    provenance=dict(input_inventory_sha256=sha(ip),input_plan_sha256=sha(pp),policy="Cap filename speed only; retain original source links; never overwrite original archive.")
    prov=a.out/"recovery_inputs.json"
    if prov.exists() and json.loads(prov.read_text())!=provenance: raise ValueError("Recovery inputs changed")
    atomic(prov,(json.dumps(provenance,indent=2)+"\n").encode())
    atomic(a.out/f"plan_{SCOPE}.csv",plan.to_csv(index=False).encode())
    output=[]; jobs=[]
    for (day,asset),g in inv.groupby(["date","asset"],sort=True):
        ok=g[g.status.eq("RAW_ACQUIRED")]
        if len(ok):
            if len(ok)!=1: raise ValueError("Multiple original acquired files at same key")
            row=ok.iloc[0].to_dict()
            row["path"]=str(base/"raw"/day/asset)
            output.append(row)
        else: jobs.append((day,asset))
    print("Original requests:",len(inv),"corrected unique assets:",len(output)+len(jobs),"new requests:",len(jobs),flush=True)
    for i,(day,asset) in enumerate(jobs,1):
        path=a.out/"raw"/day/asset; meta=a.out/"reports"/day/(asset+".json")
        url=month_url(day,"monthly.txt").rsplit("/",1)[0]+"/"+quote(asset)
        if meta.exists():
            row=json.loads(meta.read_text())
            if row["url"]!=url: raise ValueError("URL mismatch")
            if row["status"]=="RAW_ACQUIRED" and (not path.is_file() or sha(path)!=row["sha256"]): raise ValueError("Recovered file missing or changed")
        else:
            row=dict(date=day,asset=asset,kind="detail",url=url,path=str(path),status="",sha256=None,bytes=0)
            try:
                blob,resolved=fetch_asset(url,timeout=a.timeout)
                atomic(path,blob)
                row.update(status="RAW_ACQUIRED",sha256=sha(path),bytes=len(blob),resolved_url=resolved)
            except Exception as exc:
                row.update(status="RECOVERY_FAILED",error=str(exc))
            atomic(meta,(json.dumps(row,indent=2)+"\n").encode())
            time.sleep(a.delay)
        output.append(row)
        if i%100==0: print(i,len(jobs),row["status"],flush=True)
    q=pd.DataFrame(output)
    if q.duplicated(["date","asset"]).any() or set(zip(q.date,q.asset))!=set(zip(plan.date,plan.asset)): raise ValueError("Corrected inventory/plan mismatch")
    atomic(a.out/f"inventory_{SCOPE}.csv",q.to_csv(index=False).encode())
    print(q.status.value_counts().to_string())
    print("P6 SEEDS RECOVERY COMPLETED",a.out,flush=True)
if __name__=="__main__": main()
