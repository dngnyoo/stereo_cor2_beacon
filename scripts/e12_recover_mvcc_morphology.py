"""Acquire missing MVCC morphology using explicit monthly txtFile, not guessed dataPath."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import quote
from cme_pipeline.stages.validation.fetch_mvcc import BASE
from cme_pipeline.stages.validation.fetch_seeds_monthly import fetch_asset
from cme_pipeline.stages.validation.parse_mvcc import safe_name
from scripts.e12_fetch_external_details import atomic
import pandas as pd

SCOPE="20070101_20261128"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--external",type=Path,required=True)
    p.add_argument("--details",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    base=a.details/"mvcc"
    pp=base/f"plan_{SCOPE}.csv"; ip=base/f"inventory_{SCOPE}.csv"
    sp=a.external/"normalized_audit_001/mvcc_raw_rows.csv"
    plan=pd.read_csv(pp,dtype={"date":str})
    inv=pd.read_csv(ip,dtype={"date":str})
    src=pd.read_csv(sp,low_memory=False).set_index("source_record_id")
    bad=plan[plan.kind.eq("INVALID_SOURCE_FOLDER")]
    if len(bad)!=19 or len(inv)!=3490: raise ValueError("Unexpected frozen inventory")
    a.out.mkdir(parents=True,exist_ok=True)
    provenance={str(p):sha(p) for p in (pp,ip,sp)}
    prov=a.out/"inputs.json"
    if prov.exists() and json.loads(prov.read_text())!=provenance: raise ValueError("Inputs changed")
    atomic(prov,(json.dumps(provenance,indent=2)+"\n").encode())
    inv["path"]=[str(base/"raw"/r.date/r.asset) for r in inv.itertuples()]
    keys=set(zip(inv.date,inv.asset))
    extra=[]; links=[]
    for r in bad.itertuples():
        row=src.loc[r.source_record_id]
        asset=safe_name(row.txtFile); day=r.date
        if str(row.date).replace("-","")!=day or row.measurement_status!="CORSET": raise ValueError("Source mismatch")
        links.append(dict(source_record_id=r.source_record_id,date=day,asset=asset,kind="morphology"))
        if (day,asset) in keys: continue
        keys.add((day,asset))
        path=a.out/"raw"/day/asset
        meta=a.out/"reports"/day/(asset+".json")
        url=BASE+"/indivFiles/"+quote(asset)
        if meta.exists():
            rec=json.loads(meta.read_text())
            if rec["url"]!=url: raise ValueError("URL mismatch")
            if rec["status"]=="RAW_ACQUIRED" and sha(path)!=rec["sha256"]: raise ValueError("Hash mismatch")
        else:
            rec=dict(date=day,asset=asset,kind="morphology",url=url,path=str(path),status="",sha256=None,bytes=0)
            try:
                blob,resolved=fetch_asset(url,timeout=30)
                atomic(path,blob)
                rec.update(status="RAW_ACQUIRED",sha256=sha(path),bytes=len(blob),resolved_url=resolved)
            except Exception as exc: rec.update(status="RECOVERY_FAILED",error=str(exc))
            atomic(meta,(json.dumps(rec,indent=2)+"\n").encode())
            time.sleep(.5)
        extra.append(rec)
        print(day,asset,rec["status"],flush=True)
    q=pd.concat([inv,pd.DataFrame(extra)],ignore_index=True)
    plan=pd.concat([plan,pd.DataFrame(links)],ignore_index=True)
    if q.duplicated(["date","asset"]).any(): raise ValueError("Duplicate asset")
    atomic(a.out/f"inventory_{SCOPE}.csv",q.to_csv(index=False).encode())
    atomic(a.out/f"plan_{SCOPE}.csv",plan.to_csv(index=False).encode())
    print("Additional assets",len(extra),"new links",len(links))
    if extra: print(pd.DataFrame(extra).status.value_counts().to_string())
    print("MVCC MORPHOLOGY RECOVERY COMPLETED")
if __name__=="__main__": main()
