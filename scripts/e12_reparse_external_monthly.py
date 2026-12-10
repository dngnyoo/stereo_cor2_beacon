"""Reparse archived E12 monthly sources without modifying acquisition records."""
import argparse
import hashlib
from pathlib import Path
import pandas as pd
from scripts.e12_fetch_external_monthly import validate
from cme_pipeline.stages.validation.parse_cactus_monthly import parse_monthly as cactus
from cme_pipeline.stages.validation.parse_seeds_monthly import parse_monthly as seeds
import json
import calendar
from cme_pipeline.stages.validation.parse_mvcc import daily_events

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    inventory=[]; tables={}; duplicates=[]
    for name in ("cactus","seeds","mvcc"):
        df=pd.read_csv(a.root/"reports"/name/"monthly_inventory.csv",dtype={"month":str})
        parts=[]
        for r in df.to_dict("records"):
            old=r["status"]; r["acquisition_status"]=old
            if pd.notna(r.get("sha256")):
                path=Path(r["path"]); b=path.read_bytes()
                if hashlib.sha256(b).hexdigest()!=r["sha256"]: raise ValueError(f"Source hash mismatch {path}")
                status,n=validate(name,r["asset"],b,r["month"])
                r.update(status=status,event_count=n)
                if status=="PARSED":
                    month=r["month"]
                    if name=="cactus": t=cactus(b.decode("utf-8-sig"),month)
                    elif name=="seeds": t=seeds(b.decode("utf-8-sig"))
                    else:
                        y,m=int(month[:4]),int(month[4:])
                        payload=json.loads(b)
                        t=pd.DataFrame([v for d in range(1,calendar.monthrange(y,m)[1]+1) for v in daily_events(payload,f"{month}{d:02d}")])
                    t["source_month"]=month
                    t["source_row_ordinal"]=range(1,len(t)+1)
                    t["source_sha256"]=r["sha256"]
                    parts.append(t)
            inventory.append(r)
        t=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()
        if len(t):
            if name=="seeds":
                keys=["timestamp_utc","observation_count","pa_deg","angular_width_deg","speed_km_s","auxiliary_raw"]
            elif name=="cactus":
                keys=["event_type","onset_utc","liftoff_duration_hours","cpa_deg","angular_width_deg","median_speed_km_s","speed_std_km_s","min_speed_km_s","max_speed_km_s","halo_flag"]
            else: keys=["catalog_event_id"]
            t["exact_key_duplicate"]=t.duplicated(keys,keep=False)
            t["duplicate_after_first"]=t.duplicated(keys,keep="first")
            t["source_record_id"]=[f"{name}:{m}:{i}" for m,i in zip(t.source_month,t.source_row_ordinal)]
            duplicates.append(dict(catalog=name,raw_rows=len(t),duplicate_group_rows=int(t.exact_key_duplicate.sum()),duplicate_after_first=int(t.duplicate_after_first.sum()),distinct_keys=int((~t.duplicate_after_first).sum())))
        tables[name]=t
    inv=pd.DataFrame(inventory)
    a.out.mkdir(parents=True,exist_ok=False)
    inv.to_csv(a.out/"reparsed_inventory.csv",index=False)
    for name,t in tables.items(): t.to_csv(a.out/f"{name}_raw_rows.csv",index=False)
    pd.DataFrame(duplicates).to_csv(a.out/"duplicate_summary.csv",index=False)
    print(inv.groupby(["catalog","asset","status"]).size().to_string())
    print(pd.DataFrame(duplicates).to_string(index=False))
    s=tables["seeds"]
    if len(s):
        print("SEEDS speed quantiles (raw rows):",s.speed_km_s.quantile([0,.01,.5,.9,.95,.99,1]).to_dict())
        print("SEEDS asterisk auxiliary rows:",int(s.auxiliary_raw.str.startswith("*").sum()))
        print("SEEDS repeated event ID rows:",int(s.event_id.duplicated(keep=False).sum()))
    print("P6-A REPARSE COMPLETED",a.out)
if __name__=="__main__": main()
