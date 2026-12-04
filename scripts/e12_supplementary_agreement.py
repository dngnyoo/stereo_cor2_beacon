"""P6-B2/C3: pair-specific time/PA agreement for MVCC and Gottingen."""
import argparse
import hashlib
import json
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scripts.e12_external_pair_agreement import match

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--common",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    ep=a.common/"common_events_primary.csv"; dp=a.common/"daily_availability.csv"; mp=a.common/"mvcc_monthly_original_fields.csv"
    t=pd.read_csv(ep,dtype={"pa_raw_deg":"string","pa_candidates_deg":"string"})
    d=pd.read_csv(dp); m=pd.read_csv(mp)
    # Use published event CPA only for CORSET records with valid angle and positive width.
    # A zero CPA is a valid north direction; a zero width is not valid geometry.
    m["cpa"]=pd.to_numeric(m.CPA,errors="coerce")
    m["width_num"]=pd.to_numeric(m.width,errors="coerce")
    v=m.measurement_status.eq("CORSET") & m.cpa.between(0,360) & m.width_num.gt(0) & m.width_num.le(360)
    z=m.loc[v].set_index("source_record_id")
    sel=t.catalog.eq("MVCC") & t.source_record_id.isin(z.index)
    t.loc[sel,"cpa_deg"]=t.loc[sel,"source_record_id"].map(z.cpa)%360
    t.loc[sel,"time_pa_evaluable"]=t.loc[sel,"reference_time_utc"].notna() & t.loc[sel,"in_e12_period"]
    print("MVCC CORSET rows:",int(m.measurement_status.eq("CORSET").sum()),"valid monthly geometry:",int(v.sum()),"time/PA eligible:",int((sel & t.time_pa_evaluable).sum()))
    t=t[t.time_pa_evaluable & t.in_e12_period].copy()
    t.reference_time_utc=pd.to_datetime(t.reference_time_utc,utc=True).astype("datetime64[s, UTC]")
    masks={"CACTus":d.cactus_monthly_status.eq("PARSED"),"SEEDS":d.seeds_monthly_status.eq("PARSED") & d.seeds_images.gt(0),"MVCC":d.mvcc_monthly_status.eq("PARSED"),"Gottingen":d.gottingen_export_scope,"E12_IDENTITY":d.e12_rd_pairs.gt(0),"E12_R1":d.e12_rd_pairs.gt(0)}
    pairs=[(x,y) for x,y in combinations(masks,2) if {"MVCC","Gottingen"} & {x,y}]
    # Restrict both E12 methods to identical day masks; pair-specific coverage otherwise.
    result=[]; evidence=[]
    for ca,cb in pairs:
        days=set(d.loc[masks[ca]&masks[cb],"date"])
        x=t[t.catalog.eq(ca)&t.reference_day.isin(days)]
        y=t[t.catalog.eq(cb)&t.reference_day.isin(days)]
        for tol,pa in [(120,30),(60,30),(240,30),(120,15),(120,45)]:
            aa,bb,rows=match(x,y,tol,pa)
            hits=[r for r in rows if r["matched"]]; n=len(hits)
            if len({r["event_a"] for r in hits})!=n or len({r["event_b"] for r in hits})!=n: raise ValueError("Nonunique assignment")
            result.append(dict(catalog_a=ca,catalog_b=cb,days=len(days),tolerance_min=tol,max_pa_deg=pa,events_a=len(aa),events_b=len(bb),matched=n,matched_fraction_a=n/len(aa) if len(aa) else np.nan,matched_fraction_b=n/len(bb) if len(bb) else np.nan,agreement_dice=2*n/(len(aa)+len(bb)) if len(aa)+len(bb) else np.nan,median_abs_delta_min=np.median([abs(r["signed_delta_min"]) for r in hits]) if n else np.nan,median_pa_delta_deg=np.median([r["pa_delta_deg"] for r in hits]) if n else np.nan))
            if (tol,pa)==(120,30): evidence.extend(dict(catalog_a=ca,catalog_b=cb,**r) for r in rows)
    a.out.mkdir(parents=True,exist_ok=False)
    q=pd.DataFrame(result)
    q.to_csv(a.out/"agreement_summary.csv",index=False)
    pd.DataFrame(evidence).to_csv(a.out/"baseline_candidates.csv",index=False)
    m.assign(monthly_geometry_eligible=v).to_csv(a.out/"mvcc_geometry_audit.csv",index=False)
    (a.out/"provenance.json").write_text(json.dumps({"inputs":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ep,dp,mp)},"policy":"Pair-specific reference-day overlap; MVCC CORSET only, valid monthly CPA and width; Gottingen strict single PA selected-event export; monthly coverage not daily observing proof. Dice descriptive, not detection accuracy. MVCC published event CPA definition: DOI 10.3847/1538-4357/aa67f0. Monthly field mapping assumed from source schema; no speed comparison."},indent=2)+"\n")
    print(q.query("tolerance_min==120 and max_pa_deg==30").round(5).to_string(index=False))
    print("P6-B2/C3 COMPLETED",a.out)
if __name__=="__main__": main()
