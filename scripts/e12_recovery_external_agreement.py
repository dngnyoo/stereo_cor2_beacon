"""P6-C1: shared-day external agreement and paired Recovery lineage audit."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.e12_external_pair_agreement import match

PAIRS=[("CACTus","SEEDS"),("E12_IDENTITY","CACTus"),("E12_R1","CACTus"),("E12_IDENTITY","SEEDS"),("E12_R1","SEEDS")]
SETTINGS=[(120,30),(60,30),(240,30),(120,15),(120,45)]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--common",type=Path,required=True)
    p.add_argument("--reconciled",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    ep=a.common/"common_events_primary.csv"; dp=a.common/"daily_availability.csv"; lp=a.reconciled/"event_lineage_map.csv"
    t=pd.read_csv(ep,dtype={"pa_raw_deg":"string","pa_candidates_deg":"string"})
    d=pd.read_csv(dp); l=pd.read_csv(lp)
    ic,rc="reconciled_event_id_identity","reconciled_event_id_r1"
    if l.reconciled_lineage_key.duplicated().any() or l[ic].notna().sum()!=25416 or l[rc].notna().sum()!=25470 or l[ic].isna().sum()!=54 or l[rc].isna().any(): raise ValueError("Unexpected lineage map")
    for name,col in [("E12_IDENTITY",ic),("E12_R1",rc)]:
        if set(t.loc[t.catalog.eq(name),"event_id"])!=set(l[col].dropna()): raise ValueError("Lineage/catalog mismatch")
    t=t[t.time_pa_evaluable & t.in_e12_period].copy()
    t.reference_time_utc=pd.to_datetime(t.reference_time_utc,utc=True).astype("datetime64[s, UTC]")
    common=d.cactus_monthly_status.eq("PARSED") & d.seeds_monthly_status.eq("PARSED") & d.seeds_images.gt(0) & d.e12_rd_pairs.gt(0)
    scopes={"common_rd_days":common,"regular_25_60":common & d.seeds_images.between(25,60),"other_positive_images":common & ~d.seeds_images.between(25,60)}
    summaries=[]; evidence=[]; lineage=[]; transitions=[]; ref_transitions=[]
    for scope,mask in scopes.items():
        days=set(d.loc[mask,"date"])
        tables={k:t[t.catalog.eq(k)&t.reference_day.isin(days)] for k in ("CACTus","SEEDS","E12_IDENTITY","E12_R1")}
        for tol,pa in SETTINGS:
            maps={}
            for ca,cb in PAIRS:
                aa,bb,rows=match(tables[ca],tables[cb],tol,pa)
                selected=[r for r in rows if r["matched"]]
                n=len(selected)
                ma={r["event_a"]:r["event_b"] for r in selected}
                mb={r["event_b"]:r["event_a"] for r in selected}
                if len(ma)!=n or len(mb)!=n: raise ValueError("Nonunique assignment")
                maps[ca,cb]=(ma,mb)
                summaries.append(dict(scope=scope,catalog_a=ca,catalog_b=cb,tolerance_min=tol,max_pa_deg=pa,days=len(days),events_a=len(aa),events_b=len(bb),matched=n,unmatched_a=len(aa)-n,unmatched_b=len(bb)-n,matched_fraction_a=n/len(aa) if len(aa) else np.nan,matched_fraction_b=n/len(bb) if len(bb) else np.nan,agreement_dice=2*n/(len(aa)+len(bb)) if len(aa)+len(bb) else np.nan,median_abs_delta_min=np.median([abs(r["signed_delta_min"]) for r in selected]) if n else np.nan,median_pa_delta_deg=np.median([r["pa_delta_deg"] for r in selected]) if n else np.nan))
                if (tol,pa)==(120,30): evidence.extend(dict(scope=scope,catalog_a=ca,catalog_b=cb,**r) for r in rows)
            ie=set(tables["E12_IDENTITY"].event_id); re=set(tables["E12_R1"].event_id)
            for ref in ("CACTus","SEEDS"):
                im,ib=maps["E12_IDENTITY",ref]; rm,rb=maps["E12_R1",ref]
                z=l[["reconciled_lineage_key",ic,rc]].copy()
                z["identity_eligible"]=z[ic].isin(ie); z["r1_eligible"]=z[rc].isin(re)
                z["identity_match"]=z[ic].map(im); z["r1_match"]=z[rc].map(rm)
                both=z.identity_eligible & z.r1_eligible
                i=z.identity_match.notna(); r=z.r1_match.notna()
                z["transition"]=np.select([both&i&r&z.identity_match.eq(z.r1_match),both&i&r,both&~i&r,both&i&~r,both&~i&~r,z[ic].isna()&z.r1_eligible,z.identity_eligible&~z.r1_eligible,~z.identity_eligible&z.r1_eligible],["BOTH_SAME_REFERENCE","BOTH_DIFFERENT_REFERENCE","R1_GAINED","R1_LOST","NEITHER","R1_ONLY_LINEAGE","IDENTITY_ONLY_IN_SCOPE","R1_ONLY_IN_SCOPE"],default="OUTSIDE_SCOPE")
                z=z[z.transition.ne("OUTSIDE_SCOPE")]
                for k,g in z.groupby("transition"):
                    transitions.append(dict(scope=scope,reference=ref,tolerance_min=tol,max_pa_deg=pa,transition=k,lineages=len(g),identity_matched=int(g.identity_match.notna().sum()),r1_matched=int(g.r1_match.notna().sum())))
                if (tol,pa)==(120,30):
                    z.insert(0,"reference",ref); z.insert(0,"scope",scope); lineage.append(z)
                refs=tables[ref].event_id
                i_hit=refs.isin(ib); r_hit=refs.isin(rb)
                for label,sel in [("BOTH",i_hit&r_hit),("R1_GAINED",~i_hit&r_hit),("R1_LOST",i_hit&~r_hit),("NEITHER",~i_hit&~r_hit)]:
                    ref_transitions.append(dict(scope=scope,reference=ref,tolerance_min=tol,max_pa_deg=pa,transition=label,reference_events=int(sel.sum())))
    a.out.mkdir(parents=True,exist_ok=False)
    result=pd.DataFrame(summaries); tr=pd.DataFrame(transitions); rt=pd.DataFrame(ref_transitions)
    result.to_csv(a.out/"agreement_summary.csv",index=False)
    pd.DataFrame(evidence).to_csv(a.out/"baseline_candidates.csv",index=False)
    pd.concat(lineage,ignore_index=True).to_csv(a.out/"baseline_lineage_status.csv",index=False)
    tr.to_csv(a.out/"lineage_transition_summary.csv",index=False)
    rt.to_csv(a.out/"reference_transition_summary.csv",index=False)
    (a.out/"provenance.json").write_text(json.dumps({"inputs":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ep,dp,lp)},"policy":"Shared dates: both monthly sources parsed, SEEDS images >0, E12 RD >0. Event eligibility by each method's own reference day; paired transitions require both eligible. Assignment independent per catalog pair. No speed or width filters. Daily availability proxy, not verified simultaneous observing coverage."},indent=2)+"\n")
    print("BASELINE AGREEMENT")
    print(result.query("tolerance_min==120 and max_pa_deg==30").round(5).to_string(index=False))
    print("BASELINE LINEAGE TRANSITIONS")
    print(tr.query("tolerance_min==120 and max_pa_deg==30").to_string(index=False))
    print("BASELINE REFERENCE TRANSITIONS")
    print(rt.query("tolerance_min==120 and max_pa_deg==30").to_string(index=False))
    print("P6-C1 COMPLETED",a.out)
if __name__=="__main__": main()
