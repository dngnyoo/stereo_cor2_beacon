"""P6-B1: symmetric CACTus/SEEDS event agreement, component-local assignment."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

def match(a,b,tol,pa_tol):
    a=a.sort_values(["reference_time_utc","event_id"]).reset_index(drop=True)
    b=b.sort_values(["reference_time_utc","event_id"]).reset_index(drop=True)
    # Explicit seconds avoid pandas datetime resolution assumptions.
    at=a.reference_time_utc.astype("int64").to_numpy()
    bt=b.reference_time_utc.astype("int64").to_numpy()
    ap=a.cpa_deg.to_numpy(float); bp=b.cpa_deg.to_numpy(float)
    n,m=len(a),len(b)
    parent=list(range(n+m))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    rows=[]
    for i,t in enumerate(at):
        lo,hi=np.searchsorted(bt,[t-tol*60,t+tol*60],side="left")
        hi=np.searchsorted(bt,t+tol*60,side="right")
        for j in range(lo,hi):
            dp=abs((ap[i]-bp[j]+180)%360-180)
            if dp>pa_tol: continue
            dt=(bt[j]-t)/60
            parent[root(n+j)]=root(i)
            rows.append((i,j,float(dt),float(dp)))
    groups={}
    for k,(i,j,dt,dp) in enumerate(rows):
        groups.setdefault(root(i),[]).append(k)
    chosen=set()
    for indices in groups.values():
        aa=sorted({rows[k][0] for k in indices}); bb=sorted({rows[k][1] for k in indices})
        ai={v:i for i,v in enumerate(aa)}; bi={v:i for i,v in enumerate(bb)}
        w=np.zeros((len(aa),len(bb)))
        bonus=min(len(aa),len(bb))+1
        for k in indices:
            i,j,dt,dp=rows[k]
            w[ai[i],bi[j]]=bonus-(abs(dt)/tol+dp/pa_tol)/2
        rr,cc=linear_sum_assignment(-w)
        chosen.update((aa[i],bb[j]) for i,j in zip(rr,cc) if w[i,j]>0)
    out=[]
    for i,j,dt,dp in rows:
        x,y=a.iloc[i],b.iloc[j]
        out.append(dict(event_a=x.event_id,event_b=y.event_id,time_a=x.reference_time_utc,time_b=y.reference_time_utc,
            signed_delta_min=dt,pa_delta_deg=dp,matched=(i,j) in chosen))
    return a,b,out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--common",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    ep=a.common/"common_events_primary.csv"; dp=a.common/"daily_availability.csv"
    t=pd.read_csv(ep); d=pd.read_csv(dp)
    t=t[t.time_pa_evaluable & t.in_e12_period].copy()
    t.reference_time_utc=pd.to_datetime(t.reference_time_utc,utc=True).astype("datetime64[s, UTC]")
    common=d.cactus_monthly_status.eq("PARSED") & d.seeds_monthly_status.eq("PARSED") & d.seeds_images.gt(0)
    scopes={"common_reported_days":common,"regular_25_60":common & d.seeds_images.between(25,60),"other_positive_images":common & ~d.seeds_images.between(25,60)}
    summaries=[]; evidence=[]; denominators=[]
    for scope,mask in scopes.items():
        days=set(d.loc[mask,"date"])
        x=t[t.catalog.eq("CACTus") & t.reference_day.isin(days)]
        y=t[t.catalog.eq("SEEDS") & t.reference_day.isin(days)]
        # Preserve source event IDs and allow candidates spanning midnight only if both dates eligible.
        for tol,pa in [(120,30),(60,30),(240,30),(120,15),(120,45)]:
            aa,bb,rows=match(x,y,tol,pa)
            selected=[r for r in rows if r["matched"]]
            n=len(selected)
            if len({r["event_a"] for r in selected})!=n or len({r["event_b"] for r in selected})!=n: raise ValueError("Nonunique assignment")
            summaries.append(dict(scope=scope,tolerance_min=tol,max_pa_deg=pa,days=len(days),events_a=len(aa),events_b=len(bb),matched=n,
                unmatched_a=len(aa)-n,unmatched_b=len(bb)-n,
                matched_fraction_a=n/len(aa) if len(aa) else np.nan,matched_fraction_b=n/len(bb) if len(bb) else np.nan,
                agreement_dice=2*n/(len(aa)+len(bb)) if len(aa)+len(bb) else np.nan,
                median_abs_delta_min=np.median([abs(r["signed_delta_min"]) for r in selected]) if n else np.nan,
                median_pa_delta_deg=np.median([r["pa_delta_deg"] for r in selected]) if n else np.nan))
            if (tol,pa)==(120,30):
                evidence.extend(dict(scope=scope,**r) for r in rows)
                for side,table in [("a",aa),("b",bb)]:
                    matched={r["event_"+side] for r in selected}
                    denominators.extend(dict(scope=scope,side=side,event_id=r.event_id,reference_day=r.reference_day,matched=r.event_id in matched) for r in table.itertuples())
    a.out.mkdir(parents=True,exist_ok=False)
    result=pd.DataFrame(summaries)
    result.to_csv(a.out/"agreement_summary.csv",index=False)
    pd.DataFrame(evidence).to_csv(a.out/"baseline_candidates.csv",index=False)
    pd.DataFrame(denominators).to_csv(a.out/"baseline_event_status.csv",index=False)
    (a.out/"provenance.json").write_text(json.dumps({"inputs":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ep,dp)},"policy":"Both reference days must have parsed monthly sources and positive SEEDS image count. CACTus daily observation coverage unknown; not physical ground truth. No speed filter. Exact record deduplication only. Max cardinality then min normalized time/PA discrepancy."},indent=2)+"\n")
    print(result.round(5).to_string(index=False))
    print("P6-B1 COMPLETED",a.out)
if __name__=="__main__": main()
