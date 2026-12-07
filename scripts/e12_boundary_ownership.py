"""P5-F2: recovery-independent boundary ownership evidence. No merges."""
import argparse
import ast
import json
from pathlib import Path
from cme_pipeline.core.stage_lineage import StageArtifacts
from collections import defaultdict
import numpy as np
import pandas as pd


def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def load_run(root,year):
    base=root/f"e12_{year}_identity_002"
    tracking=StageArtifacts(base,"tracking")
    gates=StageArtifacts(base,"gates")
    m=pd.read_csv(tracking.historical_tracking_path("tracking_observation_manifest"))
    a=np.load(tracking.path("track_ownership"),mmap_mode="r",allow_pickle=False)
    g=pd.read_csv(gates.path("gate_decisions"))
    require(a.shape==(len(m),64,64) and a.dtype.kind in "iu",f"Invalid ownership shape {year}")
    require(np.array_equal(m.f_idx.to_numpy(),np.arange(len(m))),f"Unexpected f_idx {year}")
    require(m.pair_index.is_unique and g.family_id.is_unique,f"Duplicate manifest/family key {year}")
    for c in ("start_time","end_time"):
        m[c]=pd.to_datetime(m[c],utc=True,format="mixed")
    keys=["start_time","end_time","start_file","end_file"]
    require(not m.duplicated(keys).any(),f"Duplicate RD identity {year}")
    mapping={}
    for r in g.itertuples(index=False):
        ids=ast.literal_eval(str(r.member_track_ids))
        for t in ids:
            require(t not in mapping and int(t)>0,f"Ambiguous membership {year} {t}")
            mapping[int(t)]=str(r.family_id)
    return m,a,g.set_index("family_id"),mapping

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--union",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    require(not a.out.exists(),"Output exists; choose new directory")
    catalogs={m:pd.read_csv(a.union/f"{m}_catalog.csv") for m in ("identity","r1")}
    require(all(not t.duplicated(["run_year","family_id"]).any() for t in catalogs.values()),"Ambiguous catalog family")
    records=[]; coverage=[]; frame_rows=[]
    keys=["start_time","end_time","start_file","end_file"]
    for y in range(2007,2026):
        ma,aa,ga,ta=load_run(a.runs,y)
        mb,ab,gb,tb=load_run(a.runs,y+1)
        boundary=pd.Timestamp(f"{y+1}-01-01",tz="UTC")
        start=boundary-pd.Timedelta(days=2)
        sa=ma[ma.end_time.ge(start)&ma.end_time.lt(boundary)]
        sb=mb[mb.end_time.ge(start)&mb.end_time.lt(boundary)]
        joined=sa.merge(sb,on=keys,suffixes=("_a","_b"),validate="one_to_one")
        coverage.append(dict(boundary_year=y+1,prev_pairs=len(sa),next_pairs=len(sb),common_pairs=len(joined)))
        totals_a=defaultdict(int); totals_b=defaultdict(int); hits=defaultdict(list)
        for r in joined.itertuples(index=False):
            x=aa[r.f_idx_a]; z=ab[r.f_idx_b]
            def counts(arr,mapping):
                labels,n=np.unique(arr[arr>0],return_counts=True)
                d=defaultdict(int)
                for t,c in zip(labels,n):
                    require(int(t) in mapping,f"Unmapped track {y} {t}")
                    d[mapping[int(t)]]+=int(c)
                return d
            ca=counts(x,ta); cb=counts(z,tb)
            for f,n in ca.items(): totals_a[f]+=n
            for f,n in cb.items(): totals_b[f]+=n
            both=(x>0)&(z>0)
            if not both.any(): continue
            pairs,n=np.unique(np.stack([x[both],z[both]],axis=1),axis=0,return_counts=True)
            inter=defaultdict(int)
            for (t,u),c in zip(pairs,n): inter[ta[int(t)],tb[int(u)]]+=int(c)
            for (f,g),i in inter.items():
                na,nb=ca[f],cb[g]
                row=dict(boundary_year=y+1,prev_family=f,next_family=g,timestamp=r.end_time,intersection=i,prev_patches=na,next_patches=nb,iou=i/(na+nb-i),prev_containment=i/na,next_containment=i/nb,exact=(i==na==nb))
                hits[f,g].append(row); frame_rows.append(row)
        local=[]
        for (f,g),rows in hits.items():
            d=pd.DataFrame(rows); inter=int(d.intersection.sum())
            rec=dict(boundary_year=y+1,prev_family=f,next_family=g,overlap_frames=len(d),exact_frames=int(d.exact.sum()),median_iou=float(d.iou.median()),median_prev_containment=float(d.prev_containment.median()),median_next_containment=float(d.next_containment.median()),intersection=inter,window_prev_patches=totals_a[f],window_next_patches=totals_b[g],window_iou=inter/(totals_a[f]+totals_b[g]-inter),prev_gate=ga.loc[f,"status"],next_gate=gb.loc[g,"status"])
            for method,t in catalogs.items():
                for side,year,fid in (("prev",y,f),("next",y+1,g)):
                    s=t.loc[t.run_year.eq(year)&t.family_id.eq(fid),"global_event_id"]
                    rec[f"{method}_{side}_id"]=s.iloc[0] if len(s) else ""
            local.append(rec)
        if local:
            d=pd.DataFrame(local)
            # Reciprocal unique maximum intersection across ALL tracked families.
            for side,other in (("prev_family","next_family"),("next_family","prev_family")):
                maxv=d.groupby(side).intersection.transform("max")
                top=d.intersection.eq(maxv)
                n=top.groupby(d[side]).transform("sum")
                d[side+"_unique_best"]=top & n.eq(1)
            d["reciprocal_unique_best"]=d.prev_family_unique_best & d.next_family_unique_best
            records.extend(d.to_dict("records"))
    out=pd.DataFrame(records)
    require(len(out)>0,"No overlapping ownership candidates")
    # Diagnostic only: retain every catalog-linked overlap, including one frame.
    linked=out[(out.identity_prev_id.ne("")|out.r1_prev_id.ne("")) & (out.identity_next_id.ne("")|out.r1_next_id.ne(""))].copy()
    a.out.mkdir(parents=True,exist_ok=False)
    out.to_csv(a.out/"all_ownership_overlaps.csv",index=False)
    linked.to_csv(a.out/"catalog_linked_overlaps.csv",index=False)
    pd.DataFrame(frame_rows).to_csv(a.out/"ownership_frame_evidence.csv",index=False)
    pd.DataFrame(coverage).to_csv(a.out/"rd_overlap_coverage.csv",index=False)
    print("========== RD OVERLAP COVERAGE ==========")
    print(pd.DataFrame(coverage).to_string(index=False))
    print("========== CATALOG-LINKED OWNERSHIP OVERLAPS ==========")
    cols=["boundary_year","prev_family","next_family","overlap_frames","exact_frames","median_iou","window_iou","reciprocal_unique_best","identity_prev_id","identity_next_id","r1_prev_id","r1_next_id"]
    print(linked[cols].round(4).to_string(index=False))
    print(json.dumps(dict(all_overlaps=len(out),catalog_linked=len(linked),reciprocal=int(linked.reciprocal_unique_best.sum()),policy="diagnostic only; no automatic merges"),indent=2))
    print("P5-F2 COMPLETED",a.out)

if __name__=="__main__":
    main()
