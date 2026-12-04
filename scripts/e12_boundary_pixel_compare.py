"""P5-G2b: RD-aligned family pixel masks and catalog comparison for boundary controls."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

KEYS=["start_time","end_time","start_file","end_file"]
TRACK=Path("stage_runs/03_05_tracking_association_gates/03_tracking/data/tables/live_observation_manifest.csv")
CAT=Path("stage_runs/08_catalog/08_catalog/data/tables")
CASES=[("c01",2013,"20131229","20140103","FAM_T4540","FAM_T08",37),
       ("c01",2013,"20131229","20140103","FAM_T4541","FAM_T09",38),
       ("c02",2022,"20221229","20230103","FAM_T5125","FAM_T01",39),
       ("c03",2024,"20241229","20250103","FAM_T4740","FAM_T01",35)]
EMPTY=np.zeros((256,256),dtype=bool)

def require(ok,msg):
    if not ok: raise ValueError(msg)

def manifest(run):
    m=pd.read_csv(run/TRACK)
    for k in KEYS[:2]: m[k]=pd.to_datetime(m[k],utc=True,format="mixed")
    require(np.array_equal(m.f_idx,np.arange(len(m))) and not m.duplicated(KEYS).any(),f"Invalid manifest {run}")
    return m

def family_mask(run,fid,n):
    archive=run/"stage_runs/07_segmentation/07_segmentation/data/arrays/family_pixel_masks.npz"
    require(archive.is_file(),f"Missing canonical family mask archive: {archive}")
    key="mask_"+fid
    with np.load(archive,allow_pickle=False) as z:
        require("__sparse_frame_mask_v1__" in z.files and z["__sparse_frame_mask_v1__"].item()==1,f"Expected sparse masks {run}")
        require(key+"__shape" in z.files,f"Missing family {fid}: {run}")
        shape,idx,frames=(z[key+s] for s in ("__shape","__indices","__frames"))
        require(tuple(shape)==(n,256,256) and idx.ndim==1 and idx.dtype.kind in "iu" and frames.dtype==np.bool_ and frames.shape==(len(idx),256,256) and np.all((idx>=0)&(idx<n)) and np.all(idx[1:]>idx[:-1]) and frames.any(axis=(1,2)).all(),f"Invalid sparse family {run} {fid}")
        return dict(zip(idx.tolist(),frames))

def check_catalog(mask,m,table,fid):
    rows=table[table.family_id.eq(fid)]
    require(len(rows)==1,f"Expected one full catalog row {fid}")
    r=rows.iloc[0]
    require(len(mask)==r.n_observed_frames and sum(int(v.sum()) for v in mask.values())==r.total_mask_pixels,f"Mask/catalog totals differ {fid}")
    return r

def time_scope(t,lo,hi):
    return t.end_time.ge(lo)&t.end_time.lt(hi)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--reconciled",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    require(not a.out.exists(),"Output exists")
    summaries=[]; frames=[]; metrics=[]
    for case,y,start,end,old,new,tid in CASES:
        lo=pd.Timestamp(start,tz="UTC"); hi=pd.Timestamp(end,tz="UTC")+pd.Timedelta(days=1)
        boundary=pd.Timestamp(f"{y+1}-01-01",tz="UTC")
        continuous_id=a.runs/f"e12_boundary_{case}_identity_001"
        cm=manifest(continuous_id)
        for method in ("identity","r1"):
            cr=a.runs/f"e12_boundary_{case}_{method}_001"
            cf=f"FAM_T{tid:02d}"
            cz=family_mask(cr,cf,len(cm))
            cc=check_catalog(cz,cm,pd.read_csv(cr/CAT/"cme_event_catalog.csv"),cf)
            reconciled=pd.read_csv(a.reconciled/f"{method}_catalog.csv")
            rr=reconciled[reconciled.reconciled_lineage_key.eq(f"BOUNDARY:{y}:{old}:{new}")]
            require(len(rr)==1,"Missing reconciled event")
            rr=rr.iloc[0]
            target=rr.reconciled_event_id
            local=[]
            annual_total=0; continuous_total=0
            for year,fid,left,right in ((y,old,lo,boundary),(y+1,new,boundary,hi)):
                ar=a.runs/f"e12_{year}_{method}_002"
                am=manifest(a.runs/f"e12_{year}_identity_002")
                az=family_mask(ar,fid,len(am))
                ac=check_catalog(az,am,pd.read_csv(ar/CAT/"cme_event_catalog.csv"),fid)
                annual_total+=sum(int(v.sum()) for i,v in az.items() if (year==y or am.end_time.iloc[i]>=boundary))
                j=am[time_scope(am,left,right)].merge(cm[time_scope(cm,left,right)],on=KEYS,suffixes=("_a","_c"),validate="one_to_one")
                require(len(j)==int(time_scope(am,left,right).sum())==int(time_scope(cm,left,right).sum()),f"RD coverage mismatch {case}")
                for r in j.itertuples(index=False):
                    x=az.get(r.f_idx_a,EMPTY); z=cz.get(r.f_idx_c,EMPTY)
                    nx,nz=int(x.sum()),int(z.sum())
                    if not nx and not nz: continue
                    inter=int(np.count_nonzero(x&z))
                    row=dict(case=case,method=method,reconciled_event_id=target,continuous_family=cf,timestamp=r.end_time,annual_pixels=nx,continuous_pixels=nz,intersection=inter,union=nx+nz-inter,iou=inter/(nx+nz-inter),exact=bool(np.array_equal(x,z)))
                    local.append(row)
            require(annual_total==rr.total_mask_pixels,f"Reconciled pixel total differs {target}")
            d=pd.DataFrame(local)
            require(len(d)>0,f"No mask support {target}")
            frames.extend(local)
            summaries.append(dict(case=case,method=method,reconciled_event_id=target,continuous_family=cf,union_frames=len(d),both_active=int(((d.annual_pixels>0)&(d.continuous_pixels>0)).sum()),annual_only_frames=int(((d.annual_pixels>0)&(d.continuous_pixels==0)).sum()),continuous_only_frames=int(((d.continuous_pixels>0)&(d.annual_pixels==0)).sum()),exact_frames=int(d.exact.sum()),mean_frame_iou=d.iou.mean(),window_pixel_iou=d.intersection.sum()/d.union.sum(),annual_window_pixels=int(d.annual_pixels.sum()),continuous_window_pixels=int(d.continuous_pixels.sum()),annual_full_pixels=int(rr.total_mask_pixels),continuous_full_pixels=int(cc.total_mask_pixels),annual_full_history_in_window=bool(d.annual_pixels.sum()==rr.total_mask_pixels),continuous_full_history_in_window=bool(d.continuous_pixels.sum()==cc.total_mask_pixels)))
            for col in ("cpa_deg","angular_width_deg","max_front_rsun","plane_of_sky_speed_km_s","speed_fit_r2","duration_min","n_observed_frames","total_mask_pixels"):
                v,w=float(rr[col]),float(cc[col]); delta=w-v
                if col=="cpa_deg": delta=(delta+180)%360-180
                metrics.append(dict(case=case,method=method,reconciled_event_id=target,continuous_family=cf,metric=col,annual_reconciled=v,continuous=w,continuous_minus_annual=delta,annual_speed_quality=rr.speed_quality,continuous_speed_quality=cc.speed_quality))
    a.out.mkdir(parents=True,exist_ok=False)
    for name,rows in (("pixel_summary",summaries),("pixel_frame_evidence",frames),("catalog_metric_comparison",metrics)):
        pd.DataFrame(rows).to_csv(a.out/f"{name}.csv",index=False)
    print("========== PIXEL MASK COMPARISON ==========")
    print(pd.DataFrame(summaries).round(5).to_string(index=False))
    print("========== CATALOG COMPARISON ==========")
    print(pd.DataFrame(metrics).round(5).to_string(index=False))
    print("P5-G2b COMPLETED",a.out)

if __name__=="__main__": main()
