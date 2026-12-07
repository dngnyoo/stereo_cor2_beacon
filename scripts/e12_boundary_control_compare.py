"""P5-G2a: compare annual and continuous controls on identical RD observations."""
import argparse
from pathlib import Path
from cme_pipeline.core.stage_lineage import StageArtifacts
from collections import defaultdict
import numpy as np
import pandas as pd

KEYS=["start_time","end_time","start_file","end_file"]
CASES=[("c01",2013,"20131229","20140103",[("FAM_T4540","FAM_T08"),("FAM_T4541","FAM_T09")]),("c02",2022,"20221229","20230103",[("FAM_T5125","FAM_T01")]),("c03",2024,"20241229","20250103",[("FAM_T4740","FAM_T01")])]
def load(run):
    artifacts=StageArtifacts(run,"tracking")
    m=pd.read_csv(artifacts.historical_tracking_path("tracking_observation_manifest"))
    for k in KEYS[:2]: m[k]=pd.to_datetime(m[k],utc=True,format="mixed")
    own=np.load(artifacts.path("track_ownership"),mmap_mode="r",allow_pickle=False)
    act=np.load(artifacts.historical_tracking_path("tracking_input_activation"),mmap_mode="r",allow_pickle=False)
    if own.shape!=act.shape or own.shape!=(len(m),64,64) or not np.array_equal(m.f_idx,np.arange(len(m))) or m.duplicated(KEYS).any():
        raise ValueError(f"Invalid alignment {run}")
    return m,own,act
def iou(x,z):
    union=np.count_nonzero(x|z)
    return np.count_nonzero(x&z)/union if union else np.nan
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    frames=[]; targets=[]; coverage=[]
    for case,y,start,end,links in CASES:
        lo=pd.Timestamp(start,tz="UTC"); hi=pd.Timestamp(end,tz="UTC")+pd.Timedelta(days=1)
        boundary=pd.Timestamp(f"{y+1}-01-01",tz="UTC")
        cm,co,ca=load(a.runs/f"e12_boundary_{case}_identity_001")
        stats=[defaultdict(lambda: [0,0]) for _ in links]
        totals=[0]*len(links); ct=defaultdict(int)
        for year in (y,y+1):
            am,ao,aa=load(a.runs/f"e12_{year}_identity_002")
            left,right=(lo,boundary) if year==y else (boundary,hi)
            am=am[am.end_time.ge(left)&am.end_time.lt(right)]
            sub=cm[cm.end_time.ge(left)&cm.end_time.lt(right)]
            j=am.merge(sub,on=KEYS,suffixes=("_a","_c"),validate="one_to_one")
            coverage.append(dict(case=case,year=year,annual_pairs=len(am),continuous_pairs=len(sub),common_pairs=len(j)))
            if len(j)!=len(am) or len(j)!=len(sub): raise ValueError(f"RD pair mismatch {case} {year}")
            for r in j.itertuples(index=False):
                x=ao[r.f_idx_a]; z=co[r.f_idx_c]
                u=aa[r.f_idx_a].astype(bool); v=ca[r.f_idx_c].astype(bool)
                frames.append(dict(case=case,year=year,timestamp=r.end_time,activation_equal=bool(np.array_equal(u,v)),activation_iou=iou(u,v),owned_union_equal=bool(np.array_equal(x>0,z>0)),owned_union_iou=iou(x>0,z>0),annual_usable=r.usable_detection_a,continuous_usable=r.usable_detection_c))
                ids,counts=np.unique(z[z>0],return_counts=True)
                for t,n in zip(ids,counts): ct[int(t)]+=int(n)
                for k,link in enumerate(links):
                    tid=int(link[0 if year==y else 1].removeprefix("FAM_T"))
                    mask=x==tid; totals[k]+=int(mask.sum())
                    ids,counts=np.unique(z[mask & (z>0)],return_counts=True)
                    for t,n in zip(ids,counts):
                        stats[k][int(t)][0]+=int(n); stats[k][int(t)][1]+=1
        for k,link in enumerate(links):
            for t,(inter,nframes) in sorted(stats[k].items(),key=lambda item:-item[1][0]):
                targets.append(dict(case=case,prev_family=link[0],next_family=link[1],continuous_track=t,intersection=inter,overlap_frames=nframes,annual_patches=totals[k],continuous_patches=ct[t],window_iou=inter/(totals[k]+ct[t]-inter),annual_containment=inter/totals[k],continuous_containment=inter/ct[t]))
            if not stats[k]: targets.append(dict(case=case,prev_family=link[0],next_family=link[1],continuous_track=None,intersection=0,overlap_frames=0,annual_patches=totals[k]))
    f=pd.DataFrame(frames); t=pd.DataFrame(targets); c=pd.DataFrame(coverage)
    summary=f.groupby(["case","year"]).agg(pairs=("timestamp","size"),activation_exact=("activation_equal","sum"),activation_mean_iou=("activation_iou","mean"),ownership_union_exact=("owned_union_equal","sum"),ownership_union_mean_iou=("owned_union_iou","mean")).reset_index()
    a.out.mkdir(parents=True,exist_ok=False)
    for name,table in [("rd_coverage",c),("frame_comparison",f),("stage_summary",summary),("target_ownership",t)]: table.to_csv(a.out/f"{name}.csv",index=False)
    print(c.to_string(index=False)); print(summary.round(5).to_string(index=False)); print(t.round(5).to_string(index=False))
    print("P5-G2a COMPLETED",a.out)
if __name__=="__main__": main()
