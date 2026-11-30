import argparse
from zipfile import ZipFile
import numpy as np
import pandas as pd
from PIL import Image
from experiments.ret_tracking.run_d6_angular_gaussian_tracking import OUT,DAYS,D2I,METHODS
from experiments.ret_tracking.run_d2i_patch_ownership import ROOT,DETECTION
parser=argparse.ArgumentParser()
parser.add_argument("--run-id",required=True)
root=OUT/parser.parse_args().run_id
archive_events=[]
for day,n in zip(DAYS,(63,138,138)):
    d=root/day
    h=pd.read_csv(d/"angular_tracking_history.csv")
    detected=np.load(ROOT/DETECTION[day]/"patch_state_p04.npy",mmap_mode="r")==1
    frames=np.load(d/"angular_profiles.npy",mmap_mode="r")
    assert len(frames)==n
    for p in d.glob("*_owners.npy"):
        method=p.name[:4]
        owner=np.load(p,mmap_mode="r")
        assert owner.shape==detected.shape and not np.any((owner>0)&~detected)
        for i,mask in enumerate(owner):
            allowed=h[(h.frame==i)&(h.method==method)&h.observed].track_id
            assert set(np.unique(mask))<={0,*allowed}
    v=d/"visualizations"
    for tag,count in ([("all_frames",n),("Pairs33-44",12)] if day=="20101212" else [("all_frames",n)]):
        with ZipFile(v/f"{tag}.zip") as z:
            assert len(z.namelist())==count and z.testzip() is None
        with Image.open(v/f"{tag}.gif") as im:
            assert im.n_frames==count
    events=pd.read_csv(D2I/"tables"/f"{day}_events.csv.gz")
    events["date"]=day
    events["method"]="B2"
    events["reason"]="Archive does not distinguish radial vs missed termination"
    archive_events.append(events)
    print(f"{day}: 8 owner arrays observed-only and detected-only; visuals verified")
pd.concat(archive_events,ignore_index=True).to_csv(root/"B2_archived_lifecycle_events.csv",index=False)
