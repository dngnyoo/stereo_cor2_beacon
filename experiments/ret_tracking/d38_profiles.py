"""Reconstruct and archive every evaluated radial corridor without replaying tracking."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments.ret_tracking.d33_inputs import d29,load,records
from experiments.ret_tracking.d33_model import distance,frames_witness
from experiments.ret_tracking.d38_relative import native_corridors
from experiments.ret_tracking.run_d31 import frame_at
from experiments.ret_tracking.run_d38 import ARCHIVE,INPUTS


def run(root):
    for day in d29.DAYS:
        d,r,_,_,_=load(day,"B2-100")
        archived=records(ARCHIVE/day/"fitting/models.jsonl.gz")
        for name,label in INPUTS.items():
            loc=root/day/name
            if not loc.is_dir():
                continue
            fits=[a["model"] for a in archived if a["mode"]==label]
            df=pd.read_csv(loc/"maximum_relative_candidates.csv")
            archive={}
            index=[]
            for i,frame in df.groupby("frame"):
                _,_,_,f=frame_at(d,i,fits[i])
                prof=[native_corridors(w) for w in frames_witness(f,d.pa)]
                for item in frame.itertuples():
                    angle=int(np.argmin(abs(distance(d.pa,item.old_angular))))
                    key=f"i{i}_g{item.component}_pa{angle}"
                    row=prof[item.component][angle]
                    if key not in archive:
                        archive[key]=row
                    np.testing.assert_allclose(row.max(),item.e_max,rtol=1e-12,atol=1e-12)
                    index.append(dict(frame=i,pair=item.pair,mode=item.mode,track=item.track,
                        component=item.component,angle=d.pa[angle],profile=key))
            pd.DataFrame(index).to_csv(loc/"radial_profile_index.csv",index=False)
            np.savez_compressed(loc/"full_radial_profiles.npz",radius=r,**archive)


if __name__=="__main__":
    run(Path(sys.argv[1]))
