"""Measure downstream survival of reference-case patches from frozen D2-I ownership."""
import numpy as np
import pandas as pd

from experiments.ret_tracking.run_e1_pipeline_catalog_validation import METHODS, OUT

CASES = {
    ("20101212","pilot01"): {"reference_outer":(range(33,45),(7,8)), "reference_trailing":(range(33,45),(9,))},
    ("20240503","matrix01"): {"broad_cme_window":(range(100,107),()), "streamer_window":(range(100,107),())},
    ("20240510","matrix02"): {"slow_ne_and_distant_case_window":(range(129,137),())},
}


def measure():
    all_rows=[]
    for (day,attempt),cases in CASES.items():
        root=OUT/attempt/day
        obs=pd.read_csv(root/"observation_manifest.csv")
        reference=np.load(root/"B1/owners.npy",mmap_mode="r")
        for name,(pairs,tids) in cases.items():
            for b in METHODS:
                own=np.load(root/b/"owners.npy",mmap_mode="r")
                off=np.load(root/b/"OFF/recovery_union.npy",mmap_mode="r")
                on=np.load(root/b/"ON/recovery_union.npy",mmap_mode="r")
                for f in obs[obs.pair_index.isin(pairs)].itertuples():
                    i=f.f_idx
                    ref=np.isin(reference[i],tids)
                    if tids:
                        original=np.isin(own[i],tids) if b!="B0" else own[i]>0
                        retained=np.count_nonzero(ref&original)
                        recovered=np.count_nonzero(ref&(on[i]&~off[i]))
                    else:
                        retained=recovered=None
                    all_rows.append(dict(date=day,configuration=b,case=name,pair=f.pair_index,
                        timestamp=f.end_time,qc=f.observation_status,reference_patches=ref.sum() if tids else None,
                        retained_in_same_ret_tracks_or_any_B0=retained,recovered_after_gates=recovered,
                        owned_all=int(np.count_nonzero(own[i])),off_all=off[i].sum(),on_all=on[i].sum()))
    pd.DataFrame(all_rows).to_csv(OUT/"tables/matrix_v01"/"representative_case_patches.csv",index=False)


if __name__=="__main__":
    measure()
