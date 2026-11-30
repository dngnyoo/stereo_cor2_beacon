"""Duration of visible evidence in fixed descriptive sectors. No tracking."""
import argparse

import numpy as np
import pandas as pd

from experiments.ret_tracking.run_d8_evidence_volume import OUT, DAYS, SECTORS, PA, circular_pa_diff_deg


def visible_spans(seconds, active):
    cadence=np.median(np.diff(seconds))
    indices=np.flatnonzero(active)
    if not len(indices):
        return []
    split=np.flatnonzero((np.diff(indices)>1)|(np.diff(seconds[indices])>1.5*cadence))+1
    return np.split(indices,split)


def summarize(root):
    rows=[]
    for day in DAYS:
        with np.load(root/day/"evidence_volume.npz") as f:
            p,valid,t=f["evidence"],f["spatial_valid"],f["timestamp_ns"]/1e9
            pairs=f["pair_index"]
            good=f["observation_available"]&~f["qc_excluded"]
            for center,width in SECTORS[day]:
                region=np.abs(circular_pa_diff_deg(PA,center))<=width/2
                samples=np.where(valid[:,region],p[:,region],0.)
                for limit in (2.,5.):
                    exists=good&(samples.max(axis=(1,2))>=limit)
                    groups=visible_spans(t,exists)
                    longest=max(groups,key=lambda g:t[g[-1]]-t[g[0]]) if groups else None
                    rows.append(dict(date=day,center=center,width=width,display_min=limit,runs=len(groups),
                        timestamps=int(exists.sum()),longest_elapsed_hours=(t[longest[-1]]-t[longest[0]])/3600
                        if longest is not None else np.nan,start_pair=pairs[longest[0]] if longest is not None else None,
                        end_pair=pairs[longest[-1]] if longest is not None else None))
    pd.DataFrame(rows).to_csv(root/"visible_persistence_summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",required=True)
    summarize(OUT/p.parse_args().run_id)
