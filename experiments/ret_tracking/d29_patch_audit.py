"""Explain changes caused by D28 qualification using its frozen per-object assignments."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from experiments.ret_tracking.d29_gaussian import audit
from experiments.ret_tracking.run_d29_gaussian import OUT,DAYS,D28,prior,base


def run(root,day):
    data,params,*_=prior.load(day)
    scores=base.ref.d19.score
    with np.load(D28/day/"online.npz") as f:
        old=f["E0-V0"]
        new=f["E1-V0"]
        tags=f["ids"]
        methods=list(f["methods"])
    before=methods.index("E0-V0")
    after=methods.index("E1-V0")
    rows=[]
    for i in np.flatnonzero(data.target):
        lost=(old[i]>0)&(new[i]==0)
        if not lost.any():
            continue
        w,bg,un,m,bgm,unm=audit(params[i],0.,data.projection[i],data.pa)
        p=data.evidence[i]
        old_ids=tags[i,before,:len(w)]
        new_ids=tags[i,after,:len(w)]
        local_ids=np.where(m>=.1,old_ids,0)
        def calc(ids):
            active_ids=np.unique(ids[ids>0])
            assigned=np.array([w[ids==x].sum(0) for x in active_ids]).reshape(-1,len(data.pa))
            resid=un+w[ids==0].sum(0)
            return scores(p,assigned,resid,data.cache[i],active_ids)
        oi,oj,of,_,support,s,win,runner=calc(old_ids)
        ni,nj,no,_,_,n,newbest,_=calc(new_ids)
        local=calc(local_ids)
        np.testing.assert_array_equal(of,old[i,oi,oj])
        np.testing.assert_array_equal(no,new[i,ni,nj])
        for j in np.flatnonzero(lost[oi,oj]):
            excluding=m[(old_ids==of[j])&(m<.1)].sum()
            rows.append(dict(pair=int(data.pairs[i]),utc_ns=int(data.times[i]),patch_id=int(64*oi[j]+oj[j]),
                             original_owner=int(of[j]),original_score=float(win[j]),old_residual=float(s[-1,j]),
                             total_patch_strength=float(s[:,j].sum()),removed_component_mass=float(excluding),
                             new_best=float(newbest[j]),new_residual=float(n[-1,j]),
                             competing_accepted_scores=str(n[:-1,j].tolist()),
                             cause="immediate" if local[2][j]==0 else "downstream_temporal",valid_px=int(support[j])))
    pd.DataFrame(rows).to_csv(root/day/"D28_lost_patch_audit.csv",index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    for d in DAYS:
        run(OUT/a.run_id,d)


if __name__=="__main__":
    main()
