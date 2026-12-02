"""Independent vector reference slices of saved real native-grid scores."""
import argparse

import numpy as np

from experiments.ret_tracking.d30_ridge import WINDOW,RESET,corridor,kms_to_px_per_sec
from experiments.ret_tracking.d31_global import prepared,discovery
from experiments.ret_tracking.run_d31 import OUT,NATIVE,SOURCE,d29,frame_at,records,write


def check(root):
    result=[]
    for day,pair in NATIVE.items():
        d,_,rad,rsun,*_=d29.prior.load(day)
        speeds=d29.prior.V
        rows=[r for r in records(SOURCE/day/"models.jsonl.gz") if r["method"]=="F3-100"]
        i=int(np.flatnonzero(d.pairs==pair)[0])
        history=[]
        for j in range(i+1):
            valid=bool(d.accepted[j] and np.isfinite(d.projection[j]).any())
            if not valid or j and d.times[j]-d.times[j-1]>RESET:
                history=[]
            history=[f for f in history if d.times[j]-f.utc<=WINDOW]
            if valid:
                history.append(frame_at(d,j,rows[j])[3])
        for method,score,width in (("M3","S0",1),("M4","S2",2)):
            path=root/day/"G1"/f"Pair{pair:03d}_{method}_grid.npz"
            with np.load(path) as f:
                grid=f["volume"]
                map0=f["maps"]
            _,m,v=discovery(history,d.pa,rad,speeds,rsun,width=width,score=score,save=True)
            np.testing.assert_array_equal(grid,v)
            np.testing.assert_array_equal(map0,m)
            fields=np.concatenate([z.q for z in history])
            mask=np.concatenate([np.broadcast_to(z.valid,z.q.shape) for z in history])
            profile,valid,thresholds,_=prepared(fields,mask,d.pa,score)
            start=np.r_[0,np.cumsum([len(f.params) for f in history])]
            angles=np.unique(np.r_[0,359,np.arange(0,len(d.pa),15),np.unravel_index(map0[0].argmax(),map0[0].shape)[0]])
            angles=angles[angles<len(d.pa)]
            largest=0.
            for a in angles:
                contributions=[]
                elapsed=np.array([(f.utc-history[-1].utc)/1e9 for f in history])
                shifts=elapsed[:,None]*kms_to_px_per_sec(speeds,rsun)[None]
                for t in range(len(history)):
                    u=rad+shifts[t,:,None]
                    val=np.zeros(u.shape)
                    for j in range(start[t],start[t+1]):
                        q,n=corridor(profile[j,a],valid[j,a],u,rad,width)
                        val=np.maximum(val,np.where((n>0)&(q>=thresholds[j,a]),q,0.))
                    contributions.append(val)
                c=np.asarray(contributions)
                first=np.argmax(c>0,axis=0)
                disp=np.abs(shifts[first,np.arange(len(speeds))[:,None]])
                ans=np.where((disp>=np.diff(rad).mean())&(c[-1]>0),c.mean(0),0)
                err=float(np.max(abs(ans-grid[:,a])))
                largest=max(largest,err)
                np.testing.assert_allclose(ans,grid[:,a],rtol=2e-5,atol=1e-7)
            result.append(dict(date=day,pair=pair,method=method,angles=len(angles),radii=len(rad),velocities=len(speeds),
                               maximum_absolute_difference=largest,full_grid_exact_replay=True))
    write(root/"native_real_grid_check.csv",result)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    check(OUT/a.run_id)


if __name__=="__main__":
    main()
