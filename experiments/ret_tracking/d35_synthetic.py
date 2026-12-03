"""Profile count controls and identical-tracker synthetic spatial replays."""
import argparse
from collections import defaultdict
import gzip

import numpy as np

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d31_synthetic import truth_metrics
from experiments.ret_tracking.d33_synthetic import new_fixture,VEL
from experiments.ret_tracking.d30_synthetic import RADIUS,RSUN,PA as PA_IDEAL
from experiments.ret_tracking.run_d34 import Replay
from experiments.ret_tracking.d35_fit import fit,profiles,LAMBDAS,METHODS
from experiments.ret_tracking.run_d35 import REPRESENTATIVES,OUT,d29,write

PA=np.arange(360.)


def fixtures():
    def g(*args):
        return profiles(args,PA).sum(0)
    a=(115,22,14)
    base=g(a)
    for name,truth,y in (
      ("exact",1,base),("constant_background",1,base+3),
      ("asymmetric",1,base+g((136,14,4))),("skew",1,np.where(PA>115,.45,1)*base),
      ("central_peak",1,base+g((115,5,8))),("offcenter_peak",1,base+g((128,6,9))),
      ("shoulder",1,base+g((145,16,5))),("two_local_peaks",1,base+g((141,7,10))),
      ("separated",2,base+g((250,15,11))),("close",2,base+g((143,12,15))),
      ("equal_overlap",2,base+g((151,22,14))),("unequal_overlap",2,base+g((137,9,11))),
      ("small_near_large",2,base+g((167,5,9))),("narrow_true_inside",2,base+g((121,5,14))),
      ("three",3,base+g((38,13,16),(260,22,12))),("weak_on_floor",1,g((50,18,4))+3),
      ("diffuse",0,g((175,100,2))+np.ones(360)*4),("uniform",0,np.full(360,4.)),
      ("near_zero",0,base*1e-10),("wrap",2,g((355,14,13),(22,10,16))+1),
    ):
        yield name,truth,y


def profiles_run(root):
    result=[]
    with gzip.open(root/"angular_history.jsonl.gz","wt") as f:
        for name,truth,y in fixtures():
            for method,lam in [("O0",0.),*((m,l) for m in METHODS for l in LAMBDAS)]:
                a,path,_,reason=fit(y,PA,method,lam,full=True)
                full=min((v for v in path if v["active"]==v["k"] and all(q>=100 for q in v["mass"])),key=lambda q:q["j"])
                label=f"{method}-{lam:g}" if lam else "O0"
                result.append(dict(case=name,truth=truth,mode=label,k=a["k"],full_k=full["k"],r=a["r"],
                    j=a["j"],full_j=full["j"],mass=sum(a["mass"]),optimizer_failures=sum(
                    not q["success"] for t in path for q in t["optimizer"])))
                f.write(d29.base.fmt(dict(case=name,truth=truth,mode=label,path=path,stop=reason))+"\n")
    write(root/"angular_metrics.csv",result)


def spatial_run(root):
    reports=[]
    for name in ("outward","broad_splits","front_trailing_flip","similar_velocity","same_pa_different_radial",
                 "narrow_drift","wrap","stationary","slow_outward","initial_after_reset","competing","qc_missing"):
        machines={m:Replay(PA_IDEAL,RADIUS,VEL,RSUN,("C2",)) for m in REPRESENTATIVES}
        trials=defaultdict(list)
        for f,truth,valid in new_fixture(name):
            # Scale synthetic fields coherently so the unchanged absolute F3 qualification is meaningful.
            q=8*f.q
            y=q.sum((0,2))
            total=q.sum(0)
            for mode in REPRESENTATIVES:
                fam,*l=mode.split("-")
                fit_row=fit(y,PA_IDEAL,fam,float(l[0]) if l else 0.)[0]
                w=d29.model(fit_row["p"],fit_row["b"],y,PA_IDEAL)
                measured=Frame(f.idx,f.utc,w["p"],w["w"][:,:,None]*total,f.valid)
                ids=next(machines[mode].step(measured,valid))[1]["ids"]
                for k,v in enumerate(measured.q):
                    both=np.minimum(v,q).sum((1,2))
                    j=int(np.argmax(both)) if len(q) else 0
                    label=int(truth[j]) if len(q) and both[j]>0 else 0
                    trials[mode].append((f.utc,label,ids[k]))
        reports.extend(truth_metrics(name,"ideal_Q_C2",mode,rows) for mode,rows in trials.items())
    write(root/"spatial_metrics.csv",reports)


def rd_run(root):
    from experiments.ret_tracking.d32_synthetic import actual,GRID,SUN

    reports=[]
    for name in ("outward","mixed","weak","ongoing_gap","stationary","two_events"):
        machines={m:Replay(GRID.pa_bins,GRID.r_bins,d29.prior.V,SUN,("C2",)) for m in REPRESENTATIVES}
        trials=defaultdict(list)
        for i,utc,first,truth,ar in actual(name):
            a=ar["B2"]
            valid=a["valid"]
            y=d29.raw.project(a["evidence"][None],valid[None],2)[0][0]
            e=np.where(valid,a["evidence"],0.)
            for m in REPRESENTATIVES:
                fam,*arg=m.split("-")
                row=fit(y,GRID.pa_bins,fam,float(arg[0]) if arg else 0.)[0]
                w=d29.model(row["p"],row["b"],y,GRID.pa_bins)
                f=Frame(i,int(utc),w["p"],w["w"][:,:,None]*e,valid)
                ids=next(machines[m].step(f,True))[1]["ids"]
                for j,q in enumerate(f.q):
                    value,tid=max(((float(q[mask].sum()/max(q.sum(),1e-12)),k)
                                   for k,mask in truth.items()),default=(0.,0))
                    trials[m].append((int(utc),tid if value>=.15 else 0,ids[j]))
        reports.extend(truth_metrics(name,"synthetic_RD",m,rows) for m,rows in trials.items())
    write(root/"rd_metrics.csv",reports)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="v01")
    a=p.parse_args()
    root=OUT/a.run_id/"synthetic"
    root.mkdir(parents=True)
    profiles_run(root)
    spatial_run(root)
    rd_run(root)


if __name__=="__main__":
    main()
