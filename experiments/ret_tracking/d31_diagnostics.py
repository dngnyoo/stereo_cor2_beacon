"""Targeted D30 pre-gate audit and support-score sensitivity."""
import argparse

import numpy as np

from experiments.ret_tracking.d27_volume import shape_matrix
from experiments.ret_tracking.d30_ridge import RidgeTracker,Witness,radial,corridor,kms_to_px_per_sec,RESET
from experiments.ret_tracking.d30_synthetic import CASES,generate,PA,RADIUS,SPEEDS,RSUN
from experiments.ret_tracking.d31_synthetic import truth_metrics
from experiments.ret_tracking.d31_global import GlobalTracker
from experiments.ret_tracking.run_d31 import OUT,SOURCE,d29,records,frame_at,write


def stages(root):
    report=[]
    for day,pairs in (("20101212",(36,37,38)),("20240510",(111,112,113))):
        d,_,r,rsun,*_=d29.prior.load(day)
        rows=[q for q in records(SOURCE/day/"models.jsonl.gz") if q["method"]=="F3-100"]
        tr=RidgeTracker(d.pa,r,d29.prior.V,rsun)
        dr=np.diff(r).mean()
        for i,row in enumerate(rows):
            _,_,_,f=frame_at(d,i,row)
            available=bool(d.accepted[i] and np.isfinite(d.projection[i]).any())
            pair=int(d.pairs[i])
            if pair in pairs and available:
                for j,p in enumerate(f.params):
                    current=Witness(f.idx,f.utc,j,p,f.q[j],f.valid)
                    for g,seq in tr.live.items():
                        if f.utc-seq.members[-1].utc>RESET:
                            continue
                        group=np.array([o.params for o in seq.members])
                        match=shape_matrix(group,p[None],d.pa)[:,0]
                        if match[-1]<.25:
                            continue
                        for theta in dict.fromkeys((p[0],group[-1,0])):
                            diff=(d.pa-theta+180)%360-180
                            angular=np.exp(-.5*(diff/p[1])**2)
                            objects=[*seq.members,current]
                            speeds=np.r_[tr.speeds,0.,-tr.speeds]
                            steps=kms_to_px_per_sec(speeds,rsun)
                            fractions=[]
                            qualified=[]
                            for o,m in zip(objects,[*match,1.]):
                                prof,valid,mass=radial(o,angular,r,False)
                                coord=r[None]+steps[:,None]*(o.utc-f.utc)/1e9
                                e,count=corridor(prof,valid,coord,r,1)
                                z=e/mass if mass>0 else e
                                fractions.append(z)
                                qualified.append((z>=.025)&(count>0)&(m>=.25))
                            accepted=np.asarray(qualified)
                            count=accepted.sum(0)*accepted[-1]
                            score=np.mean(np.where(accepted,fractions,0.),axis=0)
                            n_out=len(tr.speeds)
                            opts=count[:n_out]
                            k=int(np.argmax(np.where(opts==opts.max(),score[:n_out],-np.inf)))
                            v,b=np.unravel_index(k,opts.shape)
                            hit=accepted[:,v,b]
                            first=min([o.utc for o,u in zip(objects,hit) if u],default=f.utc)
                            report.append(dict(date=day,pair=pair,component=j,group=g,track=seq.published,
                                theta=theta,width_current=p[1],angular_latest=match[-1],
                                max_outward_utc=int(opts.max()),max_stationary_utc=int(count[n_out].max()),
                                max_inward_utc=int(count[n_out+1:].max()),velocity=tr.speeds[v],
                                displacement_bins=steps[v]*(f.utc-first)/1e9/dr,
                                current_max_fraction=float(np.max(fractions[-1])),
                                past_max_fractions=";".join(f"{v.max():.6g}" for v in fractions[:-1]),
                                selected_fractions=";".join(f"{v[vv,b]:.6g}" for v,vv in zip(fractions,[v]*len(fractions)))))
            tr.update(f,available)
    write(root/"d30_score_stages.csv",report)


def support_controls(root):
    result=[]
    for case in CASES:
        variants={m:GlobalTracker(PA,RADIUS,SPEEDS,RSUN,score=m,width=w)
                  for m,w in (("S1",2),("S3",2))}
        rows={m:[] for m in variants}
        for f,truth,valid in generate(case):
            for m,state in variants.items():
                ids,*_=state.update(f,valid)
                rows[m].extend((f.utc,int(t),int(i)) for t,i in zip(truth,ids))
        for m,r in rows.items():
            result.append(truth_metrics(case,"ideal",m,r))
    write(root/"synthetic/additional_score_controls.csv",result)


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--run-id",default="v01")
    a=arg.parse_args()
    root=OUT/a.run_id
    stages(root)
    support_controls(root)


if __name__=="__main__":
    main()
