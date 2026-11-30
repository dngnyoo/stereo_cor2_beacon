"""Causal synthetic identity controls for the frozen AGT policy."""
import argparse

import numpy as np
import pandas as pd

from experiments.ret_tracking.d6_angular_tracker import Tracker, angular_fit
from experiments.ret_tracking.run_d5_angular_profile_fitting import components, profiles
from experiments.ret_tracking.run_d6_angular_gaussian_tracking import METHODS, OUT

CASES=("two peaks and trailing","changing dominant radius","distinct velocities",
       "independent separated PA","independent same PA different radius","independent same PA separated time",
       "independent same PA consecutive","temporary missing evidence","wraparound")


def signals(case,t):
    # (physical event, angular center, radial center, peak strength)
    if case==0:
        return [(1,97,45+2*t,1),(1,122,47+2*t,1),(1,110,30+t,.8)]
    if case==1:
        return [(1,105,40+2*t,1.3 if t<3 else .5),(1,105,61+2*t,.5 if t<3 else 1.3)]
    if case==2:
        return [(1,105,43+5*t,1),(1,105,35+t,.7)]
    if case==3:
        return [(1,75,40+t,1),(2,145,60+t,1)]
    if case==4:
        return [(1,105,43+t,1),(2,105,72+t,.8)]
    if case==5:
        return [(1,105,50+t,1)] if t<2 else [(2,105,45+t,1)] if t>=5 else []
    if case==6:
        return [(1 if t<3 else 2,105,45+t,1)]
    if case==7:
        return [] if t in (2,3) else [(1,105,45+t,1)]
    return [(1,(354+3*t)%360,45+t,1)]


def run(root):
    pa=np.arange(360)
    r=np.arange(22,123)
    valid=np.ones((360,len(r)),bool)
    observations,summary=[],[]
    for k,name in enumerate(CASES):
        trackers={m:Tracker() for m in METHODS}
        observed={m:[] for m in METHODS}
        for t in range(8):
            truth=signals(k,t)
            p=np.zeros_like(valid,float)
            for _,center,radius,amp in truth:
                p+=components(pa,[[amp,center,10]])[0,:,None]*np.exp(-.5*((r-radius)/3)**2)[None]
            for m,profile in zip(METHODS,profiles(p,valid,r)[0]):
                pars,seeds,_=angular_fit(profile)
                ids,states=trackers[m].step(pars,1800.*t)
                event_assignment={}
                for event,center,radius,_ in truth:
                    value=components(np.array([center]),pars)[:,0]
                    tid=ids[np.argmax(value)] if len(ids) else 0
                    event_assignment.setdefault(event,set()).add(tid)
                    observations.append(dict(case=name,method=m,step=t,event=event,seed_pa=center,
                        seed_radius=radius,track_id=tid,observed_candidates=len(ids),predicted=sum(s=="PREDICTED" for _,s,_ in states)))
                observed[m].append(event_assignment)
        for m,records in observed.items():
            pairs={(event,tid) for record in records for event,tracks in record.items() for tid in tracks if tid}
            true_ids={event for event,_ in pairs}
            tracks={tid for _,tid in pairs}
            summary.append(dict(case=name,method=m,truth_events=len({s[0] for t in range(8) for s in signals(k,t)}),
                detected_truth_events=len(true_ids),observed_tracks=len(tracks),births=trackers[m].next_tid-1,
                fragmentation=sum(sum(e==event for e,_ in pairs)>1 for event in true_ids),
                identity_collisions=sum(sum(te==tid for _,te in pairs)>1 for tid in tracks),
                simultaneous_collision_steps=sum(any(len({e for e,ids in rec.items() if tid in ids})>1 for tid in tracks) for rec in records)))
    pd.DataFrame(observations).to_csv(root/"synthetic_temporal_history.csv",index=False)
    pd.DataFrame(summary).to_csv(root/"synthetic_temporal_summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",required=True)
    run(OUT/p.parse_args().run_id)
