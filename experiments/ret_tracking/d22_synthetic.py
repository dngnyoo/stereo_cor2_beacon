"""Small signed-front, support and interpolation tests on the original statistic."""
import json
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d22_online_evidence import OutwardState, project, parity
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


def calculate(root):
    start=perf_counter()
    out=root/"synthetic"
    out.mkdir()
    r=np.arange(22.,66.,dtype=np.float32)
    v=np.array([100.,200.,400.,800.])
    rsun=8.163
    t=np.arange(17)*1800.
    x,y=np.meshgrid(r,np.arange(8),indexing="ij")
    speed=kms_to_px_per_sec(400.,rsun)
    def moving(dt,center=27,direction=1,width=1.7,pa=3):
        return np.exp(-.5*((x-center-direction*speed*dt)/width)**2-.5*((y-pa)/1.3)**2)
    front=np.stack([moving(dt) for dt in t])
    static=np.stack([moving(0) for dt in t])
    mixed=np.stack([moving(dt,center=28)-moving(dt-1800,center=28) for dt in t])
    rng=np.random.default_rng(72)
    cases={"bright":front,"negative":-front,"running_difference_pair":mixed,
        "internal_radial":front+.5*np.stack([moving(dt,center=23) for dt in t]),
        "stationary_positive":static,"stationary_negative":-static,
        "inward":np.stack([moving(dt,center=63,direction=-1) for dt in t]),
        "signed_noise":rng.normal(0,.15,front.shape),
        "alternating":np.where(np.arange(len(t))[:,None,None]%2==0,front,-front),
        "irregular":front,"qc_missing":front,"long_gap":front,
        "exit_fov":np.stack([moving(dt,center=54) for dt in t]),
        "weak_neighbor":front+.13*np.stack([moving(dt,center=32,pa=6) for dt in t])}
    metrics=[]
    for name,signed in cases.items():
        times=t.copy()
        valid=np.ones(signed.shape,bool)
        if name=="irregular":
            times[1::2]+=433
            signed=np.stack([moving(dt) for dt in times])
        if name=="qc_missing":
            valid[5]=False
            valid[8,:,1:4]=False
        if name=="long_gap":
            times[9:]+=5*3600
            signed=np.stack([moving(dt) for dt in times])
        for k,p in enumerate((np.maximum(signed,0),np.maximum(-signed,0),abs(signed))):
            rec=OutwardState(r,v,rsun,p.shape[-1],3)
            for i,ti in enumerate(times):
                rec.step(ti,p[i].T,valid[i].T)
                full,segment=get_trailing_window_indices(times,i,None)
                window,_=get_trailing_window_indices(times,i,6.)
                def evaluate(win):
                    result=compute_d1f_volumes_at_t(p,valid,r,times,i,win,v,rsun,tau_hours=3.)
                    return result,project(result,valid[i].T,v)
                a,direct=evaluate(full)
                _,finite=evaluate(window)
                stat,ne,n,sw=rec.read()
                hybrid=project(dict(d_neff=stat-a["s_stat_neff"],s_out_neff=stat,s_stat_neff=a["s_stat_neff"],
                                       n_valid=n,n_eff=ne,sum_w=sw),valid[i].T,v)
                metrics.append(dict(case=name,frame=i,polarity=k,segment=segment,
                     finite_mass=float(np.nansum(finite["evidence"])),**parity(direct,hybrid,r)))
    pd.DataFrame(metrics).to_csv(out/"controls.csv",index=False)
    (out/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start))+"\n")
