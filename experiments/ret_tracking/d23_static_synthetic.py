"""Ground-truth motion and stationary controls on the fixed RET velocity grid."""
import json
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.run_d23_static_ablation import base, select
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec

RADIUS = np.arange(22., 123.)
RSUN = 9.
UTC = np.arange(13) * 1800.
V = base.VELOCITY


def cases():
    rng = np.random.default_rng(23)
    for speed in (100,300,500,1000,1500):
        yield f"speed_{speed}_fixed", speed, UTC, 105., 1.8, 0., "bright"
        span = min(21600., 55/kms_to_px_per_sec(speed, RSUN))
        yield f"speed_{speed}_visible", speed, np.linspace(0,span,13), 105., 1.8, 0., "bright"
    for ratio in (0,.25,.5,1.,2.,4.):
        for geometry in ("crossing","mixed","mixed_pair"):
            yield f"{geometry}_{ratio:g}", 500, UTC, 104., 2.6, ratio, geometry
    for kind, speed, width in (
        ("negative",500,1.8),("signed_rd",500,1.8),("broad",500,5),
        ("narrow",500,.6),("stationary_positive",0,2),("stationary_negative",0,2),
        ("varying_brightness_rd",0,2),("constant_brightness_rd",0,2),
        ("streamer",0,15),("intermittent",0,2),("inward",-500,2),
        ("noise",0,1),("alternating",0,1),("flash",0,1),
        ("missing",500,2),("irregular",500,2),("exit",1000,2),
    ):
        times = UTC if kind != "irregular" else np.r_[0,np.cumsum(rng.integers(800,2100,12))]
        yield kind, speed, times, 125. if kind=="exit" else 104., width, 0., kind


def sample(name, speed, t, end, width, ratio, kind):
    rng = np.random.default_rng(61)
    pos = end + kms_to_px_per_sec(speed, RSUN)*(t-t[-1])
    g = lambda center, w: np.exp(-.5*((RADIUS-center)/w)**2)
    move = g(pos[:,None],width)
    fixed_center = 77. if kind == "crossing" else 63.
    stationary = g(fixed_center,3.)
    valid = np.ones_like(move, bool)
    valid[:, :2] = False
    signed = move.copy()
    if kind in ("negative","stationary_negative"):
        signed *= -1
    if kind in ("signed_rd","mixed_pair"):
        previous = np.r_[t[0]-1800,t[:-1]]
        signed = move - g((end+kms_to_px_per_sec(speed,RSUN)*(previous-t[-1]))[:,None],width)
    if kind in ("crossing","mixed","mixed_pair"):
        signed += ratio*stationary
    if kind in ("varying_brightness_rd","constant_brightness_rd"):
        brightness = (np.ones(len(t)+1) if kind.startswith("constant")
                      else np.ones(len(t)+1)+.6*np.sin(np.arange(len(t)+1)*.7))
        signed = np.diff(brightness)[:,None]*g(end,width)
    if kind == "intermittent":
        signed[::2] = 0
    if kind in ("noise","alternating"):
        signed = rng.normal(0,.3,signed.shape) if kind=="noise" else (-1.)**np.arange(len(t))[:,None]*rng.normal(0,.3,len(RADIUS))
    if kind == "flash":
        signed[:] = 0
        signed[-2,65] = 1
    if kind == "missing":
        valid[4:7] = False
        valid[8:11,77:84] = False
    return signed[...,None], valid[...,None], abs(RADIUS-end)<=2*width, abs(RADIUS-fixed_center)<=6, pos


def run(root):
    start = perf_counter()
    root.mkdir(parents=True)
    stats, curves = [], []
    for name, speed, t, end, width, ratio, kind in cases():
        signed, mask, moving, stationary, pos = sample(name,speed,t,end,width,ratio,kind)
        if speed == 0:
            stationary = (np.zeros_like(moving) if kind in ("noise","alternating","flash") else moving)
            moving = np.zeros_like(moving)
        if ratio == 0 and speed!=0:
            stationary = np.zeros_like(stationary)
        for pol, inp in zip("PNA",(np.maximum(signed,0),np.maximum(-signed,0),abs(signed))):
            args = (inp,mask,RADIUS,t,len(t)-1,np.arange(len(t)),V,RSUN,3.)
            v = compute_d1f_volumes_at_t(*args,static_ablation=True)
            direct = compute_d1f_volumes_at_t(*args,outward_only=True)
            np.testing.assert_array_equal(direct["s_out_neff"],v["s_out_neff"])
            rv = int(np.argmin(abs(RADIUS-end)))
            for mode in range(4):
                x=select(v,mask[-1].T,V,mode)
                e=np.nan_to_num(x["evidence"][0])
                mass=e.sum()
                peak=int(e.argmax()) if mass else None
                center=(e*RADIUS).sum()/mass if mass else np.nan
                kin = x["velocity"][0,peak] if peak is not None else np.nan
                stats.append(dict(case=name,polarity=pol,mode=mode,true_velocity=speed,
                    ratio=ratio,moving_mass=e[moving].sum(),stationary_mass=e[stationary&~moving].sum(),
                    outside_mass=e[~(moving|stationary)].sum(),inward_leak=mass if speed<0 else np.nan,
                    boundary_mass=e[:5].sum()+e[-5:].sum(),total=mass, 
                    velocity=kin, velocity_error=kin-speed if speed>0 else np.nan,
                    radial_error=abs(RADIUS[peak]-end) if peak is not None and speed != 0 else np.nan,
                    width=np.sqrt((e*(RADIUS-center)**2).sum()/mass) if mass else np.nan,
                    selected_at_reference=x["velocity"][0,rv],history=len(t),
                    visible=int(np.count_nonzero((pos>=RADIUS[0])&(pos<=RADIUS[-1])))))
            for j, speed_hyp in enumerate(V):
                curves.append(dict(case=name,polarity=pol,velocity=speed_hyp,true_velocity=speed,
                    **{k:v[k][0,rv,j] for k in ("s_out_neff","s_stat_neff","local_static",
                        "d_neff","half_diff","local_diff","n_valid","local_n_valid","n_eff",
                        "radius_min","radius_max","rho_opt","candidate_count")}))
    pd.DataFrame(stats).to_csv(root/"metrics.csv",index=False)
    pd.DataFrame(curves).to_csv(root/"velocity_response.csv",index=False)
    (root/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")
