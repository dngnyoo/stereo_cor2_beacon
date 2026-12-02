"""Deterministic temporal fixtures, with truth used only to score publication."""
import numpy as np

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d30_ridge import RidgeTracker, kms_to_px_per_sec
from experiments.ret_tracking.run_d30_ridge import Replay, write

PA = np.arange(0.,360.,4.)
RADIUS = np.arange(160.)
RSUN = 16.
SPEEDS = np.array([20.,100.,200.,400.,800.,2000.])
CASES = (
    "single", "two_frames", "outward", "weak_outward", "incoherent", "stationary",
    "inward", "angular_drift", "width_change", "front_trailing", "front_trailing_flip",
    "different_internal_velocities", "independent_PA", "sequential_same_PA", "simultaneous_same_PA",
    "multiple_PA_peaks", "valid_missing", "qc_missing", "irregular", "out_of_FOV",
    "wrap", "acceleration", "intersecting", "random", "broad",
)
NO_EVENT = {"single","two_frames","incoherent","stationary","inward","random","broad"}


def generate(case):
    rng = np.random.default_rng(30)
    minutes = np.array([0,17,41,60,87,119,144]) if case=="irregular" else np.arange(7)*30
    for i, minute in enumerate(minutes):
        utc = int(minute * 60e9)
        sec = utc / 1e9
        speed = {"stationary":0,"inward":-400,"out_of_FOV":800}.get(case,400)
        center = (115 if case in {"inward","out_of_FOV"} else 45) + kms_to_px_per_sec(speed,RSUN)*sec
        if case=="acceleration":
            center = 45 + i*i*2.3
        if case in {"incoherent","random","broad"}:
            center = rng.uniform(28,132)
        specs = [(1,center, (358 if case=="wrap" else 110),14.)]
        if case in {"angular_drift","wrap"}:
            specs = [(1,center,(specs[0][2]+4*i)%360,14.)]
        if case=="width_change":
            specs = [(1,center,110,8.+3*i)]
        if case=="random":
            specs = [(1,center,rng.uniform(0,360),rng.uniform(7,24))]
        if case in {"independent_PA","simultaneous_same_PA","intersecting"}:
            branch = 110 - kms_to_px_per_sec(200.,RSUN)*sec if case=="intersecting" else 22+kms_to_px_per_sec(200.,RSUN)*sec
            specs.append((2,branch,200 if case=="independent_PA" else 110,14.))
        if case=="sequential_same_PA":
            specs = [(2,23+kms_to_px_per_sec(400.,RSUN)*(sec-7200),110,14.)] if i>=4 else (
                [] if i==3 else specs)
        if (case=="single" and i>0) or (case=="two_frames" and i>1) or (
                case in {"valid_missing","qc_missing"} and i==3):
            specs = []
        p,q,truth = [],[],[]
        for identity, r, a, width in specs:
            if r > RADIUS[-1] or r < RADIUS[0]:
                continue
            alpha = .0002 if case=="weak_outward" else 1.
            diff = (PA-a+180)%360-180
            angular = np.exp(-.5*(diff/width)**2)
            if case=="multiple_PA_peaks":
                angular += .7*np.exp(-.5*((diff-25)/7)**2)
            radial = np.exp(-.5*((RADIUS-r)/(19 if case=="broad" else 1.2))**2)
            if case in {"front_trailing","front_trailing_flip","different_internal_velocities"}:
                tail = r-17 if case!="different_internal_velocities" else 28+kms_to_px_per_sec(220.,RSUN)*sec
                radial += (3. if case=="front_trailing_flip" and i%2 else .8)*np.exp(-.5*((RADIUS-tail)/1.2)**2)
            p.append([a,width,alpha])
            q.append(alpha*angular[:,None]*radial)
            truth.append(identity if case not in NO_EVENT and not (case=="intersecting" and identity==2) else 0)
        f = Frame(i,utc,np.array(p).reshape(-1,3),np.array(q).reshape(-1,len(PA),len(RADIUS)),
                  np.ones((len(PA),len(RADIUS)),bool))
        yield f, np.array(truth), not (case=="qc_missing" and i==3)


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    out = []
    sensitivity = []
    for case in CASES:
        replay = Replay(PA,RADIUS,RSUN)
        replay.ridges = {k:RidgeTracker(PA,RADIUS,SPEEDS,RSUN,n,representative=k=="T3")
                         for k,n in (("T3",3),("T4",3),("T4-n2",2),("T4-n4",4))}
        tracker = {f"w{w}-s{s:g}":RidgeTracker(PA,RADIUS,SPEEDS,RSUN,width=w,support=s)
                   for w in (0,1,2) for s in (.0125,.025,.05)}
        for f,truth,valid in generate(case):
            ids, _, _ = replay.update(f,valid,f,np.ones(len(f.params),bool))
            for method, a in ids.items():
                out.extend(dict(case=case,method=method,frame=f.idx,utc=f.utc,component=j,
                                truth=int(t),published=int(k)) for j,(t,k) in enumerate(zip(truth,a)))
            for method, track in tracker.items():
                a,_,_,_=track.update(f,valid)
                sensitivity.extend(dict(case=case,method=method,frame=f.idx,truth=int(t),published=int(k))
                                   for t,k in zip(truth,a))
    write(root/"controls.csv",out)
    write(root/"corridor_sensitivity.csv",sensitivity)
    # References from unchanged RET synthetic inputs, kept separate from ideal trajectories.
    from experiments.ret_tracking.run_d30_ridge import SOURCE
    (root/"ret_controls_reference.txt").write_text(str(SOURCE/"synthetic/controls.csv")+"\n")
