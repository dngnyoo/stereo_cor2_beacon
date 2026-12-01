"""Recombine independent D1-F1 maximum-static polarities on the archived grids."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d23_static_ablation as d23
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_polarity_pair
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d22_online_evidence import project

base = d23.base
OUT = base.raw.RESULTS / "ret_d24_polarity_fusion"
D23 = d23.OUT / "v01"
D22 = base.OUT / "v01"
MODES = tuple(f"F{i}" for i in range(6))
BASE = dict(zip(MODES[:3], ("S0-P", "S0-N", "S0-A")))


def independent(p, n):
    """Both inputs must be usable to compute an independent fused score."""
    valid = p["valid"] & n["valid"]
    pe, ne = p["evidence"], n["evidence"]
    tied = valid & (pe == ne)
    pwin = valid & (pe > ne)
    nwin = valid & (pe < ne)
    winner = np.where(pwin, 1, np.where(nwin, 2, np.where(tied & (pe > 0), 3, 0))).astype(np.int8)
    common = dict(valid=valid, positive_velocity=p["velocity"], negative_velocity=n["velocity"])
    summed = dict(**common, evidence=np.where(valid, pe + ne, np.nan),
                  positive=np.where(valid, pe, np.nan), negative=np.where(valid, ne, np.nan))
    # Positive ties encode both equivalent support sources without inventing a winner.
    single_velocity = np.where(pwin, p["velocity"], np.where(nwin, n["velocity"],
                               np.where(tied & (pe > 0) & (p["velocity"]==n["velocity"]),
                                        p["velocity"], np.nan)))
    maximum = dict(**common, evidence=np.where(valid, np.maximum(pe, ne), np.nan), winner=winner,
                   velocity=single_velocity.astype(np.float32),
                   positive=np.where(valid, np.where(pwin, pe, np.where(tied, .5*pe, 0.)), np.nan),
                   negative=np.where(valid, np.where(nwin, ne, np.where(tied, .5*ne, 0.)), np.nan))
    return summed, maximum


def combine_channels(p, n, current, speeds):
    dp, dn = p["d_neff"], n["d_neff"]
    vp = np.isfinite(dp) & (p["n_valid"] > 0) & current[..., None]
    vn = np.isfinite(dn) & (n["n_valid"] > 0) & current[..., None]
    good = vp & vn
    support = good.any(-1)
    pe = np.maximum(dp, 0)
    ne = np.maximum(dn, 0)
    total = pe + ne
    winner = np.argmax(np.where(good,total,-np.inf),axis=-1)

    def pick(x):
        return np.where(support,np.take_along_axis(x,winner[...,None],axis=-1)[...,0],np.nan)

    score = pick(total)
    return dict(evidence=score,valid=support,positive=pick(pe),negative=pick(ne),
                velocity=np.where(support & (score>0),speeds[winner],np.nan).astype(np.float32),
                p_n_eff=pick(p["n_eff"]),n_n_eff=pick(n["n_eff"]),
                p_static_radius=pick(p["rho_opt"]),n_static_radius=pick(n["rho_opt"])), vp, vn, good


def verify_bounds(p,n,summ,maximum,same):
    common = p["valid"] & n["valid"] & same["valid"]
    a,b,c,d,e=(x["evidence"][common] for x in (p,n,summ,maximum,same))
    lower = np.maximum.reduce((a-c,b-c,a-d,b-d,d-e,e-c),initial=0.)
    assert np.all(lower <= 2e-6)
    return float(np.max(lower,initial=0))


def write(dest, fields, inputs):
    dest.mkdir()
    valid = fields["valid"] & inputs["accepted"][:,None,None]
    data = dict(fields,publication_valid=valid)
    for prefix,axis in (("pa_time",2),("radius_time",1)):
        for key,x in zip(("sum","max","support"),base.raw.project(fields["evidence"],valid,axis)):
            data[f"{prefix}_{key}"] = x
    np.savez_compressed(dest/"evidence.npz",**data,utc_ns=inputs["timestamp_ns"],
                       pair=inputs["pair"],radius_px=inputs["radius_px"],
                       radius_rsun=inputs["radius_rsun"],channels_kms=base.VELOCITY)


def read(root,day,mode,keys=None):
    path = (D23/day/BASE[mode] if mode in BASE else root/day/mode)/"evidence.npz"
    with np.load(path) as f:
        return {k:f[k] for k in (keys or f.files)}


def run(root,day):
    start = perf_counter()
    loc = root/day
    loc.mkdir(parents=True)
    source = D22/day/"inputs.npz"
    with np.load(source) as f:
        a = {k:f[k] for k in f.files if k!="signed_z"}
    keys = ("evidence","valid","publication_valid","velocity","signed","n_eff","n_valid","rho_opt")
    positive,negative,absolute = (read(root,day,m,keys) for m in MODES[:3])
    np.testing.assert_array_equal(positive["publication_valid"],negative["publication_valid"])
    np.testing.assert_array_equal(positive["publication_valid"],absolute["publication_valid"])
    fused = []
    diagnostics = []
    curves = []
    velocity_counts = np.zeros(100,np.int64)
    valid = a["polar_valid"]
    speeds = base.VELOCITY
    polarity = a["polar"]
    for i,pair in enumerate(a["pair"]):
        tick = perf_counter()
        win,_ = get_trailing_window_indices(a["ts"],i,6.)
        p,n = compute_d1f_polarity_pair(polarity[0],polarity[1],valid,a["radius_px"],a["ts"],i,
                                         win,speeds,float(a["rsun"]),3.)
        current = valid[i].T
        entries = []
        for v,v0 in ((p,positive),(n,negative)):
            item = project(v,current,speeds)
            for key in ("evidence","valid","velocity","signed","n_eff","n_valid"):
                np.testing.assert_array_equal(item[key],v0[key][i],err_msg=f"{day}/{pair}/{key}")
            entries.append(item)
        pp, nn = entries
        f5,vp,vn,joint = combine_channels(p,n,current,speeds)
        f3,f4 = independent(pp,nn)
        bound = verify_bounds(pp,nn,f3,f4,f5)
        publication = bool(a["accepted"][i])
        both = f3["valid"] & (f3["positive"]>0) & (f3["negative"]>0)
        delta = np.abs(pp["velocity"][both]-nn["velocity"][both])
        if publication and a["subset"][i]=="EVALUATION":
            velocity_counts += np.bincount((delta/20).astype(int),minlength=100)
        fast = [np.all(valid[win],axis=(0,1)) & (np.max(np.abs(polarity[j,win]),axis=(0,1))<=1e-6)
                for j in (0,1)]
        shared_support = np.array_equal(p["n_valid"],n["n_valid"]) and np.array_equal(p["n_eff"],n["n_eff"])
        assert shared_support
        domains_differ = np.count_nonzero(vp!=vn)
        joint_diff = np.count_nonzero(f5["valid"]!=f3["valid"])
        f5["positive_velocity"] = pp["velocity"]
        f5["negative_velocity"] = nn["velocity"]
        f5["gap_F3_F5"] = np.where(f3["valid"] & f5["valid"],f3["evidence"]-f5["evidence"],np.nan)
        fused.append(f5)
        diagnostics.append(dict(pair=pair,target=a["subset"][i]=="EVALUATION",published=publication,
            seconds=perf_counter()-tick,domain_mismatch=domains_differ,joint_projection_mismatch=joint_diff,
            P_projection_mismatch=np.count_nonzero(f5["valid"]!=pp["valid"]),
            N_projection_mismatch=np.count_nonzero(f5["valid"]!=nn["valid"]),
            support_identical=shared_support, P_fast_PA=np.count_nonzero(fast[0]),
            N_fast_PA=np.count_nonzero(fast[1]),different_fast_PA=np.count_nonzero(fast[0]!=fast[1]),
            both_positive=both.sum(),different_velocity=np.count_nonzero(delta),
            f3_mass=np.nansum(f3["evidence"],dtype=float),f5_mass=np.nansum(f5["evidence"],dtype=float),
            max_F3_F5_gap=np.nanmax(f5["gap_F3_F5"],initial=0),inequality_excess=bound))
        if pair in d23.FOCUS[day]:
            for pa in d23.ANGLES[day]:
                for target in (5.,8.,11.):
                    r = int(np.argmin(abs(a["radius_rsun"]-target)))
                    for k,speed in enumerate(speeds):
                        ix=(pa,r,k)
                        dp,dn=p["d_neff"][ix],n["d_neff"][ix]
                        curves.append(dict(pair=pair,pa=pa,radius_rsun=a["radius_rsun"][r],
                            speed=speed,p_valid=vp[ix],n_valid=vn[ix],joint_valid=joint[ix],
                            dp=dp,dn=dn,same=np.maximum(dp,0)+np.maximum(dn,0) if joint[ix] else np.nan,
                            p_static=p["s_stat_neff"][ix],n_static=n["s_stat_neff"][ix],
                            p_radius=p["rho_opt"][ix],n_radius=n["rho_opt"][ix]))
        if i%15==0:
            print(day,i,len(a["pair"]),flush=True)
    f3,f4 = independent(positive,negative)
    f5 = {key:np.stack([x[key] for x in fused]) for key in fused[0]}
    for mode,fields in zip(MODES[3:],(f3,f4,f5)):
        write(loc/mode,fields,a)
    pd.DataFrame(diagnostics).to_csv(loc/"parity_and_runtime.csv",index=False)
    pd.DataFrame(curves).to_csv(loc/"velocity_response.csv",index=False)
    pd.DataFrame(dict(delta_kms=np.arange(100)*20,cells=velocity_counts)).to_csv(loc/"velocity_difference.csv",index=False)
    files=[source,Path(__file__),Path(__file__).with_name("d1f_temporal_decay_engine.py")]
    files += [D23/day/m/"evidence.npz" for m in BASE.values()]
    (loc/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        sha256={str(x):base.raw.sha(x) for x in files}),indent=2)+"\n")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--date",choices=base.raw.DAYS,required=True)
    cli.add_argument("--run-id",default="v01")
    o=cli.parse_args()
    run(OUT/o.run_id,o.date)


if __name__=="__main__":
    main()
