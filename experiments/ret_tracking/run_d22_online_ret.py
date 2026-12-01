"""D22 polarity/history controls reusing the original D1-F1 discriminator."""
import argparse
import json
from pathlib import Path
import resource
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking import run_d19_loss_selection as d19
from experiments.ret_tracking import render_raw_evidence_projections as raw
from experiments.ret_tracking import run_d2g_real_data_diagnostic as st0
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d22_online_evidence import PolarGridGeometry, OutwardState, polarities, project, parity

OUT=raw.RESULTS/"ret_d22_signed_online_evidence"
MODES={f"E{i}":(i%3,i>=3) for i in range(6)}
VELOCITY=st0.V_GRID_KMS[st0.V_GRID_KMS>0]


def inputs(root,day):
    z,valid,_,_,_,_,paths,status=raw.load(day)
    dest=root/day
    dest.mkdir()
    st=st0.load_st0_volume(day)
    det=load_live_tracking_input(raw.ROOT/raw.DETECTION[day])
    g=PolarGridGeometry(det.geometry.sx,det.geometry.sy)
    np.testing.assert_array_equal(g.r_bins,st["r_px"])
    np.testing.assert_array_equal(pd.to_datetime(st["ts_str"],utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64),z["timestamp_ns"])
    q,m=[],[]
    for frame in det.frame_cache:
        x,v=polarities(frame["z_global"],frame["val"],g)
        q.append(x)
        m.append(v)
    p=np.swapaxes(np.array(q),0,1)
    np.testing.assert_array_equal(p[0],st["vol_ev"])
    np.testing.assert_array_equal(m,st["vol_val"])
    np.savez_compressed(dest/"inputs.npz",polar=p,polar_valid=m,signed_z=[x["z_global"] for x in det.frame_cache],
        ts=st["ts_unix_utc"],timestamp_ns=z["timestamp_ns"],qc=z["qc"],
        radius_px=st["r_px"],radius_rsun=st["r_rs"],rsun=st["rsun_px"],pair=z["pair_index"],
        accepted=z["observation_available"]&~z["qc_excluded"],
        subset=np.where(status.in_requested_date,"EVALUATION","WARMUP"))
    paths.extend((st0.ST0_VOL_DIR/f"{day}_polar_evidence_volume.npz",
        raw.ROOT/raw.DETECTION[day]/"detection_metadata.json",
        Path(det.dataset_metadata["input_dir"])/"target_wcs_header.txt"
        if "input_dir" in det.dataset_metadata else paths[-1].parent/"target_wcs_header.txt",
        Path(__file__),Path(__file__).with_name("d22_online_evidence.py"),
        Path(__file__).with_name("ret_evidence_engine.py"),Path(__file__).with_name("d1f_temporal_decay_engine.py")))
    (dest/"input_audit.json").write_text(json.dumps(dict(st0_bit_exact=True,
        sha256={str(p):raw.sha(p) for p in paths}),indent=2)+"\n")


def run(root,day,mode,tau=3.,window=None):
    start=perf_counter()
    loc=root/day
    kind,unlimited=MODES[mode]
    with np.load(loc/"inputs.npz") as f:
        a={name:f[name] for name in f.files if name!="signed_z"}
    p=a["polar"][kind]
    valid=a["polar_valid"].copy()
    ts=a["ts"]
    radius=a["radius_px"]
    accepted=a["accepted"]
    if unlimited:
        valid[~accepted]=False
    state=OutwardState(radius,VELOCITY,a["rsun"],p.shape[-1],tau) if unlimited else None
    dest=loc/(mode if tau==3 and window is None else f"{mode}_tau{tau:g}_sensitivity")
    dest.mkdir()
    diag=[]
    maps,recursive,periods=[],[],[]
    for i,t in enumerate(ts):
        tick=perf_counter()
        win,segment=get_trailing_window_indices(ts,i,None if unlimited else 6.)
        if unlimited:
            win=win[accepted[win]]
        rec_time=0.
        if state is not None:
            rt=perf_counter()
            state.step(t,p[i].T,valid[i].T)
            rec_time=perf_counter()-rt
        if not len(win):
            # No temporal input support. Keep the full published grid unavailable.
            m={k:np.full(p[i].T.shape,np.nan,np.float32) for k in
               ("evidence","signed","velocity","outward","static","n_valid","n_eff","sum_w")}
            m["valid"]=np.zeros(p[i].T.shape,bool)
            maps.append(m)
            if state is not None:
                recursive.append(m)
                diag.append(dict(frame=i,pair=int(a["pair"][i]),common=0))
            periods.append(dict(frame=i,window=len(win),direct_seconds=0.,state_seconds=rec_time,segment=segment))
            continue
        t0=perf_counter()
        volume=compute_d1f_volumes_at_t(p,valid,radius,ts,i,win,VELOCITY,float(a["rsun"]),tau_hours=tau)
        direct_time=perf_counter()-t0
        m=project(volume,valid[i].T,VELOCITY)
        maps.append(m)
        if state is not None:
            rt=perf_counter()
            out,ne,n,sw=state.read()
            hybrid=project(dict(d_neff=out-volume["s_stat_neff"],s_out_neff=out,
                s_stat_neff=volume["s_stat_neff"],n_eff=ne,n_valid=n,sum_w=sw),valid[i].T,VELOCITY)
            recursive.append(hybrid)
            diag.append(dict(frame=i,pair=int(a["pair"][i]),**parity(m,hybrid,radius)))
            rec_time+=perf_counter()-rt
        periods.append(dict(frame=i,window=len(win),direct_seconds=direct_time,state_seconds=rec_time,segment=segment))
    m={key:np.stack([x[key] for x in maps]) for key in maps[0]}
    if mode=="E0" and tau==3:
        with np.load(raw.D8/day/"evidence_volume.npz") as old:
            np.testing.assert_array_equal(m["valid"],old["spatial_valid"])
            np.testing.assert_allclose(m["evidence"][m["valid"]],old["evidence"][m["valid"]],rtol=0,atol=0)
        (dest/"baseline_parity.json").write_text(json.dumps(dict(max_abs=0.,verified_frames=len(ts),
            exact_validity=True,exact_projection=True),indent=2)+"\n")
    mask=m["valid"]&accepted[:,None,None]
    for prefix,axis in (("pa_time",2),("radius_time",1)):
        for key,field in zip(("sum","max","support"),raw.project(m["evidence"],mask,axis)):
            m[f"{prefix}_{key}"]=field
    np.savez_compressed(dest/"evidence.npz",**m,publication_valid=mask,utc_ns=a["timestamp_ns"],pair=a["pair"],
        radius_px=radius, radius_rsun=a["radius_rsun"],channels_kms=VELOCITY,
        slice_pa=np.array(raw.ANGLES[day]),radius_time_slices=np.where(mask,m["evidence"],np.nan)[:,raw.ANGLES[day]])
    if recursive:
        np.savez_compressed(dest/"recursive_outward_exact_static.npz",**{
            key:np.stack([x[key] for x in recursive]) for key in recursive[0]})
        pd.DataFrame(diag).to_csv(dest/"recursion_parity.csv",index=False)
    timing=pd.DataFrame(periods)
    timing.to_csv(dest/"timing.csv",index=False)
    (dest/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start, tau_hours=tau,
        history="unlimited within original cadence segment" if unlimited else "six hours, legacy QC history",
        mean_direct_seconds=float(timing.direct_seconds.mean()),mean_state_seconds=float(timing.state_seconds.mean()),
        persistent_state_bytes=state.states.nbytes if state is not None else 0,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("setup","inputs","evidence"))
    a.add_argument("--date",choices=raw.DAYS,default=raw.DAYS[0])
    a.add_argument("--mode",choices=MODES,default="E0")
    a.add_argument("--tau",type=float,default=3.)
    a.add_argument("--run-id",default="v01")
    o=a.parse_args()
    root=OUT/o.run_id
    if o.stage=="setup":
        root.mkdir(parents=True)
        (root/"preservation.json").write_text(json.dumps(dict(checkpoint=subprocess.check_output(["git","rev-parse",
            "ret-d21-verified^{}"],text=True).strip(),verified_artifacts=945,regressions=65),indent=2)+"\n")
    elif o.stage=="inputs":
        inputs(root,o.date)
    else:
        run(root,o.date,o.mode,o.tau)


if __name__=="__main__":
    main()
