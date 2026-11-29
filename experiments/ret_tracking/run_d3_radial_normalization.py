"""Fixed, past-calibrated radial scaling of ST0 inputs before unchanged D1-F1."""
import argparse
import json
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.ret_evidence_engine import (
    PolarGridGeometry, apply_spatial_gaussian_spreading, compute_pixel_evidence, sample_polar_evidence,
)
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.run_d2g_real_data_diagnostic import load_st0_volume, V_GRID_KMS
from experiments.ret_tracking.run_d2i_patch_ownership import ROOT, DETECTION, OUT as D2I

OUT = D2I.parent / "ret_d3_radial_normalization"
D3_BASE = "d84c846957c53ceb7212e13c60c832f63616b43e"


def gain(scale, counts):
    # At least one complete angular grid worth of pooled samples; unit gain on unsupported bins.
    good = np.isfinite(scale) & (scale > np.finfo(np.float32).eps) & (counts >= 360)
    ref = np.median(scale[good]) if good.any() else np.nan
    return np.divide(ref, scale, out=np.ones_like(scale), where=good), good, ref


def regions(day, pair, radius, seeds):
    pa = np.arange(360)[:,None]
    r = radius[None,:]
    masks = {"scene": np.ones((360,len(radius)),bool), "outer_fov": (r>=116)&(pa>=0)}
    if day == "20101212":
        core = (pa>=80)&(pa<=125)
        masks["background"] = ((pa>=190)&(pa<=240))&(r>=22)
        for name, ids in [("outer_reference",[7,8]),("trailing_reference",[9])]:
            selected = seeds[(seeds.pair==pair)&seeds.track_id.isin(ids)]
            if len(selected):
                masks[name] = core & (abs(r-selected.seed_r_px.mean())<=6)
        if pair==33:
            masks["prebirth_sector"] = core & (r>=22)
    elif day=="20240503":
        masks.update(streamer=(abs(pa-110)<=5)&(r>=22), background=(pa>=145)&(pa<=185)&(r>=22))
    else:
        masks.update(ne=(pa<=65)&(r>=22), background=(pa>=250)&(pa<=290)&(r>=22))
    return masks


def run(day, part="all"):
    t0=perf_counter()
    folder=OUT/day if part=="all" else OUT/f"{day}_{part}"
    folder.mkdir(parents=True,exist_ok=False)
    det=load_live_tracking_input(ROOT/DETECTION[day])
    v=load_st0_volume(day)
    ev,valid,r,ts=(v[k] for k in ("vol_ev","vol_val","r_px","ts_unix_utc"))
    target=(det.manifest_df.warmup_or_eval=="EVALUATION").to_numpy()
    cutoff=np.flatnonzero(target)[0]
    calibration=np.arange(len(ts))<cutoff
    # Select strictly earlier frames; QC failures remain described in the archive.
    calibration &= ts<ts[cutoff]
    calibration &= ~det.manifest_df.observation_status.isin(["GLOBAL_ACTIVATION","SPATIAL_QC"]).to_numpy()
    grid=PolarGridGeometry(sx=det.geometry.sx,sy=det.geometry.sy)
    signed=[]
    for i,frame in enumerate(det.frame_cache):
        assert pd.Timestamp(frame["timestamp"])==pd.Timestamp(v["ts_str"][i])
        if calibration[i] or i==cutoff:
            z,mask=frame["z_global"],frame["val"]
            e,m=sample_polar_evidence(apply_spatial_gaussian_spreading(
                compute_pixel_evidence(z,mask),mask,2.),mask,grid)
            np.testing.assert_array_equal(m,valid[i])
            np.testing.assert_array_equal(e,ev[i])
            if calibration[i]:
                sm,_=sample_polar_evidence(apply_spatial_gaussian_spreading(z,mask,2.),mask,grid)
                signed.append(sm)
    signed=np.where(valid[calibration],np.stack(signed),np.nan)
    pos=np.where(valid[calibration] & (ev[calibration]>0), ev[calibration],np.nan)
    p95=np.nanpercentile(pos,95,axis=(0,2))
    med=np.nanmedian(signed,axis=(0,2))
    mad=1.4826*np.nanmedian(abs(signed-med[None,:,None]),axis=(0,2))
    counts=[np.isfinite(x).sum(axis=(0,2)) for x in (pos,signed)]
    g1,b1,s1=gain(p95,counts[0])
    g2,b2,s2=gain(mad,counts[1])
    pd.DataFrame(dict(radius=r,p95=p95,mad=mad,gain_R1=g1,gain_R2=g2,
                      supported_R1=b1,supported_R2=b2,count_R1=counts[0],count_R2=counts[1])).to_csv(folder/"scales.csv",index=False)
    det.manifest_df.assign(calibration=calibration).loc[:,["pair_index","end_time","warmup_or_eval",
                          "observation_status","calibration"]].to_csv(folder/"observations.csv",index=False)
    cubes=[ev,*[(ev*g[None,:,None]).astype(np.float32) for g in (g1,g2)]]
    seeds=pd.read_csv(D2I/"tables"/f"{day}_fits.csv.gz")
    maps=np.full((len(ts),3,360,len(r)),np.nan,np.float32)
    rows=[]; checks=[]
    ranges={"all": range(len(ts)), "history": range(cutoff),
            "early": range(cutoff,(cutoff+len(ts))//2), "late": range((cutoff+len(ts))//2,len(ts))}
    for i in ranges[part]:
        frame=det.frame_cache[i]
        pair=int(frame["pair_idx"])
        win,_=get_trailing_window_indices(ts,i,win_hours=6.)
        areas=regions(day,pair,r,seeds)
        for k,cube in enumerate(cubes if i>=cutoff else cubes[:1]):
            score=compute_d1f_volumes_at_t(cube,valid,r,ts,i,win,V_GRID_KMS,v["rsun_px"],tau_hours=3.)
            d=score["d_neff"][:,:,1:]
            mask=np.isfinite(d).any(axis=2)&score["current_val"]
            best=np.argmax(np.where(np.isfinite(d),d,-np.inf),axis=2)
            def selected(x):
                return np.take_along_axis(x,best[:,:,None],axis=2)[:,:,0]
            raw=selected(d)
            p=np.where(mask,np.maximum(raw,0),np.nan)
            maps[i,k]=p
            archive=D2I.parent/"ret_d2j_whole_cme_h2"/day/"q"/f"pair_{pair:03d}.npz"
            if k==0 and archive.is_file():
                with np.load(archive) as old:
                    np.testing.assert_array_equal(np.maximum(d,0),old["q_out"])
                    np.testing.assert_array_equal(mask,old["valid"])
                checks.append(pair)
            out=selected(score["s_out_neff"][:,:,1:])
            static=selected(score["s_stat_neff"][:,:,1:])
            for name,area in areas.items():
                use=area&mask
                if not use.any(): continue
                y,x=np.unravel_index(np.argmax(np.where(use,p,-np.inf)),p.shape)
                rows.append(dict(pair=pair,variant=f"R{k}",region=name,subset="target" if target[i] else "history",
                                 count=int(use.sum()), positive_mean=float(p[use].mean()), p95=float(np.percentile(p[use],95)),
                                 peak=float(p[y,x]), peak_pa=y, peak_r=float(r[x]), velocity=float(V_GRID_KMS[1:][best[y,x]]) if p[y,x]>0 else np.nan,
                                 out_mean=float(out[use].mean()),static_mean=float(static[use].mean()),diff_mean=float(raw[use].mean()),
                                 out_peak=float(out[y,x]),static_peak=float(static[y,x]),
                                 above_legacy_raw_1_5=int((p[use]>=1.5).sum())))
        if i<cutoff:
            maps[i,1:]=maps[i,0]
        if i%10==0: print(day,pair,round(perf_counter()-t0,2),flush=True)
    np.savez_compressed(folder/"projections.npz",maps=maps,radius=r,input=ev,input_valid=valid)
    pd.DataFrame(rows).to_csv(folder/"metrics.csv",index=False)
    (folder/"run.json").write_text(json.dumps(dict(baseline=D3_BASE,calibration=int(calibration.sum()),activation_pair=det.frame_cache[cutoff]["pair_idx"],
                    min_input=float(ev[valid].min()),max_input=float(ev[valid].max()),references=[float(s1),float(s2)],r0_exact_pairs=checks,
                    seconds=perf_counter()-t0,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2,default=int))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("day",choices=list(DETECTION))
    ap.add_argument("--part",choices=("all","history","early","late"),default="all")
    args=ap.parse_args()
    run(args.day,args.part)
