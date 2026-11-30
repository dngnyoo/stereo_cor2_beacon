"""Saved-input full-day AGT replay and diagnostic tables."""
import argparse
import json
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d6_angular_tracker import Tracker, angular_fit, owners
from experiments.ret_tracking.d2_front_kinematics import compute_track_kinematics
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling, footprint_geometry, patch_scores
from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs
from experiments.ret_tracking.run_d2g_real_data_diagnostic import load_st0_volume
from experiments.ret_tracking.run_d2i_patch_ownership import OUT as D2I
from experiments.ret_tracking.run_d5_angular_profile_fitting import FWHM, profiles

OUT=D2I.parent/"ret_d6_angular_gaussian_tracking"
DAYS=("20101212","20240503","20240510")
METHODS=("D6-A","D6-B")
RULES=("O1_full","O1_fwhm","O2_full","O2_fwhm")


def iou(a,b):
    den=(a|b).sum()
    return (a&b).sum()/den if den else np.nan


def real(day,dest):
    start=perf_counter()
    inputs=Inputs(day)
    f=D2I/"arrays"/f"{day}_diagnostic_evidence.npz"
    with np.load(f) as saved:
        maps=saved["maps"][:,0]
        valid=saved["valid"]
        radius=saved["radius"]
    data=load_st0_volume(day)
    rsun=data["rsun_px"]
    np.testing.assert_array_equal(pd.to_datetime(data["ts_str"],utc=True),inputs.times)
    assert len(maps)==len(inputs.times)
    sampler=PatchSampling((256,256),inputs.geometry.sx,inputs.geometry.sy,radius)
    trackers={m:Tracker() for m in METHODS}
    old=pd.read_csv(D2I/"tables"/f"{day}_tracks.csv.gz").query("method=='I1'")
    owners_list={f"{m}_{rule}":[] for m in METHODS for rule in RULES}
    tables={key:[] for key in ("angular_candidate_parameters","angular_tracking_history","tracking_association_diagnostics",
                              "patch_ownership_summary","reference_fragmentation_diagnostics","leading_front_measurements")}
    previous={}
    profile_arrays=[]
    d2j=D2I.parent/"ret_d2j_whole_cme_h2"/day/"q"
    for i,t in enumerate(inputs.times):
        frame=inputs.frame(i)
        pair=frame["pair_idx"]
        status=frame["observation_status"]
        meta=dict(date=day,frame=i,pair=pair,timestamp=t.isoformat(),time_unix=t.timestamp(),qc=status,subset=inputs.subset(i))
        p=np.where(valid[i],maps[i],0)
        ps,_=profiles(p,valid[i],radius)
        profile_arrays.append(ps)
        detected=inputs.states[i]==1
        b2=inputs.owners[1][i]
        archive=old[old.frame.eq(i)]
        qpath=d2j/f"pair_{pair:03}.npz"
        spectra=None
        if qpath.exists():
            with np.load(qpath) as q:
                raw=np.nan_to_num(q["q_out"],nan=0.)
                spectra=sampler.sample(raw.transpose(2,0,1)),q["velocity_kms"]
        all_owners={("B2","baseline"):b2}
        for r in archive.itertuples():
            tables["angular_tracking_history"].append(dict(**meta,method="B2",track_id=r.track_id,
                state=r.state,observed=r.observed,center=r.cpa_d2_deg,sigma=np.nan,fwhm=np.nan,
                termination_reason="",misses=np.nan))
        for method,profile in zip(METHODS,ps):
            enabled=status in ("VALID","WARMUP")
            params,seeds,converged=angular_fit(profile) if enabled else (np.empty((0,3)),[],True)
            ids,tracks=trackers[method].step(params,t.timestamp())
            for j,(tid,z,peak) in enumerate(zip(ids,params,seeds)):
                tables["angular_candidate_parameters"].append(dict(**meta,method=method,track_id=tid,candidate=j,
                    initial_peak=peak,amplitude=z[0],center=z[1],sigma=z[2],fwhm=FWHM*z[2],converged=converged))
            for track,state,event in tracks:
                tables["angular_tracking_history"].append(dict(**meta,method=method,track_id=track.tid,state=state,
                    observed=state in ("ACTIVE","TENTATIVE"),center=track.params[1],sigma=track.params[2],
                    fwhm=FWHM*track.params[2],termination_reason=event if state=="TERMINATED" else "",
                    misses=track.misses,birth=event=="birth"))
            tables["tracking_association_diagnostics"].extend(dict(**meta,method=method,**x) for x in trackers[method].diagnostics)
            grids,support,unsupported=owners(p,valid[i],frame["val"],detected,sampler,params,ids)
            for rule,grid in grids.items():
                assert set(np.unique(grid))<={0,*ids}
                owners_list[f"{method}_{rule}"].append(grid)
                all_owners[method,rule]=grid
        if not len(METHODS):
            raise AssertionError("No ownership variants")
        reference=day=="20101212" and 33<=pair<=44
        outer=np.isin(b2,[7,8]) if reference else np.zeros_like(detected)
        trailing=(b2==9) if reference else np.zeros_like(detected)
        for (method,rule),grid in all_owners.items():
            base=dict(**meta,method=method,rule=rule)
            prev=previous.get((method,rule))
            far=0
            if method in METHODS:
                restricted=all_owners[method,rule.split("_")[0]+"_fwhm"]
                far=int(((grid>0)&(restricted==0)).sum())
            same_id=int(np.count_nonzero((grid>0)&(grid==prev))) if prev is not None else 0
            tables["patch_ownership_summary"].append(dict(**base,detected=int(detected.sum()),assigned=int((grid>0).sum()),
                unassigned=int((detected&(grid==0)).sum()),without_positive_support=unsupported,outside_all_fwhm=far,
                adjacent_assigned_iou=iou(grid>0,prev>0) if prev is not None else np.nan,same_id_pixels=same_id))
            previous[method,rule]=grid
            for tid in np.unique(grid[grid>0]):
                mask=grid==tid
                pix=np.repeat(np.repeat(mask,4,axis=0),4,axis=1)&support
                geom=footprint_geometry(grid,support,sampler,tid)
                radii=sampler.radius[pix]
                mode=np.nan
                if spectra is not None and pix.any():
                    values=spectra[0][:,pix].sum(axis=1)
                    if values.max()>0:
                        mode=spectra[1][values.argmax()]
                tables["leading_front_measurements"].append(dict(**base,track_id=tid,patches=int(mask.sum()),
                    minimum_r_px=radii.min(initial=np.inf) if len(radii) else np.nan,
                    radial_extent_px=np.ptp(radii) if len(radii) else np.nan,ret_mode_kms=mode,
                    leading_rsun=geom["leading_r_px"]/rsun,**geom))
                if reference:
                    nout=int((outer&mask).sum())
                    nin=int((trailing&mask).sum())
                    if nout or nin:
                        opix=np.repeat(np.repeat(outer&mask,4,axis=0),4,axis=1)&support
                        tables["reference_fragmentation_diagnostics"].append(dict(**base,track_id=tid,
                            outer_reference=int(outer.sum()),trailing_reference=int(trailing.sum()),outer_retained=nout,
                            trailing_retained=nin,competitor_absorbed=int((mask&(b2>0)&~outer&~trailing).sum()),
                            other_assigned=int((mask&~outer&~trailing).sum()),outer_leading_r_px=
                            sampler.radius[opix].max() if opix.any() else np.nan))
    for key,rows in tables.items():
        pd.DataFrame(rows).to_csv(dest/f"{key}.csv",index=False)
    for key,sequence in owners_list.items():
        np.save(dest/f"{key}_owners.npy",sequence)
    np.save(dest/"angular_profiles.npy",profile_arrays)
    summarize(dest,tables,rsun)
    return dict(seconds=perf_counter()-start,frames=len(maps))


def summarize(dest,tables,rsun):
    histories=pd.DataFrame(tables["angular_tracking_history"])
    fronts=pd.DataFrame(tables["leading_front_measurements"])
    life=[]
    for (method,tid),g in histories.groupby(["method","track_id"]):
        obs=g[g.observed]
        if obs.empty:
            continue
        last=g.iloc[-1]
        final=last.termination_reason if last.state=="TERMINATED" else "archive endpoint" if method=="B2" else "right censored"
        owned=set(fronts.loc[(fronts.method==method)&(fronts.track_id==tid),"frame"])
        target=g.subset.eq("EVALUATION").any()
        life.append(dict(method=method,track_id=tid,target_day=target,birth_frame=obs.frame.min(),
            last_observed_frame=obs.frame.max(),birth_pair=obs.pair.iloc[0],last_observed_pair=obs.pair.iloc[-1],
            termination_pair=last.pair,termination_reason=final,observed=len(obs),
            predicted=g.state.eq("PREDICTED").sum(),observed_without_owned_patch=int((~obs.frame.isin(owned)).sum()),
            last_owned_frame=max(owned,default=np.nan),duration_min=(obs.time_unix.max()-obs.time_unix.min())/60))
    life=pd.DataFrame(life)
    life.to_csv(dest/"track_lifecycle_summary.csv",index=False)
    kin=[]
    for (m,rule,tid),g in fronts.groupby(["method","rule","track_id"]):
        g=g.sort_values("frame")
        values=compute_track_kinematics(g.time_unix.tolist(),g.leading_r_px.tolist(),[True]*len(g),rsun)
        series=values.pop("v_front_kms_series")
        fronts.loc[g.index,"front_increment_kms"]=series
        kin.append(dict(method=m,rule=rule,track_id=tid,**values))
    fronts.to_csv(dest/"leading_front_measurements.csv",index=False)
    pd.DataFrame(kin).to_csv(dest/"kinematic_summary.csv",index=False)
    patches=pd.DataFrame(tables["patch_ownership_summary"])
    daily=[]
    for (method,rule),g in patches.query("subset=='EVALUATION'").groupby(["method","rule"]):
        h=histories.query("method==@method and subset=='EVALUATION'")
        daily.append(dict(method=method,rule=rule,frames=len(g),
            observed_candidates=int(h.observed.sum()),observed_tracks=h[h.observed].track_id.nunique(),
            target_births=int(sum((life.method==method)&(life.birth_frame>=g.frame.min()))),
            predictions=int(h.state.eq("PREDICTED").sum()),terminations=int(h.state.eq("TERMINATED").sum()),
            assigned=g.assigned.sum(),unassigned=g.unassigned.sum(),detected=g.detected.sum(),
            unsupported=g.without_positive_support.sum(),outside_fwhm=g.outside_all_fwhm.sum(),
            adjacent_iou=g.adjacent_assigned_iou.mean()))
    pd.DataFrame(daily).to_csv(dest/"daily_tracking_summary.csv",index=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",required=True)
    args=parser.parse_args()
    root=OUT/args.run_id
    root.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    times={}
    for day in DAYS:
        dest=root/day
        dest.mkdir()
        times[day]=real(day,dest)
        print(day,times[day],flush=True)
    (root/"runtime.json").write_text(json.dumps(dict(days=times,seconds=perf_counter()-started,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2))


if __name__=="__main__":
    main()
