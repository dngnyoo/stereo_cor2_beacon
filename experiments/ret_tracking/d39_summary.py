"""Measurement preview and D40 candidate preparation from frozen D39 arrays."""
import argparse
import json

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices,kms_to_px_per_sec
from experiments.ret_tracking.d38_bridge import bridge
from experiments.ret_tracking.run_d39 import Inputs,D38,MODES,OUT
from experiments.ret_tracking.d33_inputs import records,d29
from experiments.ret_tracking.d39_accumulate import radial

SUN_KM=695700.


def motion(frame,field,rsun):
    a=frame.dropna(subset=[field])
    if len(a)<3:
        return dict(n=len(a),speed=None,rmse_rsun=None,first=None,last=None)
    t=(a.utc.to_numpy(dtype=np.int64)-int(a.utc.iloc[0]))/1e9
    r=a[field].to_numpy()/rsun
    slope,base=np.polyfit(t,r,1)
    return dict(n=len(a),speed=slope*SUN_KM,rmse_rsun=float(np.sqrt(np.mean((r-slope*t-base)**2))),
                first=int(a.utc.iloc[0]),last=int(a.utc.iloc[-1]))


def history(d,frame,i,j):
    t=(d.utc-d.utc[0])/1e9
    win,_=get_trailing_window_indices(t,i,6.)
    _,slot=np.unravel_index(frame.q[j].argmax(),frame.q[j].shape)
    angle=int(np.unravel_index(frame.q[j].argmax(),frame.q[j].shape)[0])
    vel=d.velocity[i,angle,slot]
    if np.isfinite(vel):
        positions=d.rad[slot]+kms_to_px_per_sec(float(vel),d.rsun)*(t[win]-t[i])
        eligible=(positions>=d.rad[0])&(positions<=d.rad[-1])
    else:
        eligible=win==i
    return win,eligible,dict(peak_pa=d.pa[angle],peak_radius=d.rad[slot],velocity=vel,
        archived_neff=d.neff[i,angle,slot],trajectory_weights=np.exp((t[win]-t[i])/(3*3600)).tolist(),
        trajectory_in_radial_fov=eligible.tolist())


def run(root,day):
    d=Inputs(day)
    loc=root/day
    parsed=records(D38/day/"G0/decisions.jsonl.gz")
    for m in MODES:
        run=loc/m
        tr=[x for x in parsed if x["mode"]==m]
        data=pd.read_csv(run/"track_observation_measurements.csv")
        mem=pd.read_csv(run/"track_membership.csv")
        out=[]; tracks=[]; cache={}
        for tid,a in data.groupby("track"):
            a=a.sort_values("utc")
            first=a.utc.iloc[0]
            online=a[~a.historical]
            tracks.append(dict(track=tid,first_witness=int(first),confirmation=int(d.utc[int(mem[mem.track==tid].published.min())]),
                first_online=int(online.utc.min()),last_associated=int(a.utc.iloc[-1]),available_memberships=len(a),
                target_memberships=int(a.target.sum()),online_memberships=len(online),
                gaussian_only_online=int((online.online_p04==0).sum()),
                median_gaussian_cpa=float(a.gaussian_cpa.median()),median_fwhm=float(a.fwhm.median())))
            a.to_csv(run/"tracks"/f"T{tid:04d}"/"measurements.csv",index=False)
            variants={"V1":"q_peak_px","V2":"q_r90_px","V3":"positive_peak_px","V4":"positive_r90_px"}
            for v,f in variants.items():
                out.append(dict(track=tid,variant=v,**motion(a,f,d.rsun)))
            out.append(dict(track=tid,variant="V0",n=online.model_velocity.count(),speed=online.model_velocity.median()))
        pd.DataFrame(tracks).to_csv(run/"track_catalog_preview.csv",index=False)
        pd.DataFrame(out).to_csv(run/"motion_measurements.csv",index=False)
        prior={}; hist=[]
        for a in mem.sort_values(["track","frame"]).itertuples():
            i=a.frame; j=a.slot
            if i not in cache:
                cache[i]=d.frame(i)
            win,elig,diag=history(d,cache[i],i,j)
            before=prior.get(a.track,set())
            now=set(win[elig].tolist())
            hist.append(dict(track=a.track,pair=d.pair[i],window_pairs=d.pair[win].tolist(),
                radial_fov_window_overlap=len(now&before),radial_fov_window_union=len(now|before),
                exact_cell_support=False,**diag))
            prior[a.track]=now
        pd.DataFrame(hist).to_csv(run/"ret_history_overlap.csv",index=False)
        if day!="20101212":
            continue
        rows=[]; arrays={}
        for i in range(1,len(tr)):
            pair=d.pair[i]
            if not 30<=pair<=50 or d.meta.status.iloc[i]!="available":
                continue
            x,k=d.parts[i-1]
            f=d.frame(i)
            for j,tid in enumerate(tr[i-1]["ids"]):
                if not tid:
                    continue
                w=x["w"][k][j]
                b0,b1=bridge(d.signed[i-1],d.signed[i],w[:,None])
                centroid=radial(np.nansum(b0,axis=0),d.rad)["centroid"]
                prefix=f"p{pair}_t{tid}"
                arrays[prefix+"_B0"]=b0
                arrays[prefix+"_B1"]=b1
                for slot in range(len(f.params)):
                    cand=next((t for t in tr[i]["trials"] if t["track"]==tid and t["component"]==slot),{})
                    native,_,weight=d.maps(i,slot)
                    arrays[f"p{pair}_g{slot}_rd_positive"]=native[1]
                    arrays[f"p{pair}_g{slot}_rd_negative"]=native[2]
                    outer=d.rad>centroid if centroid is not None else np.zeros(len(d.rad),bool)
                    rows.append(dict(pair=pair,track=tid,previous_slot=j,candidate=slot,
                        current_confirmed_id=tr[i]["ids"][slot],centroid_px=centroid,
                        exterior_q=f.q[slot,:,outer].sum(),exterior_positive=float(np.nansum(native[1][:,outer])),
                        old_model=cand.get("old"),raw_corridor=cand.get("absolute"),s2=cand.get("s2"),
                        new_id=tr[i]["ids"][slot]))
        pd.DataFrame(rows).to_csv(run/"D40_candidates.csv",index=False)
        np.savez_compressed(run/"D40_bridge_fields.npz",**arrays)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--date",required=True,choices=d29.DAYS)
    parser.add_argument("--run-id",default="v01")
    args=parser.parse_args()
    run(OUT/args.run_id,args.date)
