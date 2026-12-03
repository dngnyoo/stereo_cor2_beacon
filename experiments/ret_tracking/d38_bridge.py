"""Read-only signed-RD bridge, deliberately isolated from scientific replay."""
import argparse
from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d33_inputs import load,d29,records
from experiments.ret_tracking.run_d31 import frame_at
from experiments.ret_tracking.run_d38 import D37,ARCHIVE,OUT


def bridge(previous,current,weight):
    positive=np.maximum(previous,0.)
    negative=np.maximum(-current,0.)
    return np.minimum(weight*positive,negative),weight*np.minimum(positive,negative)


def source(path):
    return next((p for p in Path(path).parts if p.lower() in ("science","beacon")),"unknown")


def header(path):
    if not Path(path).is_file():
        return {}
    h=fits.getheader(path)
    return {key:h.get(key) for key in ("EXPTIME","DATE-OBS","TIME-OBS","INSTRUME","DETECTOR","LEVEL","BUNIT")}


def inspect(root,day):
    loc=root/day/"bridge"
    loc.mkdir(parents=True)
    d,r,rsun,_,_=load(day,"B2-100")
    rd=ref.d19.d18.Inputs(day)
    z,_,_,_=ref.read(d29.base.D22,day)
    fits_rows=[a["model"] for a in records(ARCHIVE/day/"fitting/models.jsonl.gz") if a["mode"]=="O0"]
    prev_rows=[a for a in records(D37/day/"G0/decisions.jsonl.gz") if a["mode"]=="T0"]
    x,y=pa_r_to_xy(d.pa[:,None],r[None,:],rd.geometry.sx,rd.geometry.sy)
    signed=[]
    valid=[]
    for f,v in zip(rd.rd,rd.valid):
        mask=map_coordinates(v.astype(float),[y,x],order=1,mode="constant",cval=0.)>=1-1e-9
        a=map_coordinates(np.where(v,f,0.),[y,x],order=1,mode="constant",cval=0.)
        signed.append(np.where(mask,a,np.nan))
        valid.append(mask)
    signed=np.asarray(signed)
    valid=np.asarray(valid)
    shape=signed.shape
    direct=np.full(shape,np.nan,np.float32)
    amount=np.full(shape,np.nan,np.float32)
    dates=[]; candidates=[]; fields={}
    headers={}
    for i,a in rd.manifest.iterrows():
        b=rd.manifest.iloc[i-1] if i else None
        p=int(a.pair_index)
        previous_end=str(b.end_file) if b is not None else ""
        current_start=str(a.start_file)
        ids=[str(a.start_file),str(a.end_file)]
        if b is not None:
            ids=[str(b.start_file),str(b.end_file),*ids]
        for path in ids:
            if path not in headers:
                headers[path]=header(path)
        shared=b is not None and Path(previous_end).is_file() and Path(current_start).is_file() and (
               Path(previous_end).samefile(current_start))
        same_time=b is not None and pd.Timestamp(b.end_time)==pd.Timestamp(a.start_time)
        compatible=b is not None and a.unit==b.unit=="DN/s"
        dt=(int(d.times[i])-int(d.times[i-1]))/6e10 if i else None
        transition=bool(b is not None and source(b.end_file)!=source(a.end_file))
        reset=dt is None or dt>75 or not d.accepted[i] or not d.accepted[i-1]
        common=valid[i-1]&valid[i] if i else np.zeros_like(valid[i])
        reason=("first_observation" if b is None else "same_utc_different_original" if same_time and not shared else
                "different_original" if not shared else "qc_excluded" if not d.accepted[i] or not d.accepted[i-1] else
                "temporal_reset" if reset else "incompatible_units" if not compatible else
                "empty_common_fov" if not common.any() else "available")
        previous_seconds=float(b.delta_t_min)*60 if b is not None else None
        current_seconds=float(a.delta_t_min)*60
        expo=[headers[path].get("EXPTIME") for path in ids]
        dates.append(dict(pair=p,frame=i,utc=a.end_time,target=bool(d.target[i]),prev_pair=int(b.pair_index) if b is not None else None,
            prev_start_utc=b.start_time if b is not None else None,prev_end_utc=b.end_time if b is not None else None,
            current_start_utc=a.start_time,current_end_utc=a.end_time,previous_start_file=str(b.start_file) if b is not None else None,
            previous_end_file=previous_end,current_start_file=current_start,current_end_file=str(a.end_file),
            previous_source=source(previous_end),current_start_source=source(current_start),current_end_source=source(a.end_file),
            exposures=expo,previous_rd_seconds=previous_seconds,current_rd_seconds=current_seconds,rd_gap_minutes=dt,
            qc=z["qc"][i],previous_qc=z["qc"][i-1] if i else None,exact_shared=shared,same_nominal_utc=same_time,
            transition=transition,reset=reset,common_pixels=int(common.sum()),status=reason))
        if reason!="available":
            continue
        f0,f1=signed[i-1],signed[i]
        direct[i]=np.where(common,bridge(f0,f1,1.)[0],np.nan)
        amount[i]=np.where(common,bridge(f0*previous_seconds,f1*current_seconds,1.)[0],np.nan)
        if day!="20101212" or not 30<=p<=50:
            continue
        x0,k0,_,_=frame_at(d,i-1,fits_rows[i-1])
        x1,k1,_,now=frame_at(d,i,fits_rows[i])
        ids=prev_rows[i-1]["ids"]
        for j,(track,w) in enumerate(zip(ids,x0["w"][k0])):
            if not track:
                continue
            a0,b0=bridge(f0,f1,w[:,None])
            c=np.where(common,a0,np.nan)
            c2=np.where(common,b0,np.nan)
            prior=np.where(common,w[:,None]*np.maximum(f0,0),np.nan)
            fields[f"p{p}_t{track}_direct"]=c
            fields[f"p{p}_t{track}_weighted"]=c2
            fields[f"p{p}_t{track}_previous_owned_positive"]=prior
            fields[f"p{p}_t{track}_current_q"]=now.q
            row=next((t for t in prev_rows[i]["states"] if t["track"]==track),None)
            mass=np.nansum(c,axis=0)
            centroid=float(mass@r/mass.sum()) if mass.sum() else None
            for k,q in enumerate(now.q):
                current=np.where(common,x1["w"][k1][k,:,None]*np.maximum(f1,0.),np.nan)
                fields[f"p{p}_g{k}_current_owned_positive"]=current
                outer=(r>centroid) if centroid is not None else np.zeros(len(r),bool)
                candidates.append(dict(pair=p,track=track,previous_slot=j,current_slot=k,
                    rate_bridge=float(np.nansum(c)),alternative_weighted=float(np.nansum(c2)),
                    previous_owned_positive=float(np.nansum(prior)),bridge_centroid_px=centroid,
                    current_positive_outside=float(np.nansum(current[:,outer])),
                    current_q_outside=float(q[:,outer].sum()),predicted_current_px=row["predicted_px"] if row else None,
                    previous_anchor_utc=row["anchor_utc"] if row else None,elapsed_min=dt))
    pd.DataFrame(dates).to_csv(loc/"shared_rd_observations.csv",index=False)
    pd.DataFrame(candidates).to_csv(loc/"polarity_bridge_candidates.csv",index=False)
    pd.DataFrame([dict(path=p,**h) for p,h in headers.items()]).to_csv(loc/"original_metadata.csv",index=False)
    np.savez_compressed(loc/"signed_bridge.npz",signed=signed,valid=valid,bridge_rate=direct,bridge_delta_dn=amount,
        pair=d.pairs,utc=d.times,target=d.target,pa=d.pa,radius=r,rsun=rsun,**fields)


def synthetic(root):
    loc=root/"synthetic"
    loc.mkdir(parents=True,exist_ok=True)
    r=np.arange(101.)
    g=lambda m,s=3.:np.exp(-.5*((r-m)/s)**2)
    cases={
        "outward":(g(30),g(42),g(54)),
        "expanding":(g(30,2),g(42,4),g(54,7)),
        "stationary_brightening":(g(42),2*g(42),3*g(42)),
        "stationary_fading":(3*g(42),2*g(42),g(42)),
        "bright_artifact":(0*g(42),g(42),0*g(42)),
        "dark_artifact":(g(42),0*g(42),g(42)),
        "streamer_variation":(g(42,15),1.5*g(42,15),g(42,15)),
        "two_outward":(g(30)+g(52),g(42)+g(59),g(54)+g(66)),
        "unrelated_bright":(0*g(42),g(42),g(75)),
        "weak_tail_transfer":(0*g(42),g(42),g(66)+1e-5*g(42)),
        "variable_brightness":(2*g(30),.2*g(42),1.5*g(54)),
        "nonshared":(g(30),g(42),g(54)),
    }
    table=[]; arrays={}
    for case,(a,b,c) in cases.items():
        prev=b-a
        curr=c-(g(67) if case=="nonshared" else b)
        first,second=bridge(prev,curr,.6)
        centroid=float(first@r/first.sum()) if first.sum() else None
        table.append(dict(case=case,shared=case!="nonshared",bridge=first.sum(),
            alternative=second.sum(),previous_positive=np.maximum(prev,0).sum(),
            current_positive=np.maximum(curr,0).sum(),
            outer_positive=np.maximum(curr[r>centroid],0).sum() if centroid is not None else None))
        arrays[case]=np.stack((a,b,c,prev,curr,first,second))
    pd.DataFrame(table).to_csv(loc/"polarity_bridge_controls.csv",index=False)
    np.savez_compressed(loc/"polarity_bridge_controls.npz",radius=r,**arrays)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--date",choices=(*d29.DAYS,"synthetic"),required=True)
    parser.add_argument("--run-id",default="v01")
    a=parser.parse_args()
    root=OUT/a.run_id
    synthetic(root) if a.date=="synthetic" else inspect(root,a.date)
