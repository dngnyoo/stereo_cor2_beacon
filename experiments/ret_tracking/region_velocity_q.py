"""Read-only velocity archive audit and visualization."""
import json
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from experiments.ret_tracking import run_d9_spatiotemporal_ridges as d9
from experiments.ret_tracking.region_fuzzy_policy import stats, write
from experiments.ret_tracking.region_figures import polar, save
from experiments.ret_tracking.run_d10_motion_evidence import DAYS


def archive(day,z):
    meta=json.loads((d9.BASE/"volume_metadata.json").read_text())["days"][day]
    pairs=z["pair_index"]
    output={}
    rows=[]
    for info in meta["q_mapping"]:
        pair=info["pair"]
        i=int(np.flatnonzero(pairs==pair)[0])
        with np.load(info["path"]) as f:
            p=f["q_out"]
            v=f["valid"]
            vel=f["velocity_kms"]
            np.testing.assert_array_equal(f["radius_px"],z["radius_px"])
        np.testing.assert_array_equal(v,z["spatial_valid"][i])
        np.testing.assert_array_equal(vel,np.arange(20,2001,20))
        assert (p[np.isfinite(p)]>=0).all()
        reconstructed=np.nan_to_num(p,nan=0).max(axis=2)
        np.testing.assert_array_equal(reconstructed[v],z["evidence"][i][v])
        m=p[v]
        rows.append(dict(date=day,frame=i,pair=pair,utc=pd.Timestamp(z["timestamp_ns"][i],tz="UTC"),
            shape=str(p.shape),velocity_min=vel[0],velocity_max=vel[-1],velocity_spacing=vel[1]-vel[0],
            valid_voxels=v.sum(),finite_channels=np.isfinite(m).sum(),negative_channels=int((m<0).sum()),
            minimum=np.nanmin(m),maximum=np.nanmax(m),projection_exact=True,path=info["path"]))
        output[i]=p
    assert len(output)==dict(zip(DAYS,(31,3,4)))[day]
    return output,rows,float(meta["rsun_px"])


def availability(day,z,q,seg):
    rows=[]
    for f in range(1,len(seg)):
        a,b=f-1 in q,f in q
        rows.append(dict(date=day,from_pair=z["pair_index"][f-1],to_pair=z["pair_index"][f],
            to_utc=pd.Timestamp(z["timestamp_ns"][f],tz="UTC"),
            delta_s=(z["timestamp_ns"][f]-z["timestamp_ns"][f-1])/1e9,
            source_q=a,target_q=b,category="both" if a and b else "source_only" if a else "target_only" if b else "neither",
            admissible=bool(seg[f]>=0 and seg[f-1]==seg[f])))
    return rows


def peak_maps(q):
    peak=q.max(axis=-1)
    top=q.argmax(axis=-1)
    pad=np.pad(q,((0,0),(0,0),(1,1)),constant_values=-np.inf)
    maxima=(q>=pad[:,:,:-2])&(q>pad[:,:,2:])&(q>0)
    np.put_along_axis(maxima,top[...,None],False,axis=-1)
    secondary=np.where(maxima.any(axis=-1),np.where(maxima,q,-1).argmax(axis=-1),-1)
    width=(q>=peak[...,None]*.5).sum(axis=-1)
    return peak,top,secondary,width


def visualize(folder,day,z,q):
    vel=np.arange(20,2001,20)
    r=z["radius_px"]
    if day==DAYS[0]:
        i=int(np.flatnonzero(z["pair_index"]==36)[0])
        array=np.nan_to_num(q[i],nan=0)
        valid=z["spatial_valid"][i]
        peak,top,secondary,width=peak_maps(array)
        fig,axes=plt.subplots(2,4,figsize=(15,8),layout="constrained")
        for ax,val in zip(axes.ravel(),(60,200,280,500,580,1420,0)):
            x=peak if not val else array[:,:,val//20-1]
            im=polar(ax,np.where(valid,x,np.nan),r,peak.max(),f"{val} km/s" if val else "Velocity max")
        axes.ravel()[-1].axis("off")
        fig.colorbar(im,ax=axes.ravel(),label="Absolute positive differential RET")
        save(fig,folder/"Pair036_velocity_slices.png")
        fig,axs=plt.subplots(1,3,figsize=(14,5),layout="constrained")
        for ax,x,title,vmax in zip(axs,(20*(top+1),20*(secondary+1),width),
                                     ("Dominant km/s","Secondary local peak km/s","Half-max channel count"),(2000,2000,100)):
            im=polar(ax,np.where(valid&(peak>0)&(x>0),x,np.nan),r,vmax,title)
            fig.colorbar(im,ax=ax,shrink=.7)
        save(fig,folder/"Pair036_velocity_modes.png")
        primary=[("outer",100,(58,80)),("trailing",110,(36,52)),("nearby",40,(28,50))]
        frames=(i,)
    else:
        primary=[("NE",24,(30,100)),("streamer direction",110,(25,85))]
        frames=sorted(q)
    rows=[]
    fig,axes=plt.subplots(1,len(primary),figsize=(14,5),layout="constrained")
    for ax,(label,pa,(lo,hi)) in zip(axes,primary):
        for i in frames:
            arr=np.nan_to_num(q[i],nan=0)
            pa_r=np.flatnonzero((r>=lo)&(r<=hi))
            rb=pa_r[arr[pa,pa_r].max(axis=1).argmax()]
            for angular,radial in ((0,0),(-1,0),(1,0),(0,1),(0,-1)):
                pp,rr=(pa+angular)%360,rb+radial
                y=arr[pp,rr]
                pair=z["pair_index"][i]
                if day==DAYS[0] or angular==radial==0:
                    ax.plot(vel,y,lw=2 if angular==radial==0 else .8,alpha=1 if angular==radial==0 else .6,
                            label=f"Pair {pair} | PA {pp}° r={r[rr]:.1f}")
                for v,x in zip(vel,y):
                    rows.append(dict(pair=pair,landmark=label,pa=pp,radius_px=r[rr],velocity_kms=v,value=x,
                                     r_bin=rr,main_sample=angular==radial==0,valid=z["spatial_valid"][i,pp,rr]))
        ax.set(title=label,xlabel="Velocity (km/s)",ylabel="Absolute q_out")
        ax.legend(fontsize=7)
    write(folder,"velocity_profiles",rows)
    save(fig,folder/("Pair036_velocity_profiles.png" if day==DAYS[0] else "velocity_profiles.png"))


def run_q(root):
    start=perf_counter()
    target=root/"q_audit"
    target.mkdir()
    audit=[]
    transitions=[]
    for day in DAYS:
        folder=target/day
        folder.mkdir()
        with np.load(d9.BASE/day/"evidence_volume.npz") as z:
            item=dict(z)
        q,audit_day,_=archive(day,item)
        seg=pd.read_csv(d9.OUT.parent/"ret_d13_fuzzy_connectedness"/"v02"/day/"input_audit.csv").segment.to_numpy()
        trans=availability(day,item,q,seg)
        audit.extend(audit_day)
        transitions.extend(trans)
        visualize(folder,day,item,q)
    write(target,"q_availability",audit)
    write(target,"transition_availability",transitions)
    stats(target,start)
