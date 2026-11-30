"""Inspect frozen PA–radius–time evidence without rerunning RET."""
import argparse
import base64
import json
import resource
import subprocess
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, dates as mdates
from matplotlib.colors import LogNorm
from PIL import Image

from experiments.ret_tracking.run_d6_angular_gaussian_tracking import DAYS, D2I
from experiments.ret_tracking.run_d2g_real_data_diagnostic import load_st0_volume
from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs,base,detection,track_color
from experiments.ret_tracking.d2j_whole_cme_h2 import polar_patch_addresses
from experiments.ret_tracking.d2_continuous_localization import circular_pa_diff_deg
from experiments.ret_tracking.d2_front_kinematics import compute_track_kinematics
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec

OUT=D2I.parent/"ret_d8_spatiotemporal_evidence_volume"
D7=D2I.parent/"ret_d7_motion_aware_gaussian_fitting"/"v03"
D6=D2I.parent/"ret_d6_angular_gaussian_tracking"/"v01"
PA=np.arange(360)
SLICES={"20101212":[40,80,90,100,110,120,130],"20240503":[25,110,210,250],"20240510":[12,24,41,90,176]}
KEYS={"20101212":[15,24,32,33,34,36,42,44],"20240503":[100,121,124],"20240510":[120,132,134,137]}
SECTORS={"20101212":[(110,20),(110,60),(40,20)],"20240503":[(110,20),(240,60)],"20240510":[(24,20),(24,60)]}


def projections(p,valid):
    count=valid.sum(axis=2)
    raw=np.where(valid,p,0.)
    total=raw.sum(axis=2,dtype=float)
    top=raw.max(axis=2)
    return (np.where(count,total,np.nan),np.where(count,top,np.nan),
            np.divide(total,count,out=np.full_like(total,np.nan),where=count>0)),count


def time_cells(times,values):
    """Observed samples occupy at most half the median cadence on either side."""
    d=np.diff(times)
    if np.any(d<=0):
        raise ValueError("UTC timestamps must increase")
    cadence=np.median(d) if len(d) else 1/48
    half=np.minimum(cadence/2,d/2)
    left=times-np.r_[cadence/2,half]
    right=times+np.r_[half,cadence/2]
    edges=[left[0]]
    out=[]
    for i,z in enumerate(values):
        if left[i]-edges[-1]>1e-9:
            out.append(np.full_like(z,np.nan,dtype=float))
            edges.append(left[i])
        out.append(z)
        edges.append(right[i])
    return np.asarray(edges),np.asarray(out)


def show_time(ax,t,z,axis,qc,top=None,norm=None):
    edges,val=time_cells(t,z)
    mesh=ax.pcolormesh(edges,axis,val.T,shading="flat" if len(axis)==val.shape[1]+1 else "auto",
                       cmap="inferno",vmin=0 if norm is None else None,vmax=top,norm=norm)
    delta=np.median(np.diff(t))/2
    for x,status in zip(t,qc):
        if status not in ("VALID","WARMUP"):
            ax.axvspan(x-delta,x+delta,color="deepskyblue",alpha=.19,lw=0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    return mesh


def centers_edges(a):
    return np.r_[a[0]-(a[1]-a[0])/2,(a[:-1]+a[1:])/2,a[-1]+(a[-1]-a[-2])/2]


def gather(day):
    data=Inputs(day)
    st=load_st0_volume(day)
    source=D2I/"arrays"/f"{day}_diagnostic_evidence.npz"
    with np.load(source) as z:
        p,valid,radius=z["maps"][:,0].copy(),z["valid"],z["radius"]
    n=len(data.times)
    assert p.shape==valid.shape==(n,360,len(radius))
    assert np.isfinite(p[valid]).all() and (p[valid]>=0).all()
    np.testing.assert_array_equal(radius,st["r_px"])
    np.testing.assert_array_equal(pd.to_datetime(st["ts_str"],utc=True),data.times)
    assert st["vol_ev"].shape==st["vol_val"].shape==(n,len(radius),360)
    st["vol_ev"]=st["vol_ev"].transpose(0,2,1)
    st["vol_val"]=st["vol_val"].transpose(0,2,1)
    assert np.all(np.diff(radius)>0)
    ts=data.times.to_numpy(dtype="datetime64[ns]")
    sec=ts.astype("int64")/1e9
    assert np.all(np.diff(sec)>0)
    pair=data.manifest.pair_index.to_numpy()
    assert len(set(pair))==len(pair)
    qc=data.qc.status.to_numpy(str)
    projections_out,count=projections(p,valid)
    archive=np.load(D6/day/"angular_profiles.npy")
    np.testing.assert_array_equal(np.isnan(projections_out[0]),np.isnan(archive[:,1]))
    np.testing.assert_array_equal(np.isnan(projections_out[1]),np.isnan(archive[:,0]))
    return dict(day=day,data=data,st=st,p=p,valid=valid,radius=radius,ts=ts,sec=sec,pair=pair,qc=qc,
                t=mdates.date2num(ts),proj=projections_out,count=count,archive=archive,source=source)


def record(rows,table,**data):
    rows.setdefault(table,[]).append(data)


def stats(folder,z,rows,meta):
    day,data,st,p,valid,radius,pair,qc,sec,ts,proj=(z[k] for k in
        ("day","data","st","p","valid","radius","pair","qc","sec","ts","proj"))
    s,a,mean=proj
    provenance=[]
    velocity_root=D2I.parent/"ret_d2j_whole_cme_h2"/day/"q"
    available=np.asarray(data.manifest.start_file.notna()&data.manifest.end_file.notna())
    excluded=~np.isin(qc,["VALID","WARMUP"])
    observed_count=np.count_nonzero(available)
    raw=z["archive"]
    max_q=[]
    with np.load(z["source"]) as original:
        original_maps=original["maps"]
        for i in range(len(pair)):
            np.testing.assert_array_equal(p[i],original_maps[i,0])
    dt=np.r_[np.nan,np.diff(sec)]
    for i,num in enumerate(pair):
        t=pd.Timestamp(ts[i],tz="UTC")
        local=dict(date=day,frame=i,pair=num,timestamp=t.isoformat(),qc=qc[i],subset=data.subset(i))
        pp=p[i]
        vv=valid[i]
        stv=st["vol_val"][i]
        stp=st["vol_ev"][i]
        good=vv&stv&np.isfinite(stp)
        positive=np.where(vv,pp,0.)
        inst=(stp>0)&good
        hist=(pp>0)&good
        overlap=(hist&inst).sum()
        detected=data.states[i]==1
        record(rows,"volume_input_audit",**local,available=bool(available[i]),valid=int(vv.sum()),shape=str(pp.shape),
               archive_exact=True,elapsed_previous_sec=dt[i],archive_pair_step=(pair[i]-pair[i-1] if i else None),
               gap_over_1_5_median=bool(dt[i]>1.5*np.median(dt[1:])),missing_inside_frame=not bool(available[i]))
        record(rows,"angular_projection_equivalence",**local,finite_rows=np.isfinite(s[i]).sum(),
               sum_max_abs=np.max(np.abs(np.nan_to_num(s[i]-raw[i,1])),initial=0.),
               max_max_abs=np.max(np.abs(np.nan_to_num(a[i]-raw[i,0])),initial=0.),
               support_min=z["count"][i].min(),support_max=z["count"][i].max())
        record(rows,"temporal_evidence_statistics",**local,mass=positive.sum(),maximum=positive.max(),
               valid_fraction=vv.mean(),observed_zero=(vv&(pp==0)).sum(),positive=(vv&(pp>0)).sum(),
               peak_pa=int(np.nansum(positive,axis=1).argmax()) if positive.max()>0 else np.nan,
               angular_sum_max=np.max(s[i],where=np.isfinite(s[i]),initial=0.),
               angular_mean_max=np.max(mean[i],where=np.isfinite(mean[i]),initial=0.))
        record(rows,"temporal_memory_diagnostics",**local,instantaneous_st0_available=True,
               detected_patches=int(detected.sum()),st0_positive_mass=float(np.maximum(stp[good],0).sum()),
               accumulated_mass=float(positive.sum()),ret_positive_st0_nonpositive_mass=float(positive[hist&~inst].sum()),
               simultaneous_positive_cells=int(overlap),comparable_valid_cells=int(good.sum()),
               trailing_archive_observations=int(((sec<=sec[i])&(sec>=sec[i]-21600)).sum()))
        qpath=velocity_root/f"pair_{num:03}.npz"
        qstats={}
        if qpath.exists():
            with np.load(qpath) as q:
                np.testing.assert_array_equal(q["valid"],vv)
                np.testing.assert_array_equal(q["radius_px"],radius)
                v=q["velocity_kms"]
                q_out=np.nan_to_num(q["q_out"],nan=0.)
                np.testing.assert_allclose(q_out.max(axis=2)[vv],pp[vv],rtol=1e-7,atol=1e-7)
                byv=np.where(vv[:,:,None],q_out,0.).sum(axis=(0,1))
                qstats=dict(channels=len(v),velocity_min=v.min(),velocity_max=v.max(),
                            mode_kms=v[byv.argmax()] if byv.max()>0 else np.nan)
                z.setdefault("qmode",{})[num]=(v,q_out.argmax(axis=2),q_out.max(axis=2)>0,qpath)
            provenance.append(dict(pair=int(num),path=str(qpath)))
        record(rows,"velocity_availability",**local,available=qpath.exists(),path=str(qpath) if qpath.exists() else "",**qstats)
        for center,width in [(t,1) for t in set(SLICES[day])|set(range(0,360,30))]+SECTORS[day]:
            select=np.abs(circular_pa_diff_deg(PA,center))<=width/2
            radial=np.where(vv[select],pp[select],0.).sum(axis=0)
            supported=np.any(vv[select],axis=0)
            record(rows,"radial_slice_statistics",**local,pa=center,sector_width_deg=width,
                   radial_valid=int(supported.sum()),mass=radial.sum(),
                   peak_radius_px=radius[radial.argmax()] if np.any(radial>0) else np.nan,
                   centroid_radius_px=(radial@radius/radial.sum()) if radial.sum()>0 else np.nan)
    values=p[valid]
    pos=values[values>0]
    record(rows,"evidence_volume_summary",date=day,shape=str(p.shape),dtype=str(p.dtype),
           evidence_bytes=p.nbytes,valid_bytes=valid.nbytes,observations=observed_count,
           valid_qc=int((qc=="VALID").sum()),warmup_qc=int((qc=="WARMUP").sum()),excluded=int(excluded.sum()),
           valid_fraction=valid.mean(),positive_count=pos.size,valid_zero_count=values.size-pos.size,
           positive_p50=np.median(pos),positive_p95=np.quantile(pos,.95),maximum=pos.max(),
           available_q=len(provenance),gaps=int(np.sum(dt>1.5*np.median(dt[1:]))),longest_gap_sec=np.nanmax(dt),
           radial_px_first=radius[0],radial_px_last=radius[-1],rsun_px=st["rsun_px"],
           relation_sum_max_corr=np.corrcoef(s[np.isfinite(s)],a[np.isfinite(a)])[0,1],
           relation_sum_mean_corr=np.corrcoef(s[np.isfinite(s)],mean[np.isfinite(mean)])[0,1])
    np.savez_compressed(folder/"evidence_volume.npz",evidence=p,spatial_valid=valid,qc=qc,timestamp_ns=ts.astype("int64"),
                        pair_index=pair,observation_available=available,qc_excluded=excluded,pa_deg=PA,radius_px=radius,
                        radius_rsun=st["r_rs"],radial_sum=s,radial_max=a,radial_mean=mean,radial_support=z["count"])
    meta[day]=dict(source=str(z["source"]),st0=str(D2I.parent/"ret_st0_spatiotemporal_evidence/evidence_volumes"/
            f"{day}_polar_evidence_volume.npz"),projection_archive=str(D6/day/"angular_profiles.npy"),
            detection_metadata=str(data.det_dir/"detection_metadata.json"),rd_manifest=str(data.pre/"01_rd_manifest.csv"),
            shape=list(p.shape),q_mapping=provenance,rsun_px=st["rsun_px"],
            source_layout="time, channel=0, PA, radius",output_layout="time, PA, radius")


def overviews(folder,z,scale):
    t,qc,r,p,valid=z["t"],z["qc"],z["radius"],z["p"],z["valid"]
    for kind in ("linear","log"):
        fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True,layout="constrained")
        for ax,values,title,top in zip(axes,z["proj"],("Radial sum","Radial maximum","Valid radial mean"),scale):
            norm=LogNorm(vmin=top*1e-5,vmax=top) if kind=="log" else None
            im=show_time(ax,t,values,centers_edges(PA),qc,top if norm is None else None,norm=norm)
            ax.set(ylabel="PA (deg)",title=title)
            fig.colorbar(im,ax=ax,shrink=.75)
        axes[-1].set_xlabel("UTC | cyan QC overlay; blank gaps; zero is dark on linear scale")
        fig.savefig(folder/f"PA_time_{kind}.png",dpi=120)
        plt.close(fig)
    for pas,name in ((list(range(0,360,30)),"overview"),(SLICES[z["day"]],"detail")):
        fig,axes=plt.subplots((len(pas)+2)//3,3,figsize=(15,3.05*((len(pas)+2)//3)),
                             sharex=True,sharey=True,squeeze=False,layout="constrained")
        for ax,pa in zip(axes.flat,pas):
            im=show_time(ax,t,np.where(valid[:,pa],p[:,pa],np.nan),centers_edges(r),qc,scale[1])
            ax.set(title=f"PA {pa}°",ylabel="Radius (px)")
            if name=="detail" and z.get("qmode"):
                num=36 if z["day"]=="20101212" else 134 if z["day"]=="20240510" else 137
                if num in z["qmode"]:
                    k=np.where(z["pair"]==num)[0][0]
                    if (p[k,pa]>0).any():
                        j=p[k,pa].argmax()
                        chan,mode,has,_=z["qmode"][num]
                        if has[pa,j]:
                            vv=chan[mode[pa,j]]
                            hours=np.array([0.,1.])
                            ax.plot(t[k]+hours/24,r[j]+kms_to_px_per_sec(vv,z["st"]["rsun_px"])*hours*3600,
                                    color="cyan",lw=1,label=f"{vv:g} km/s channel")
                            ax.legend(fontsize=7)
        for ax in axes.flat[len(pas):]:
            ax.set_visible(False)
        fig.colorbar(im,ax=list(axes.flat),label="RET positive evidence",shrink=.7)
        fig.savefig(folder/f"radius_time_{name}.png",dpi=105)
        plt.close(fig)
    fig,axs=plt.subplots(len(SECTORS[z["day"]]),1,figsize=(12,8),sharex=True,squeeze=False,layout="constrained")
    for ax,(pa,width) in zip(axs[:,0],SECTORS[z["day"]]):
        m=np.abs(circular_pa_diff_deg(PA,pa))<=width/2
        rs=np.where(valid[:,m],p[:,m],0).sum(axis=1)
        num=valid[:,m].sum(axis=1)
        avg=np.divide(rs,num,out=np.full_like(rs,np.nan),where=num>0)
        im=show_time(ax,t,avg,centers_edges(r),qc,scale[1])
        ax.set(title=f"Valid-PA mean | {pa}° ± {width/2:g}° ({m.sum()} bins)",ylabel="Radius (px)")
    fig.colorbar(im,ax=axs[:,0].tolist(),shrink=.7,label="RET positive evidence")
    fig.savefig(folder/"radius_time_sectors.png",dpi=115)
    plt.close(fig)


def orthogonal(folder,z,i,pa=110,rad=50):
    p,v,r,t,qc=z["p"],z["valid"],z["radius"],z["t"],z["qc"]
    k=np.abs(r-rad).argmin()
    im=np.where(v,p,np.nan)
    high=z["display_max"]
    fig,ax=plt.subplots(1,3,figsize=(15,4.4),layout="constrained")
    a=ax[0].pcolormesh(PA,r,im[i].T,shading="nearest",cmap="inferno",vmin=0,vmax=high)
    ax[0].axvline(pa,color="cyan",lw=.7)
    ax[0].axhline(r[k],color="cyan",lw=.7)
    show_time(ax[1],t,im[:,:,k],centers_edges(PA),qc,high)
    show_time(ax[2],t,im[:,pa,:],centers_edges(r),qc,high)
    for b in ax[1:]:
        b.axvline(t[i],color="cyan",lw=.8)
    ax[1].axhline(pa,color="cyan",lw=.8)
    ax[2].axhline(r[k],color="cyan",lw=.8)
    for b,title in zip(ax,("PA–Radius","PA–Time","Radius–Time")):
        b.set_title(title)
    fig.colorbar(a,ax=ax.tolist(),label="Evidence | same absolute scale",shrink=.7)
    fig.suptitle(z["data"].header(i))
    fig.savefig(folder/f"Pair{z['pair'][i]:03}_orthogonal.png",dpi=105)
    plt.close(fig)


def volume_figure(folder,z):
    p,v,t,r=z["p"],z["valid"],z["t"],z["radius"]
    hours=(t-t[0])*24
    fig=plt.figure(figsize=(13,6),layout="constrained")
    for k,threshold in enumerate((2.,5.)):
        ax=fig.add_subplot(1,2,k+1,projection="3d")
        ids=np.where(v&(p>=threshold))
        stride=max(1,int(np.ceil(len(ids[0])/14000)))
        i,j,l=(a[::stride] for a in ids)
        m=ax.scatter(j,r[l],hours[i],c=p[i,j,l],s=2,alpha=.4,cmap="inferno",
                     vmin=0,vmax=z["display_max"])
        ax.set(title=f"Display only ≥ {threshold:g} | {len(i):,} shown / {len(ids[0]):,}",
               xlabel="Circular PA (deg)",ylabel="Radius (px)",zlabel="Hours since first UTC")
    fig.colorbar(m,ax=fig.axes,shrink=.65,label="Evidence")
    fig.savefig(folder/"volume_3d.png",dpi=125)
    plt.close(fig)


def review_primary(folder,z,rows):
    data,p,v,st,sec,t,pair,qc,r=(z[k] for k in ("data","p","valid","st","sec","t","pair","qc","radius"))
    params=pd.read_csv(D7/"sequential_gaussian_parameters.csv").query("dataset=='20101212' and threshold==10")
    history=pd.read_csv(D7/"temporal_continuation_diagnostics.csv").query("dataset=='20101212' and threshold==10")
    props=pd.read_csv(D7/"residual_gaussian_proposals.csv").query("dataset=='20101212' and threshold==10 and accepted")
    patches=pd.read_csv(D7/"primary_patch_support_history.csv").query("threshold==10")
    py,px=polar_patch_addresses(r,data.geometry.sx,data.geometry.sy)
    id_ret=np.full((len(t),len(r)),np.nan)
    id_st0=np.full_like(id_ret,np.nan)
    fig,axes=plt.subplots(4,1,figsize=(13,11),sharex=True,layout="constrained")
    for ax,method in zip(axes,("T0","T1","T2","T2_weight1")):
        show_time(ax,t,z["proj"][0],centers_edges(PA),qc,z["scale"][0])
        g=params[params.method.eq(method)]
        records=history[history.method.eq(method)]
        events=props[props.method.eq(method)]
        birth=g.groupby("track_id").frame.transform("min").eq(g.frame)
        for (_,row),is_birth in zip(g.iterrows(),birth):
            i=int(row.frame)
            own=patches[patches.method.eq(method)&patches.track_id.eq(row.track_id)&patches.frame.eq(i)]
            count=int(own.owned.iloc[0]) if len(own) else 0
            c=track_color(int(row.track_id))
            ax.scatter(t[i],row.center,marker="*" if is_birth else "o",s=24 if is_birth else 10,
                       facecolors=c if count else "none",edgecolors=c)
            ax.scatter([t[i],t[i]],[(row.center-row.fwhm/2)%360,(row.center+row.fwhm/2)%360],
                       color=c,s=4)
            if method=="T2" and row.track_id==2:
                select=np.abs(circular_pa_diff_deg(PA,row.center))<=row.fwhm/2
                vals=np.where(v[i,select],p[i,select],0.).sum(axis=0)
                stv=st["vol_val"][i,select]
                inst=np.where(stv,np.maximum(st["vol_ev"][i,select],0),0).sum(axis=0)
                now=np.where(v[i,select],p[i,select],0.)
                common=stv&v[i,select]
                unconfirmed=float(now[common&(st["vol_ev"][i,select]<=0)].sum())
                vr=v[i,select].sum(axis=0)
                vs=stv.sum(axis=0)
                id_ret[i]=np.divide(vals,vr,out=np.full(len(r),np.nan),where=vr>0)
                id_st0[i]=np.divide(inst,vs,out=np.full(len(r),np.nan),where=vs>0)
                record(rows,"id2_radial_support",pair=int(pair[i]),timestamp=str(z["ts"][i]),assigned=count,
                       angular_center=row.center,fwhm=row.fwhm,ret_mass=vals.sum(),st0_mass=inst.sum(),
                       ret_without_positive_st0_mass=unconfirmed,
                       peak_r_px=r[vals.argmax()] if vals.max()>0 else np.nan,
                       st0_peak_r_px=r[inst.argmax()] if inst.max()>0 else np.nan)
            record(rows,"d7_track_volume_diagnostics",method=method,pair=int(pair[i]),frame=i,
                timestamp=str(z["ts"][i]),track_id=int(row.track_id),state="OBSERVED",
                birth=bool(is_birth),owned=count,center=row.center,fwhm=row.fwhm)
        for row in records[records.state.isin(["PREDICTED","TERMINATED"])].itertuples():
            old=g[g.track_id.eq(row.track_id)&g.frame.lt(row.frame)]
            if len(old):
                last=old.iloc[-1]
                ax.scatter(t[int(row.frame)],last.center,marker="x" if row.state=="PREDICTED" else "v",s=14,
                           color=track_color(int(row.track_id)))
                record(rows,"d7_track_volume_diagnostics",method=method,pair=int(row.pair),frame=int(row.frame),
                       track_id=int(row.track_id),timestamp=str(z["ts"][int(row.frame)]),state=row.state,
                       birth=False,owned=0,center=last.center,fwhm=last.fwhm)
        ax.set(ylabel=f"{method} | PA",ylim=(0,360),xlim=(t[10],t[43]+.02))
    axes[-1].set_xlabel("UTC | star = birth, hollow = observed with zero owned patches, x = predicted, v = terminated")
    fig.savefig(folder/"D7_tracks_PA_time.png",dpi=125)
    plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(13,8),sharex=True,layout="constrained")
    for ax,q,mask,title in ((axs[0],p,v,"Accumulated RET"),(axs[1],st["vol_ev"],st["vol_val"],"Current ST0 positive evidence")):
        sector=np.abs(circular_pa_diff_deg(PA,110))<=30
        n=mask[:,sector].sum(axis=1)
        y=np.where(mask[:,sector],np.maximum(q[:,sector],0),0).sum(axis=1)
        y=np.divide(y,n,out=np.full_like(y,np.nan),where=n>0)
        im=show_time(ax,t,y,centers_edges(r),qc,np.nanmax(y))
        fig.colorbar(im,ax=ax,shrink=.7)
        ax.set(title=f"{title} | 80°–140° valid PA mean",ylabel="Radius (px)",xlim=(t[10],t[43]+.02))
        for i in range(32,44):
            grid=data.owners[1][i]
            for name,ids,color in (("outer",[7,8],"cyan"),("trailing",[9],"lime")):
                m=np.isin(grid,ids)[py,px]&v[i]
                if m.any():
                    j,k=np.nonzero(m)
                    support=r[k]
                    line=float(np.quantile(support,.9))
                    ax.scatter(t[i],line,s=18,color=color)
                    if ax==axs[0]:
                        record(rows,"representative_structure_diagnostics",pair=int(pair[i]),timestamp=str(z["ts"][i]),
                               utc_unix=sec[i],structure=name,n_grid_cells=m.sum(),detected_reference_patches=int(np.isin(grid,ids).sum()),
                               pa_min=int(j.min()),pa_max=int(j.max()),r_min_px=float(support.min()),
                               r_p90_px=line,r_max_px=float(support.max()),ret_evidence_mass=float(p[i][m].sum()))
        for num in (15,33,34):
            ax.axvline(t[np.where(pair==num)[0][0]],color="white",lw=.65,ls=":")
    axs[-1].set_xlabel("UTC | cyan outer T7/T8 and green T9 radial P90 from B2 patch footprint")
    fig.savefig(folder/"ID2_memory_and_reference_radius.png",dpi=125)
    plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,layout="constrained")
    for ax,z0,name in zip(axes,(id_ret,id_st0),("ID 2 FWHM | RET","ID 2 FWHM | current ST0")):
        im=show_time(ax,t,z0,centers_edges(r),qc,np.nanmax(z0))
        ax.set(title=name,ylabel="Radius (px)",xlim=(t[10],t[43]+.02))
        fig.colorbar(im,ax=ax,shrink=.75)
        for num in (15,33,34):
            ax.axvline(t[np.where(pair==num)[0][0]],color="white",lw=.65,ls=":")
    axes[-1].set_xlabel("UTC | only archived observed ID 2 rows shown")
    fig.savefig(folder/"ID2_FWHM_radius_time.png",dpi=125)
    plt.close(fig)
    tab=pd.DataFrame(rows["representative_structure_diagnostics"])
    for key,g in tab.groupby("structure"):
        out=compute_track_kinematics(g.utc_unix.tolist(),g.r_p90_px.tolist(),[True]*len(g),st["rsun_px"])
        out.pop("v_front_kms_series")
        record(rows,"representative_slope_summary",structure=key,**out)


def rd_review(folder,z):
    rd=[]
    for i in np.flatnonzero(np.isin(z["pair"],KEYS[z["day"]])|
             ((z["day"]=="20101212")&(z["pair"]>=33)&(z["pair"]<=44))):
        num=z["pair"][i]
        data=z["data"]
        fig,ax=plt.subplots(1,3,figsize=(13,4),layout="constrained")
        base(ax[0],data.frame(i))
        detection(ax[0],data.states[i],data.meta,guides=False)
        for a,raw,mask,title in ((ax[1],z["st"]["vol_ev"][i],z["st"]["vol_val"][i],"Current ST0"),
                                 (ax[2],z["p"][i],z["valid"][i],"Accumulated RET")):
            image=np.where(mask,np.maximum(raw,0),np.nan)
            limit=z["display_max"] if title=="Accumulated RET" else z["st_display_max"]
            im=a.pcolormesh(PA,z["radius"],image.T,shading="nearest",vmin=0.,vmax=limit,cmap="inferno")
            fig.colorbar(im,ax=a,shrink=.65)
            a.set(title=title,xlabel="PA (deg)",ylabel="Radius (px)")
        fig.suptitle(data.header(i))
        png=folder/f"Pair{num:03}_RD_ST0_RET.png"
        fig.savefig(png,dpi=100)
        plt.close(fig)
        if z["day"]=="20101212" and 33<=num<=44:
            rd.append(png)
    if rd:
        images=[]
        for f in rd:
            with Image.open(f) as img:
                images.append(img.convert("RGB").quantize(colors=192))
        images[0].save(folder/"representative.gif",save_all=True,append_images=images[1:],duration=650,loop=0)


def explorer(folder,z):
    # Self-contained offline dataset. Display sampling in canvas leaves array values intact.
    p,v=z["p"],z["valid"]
    encoded=base64.b64encode(np.where(v,p,np.nan).astype("<f4").tobytes()).decode()
    payload=dict(n=len(p),nr=len(z["radius"]),pairs=z["pair"].tolist(),radius=z["radius"].tolist(),
                 times=z["sec"].tolist(),qc=z["qc"].tolist(),value=encoded,
                 max=float(z["display_max"]))
    script="""
const d=DATA;
const bytes=Uint8Array.from(atob(d.value),c=>c.charCodeAt(0));
const v=new Float32Array(bytes.buffer);
const t=document.querySelector('#t'), pa=document.querySelector('#pa'), r=document.querySelector('#r'), hi=document.querySelector('#hi');
t.max=d.n-1;r.max=d.nr-1;hi.value=d.max.toFixed(2);
const val=(i,j,k)=>v[(i*360+j)*d.nr+k];
const stamp=s=>new Date(s*1000).toISOString();
const e=d.times.slice(1).map((s,i)=>s-d.times[i]).sort((a,b)=>a-b);
const cadence=e[Math.floor(e.length/2)]||1800;
function index(x){
 let best=0;
 for(let i=1;i<d.n&&d.times[i]<=x+cadence/2;i++)best=i;
 return Math.abs(x-d.times[best])<=cadence/2?best:-1;
}
function paint(id,w,h,sample,lineX,lineY){
 const c=document.getElementById(id), ctx=c.getContext('2d');
 c.width=w;c.height=h;
 const image=ctx.createImageData(w,h);
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  const sampleValue=sample(x,h-1-y);
  const z=Math.min(1,Math.max(0,sampleValue/Math.max(.000001,+hi.value)));
  const at=(y*w+x)*4;
  const color=!Number.isFinite(z)?[208,208,208]:[255*Math.min(1,z*1.8),255*z**1.8,125*Math.sin(Math.PI*z)];
  image.data.set([...color,255],at);
 }
 ctx.putImageData(image,0,0);
 ctx.strokeStyle='#00dfff';ctx.beginPath();ctx.moveTo(lineX+.5,0);ctx.lineTo(lineX+.5,h);
 ctx.moveTo(0,h-lineY-.5);ctx.lineTo(w,h-lineY-.5);ctx.stroke();
}
function draw(){
 const i=+t.value,j=+pa.value,k=+r.value,w=440;
 const span=d.times[d.n-1]-d.times[0]||1;
 const xt=x=>index(d.times[0]+x*span/(w-1));
 const x=Math.round((d.times[i]-d.times[0])/span*(w-1));
 paint('slice',360,d.nr,(j,k)=>val(i,j,k),j,k);
 paint('pat',w,360,(a,j)=>xt(a)<0?NaN:val(xt(a),j,k),x,j);
 paint('rt',w,d.nr,(a,k)=>xt(a)<0?NaN:val(xt(a),j,k),x,k);
 document.querySelector('#info').textContent='Pair '+d.pairs[i]+' | '+stamp(d.times[i])+' | '+d.qc[i]+' | PA '+j+'° | radius '+d.radius[k].toFixed(2)+' px | evidence '+val(i,j,k).toPrecision(4);
}
[t,pa,r,hi].forEach(input=>input.oninput=draw);draw();
"""
    filename=folder/"evidence_explorer.html"
    filename.write_text("""<!doctype html><meta charset="utf-8"><title>RET D8 evidence explorer</title>
<style>body{background:#15171d;color:#eee;font:15px system-ui;padding:20px} label{display:block} section{display:flex;gap:20px;flex-wrap:wrap} canvas{image-rendering:pixelated;background:#999;width:100%;height:220px} article{min-width:330px;flex:1}</style>
<h1>RET D8 evidence explorer</h1><p>Absolute RET evidence. Gray = invalid or unsampled time. QC in observation label. UTC time runs left to right in the two time panels.</p>
<label>Observation <input type="range" id="t" value="35" min="0"></label>
<label>PA <input type="range" id="pa" min="0" max="359" value="110"></label>
<label>Radius bin <input type="range" id="r" min="0" value="28"></label>
<label>Display maximum <input type="number" id="hi" min=".001" step=".1"></label>
<p id="info"></p>
<section><article><h2>PA → × Radius ↑</h2><canvas id="slice"></canvas></article><article><h2>UTC → × PA ↑</h2><canvas id="pat"></canvas></article><article><h2>UTC → × Radius ↑</h2><canvas id="rt"></canvas></article></section><script>"""+
        script.replace("DATA",json.dumps(payload,separators=(",",":")),1)+"</script>",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",required=True)
    args=parser.parse_args()
    root=OUT/args.run_id
    root.mkdir(parents=True,exist_ok=False)
    rows,metadata={},{}
    start=perf_counter()
    sources=[gather(day) for day in DAYS]
    scales=[max(np.nanmax(z["proj"][i]) for z in sources) for i in range(3)]
    stmax=max(float(np.max(z["st"]["vol_ev"][z["st"]["vol_val"]],initial=0.)) for z in sources)
    for z in sources:
        day=z["day"]
        folder=root/day
        folder.mkdir()
        z.update(scale=scales,display_max=scales[1],st_display_max=stmax)
        stats(folder,z,rows,metadata)
        overviews(folder,z,scales)
        for i in np.flatnonzero(np.isin(z["pair"],KEYS[day])):
            orthogonal(folder,z,int(i),110 if day!="20240510" else 24)
        volume_figure(folder,z)
        rd_review(folder,z)
        explorer(folder,z)
        if day=="20101212":
            review_primary(folder,z,rows)
        print(day,"complete",flush=True)
    for name,table in rows.items():
        pd.DataFrame(table).to_csv(root/f"{name}.csv",index=False)
    (root/"volume_metadata.json").write_text(json.dumps(dict(
        checkpoint=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        units="positive D1-F1 outward-minus-static RET evidence in archived score units",
        pa="integer degrees, circular [0,360), no repeated endpoint",
        time="nanosecond UTC archive timestamps; no invented samples",days=metadata),indent=2))
    with ZipFile(root/"diagnostic_pngs.zip","w",ZIP_DEFLATED) as z:
        for p in sorted(root.glob("*/*.png")):
            z.write(p,p.relative_to(root))
    runtime=dict(seconds=perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (root/"runtime.json").write_text(json.dumps(runtime,indent=2))
    print(runtime)


if __name__=="__main__":
    main()
