"""Extract diagnostic outward paths directly from the saved D8 evidence volume."""
import argparse
import csv
import json
import resource
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, dates as mdates
from PIL import Image

from experiments.ret_tracking import run_d8_evidence_volume as d8
from experiments.ret_tracking.d9_outward_ridges import dynamic,exclude,segments,radial_peaks,sequential,path_statistics
from experiments.ret_tracking.run_d2g_real_data_diagnostic import V_GRID_KMS,load_st0_volume
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.d2j_whole_cme_h2 import polar_patch_addresses
from experiments.ret_tracking.render_d2i_visualization_v2 import Inputs,base,detection
from experiments.ret_tracking.render_d6_angular_tracking import export

OUT=d8.OUT.parent/"ret_d9_spatiotemporal_ridge_tracking"
BASE=d8.OUT/"v02"
V_MAX=float(V_GRID_KMS.max())
HEIGHTS=(1.5,2.,5.)
WINDOWS=(4,6)
VIEWS={"20101212":[40,80,90,100,110,120,130],"20240503":[110,240],"20240510":[12,24,41]}
KEYS={"20101212":[15,32,33,34,36,42,44],"20240503":[100,121,124],"20240510":[120,132,134,137]}
FIELDS=dict(path_summary="date path_id method setting pa pass_id start_frame end_frame start_pair end_pair termination cumulative mean minimum duration_s net_px speed_px_hr speed_step_sd_px_hr positive_steps stationary_steps n n_supported n_at_least_1_5 n_unsupported max_interval_sec outward_over_one_bin speed_kms st0_positive patch_supported longest_ret_without_patch longest_ret_without_st0 ref_outer ref_trailing",
            points="date path_id pa frame pair timestamp radial_bin radius_px evidence",
            path_observation_support="date path_id method setting pa frame pair st0 st0_valid patch_detected reference_owner ret_positive",
            radial_peak_candidates="date frame pair pa radial_bin radius_px height local_three_bin_mass",
            path_score_diagnostics="date path_id pa window start_pair end_pair pass_id exclusion_bins endpoint_score duration_s mean cumulative net_px outward_over_one_bin",
            adjacent_pa_path_diagnostics="date frame pair pa supported_bins neighbor_pa overlap_bins",
            reference_path_comparison="date path_id method setting pa pair frame radius_px evidence reference_owner",
            d7_comparison="date method track_id pair state assigned center fwhm r1_points_in_fwhm r2_points_in_fwhm")


class Tables:
    def __init__(self,root):
        self.root=root
        self.files={}
        self.writers={}

    def write(self,table,**values):
        if table not in self.writers:
            f=(self.root/f"{table}.csv").open("x",newline="")
            self.files[table]=f
            columns=FIELDS.get("points" if table in ("r1_path_points","r2_path_points") else table)
            w=csv.DictWriter(f,fieldnames=columns.split() if columns else list(values),lineterminator="\n")
            self.writers[table]=w
            w.writeheader()
        self.writers[table].writerow(values)

    def close(self):
        for f in self.files.values():
            f.close()


def longest(flags):
    bounds=np.flatnonzero(np.diff(np.r_[False,flags,False]))
    return int(np.diff(bounds)[::2].max(initial=0))


def synth_scene(kind):
    radius=np.arange(22.,123.)
    dt=np.full(9,1800.)
    if kind=="long gap":
        dt[4]=16200.
    t=np.r_[0,np.cumsum(dt)]
    j=np.arange(len(t))
    tracks=[(35+3*j,np.full(len(t),7.))]
    if kind=="accelerating":
        tracks=[(35+j+.36*j*j,np.full(len(t),7.))]
    if kind=="slow repeated bins":
        tracks=[(35+.38*j,np.full(len(t),7.))]
    if kind=="outer trailing":
        tracks=[(50+4*j,np.full(len(t),7.)),(35+1.2*j,np.full(len(t),4.))]
    if kind=="nearby ridges":
        tracks=[(35+2.0*j,np.full(len(t),7.)),(40+2*j,np.full(len(t),4.))]
    if kind=="stationary":
        tracks=[(np.full(len(t),55.),np.full(len(t),8.))]
    if kind=="inward":
        tracks=[(70-3*j,np.full(len(t),8.))]
    if kind=="sequential distinct":
        tracks=[(35+3*j,np.where(j<5,7.,0)),(62+2*(j-5),np.where(j>=5,7.,0))]
    if kind=="weak near strong":
        tracks=[(42+2*j,np.full(len(t),7.)),(34+j,np.full(len(t),1.2))]
    p=np.zeros((len(t),len(radius)))
    for r,a in tracks:
        p+=a[:,None]*np.exp(-.5*((radius[None,:]-r[:,None])/1.15)**2)
    if kind=="noise":
        tracks=[]
        rng=np.random.default_rng(2029)
        p[:]=0.
        for k in range(len(t)):
            p[k,rng.choice(len(radius),4,replace=False)]=rng.uniform(1,6,4)
    if kind=="temporary missing":
        p[4]=0.
    if kind=="persistent tails":
        for k in range(1,len(t)):
            p[k]+=.7*p[k-1]
    available=np.ones(len(t),bool)
    if kind=="temporary missing":
        available[4]=False
    return t,radius,p,tracks,available


def windows(s,n):
    if len(s)<n:
        return
    starts=sorted(set(range(0,len(s)-n+1,n//2))|{len(s)-n})
    for a in starts:
        yield np.asarray(s[a:a+n])


def synthetic(tables,folder):
    scenes=("constant","accelerating","slow repeated bins","outer trailing","nearby ridges","stationary","inward",
            "noise","temporary missing","long gap","sequential distinct","weak near strong","persistent tails")
    fig,axes=plt.subplots(5,3,figsize=(13,13),layout="constrained",squeeze=False)
    for name,ax in zip(scenes,axes.flat):
        t,r,p,truth,avail=synth_scene(name)
        seg=list(segments(t,avail,np.zeros(len(t),bool),np.r_[False,np.diff(t)>3000]))
        for mode in ("R1","R2"):
            for setting in HEIGHTS if mode=="R1" else (4,6):
                out=[]
                for frames in seg:
                    if mode=="R1":
                        peaks={i:[(j,p[i,j]) for j in radial_peaks(p[i],np.ones(len(r),bool)) if p[i,j]>=setting] for i in frames}
                        out.extend(t for t,_ in sequential(peaks,frames,r,t,8.,V_MAX))
                    else:
                        for window in windows(frames,setting):
                            y=p[window,None,:]
                            mask=np.ones_like(y,bool)
                            paths,_=dynamic(y,mask,window,t,r,8.,V_MAX)
                            second,_=dynamic(y,exclude(mask,paths,1),window,t,r,8.,V_MAX)
                            out.extend(list(zip(window,path[0])) for path in (paths,second) if path[0,0]>=0)
                scales=[path_statistics(np.asarray([f for f,_ in a]),np.asarray([j for _,j in a]),r,t,
                                         np.array([p[f,j] for f,j in a])) for a in out]
                descriptions=[]
                for truth_r,truth_a in truth:
                    candidates=[]
                    for path,st in zip(out,scales):
                        good=[(f,j) for f,j in path if truth_a[f]>0]
                        if good:
                            f,j=np.array(good).T
                            err=r[j]-truth_r[f]
                            localization=np.mean(np.abs(err))
                            frac=np.mean(np.abs(err)<=2)
                            target=np.polyfit(t[f],truth_r[f],1)[0]*3600 if len(f)>1 else np.nan
                            candidates.append((int((np.abs(err)<=2).sum()),-localization,frac,st["speed_px_hr"]-target))
                    best=max(candidates,default=(0,np.nan,0,np.nan))
                    descriptions.append(best)
                switches=0
                false=0
                for path,st in zip(out,scales):
                    if not st["outward_over_one_bin"] or st["n"]<3:
                        continue
                    identities=[]
                    for i,j in path:
                        active=[(abs(x[i]-r[j]),k) for k,(x,a) in enumerate(truth) if a[i]>0]
                        distance,k=min(active,default=(np.inf,-1))
                        identities.append(k if distance<=2 else -1)
                    sequence=[j for j in identities if j>=0]
                    switches+=sum(a!=b for a,b in zip(sequence,sequence[1:]))
                    false+=not sequence or name in ("stationary","inward")
                gap_crossings=sum(any(not any(a in s and b in s for s in seg) for (a,_),(b,_) in zip(path,path[1:])) for path in out)
                tables.write("synthetic_path_validation",case=name,method=mode,setting=setting,truth=len(truth),
                    extracted=len(out),candidate_outward=sum(s["outward_over_one_bin"] and s["n"]>=3 for s in scales),
                    false_outward=false,switches=switches,gap_crossings=gap_crossings,
                    truth_near_points=str([q[0] for q in descriptions]),
                    truth_mean_abs_radius_error_px=str([-float(q[1]) for q in descriptions]),
                    truth_speed_error_px_hr=str([float(q[3]) for q in descriptions]),
                    missed_truths=sum(q[0]<3 for q in descriptions))
                if (mode,setting)==("R2",4):
                    for path in out:
                        f,j=np.asarray(path).T
                        ax.plot(t[f]/3600,r[j],color="cyan",lw=.6)
        ax.pcolormesh(t/3600,r,p.T,shading="nearest",cmap="inferno",vmin=0,vmax=8,zorder=-1)
        for k,a in truth:
            ax.plot(t/3600,np.where(a>0,k,np.nan),ls="--",color="lime",lw=.7)
        ax.set(title=name,xlabel="hours",ylabel="radius px")
    for ax in axes.flat[len(scenes):]:
        ax.set_visible(False)
    fig.savefig(folder/"synthetic_radius_time.png",dpi=120)
    plt.close(fig)


def real(day,folder,tables,scale):
    data=Inputs(day)
    st=load_st0_volume(day)
    with np.load(BASE/day/"evidence_volume.npz") as z:
        p,v,r,ts,pairs,available,qc,excluded,angular=(z[k] for k in (
            "evidence","spatial_valid","radius_px","timestamp_ns","pair_index","observation_available",
            "qc","qc_excluded","radial_sum"))
    seconds=ts/1e9
    fmt=pd.to_datetime(ts,utc=True)
    archive=pd.read_csv(BASE/"volume_input_audit.csv").query("date==@day_num",local_dict=dict(day_num=int(day)))
    np.testing.assert_array_equal(pairs,archive.pair)
    np.testing.assert_array_equal(pd.to_datetime(archive.timestamp,utc=True),fmt)
    np.testing.assert_array_equal(pd.to_datetime(st["ts_str"],utc=True),fmt)
    np.testing.assert_array_equal(r,st["r_px"])
    np.testing.assert_array_equal(data.qc.status.to_numpy(str),qc)
    gap=archive.gap_over_1_5_median.to_numpy(bool)
    parts=list(segments(seconds,available,excluded,gap))
    frameset={i for part in parts for i in part}
    sy,sx=polar_patch_addresses(r,data.geometry.sx,data.geometry.sy)
    raw_patches=(data.states==1)[:,sy,sx]
    owners=data.owners[1][:,sy,sx]
    sve=st["vol_ev"].transpose(0,2,1)
    sv=st["vol_val"].transpose(0,2,1)
    stamps=[x.isoformat() for x in fmt]
    num=0
    views=defaultdict(list)
    short=[]
    maps=np.zeros_like(v)
    r1_maps=np.zeros_like(v)
    candidates=defaultdict(dict)
    saved_dp=[]
    accepted=np.where(available&~excluded)[0]
    for i in range(len(p)):
        peaks_n=0
        raw_candidates=[radial_peaks(p[i,j],v[i,j]) for j in range(360)] if i in frameset else []
        for pa,idx in enumerate(raw_candidates):
            cells=p[i,pa]
            peaks_n+=len(idx)
            candidates[pa][i]=[(b,cells[b]) for b in idx if cells[b]>=HEIGHTS[0]]
            for b in idx:
                local=slice(max(0,b-1),b+2)
                if cells[b]>=HEIGHTS[0]:
                    tables.write("radial_peak_candidates",date=day,frame=i,pair=int(pairs[i]),pa=pa,radial_bin=b,
                                 radius_px=r[b],height=cells[b],local_three_bin_mass=np.where(v[i,pa,local],cells[local],0.).sum())
        tables.write("input_audit",date=day,frame=i,pair=int(pairs[i]),timestamp=stamps[i],valid_voxels=int(v[i].sum()),
                     available=bool(available[i]),qc=qc[i],shape=str(p[i].shape),rsun_px=st["rsun_px"],
                     local_maxima=peaks_n,ret_max=float(p[i][v[i]].max(initial=0.)),
                     valid_zero=int((v[i]&(p[i]==0)).sum()))
        if gap[i] or excluded[i] or not available[i] or pairs[i] in KEYS[day]:
            tables.write("gap_diagnostics",date=day,frame=i,pair=int(pairs[i]),previous_pair=int(pairs[i-1]) if i else None,
                         elapsed_sec=float(seconds[i]-seconds[i-1]) if i else None,original_qc=qc[i],long_gap=bool(gap[i]),
                         available=bool(available[i]),segment_starts=bool(any(s[0]==i for s in parts)),
                         gap_bridge_allowed=False,p_max=float(p[i].max()))

    def store(path,pa,method,setting,part_pass,reason):
        nonlocal num
        num+=1
        fr,bi=np.asarray(path).T
        score=path_statistics(fr,bi,r,seconds,p[fr,pa,bi])
        st0=sve[fr,pa,bi]
        stvalid=sv[fr,pa,bi]
        patch=raw_patches[fr,pa,bi]
        ref=owners[fr,pa,bi]
        hasp=p[fr,pa,bi]>0
        ident=f"{day}-{num:06d}"
        tables.write("path_summary",date=day,path_id=ident,method=method,setting=setting,pa=pa,pass_id=part_pass,
            start_frame=fr[0],end_frame=fr[-1],start_pair=pairs[fr[0]],end_pair=pairs[fr[-1]],termination=reason,
            speed_kms=kms_to_px_per_sec(1.,st["rsun_px"])**-1*score["speed_px_hr"]/3600,
            st0_positive=int(((st0>0)&stvalid).sum()),patch_supported=int(patch.sum()),
            longest_ret_without_patch=longest(hasp&~patch),longest_ret_without_st0=longest(hasp&stvalid&(st0<=0)),
            ref_outer=int(np.isin(ref,[7,8]).sum()) if day=="20101212" else 0,
            ref_trailing=int((ref==9).sum()) if day=="20101212" else 0,**score)
        if method=="R2":
            tables.write("path_score_diagnostics",date=day,path_id=ident,pa=pa,window=setting,
                         start_pair=pairs[fr[0]],end_pair=pairs[fr[-1]],pass_id=part_pass,
                         exclusion_bins=1 if part_pass=="secondary" else 0,endpoint_score=score["cumulative"],
                         **{k:score[k] for k in ("duration_s","mean","cumulative","net_px","outward_over_one_bin")})
        if (method=="R1" and setting==2.) or (method=="R2" and setting==6 and part_pass!="exact exclusion"):
            ok=score["outward_over_one_bin"] and score["n"]>=3
            if ok:
                (maps if method=="R2" else r1_maps)[fr,pa,bi]=hasp
            if pa in VIEWS[day]:
                views[pa,method].append((fr,bi,score,part_pass))
            if ok and pa%4==0:
                short.append((pa,fr,bi,part_pass,method))
        for i,b,a,support,detect,owner,pos in zip(fr,bi,st0,stvalid,patch,ref,hasp):
            tables.write(f"{method.lower()}_path_points",date=day,path_id=ident,pa=pa,frame=i,pair=pairs[i],
                         timestamp=stamps[i],radial_bin=b,radius_px=r[b],evidence=p[i,pa,b])
            tables.write("path_observation_support",date=day,path_id=ident,method=method,setting=setting,pa=pa,
                         frame=i,pair=pairs[i],st0=float(a) if support else "",st0_valid=bool(support),
                         patch_detected=bool(detect),reference_owner=int(owner),ret_positive=bool(pos))
            if day=="20101212" and 33<=pairs[i]<=44 and owner in (7,8,9):
                tables.write("reference_path_comparison",date=day,path_id=ident,method=method,setting=setting,
                             pa=pa,pair=pairs[i],frame=i,radius_px=r[b],evidence=p[i,pa,b],reference_owner=owner)

    for part in parts:
        for pa in range(360):
            for h in HEIGHTS:
                c={i:[q for q in candidates[pa][i] if q[1]>=h] for i in part}
                for track,why in sequential(c,part,r,seconds,st["rsun_px"],V_MAX):
                    store(track,pa,"R1",h,"sequential",why)
        for length in WINDOWS:
            for f in windows(part,length):
                original,acc=dynamic(p[f],v[f],f,seconds,r,st["rsun_px"],V_MAX)
                second,_=dynamic(p[f],exclude(v[f],original,1),f,seconds,r,st["rsun_px"],V_MAX)
                focus=VIEWS[day]
                alt,_=dynamic(p[f][:,focus],exclude(v[f][:,focus],original[focus],0),f,seconds,r,st["rsun_px"],V_MAX)
                for label,model,angles in (("unsuppressed",original,range(360)),("secondary",second,range(360)),
                                            ("exact exclusion",alt,focus)):
                    for pa,path in zip(angles,model):
                        if path[0]>=0:
                            store(list(zip(f,path)),pa,"R2",length,label,"fixed window end")
                if day=="20101212" and pairs[f[0]] in (34,35,36) and length==4:
                    saved_dp.append((f,acc[:,110].copy(),original[110],second[110]))
    pnext=np.roll(maps,-1,axis=1)
    overlaps=(maps&pnext).sum(axis=2)
    for i,pa in np.argwhere(maps.any(axis=2)):
        tables.write("adjacent_pa_path_diagnostics",date=day,frame=i,pair=pairs[i],pa=pa,
                     supported_bins=int(maps[i,pa].sum()),neighbor_pa=(pa+1)%360,overlap_bins=int(overlaps[i,pa]))
    np.savez_compressed(folder/"path_support.npz",r1=r1_maps,r2=maps)
    render_real(folder,day,data,p,v,sve,sv,r,fmt,pairs,qc,angular,views,short,maps,r1_maps,saved_dp,scale,tables)


def draw_path(ax,view,t,r,minimal=False):
    for frames,bins,score,pas in view:
        if minimal and not score["outward_over_one_bin"]:
            continue
        ax.plot(t[frames],r[bins],lw=.65,color="cyan" if pas in ("sequential","unsuppressed") else "lime",
                alpha=.8 if score["outward_over_one_bin"] else .38)


def render_real(folder,day,data,p,v,st,sv,r,fmt,pairs,qc,angular,views,short,r2,r1,dp,scale,tables):
    t=mdates.date2num(fmt.to_numpy(dtype="datetime64[ns]"))
    pair_index={int(p):i for i,p in enumerate(pairs)}
    radius_edges=d8.centers_edges(r)
    pa_edges=d8.centers_edges(np.arange(360))
    st_limit=float(st[sv].max())
    for pa in VIEWS[day]:
        fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True,sharey=True,layout="constrained")
        for ax,method in zip(axes[:2],("R1","R2")):
            d8.show_time(ax,t,np.where(v[:,pa],p[:,pa],np.nan),radius_edges,qc,scale)
            draw_path(ax,views[pa,method],t,r)
            ax.set(title=f"PA {pa}° | {method} "+("height 2" if method=="R1" else "6 observations / primary cyan, secondary green"),
                   ylabel="Radius px")
        d8.show_time(axes[2],t,np.where(sv[:,pa],st[:,pa],np.nan),radius_edges,qc,st_limit)
        axes[2].set(title="Current-frame ST0 | separate absolute scale",ylabel="Radius px",xlabel="UTC")
        for ax in axes:
            for pair in KEYS[day]:
                ax.axvline(t[pair_index[pair]],color="white",alpha=.5,lw=.6,ls=":")
        fig.savefig(folder/f"PA{pa:03}_radius_time.png",dpi=115)
        plt.close(fig)
    fig,ax=plt.subplots(3,1,figsize=(13,9),sharex=True,layout="constrained")
    d8.show_time(ax[0],t,angular,pa_edges,qc,np.nanmax(angular))
    support=(r1.sum(axis=2),r2.sum(axis=2))
    for axis,raw,title in zip(ax[1:],support,("R1 positive path support","R2 positive path support")):
        d8.show_time(axis,t,np.where(v.any(axis=2),raw,np.nan),pa_edges,qc,max(u.max() for u in support))
        axis.set_title(title+" | count of supported radius bins")
    if day=="20101212":
        g=pd.read_csv(d8.D7/"sequential_gaussian_parameters.csv").query("dataset=='20101212' and method in ['T1','T2'] and threshold==10")
        h=pd.read_csv(d8.D7/"primary_patch_support_history.csv").query("threshold==10")
        for row in g.itertuples():
            i=pair_index[row.pair]
            select=np.abs((np.arange(360)-row.center+180)%360-180)<=row.fwhm/2
            c="cyan" if row.method=="T1" else "lime"
            owned=h[(h.method==row.method)&(h.track_id==row.track_id)&(h.pair==row.pair)].owned
            value=int(owned.iloc[0]) if len(owned) else 0
            ax[0].scatter(t[i],row.center,s=10,color=c,marker="o" if value else "x")
            ax[0].scatter([t[i],t[i]],[(row.center-row.fwhm/2)%360,(row.center+row.fwhm/2)%360],s=2,color=c)
            tables.write("d7_comparison",date=day,method=row.method,track_id=row.track_id,pair=row.pair,state="OBSERVED",
                       assigned=value,center=row.center,fwhm=row.fwhm,r1_points_in_fwhm=int(r1[i,select].sum()),
                       r2_points_in_fwhm=int(r2[i,select].sum()))
        ax[0].set_title("Angular Sum + D7 | cyan T1, green T2 | x = no assigned patch")
    else:
        ax[0].set_title("Angular Sum")
    for a in ax:
        a.set_ylabel("PA (deg)")
    ax[-1].set_xlabel("Actual UTC")
    fig.savefig(folder/"PA_time_path_support.png",dpi=115)
    plt.close(fig)
    fig=plt.figure(figsize=(13,7),layout="constrained")
    axis=fig.add_subplot(projection="3d")
    c=plt.get_cmap("tab20")
    indices=np.where(v&(p>=2.))
    stride=max(1,len(indices[0])//12000)
    ti,aj,k=(ar[::stride] for ar in indices)
    axis.scatter(aj,r[k],(t[ti]-t[0])*24,c=p[ti,aj,k],cmap="inferno",vmin=0,vmax=scale,s=1,alpha=.14)
    for j,(pa,f,b,rank,method) in enumerate(short[::max(1,len(short)//1200)]):
        axis.plot([pa]*len(f),r[b],(t[f]-t[0])*24,color=c(j%20),alpha=.55,lw=.65)
    axis.set(xlabel="PA degrees",ylabel="Radius px",zlabel="Hours since first archived UTC",
             title="Independent per-PA path hypotheses | display subsampling, no family assignment")
    fig.savefig(folder/"path_trajectories_3d.png",dpi=115)
    plt.close(fig)
    for f,score,first,second in dp:
        fig,ax=plt.subplots(1,3,figsize=(12,4),layout="constrained")
        y=np.where(v[f,110],p[f,110],np.nan)
        for a,z,title in zip(ax,(y,score,score),("Absolute evidence","Accumulated score","Selected + next path")):
            im=a.pcolormesh(np.arange(len(f)),r,np.where(np.isfinite(z),z,np.nan).T,cmap="inferno",shading="nearest")
            a.set(title=title,ylabel="Radius px",xticks=range(len(f)),xticklabels=pairs[f],xlabel="Pair")
            fig.colorbar(im,ax=a,shrink=.7)
        for bins,color in ((first,"cyan"),(second,"lime")):
            if bins[0]>=0:
                ax[-1].plot(np.arange(len(f)),r[bins],color=color)
        fig.suptitle("PA 110° | DP within fixed observation interval")
        fig.savefig(folder/f"Pair{pairs[f[0]]:03}_dp_score.png",dpi=110)
        plt.close(fig)
    if day=="20101212":
        reference=pd.read_csv(BASE/"representative_structure_diagnostics.csv")
        fig,ax=plt.subplots(2,1,figsize=(12,8),sharex=True,layout="constrained")
        for axis,pa in zip(ax,(100,120)):
            d8.show_time(axis,t,np.where(v[:,pa],p[:,pa],np.nan),radius_edges,qc,scale)
            draw_path(axis,views[pa,"R1"],t,r,True)
            draw_path(axis,views[pa,"R2"],t,r,True)
            for name,rows in reference.groupby("structure"):
                axis.plot([t[pair_index[i]] for i in rows.pair],rows.r_p90_px,"o--",
                          color="white" if name=="outer" else "yellow",label=f"B2 {name} P90 (all PA)")
            axis.set(xlim=(t[pair_index[32]]-.01,t[pair_index[44]]+.018),ylabel=f"PA {pa}° | r (px)")
            axis.legend(fontsize=8)
        fig.savefig(folder/"outer_trailing_reference.png",dpi=120)
        plt.close(fig)
        frames=[i for i,p in enumerate(pairs) if 33<=p<=44]
    else:
        frames=[pair_index[i] for i in KEYS[day]]
    pngs=[]
    pa=110 if day=="20101212" else 24 if day=="20240510" else 110
    for i in frames:
        fig,ax=plt.subplots(2,2,figsize=(12,8),layout="constrained")
        base(ax[0,0],data.frame(i))
        detection(ax[0,0],data.states[i],data.meta,guides=False)
        ax[0,1].pcolormesh(np.arange(360),r,np.where(v[i],p[i],np.nan).T,shading="nearest",cmap="inferno",vmin=0,vmax=scale)
        ax[0,1].set(title="Original RET PA-radius",xlabel="PA",ylabel="Radius px")
        ax[0,1].axvline(pa,color="cyan",lw=.65)
        d8.show_time(ax[1,0],t,np.where(v[:,pa],p[:,pa],np.nan),radius_edges,qc,scale)
        draw_path(ax[1,0],views.get((pa,"R2"),()),t,r)
        ax[1,0].axvline(t[i],color="white",lw=1.)
        ax[1,0].set(title=f"Radius–Time | PA {pa}°",ylabel="Radius px")
        d8.show_time(ax[1,1],t,np.where(v.any(axis=2),support[1],np.nan),pa_edges,qc,max(1,support[1].max()))
        ax[1,1].axvline(t[i],color="white",lw=1.)
        ax[1,1].set(title="PA–Time | R2 supported radial bins",ylabel="PA")
        fig.suptitle(data.header(i))
        path=folder/f"Pair{pairs[i]:03}_review.png"
        fig.savefig(path,dpi=90)
        plt.close(fig)
        pngs.append(path)
    export(pngs,folder,"representative")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",required=True)
    args=parser.parse_args()
    root=OUT/args.run_id
    root.mkdir(parents=True,exist_ok=False)
    t0=perf_counter()
    times={}
    tables=Tables(root)
    try:
        synthetic(tables,root)
        times["synthetic"]=perf_counter()-t0
        print("Synthetic diagnostics complete",flush=True)
        scale=max(pd.read_csv(BASE/"evidence_volume_summary.csv").maximum)
        for day in ("20101212","20240503","20240510"):
            s=perf_counter()
            folder=root/day
            folder.mkdir()
            real(day,folder,tables,scale)
            times[day]=perf_counter()-s
            print(day,"complete",flush=True)
    finally:
        tables.close()
    with ZipFile(root/"diagnostic_pngs.zip","w",ZIP_DEFLATED) as z:
        for f in sorted(root.rglob("*.png")):
            z.write(f,f.relative_to(root))
    stats=dict(seconds=perf_counter()-t0,per_day=times,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
               velocity_grid_kms=V_GRID_KMS.tolist(),r1_thresholds=list(HEIGHTS),r2_lengths=list(WINDOWS))
    (root/"runtime.json").write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=="__main__":
    main()
