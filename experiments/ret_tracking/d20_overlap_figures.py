"""Retrospective D20 figures, including corrected D19 residual panels."""
from pathlib import Path
from time import perf_counter
import resource
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, dates as mdates
from matplotlib.colors import TwoSlopeNorm
from PIL import Image, ImageDraw

from experiments.ret_tracking import run_d19_loss_selection as d19
from experiments.ret_tracking import render_raw_evidence_projections as raw
from experiments.ret_tracking import region_tracking_figures as fig
from experiments.ret_tracking.pa_time_model import fields
from experiments.ret_tracking.pa_time_overlap import LAMBDAS


def add_marker(ax, utc_ns, pa):
    """Scatter in the mesh's numeric date units, preserving both original limits."""
    lo,hi=ax.get_xlim()
    a,b=ax.get_ylim()
    if pd.notna(utc_ns) and pd.notna(pa):
        numeric=mdates.date2num(np.datetime64(int(utc_ns),"ns"))
        ax.scatter(numeric,pa,marker="+",s=36,c="cyan",zorder=5)
    ax.set(xlim=(lo,hi),ylim=(a,b))


def panel(ax,t,pa,values,scale,title,signed=False):
    im=raw.time_plot(ax,t,pa,values,scale,title,"PA [deg]")
    if signed:
        im.set_cmap(plt.cm.RdBu_r.with_extremes(bad="#8b96a2"))
    ax.tick_params(labelsize=7)
    return im


def fixed_d19(out,t,pa,obs,ix):
    checks=[]
    for loss in ("L0","L1","L2","L3"):
        loc=d19.OUT/"v01/focus/sum/M1"/loss
        with np.load(loc/"fit_and_ownership.npz") as f:
            r=f["residual"][:,ix]
            fit=f["reconstruction"][:,ix]
        np.testing.assert_array_equal(r,obs[None]-fit)
        rows=pd.read_csv(loc/"additions.csv")
        g,axs=plt.subplots(2,8,figsize=(22,6),layout="constrained")
        scale=raw.norm(np.r_[obs.ravel(),fit.ravel()])
        for k in range(1,9):
            a=axs[0,k-1]
            positive=np.maximum(r[k-1],0)
            im=panel(a,t,pa,positive,scale,f"K{k} | previous positive residual")
            np.testing.assert_array_equal(im.get_array().filled(np.nan),
                raw.time_cells(t,positive)[1].T)
            limits=a.get_xlim()
            row=rows.iloc[k-1]
            ns=pd.Timestamp(row.peak_utc).value if pd.notna(row.peak_utc) else np.nan
            add_marker(a,ns,row.peak_pa)
            assert a.get_xlim()==limits
            checks.append(dict(loss=loss,k=k,finite_numeric_cells=int(np.isfinite(positive).sum()),
                raw_previous_max=float(np.nanmax(positive)),start_date_num=limits[0],end_date_num=limits[1]))
            panel(axs[1,k-1],t,pa,fit[k],scale,"Optimized reconstruction")
        g.colorbar(im,ax=list(axs.flat),label="Absolute RET")
        g.suptitle(f"D19 {loss} repaired display | Previous-K residual in original UTC coordinates")
        g.savefig(out/f"D19_{loss}_incremental_corrected.png",dpi=112)
        plt.close(g)
    pd.DataFrame(checks).to_csv(out/"D19_renderer_audit.csv",index=False)


def charts(out,base,h,t,pa,obs,frame,rd,det,d19_owners):
    for typ in ("min","cos"):
        k_data={}
        recon={}
        owners={}
        for lam in LAMBDAS:
            loc=base/typ/f"{lam:g}"
            k_data[lam]=pd.read_csv(loc/"objective.csv")
            with np.load(loc/"fit.npz") as f:
                recon[lam]=f["reconstruction"]
                owners[lam]=f["patch_owners"][:,frame]
        scale=raw.norm(np.concatenate([obs.ravel(),*[v.ravel() for v in recon.values()]]))
        g,axes=plt.subplots(5,len(LAMBDAS),figsize=(26,12),layout="constrained")
        for col,lam in enumerate(LAMBDAS):
            im=panel(axes[0,col],t,pa,obs,scale,f"Raw | λ {lam:g}")
            for row,k in enumerate((2,3,4,5),1):
                panel(axes[row,col],t,pa,recon[lam][k],scale,f"K{k}")
        g.colorbar(im,ax=list(axes.flat),label="Absolute RET")
        g.suptitle(f"Representative 2010 segment | {typ} regularization path")
        g.savefig(out/f"{typ}_regularization_path.png",dpi=104)
        plt.close(g)
        for k in (3,4):
            g,axes=plt.subplots(k,len(LAMBDAS),figsize=(25,2.65*k),layout="constrained")
            for col,lam in enumerate(LAMBDAS):
                p=pd.read_csv(base/typ/f"{lam:g}/parameters.csv").params.iloc[k]
                maps=fields(np.array(json.loads(p)),h,pa,"M1")[0]
                for row,mat in enumerate(maps):
                    panel(axes[row,col],t,pa,np.where(np.isfinite(obs),mat,np.nan),scale,
                          f"λ {lam:g} | G{row+1}")
            g.colorbar(im,ax=list(axes.flat),label="Shared absolute RET score")
            g.savefig(out/f"{typ}_K{k}_components.png",dpi=108)
            plt.close(g)
        g,axes=plt.subplots(4,len(LAMBDAS),figsize=(25,10),layout="constrained")
        mx=max(np.nanmax(np.abs(obs-v[3:5])) for v in recon.values())
        diverge=TwoSlopeNorm(vmin=-mx,vcenter=0,vmax=mx)
        for col,lam in enumerate(LAMBDAS):
            for row,k in enumerate((3,4)):
                r=obs-recon[lam][k]
                signed=panel(axes[2*row,col],t,pa,r,diverge,f"λ {lam:g} | K{k} signed",True)
                pos=panel(axes[2*row+1,col],t,pa,np.maximum(r,0),scale,f"K{k} positive")
        g.colorbar(signed,ax=list(axes[::2].flat),label="Signed RET residual")
        g.colorbar(pos,ax=list(axes[1::2].flat),label="Positive RET residual")
        g.savefig(out/f"{typ}_residuals.png",dpi=108)
        plt.close(g)
        rank=[fig.panel(fig.patch_overlay(rd,det),"Detected P04")]
        for key,owner in d19_owners.items():
            rank.append(d19.d18.view_patch(rd,det,owner,0,key))
        rank += [fig.panel(Image.new("RGB",(256,256),fig.BG),"") for _ in range(10-len(rank))]
        for k in (2,3,4,5):
            for lam in LAMBDAS:
                rank.append(d19.d18.view_patch(rd,det,owners[lam][k],3,f"K{k} | λ {lam:g}"))
        fig.canvas(rank,f"Pair036 | {typ} | O2 | IDs are local to each solution",10).save(out/f"{typ}_Pair036_ownership.png")
        t0=pd.concat([x.assign(lam=lam) for lam,x in k_data.items()],ignore_index=True)
        g,axes=plt.subplots(2,3,figsize=(14,8),layout="constrained")
        for k in (2,3,4,5):
            t1=t0[t0.k==k]
            for ax,key in zip(axes.flat,("r","p","weighted_penalty","j")):
                ax.plot(t1.lam,t1[key],"o-",label=f"K{k}")
                ax.set(xscale="symlog",xlabel="λ",title=key)
        ct=[]
        for lam in LAMBDAS:
            c=pd.read_csv(base/typ/f"{lam:g}/components.csv")
            ct.append(c.assign(lam=lam))
        c=pd.concat(ct,ignore_index=True).query("k==4 and peak>0")
        for ax,key,title in zip(axes.flat[4:],("sigma_pa","peak"),("K4 widths","K4 amplitudes")):
            ax.scatter(c.lam,c[key],s=8)
            ax.set(xscale="symlog",xlabel="λ",title=title)
        axes[0,0].legend()
        g.savefig(out/f"{typ}_objective_decomposition.png",dpi=120)
        plt.close(g)
        g,ax=plt.subplots(figsize=(7,5),layout="constrained")
        t0["nondominated"]=[not np.any((t0.r<=x.r)&(t0.p<=x.p)&((t0.r<x.r)|(t0.p<x.p))) for x in t0.itertuples()]
        for k,b in t0.groupby("k"):
            ax.scatter(b.p,b.r,s=12,label=f"K{k}")
        n=t0[t0.nondominated]
        ax.scatter(n.p,n.r,facecolor="none",edgecolor="black",s=48,label="Non-dominated")
        ax.set(xlabel="Unweighted overlap",ylabel="Normalized SSE",title=f"{typ} trade-off")
        ax.legend(ncol=2,fontsize=8)
        g.savefig(out/f"{typ}_tradeoff.png",dpi=120)
        plt.close(g)
        t0.to_csv(out/f"{typ}_tradeoff.csv",index=False)


def diagnostics(root):
    start=perf_counter()
    out=root/"diagnostics"
    out.mkdir()
    z,v,t,h,obs,_,saved=d19.source("20101212")
    s=int(saved[saved.pair==36].segment.iloc[0])
    ix=np.flatnonzero(saved.segment==s)
    frame=ix[z["pair_index"][ix]==36][0]
    local=np.flatnonzero(ix==frame)[0]
    data=d19.d18.Inputs("20101212")
    rd=fig.rd_image(data,frame)
    det=data.states[frame]==1
    old={}
    for loss in ("L0","L1"):
        with np.load(d19.OUT/"v01/focus/sum/M1"/loss/"fit_and_ownership.npz") as f:
            old[f"D19 {loss} K3"]=f["patch_owners"][3,frame]
    fixed_d19(out,t[ix],z["pa_deg"],obs["sum"][ix],ix)
    charts(out,root/f"focus/sum/M1/segment_{s:02d}",h[ix]-h[ix[0]],t[ix],
           z["pa_deg"],obs["sum"][ix],local,rd,det,old)
    (out/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def screen(t,pa,mat,norm,title):
    g,ax=plt.subplots(figsize=(3.6,2.56),dpi=100)
    g.subplots_adjust(left=.14,right=.99,bottom=.22,top=.99)
    im=raw.time_plot(ax,t,pa,mat,norm,"","PA [deg]")
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(7)
    ax.yaxis.label.set_size(7)
    g.canvas.draw()
    data=Image.fromarray(np.asarray(g.canvas.buffer_rgba())[...,:3].copy())
    pixels=ax.transData.transform(np.column_stack((t,np.zeros_like(t))))[:,0]
    y=(256-int(ax.bbox.y1)+22,256-int(ax.bbox.y0)+22)
    plt.close(g)
    return fig.panel(data,title),pixels,y


def render(root,day,projection,model,typ,lam,k):
    start=perf_counter()
    z,valid,t,h,obs,_,saved=d19.source(day)
    data=d19.d18.Inputs(day)
    folder=root/day/projection/model
    dest=folder/"renders"/f"{typ}_{lam:g}_K{k}"
    dest.mkdir(parents=True)
    frames=dest/"frames"
    frames.mkdir()
    reconstruction=np.full_like(obs[projection],np.nan,dtype=float)
    owners=np.zeros(data.states.shape,np.int32)
    individual=np.zeros((len(t),k,len(z["pa_deg"])))
    for s,group in saved[saved.segment>=0].groupby("segment"):
        ix=group.index.to_numpy()
        case=folder/f"segment_{s:02d}"/typ/f"{lam:g}"
        with np.load(case/"fit.npz") as f:
            reconstruction[ix]=f["reconstruction"][k]
            owners[ix]=f["patch_owners"][k]
        params=np.array(json.loads(pd.read_csv(case/"parameters.csv").params.iloc[k])).reshape(k,5 if model=="M1" else 6)
        individual[ix]=fields(params,h[ix]-h[ix[0]],z["pa_deg"],model)[0].transpose(1,0,2)
    norm=raw.norm(np.r_[obs[projection].ravel(),reconstruction.ravel()])
    maps=[screen(t,z["pa_deg"],matrix,norm,title) for matrix,title in
          ((obs[projection],"Original PA–Time evidence"),(reconstruction,"Retrospective Gaussian reconstruction"))]
    paths=[]
    for i,pair in enumerate(z["pair_index"]):
        rd=fig.rd_image(data,i)
        detect=data.states[i]==1
        tiles=[fig.panel(Image.fromarray(rd),"Original RD"),
               fig.panel(fig.patch_overlay(rd,detect),"Original P04")]
        for im,x,y in maps:
            current=im.copy()
            ImageDraw.Draw(current).line((x[i],y[0],x[i],y[1]),fill="cyan",width=2)
            tiles.append(current)
        contribution=Image.new("RGB",(360,256),fig.BG)
        draw=ImageDraw.Draw(contribution)
        draw.line((20,223,350,223),fill="gray")
        for j,curve in enumerate(individual[i]):
            if curve.max(initial=0)==0.:
                continue
            track=int(saved.segment.iloc[i])*8+j+1
            pts=list(zip(np.linspace(20,350,len(curve)),223-200*norm(curve)))
            c=tuple(fig.rgb(track,3))
            draw.line(pts,fill=c,width=2)
            draw.text((20+(j%4)*81,238+(j//4)*10),f"G{track}",font=fig.SMALL,fill=c)
        draw.text((20,6),f"Absolute score 0–{norm.vmax:.2f} | PA 0–359°",font=fig.SMALL,fill="white")
        tiles.append(fig.panel(contribution,"Current individual Gaussian contributions"))
        tiles.append(d19.d18.view_patch(rd,detect,owners[i],3,"O2 ownership | detected P04"))
        path=frames/f"Pair{pair:03d}.png"
        fig.canvas(tiles,data.header(i)+f" | {typ}, λ={lam:g}, K{k} | PA–Time context is retrospective",3).save(path,compress_level=2)
        paths.append(path)
    fig.export(paths,dest,"tracking")
    with Image.open(dest/"tracking.gif") as gif, ZipFile(dest/"tracking.zip") as zf:
        assert gif.n_frames==len(paths)==len(zf.namelist()) and zf.testzip() is None
        assert set(zf.namelist())=={x.name for x in paths}
    (dest/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")
