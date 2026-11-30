"""Canonical RD and direct evidence diagnostics."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, dates as mdates

from experiments.ret_tracking import run_d8_evidence_volume as d8
from experiments.ret_tracking.direct_fuzzy import membership
from experiments.ret_tracking.region_figures import color,polar,save
from experiments.ret_tracking.region_direct_evidence import REP
from experiments.ret_tracking.render_d2i_visualization_v2 import base,detection
from experiments.ret_tracking.render_d6_angular_tracking import export


def volume(ax,p,mask,r,hours,title,vmax):
    f,pa,b=np.nonzero(mask)
    stride=max(1,len(f)//11000)
    f,pa,b=f[::stride],pa[::stride],b[::stride]
    if len(f):
        ax.scatter(hours[f],pa,r[b],c=p[f,pa,b],s=2,cmap="inferno",vmin=0,vmax=vmax)
    ax.set(xlabel="UTC elapsed (h)",ylabel="PA (°)",zlabel="Radius px",ylim=(0,359),
           zlim=(r[0],r[-1]),title=title,xlim=(0,max(hours[-1],.01)))


def render_synthetic(filename,p,support,mu,a):
    pa=int(np.argmax((p>.001).sum(axis=(0,2))))
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for ax,x,title in zip(axs.ravel(),(p,np.where(support["A"],p,0),mu,np.where(a["incoming"]>=0,a["incoming"],np.nan)),
                         ("Absolute RET","M2A1","Evidence membership","Incoming fuzzy overlap")):
        im=ax.imshow(x[:,pa].T,origin="lower",aspect="auto",cmap="inferno",vmin=0)
        ax.set(title=f"{title} | PA {pa}°",xlabel="Frame",ylabel="Radial bin")
        fig.colorbar(im,ax=ax)
    save(fig,filename)


def render_bounded(folder,p,v,mu,arrays,r,pairs):
    i=int(np.where(pairs==39)[0][0])
    fig,axs=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    inc=np.where(arrays["incoming"][i]>=0,arrays["incoming"][i],np.nan)
    for ax,x,title in zip(axs.ravel(),(p[i],mu[i],inc,mu[i]*inc),
                         ("Absolute RET","Evidence membership","Incoming overlap","Product")):
        im=polar(ax,np.where(v[i],x,np.nan),r,np.nanmax(p[v]) if title.startswith("Absolute") else 1,title)
        fig.colorbar(im,ax=ax)
    fig.suptitle("Bounded Pair 32–49 evaluation | Pair 39")
    save(fig,folder/"Pair039_bounded_diagnostics.png")


def render(folder,day,z,data,current,baseline,mu,motion,minimum,product,fields):
    p=z["evidence"]
    v=z["spatial_valid"]
    r=z["radius_px"]
    pairs=z["pair_index"]
    t=mdates.date2num(z["timestamp_ns"].astype("datetime64[ns]"))
    hours=(t-t[0])*24
    scale=float(p[v].max())
    raw=baseline["positive"]
    fig=plt.figure(figsize=(14,9),layout="constrained")
    for i,(mask,label) in enumerate(((raw,"All observed positive RET"),(baseline["M2A1"],"M2A1 core"),
                                     (baseline["M2B"],"M2B"),(raw&~baseline["M2B"],"Omitted by M2B"))):
        volume(fig.add_subplot(2,2,i+1,projection="3d"),p,mask,r,hours,label,scale)
    save(fig,folder/"absolute_evidence_loss_3d.png")

    target={"20101212":36,"20240503":124,"20240510":134}[day]
    k=int(np.flatnonzero(pairs==target)[0])
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax,kind in zip(axs.ravel(),("original","linear","rational","exponential")):
        value=p[k] if kind=="original" else membership(p[k],v[k],1,kind)
        im=polar(ax,np.where(v[k],value,np.nan),r,scale if kind=="original" else 1,kind+" | scale 1")
        fig.colorbar(im,ax=ax,label="RET" if kind=="original" else "Membership")
    save(fig,folder/"fuzzy_mapping_comparison.png")

    fig,axs=plt.subplots(2,3,figsize=(14,8),layout="constrained")
    for ax,x,title in zip(axs.ravel(),(mu,motion,minimum,product,~np.isfinite(motion)&raw,np.where(baseline["M2A1"],p,0)),
                         ("Evidence membership","Incoming motion","Min conjunction","Product conjunction",
                          "Motion unavailable at positive voxel","M2A1 absolute evidence")):
        im=polar(ax,np.where(v[k],x[k],np.nan),r,scale if title.startswith("M2A1") else 1,title)
        fig.colorbar(im,ax=ax)
    save(fig,folder/"continuous_motion_maps.png")

    fig,axs=plt.subplots(2,2,figsize=(13,8),layout="constrained")
    probe=24 if day=="20240510" else 110
    d8.show_time(axs[0,0],t,np.where(v[:,probe],p[:,probe],np.nan),d8.centers_edges(r),z["qc"],scale)
    d8.show_time(axs[0,1],t,motion[:,probe],d8.centers_edges(r),z["qc"],1)
    for ax,arr,title in ((axs[1,0],mu,"Evidence membership"),(axs[1,1],motion,"Incoming motion")):
        top=np.max(np.nan_to_num(arr,nan=-1),axis=2)
        top[top<0]=np.nan
        d8.show_time(ax,t,top,np.arange(361)-.5,z["qc"],1)
        ax.set_title(title+" | PA–Time")
    axs[0,0].set_title(f"Absolute RET | PA {probe}°")
    axs[0,1].set_title(f"Motion support | PA {probe}°")
    save(fig,folder/"orthogonal_views.png")

    if day=="20101212":
        f=pd.read_csv(folder/"reference_evidence_audit.csv").query("reference=='outer' and 34<=pair<=44")
        fig,axs=plt.subplots(2,1,figsize=(10,7),sharex=True,layout="constrained")
        for name,x in f.groupby("mode"):
            axs[0].plot(x.pair,x.retained_mass,"o-",label=name)
            axs[1].plot(x.pair,x.outer_px,"o-",label=name)
        axs[0].set(ylabel="Absolute RET within reference")
        axs[0].legend(ncol=4,fontsize=8)
        axs[1].set(ylabel="Outer retained radius (px)",xlabel="Pair")
        save(fig,folder/"outer_signal_disappearance.png")

    profiles=folder/"velocity_profiles.csv"
    if profiles.exists():
        df=pd.read_csv(profiles)
        fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
        for ax,pa in zip(axes,(100,120) if day=="20101212" else (24,110)):
            cut=df[df.pa==pa]
            for pair,obj in cut.groupby("pair"):
                ax.plot(obj.velocity_kms,obj.evidence,label=f"Pair {pair}, r={obj.radius_px.iloc[0]:.1f}")
            ax.set(title=f"PA {pa}° | complete saved q_out profile",xlabel="Velocity km/s",ylabel="Positive evidence")
            if not cut.empty:
                ax.legend(fontsize=7)
        save(fig,folder/"velocity_profiles.png")

    pngs=[]
    for i in np.flatnonzero(np.isin(pairs,REP[day])):
        fig,axes=plt.subplots(2,3,figsize=(14,8),layout="constrained")
        ax=axes.ravel()
        base(ax[0],data.frame(i))
        if current[i]:
            detection(ax[0],data.states[i],data.meta,guides=False)
        for a,x,title in zip(ax[1:5],(p,np.where(baseline["M2A1"],p,0),mu,motion),
                             ("Original absolute RET","D10 motion core","Direct evidence membership","Continuous motion (past→current)")):
            im=polar(a,np.where(v[i],x[i],np.nan),r,scale if "RET" in title or "core" in title else 1,title)
            fig.colorbar(im,ax=a,shrink=.7)
        label=fields["E4C_joint"][i]
        polar(ax[5],np.where(v[i],product[i],np.nan),r,1,"Product | candidate contours not used")
        pa,b=np.nonzero(label)
        if len(pa):
            step=max(1,len(pa)//1500)
            ax[5].scatter(pa[::step],r[b[::step]],c=[color(j) for j in label[pa[::step],b[::step]]],
                          s=2,alpha=.25)
        fig.suptitle(data.header(i)+" | dots show level-0.5 graph labels (including singletons)")
        path=folder/f"Pair{pairs[i]:03}_review.png"
        save(fig,path)
        pngs.append(path)
    export(pngs,folder,"representative")
