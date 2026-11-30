"""Canonical RD and full-volume fuzzy diagnostics."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, dates as mdates
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from experiments.ret_tracking import run_d8_evidence_volume as d8
from experiments.ret_tracking.region_figures import KEYS, color, polar, save
from experiments.ret_tracking.region_connectivity import scatter
from experiments.ret_tracking.region_fuzzy_policy import PRIMARY
from experiments.ret_tracking.render_d2i_visualization_v2 import base, detection
from experiments.ret_tracking.render_d6_angular_tracking import export
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy


def render_controls(folder,cases):
    fig,axes=plt.subplots(3,3,figsize=(11,9),layout="constrained")
    x=np.array([0,1,2,3])
    y=np.array([0,.4,.4,0])
    for ax,(name,(e,w)) in zip(axes.ravel(),cases.items()):
        for (u,v),val in zip(e,w):
            ax.plot(x[[u,v]],y[[u,v]],lw=1+3*val,c=plt.cm.viridis(val))
            ax.text((u+v)/2,(y[u]+y[v])/2+.03,f"{val:.2f}",fontsize=8)
        ax.scatter(x,y)
        ax.set(title=name.replace("_"," "),ylim=(-.15,.65),xticks=x,yticks=[])
    save(fig,folder/"fuzzy_graph_controls.png")


def render(folder,day,z,data,current,g,maps,levels,fields,gc,snapshots):
    p,v,r,pair,ns=[z[k] for k in ("evidence","spatial_valid","radius_px","pair_index","timestamp_ns")]
    t=mdates.date2num(ns.astype("datetime64[ns]"))
    hours=(t-t[0])*24
    angle=np.arange(360)-.5
    paedges=np.r_[angle,359.5]
    vmax=float(p[v].max())
    w=maps[PRIMARY]
    fig=plt.figure(figsize=(11,8),layout="constrained")
    ax=fig.add_subplot(projection="3d")
    step=max(1,len(w)//5000)
    ids=np.arange(0,len(w),step)
    a,b=g.coords[g.links[ids,:2].T]
    xx=lambda q:np.column_stack((hours[q[:,0]],q[:,1],r[q[:,2]]))
    usable=np.isfinite(w[ids])&(abs(a[:,1]-b[:,1])<=180)
    coll=Line3DCollection(np.stack((xx(a[usable]),xx(b[usable])),axis=1),cmap="viridis",linewidth=.6,alpha=.6)
    coll.set_array(w[ids][usable])
    coll.set_clim(0,1)
    ax.add_collection3d(coll)
    ax.set(xlim=(0,hours[-1]),ylim=(0,359),zlim=(r[0],r[-1]),
           xlabel="Elapsed UTC hours",ylabel="PA °",zlabel="Radius px",title=f"{day} | sparse edge affinity rendering")
    fig.colorbar(coll,ax=ax,shrink=.7)
    save(fig,folder/"affinity_graph_3d.png")

    result=pd.read_csv(folder/"threshold_sweep.csv")
    fig,axs=plt.subplots(2,1,figsize=(12,8),layout="constrained")
    for name,x in result.groupby("method"):
        axs[0].plot(x.level,x.components,"o-",ms=2,label=name)
    axs[0].set(xlabel="Affinity level",ylabel="Components",yscale="symlog")
    axs[0].legend(ncol=3,fontsize=7)
    tree=pd.read_csv(folder/f"merge_levels_{PRIMARY}.csv")
    axs[1].step(tree.level,tree.components,where="post")
    axs[1].set(xlabel="Actual merge affinity",ylabel="Components",
               title=f"Exact descending merge hierarchy | {PRIMARY}",yscale="symlog")
    save(fig,folder/"connectivity_hierarchy.png")

    seed=fields[next(iter(fields))]
    core,broad,top,second,winner,tie,amb,wm=seed
    top_grid=scatter(g,top)
    second_grid=scatter(g,second)
    amb_grid=scatter(g,amb)
    causal=scatter(gc,snapshots["published_0.5"])
    fig=plt.figure(figsize=(15,5),layout="constrained")
    for j,(field,title) in enumerate(((top,"Highest membership"),(second,"Second highest"),(amb,"Ambiguous"))):
        ax=fig.add_subplot(1,3,j+1,projection="3d")
        x=g.coords
        imm=ax.scatter(hours[x[:,0]],x[:,1],r[x[:,2]],c=field.astype(float),s=4,vmin=0,vmax=1,cmap="viridis")
        ax.set(xlabel="Elapsed hours",ylabel="PA",zlabel="Radius px",ylim=(0,359),title=title)
    fig.colorbar(imm,ax=fig.axes,shrink=.5)
    save(fig,folder/"competitive_membership_3d.png")

    key=36 if day=="20101212" else KEYS[day][-2]
    frame=int(np.flatnonzero(pair==key)[0])
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax,(level,ids) in zip(axes.ravel(),levels.items()):
        mask=scatter(g,ids)
        polar(ax,np.where(v[frame],p[frame],np.nan),r,vmax,f"Affinity ≥ {level:g}; positive edges only")
        y,x=np.nonzero(mask[frame])
        ax.scatter(y,r[x],c=[color(i) for i in mask[frame,y,x]],s=6)
    save(fig,folder/"threshold_sweep.png")

    pngs=[]
    for i in np.flatnonzero(np.isin(pair,KEYS[day])):
        fig=plt.figure(figsize=(15,9),layout="constrained")
        grid=fig.add_gridspec(2,3)
        ax=[fig.add_subplot(grid[j//3,j%3],projection="3d" if j==5 else None) for j in range(6)]
        base(ax[0],data.frame(i))
        if current[i]:
            detection(ax[0],data.states[i],data.meta,guides=False)
        for y,label in ((broad,"assigned extent"),(amb_grid,"ambiguous core")):
            pa,b=np.nonzero(y[i])
            xx,yy=pa_r_to_xy(pa,r[b],data.geometry.sx,data.geometry.sy)
            if len(xx):
                ax[0].scatter(xx,yy,c="yellow" if label.startswith("amb") else [color(j) for j in y[i,pa,b]],s=3,alpha=.65)
        polar(ax[1],np.where(v[i],p[i],np.nan),r,vmax,"Absolute RET")
        polar(ax[2],np.where(v[i],wm[i],np.nan),r,1,"Core and basin membership")
        pa,b=np.nonzero(amb_grid[i])
        ax[2].scatter(pa,r[b],s=7,c="yellow",marker="x")
        d8.show_time(ax[3],t,np.where(v.any(axis=2),top_grid.max(axis=2),np.nan),paedges,z["qc"],1)
        ax[3].axvline(t[i],color="cyan")
        ax[3].set_title("PA–Time max membership")
        probe=110 if day!="20240510" else 24
        d8.show_time(ax[4],t,np.where(v[:,probe],top_grid[:,probe],np.nan),d8.centers_edges(r),z["qc"],1)
        ct,cb=np.nonzero(causal[:,probe])
        if len(ct):
            ax[4].scatter(t[ct],r[cb],s=4,c=[color(k) for k in causal[ct,probe,cb]],alpha=.7)
        ax[4].axvline(t[i],color="cyan")
        ax[4].set_title(f"PA {probe}° | membership + causal IDs")
        lo=max(0,i-5)
        f,pa,b=np.nonzero(top_grid[lo:i+1])
        keep=max(1,len(f)//2500)
        f,pa,b=f[::keep]+lo,pa[::keep],b[::keep]
        ax[5].scatter(hours[f],pa,r[b],c=top_grid[f,pa,b],cmap="viridis",vmin=0,vmax=1,s=3)
        ax[5].set(xlabel="Elapsed hours",ylabel="PA",zlabel="Radius px",ylim=(0,359),title="Fuzzy core through frame")
        fig.suptitle(data.header(i)+" | yellow = ambiguous")
        path=folder/f"Pair{pair[i]:03}_review.png"
        save(fig,path)
        pngs.append(path)
    export(pngs,folder,"representative")


def render_synthetic(filename,p,g,fields):
    pa=int(np.argmax((p>.1).sum(axis=(0,2))))
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    axs[0].imshow(p[:,pa].T,origin="lower",aspect="auto",cmap="inferno")
    axs[0].set_title("Absolute RET")
    for ax,(name,field) in zip(axs[1:],fields.items()):
        _,_,top,second,_,_,amb,_=field
        im=ax.imshow(scatter(g,top-second)[:,pa].T,origin="lower",aspect="auto",cmap="viridis",vmin=0,vmax=1)
        loc=g.coords[amb&(g.coords[:,1]==pa)]
        ax.scatter(loc[:,0],loc[:,2],color="yellow",marker="x",s=8)
        ax.set_title(name+" | margin")
    fig.colorbar(im,ax=axs[1:])
    for ax in axs:
        ax.set(xlabel="Observation",ylabel="Radial bin")
    save(fig,filename)
