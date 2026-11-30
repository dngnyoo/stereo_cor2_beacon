"""Visual diagnostics for exploratory motion-region IDs and supported voxels."""
import numpy as np
from matplotlib import pyplot as plt, dates as mdates

from experiments.ret_tracking import run_d8_evidence_volume as d8
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.render_d2i_visualization_v2 import base, detection
from experiments.ret_tracking.render_d6_angular_tracking import export

KEYS = {"20101212": (15, 32, 33, *range(34,45)), "20240503": (100,121,124), "20240510": (120,132,134,137)}
COLORS = plt.get_cmap("tab20")(np.arange(20))


def color(group):
    return COLORS[(int(group)-1) % len(COLORS)]


def save(fig, path):
    fig.savefig(path,dpi=95)
    plt.close(fig)


def region_map(ax, t, field, evidence, top):
    rgba = np.ones((*field.shape,4))
    selected = field > 0
    rgba[selected] = COLORS[(field[selected]-1) % len(COLORS)]
    rgba[selected,3] = np.clip(.25+.75*evidence[selected]/top,.25,1)
    for group in np.unique(field[selected]):
        f,pa = np.where(field==group)
        if len(f) >= 8:
            mid = len(f)//2
            ax.text(t[f[mid]],pa[mid],str(group),fontsize=6)
    # Render each observed PA-time cell individually, exposing actual gaps.
    half = np.median(np.diff(t))/2
    ax.set(xlim=(t[0]-half,t[-1]+half), ylim=(-.5,359.5), ylabel="PA (deg)")
    for i in range(len(t)):
        delta_l = min(half,(t[i]-t[i-1])/2) if i else half
        delta_r = min(half,(t[i+1]-t[i])/2) if i+1 < len(t) else half
        ax.imshow(rgba[i,:,None,:],origin="lower",aspect="auto",interpolation="nearest",
                  extent=(t[i]-delta_l,t[i]+delta_r,-.5,359.5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))


def polar(ax,p,r,top,title):
    im=ax.pcolormesh(np.arange(360),r,p.T,shading="nearest",cmap="inferno",vmin=0,vmax=top)
    ax.set(title=title,xlabel="PA (deg)",ylabel="Radius (px)")
    return im


def representative(labels,p):
    choice=np.argmax(np.where(labels>0,p,-1),axis=2)
    return np.take_along_axis(labels,choice[...,None],axis=2)[...,0]


def figures(folder, day, data, z, result, current, steps, segment):
    p,v,r,pairs = (z[k] for k in ("evidence","spatial_valid","radius_px","pair_index"))
    t = mdates.date2num(z["timestamp_ns"].astype("datetime64[ns]"))
    core = result["retrospective"]["C2_core"][0]
    field = representative(core,p)
    broader = result["retrospective"]["C2_hybrid"][0]
    angular = np.where(core>0,p,0).sum(axis=2)
    scale = float(p[v].max())
    angular_top = max(float(angular.max()),1.)
    fig,axes = plt.subplots(3,1,figsize=(12,9),layout="constrained",sharex=True)
    im = d8.show_time(axes[0],t,np.where(v.any(axis=2),angular,np.nan),np.arange(361)-.5,z["qc"],angular_top)
    axes[0].set(title="Absolute M2A1 Angular Sum",ylabel="PA (deg)")
    fig.colorbar(im,ax=axes[0],location="right")
    region_map(axes[1],t,field,angular,angular_top)
    axes[1].set_title("C2 provisional regions | retrospective")
    c = result["causal"]["C2_core"][0]
    f = representative(c,p)
    region_map(axes[2],t,f,np.where(c>0,p,0).sum(axis=2),angular_top)
    axes[2].set_title("Causal prefix | earlier IDs preserved")
    save(fig,folder/"PA_time_regions.png")

    fig=plt.figure(figsize=(12,7),layout="constrained")
    ax=fig.add_subplot(projection="3d")
    for group in np.unique(broader[broader>0]):
        idx = np.argwhere(broader==group)
        if not len(idx):
            continue
        stride = max(1,len(idx)//1800)
        i,pa,b=idx[::stride].T
        ax.scatter((t[i]-t[0])*24,pa,r[b],color=color(group),s=2,alpha=.55)
    ax.set(xlabel="Hours since first UTC",ylabel="PA (deg)",zlabel="Radius (px)",
           title="C2 graph with basin extent | supported voxels, display subsampled")
    save(fig,folder/"region_volume_3d.png")

    probe=24 if day=="20240510" else 110
    target=int(np.flatnonzero(pairs==KEYS[day][-2])[0])
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax, variant in zip(axs.ravel(),("C0_26","C1_neighborPA","C2_core","C3_ratio25")):
        labels=result["retrospective"][variant][0]
        im=d8.show_time(ax,t,np.where(v[:,probe],p[:,probe],np.nan),d8.centers_edges(r),z["qc"],scale)
        f,b=np.nonzero(labels[:,probe])
        keep=(f>=max(target-8,0))&(f<=target+3)
        f,b=f[keep],b[keep]
        if len(f):
            ax.scatter(t[f],r[b],c=[color(n) for n in labels[f,probe,b]],s=10)
        ax.set(xlim=(t[max(0,target-8)],t[min(len(t)-1,target+3)]),ylabel="Radius px",
               title=f"{variant} | PA {probe}°")
    fig.colorbar(im,ax=axs.ravel(),shrink=.65)
    save(fig,folder/"connection_comparison.png")

    with np.load(folder/"core_graph_edges.npz") as edge:
        a,b,kind=(edge[key] for key in ("source","target","kind"))
        available=np.flatnonzero(kind==1)
        available=available[np.argsort(abs(b[available,0]-target)+.05*abs(b[available,1]-probe))]
        displaced=available[b[available,2]-a[available,2]>1]
        if len(displaced):
            u,w=a[displaced[0]],b[displaced[0]]
            fig,ax=plt.subplots(figsize=(9,6),layout="constrained")
            im=d8.show_time(ax,t,np.where(v[:,u[1]],p[:,u[1]],np.nan),d8.centers_edges(r),z["qc"],scale)
            ax.plot(t[[u[0],w[0]]],r[[u[2],w[2]]],"o-",color="cyan",label="Accepted C1 displacement")
            candidate=np.flatnonzero(core[w[0],u[1],:u[2]])
            if len(candidate):
                ax.plot(t[[u[0],w[0]]],r[[u[2],candidate[-1]]],"o--",color="orange",label="Rejected inward displacement")
            ax.set(xlim=(t[max(0,int(u[0])-2)],t[min(len(t)-1,int(w[0])+2)]),ylabel="Radius px",
                   title=f"Pairs {pairs[u[0]]}→{pairs[w[0]]} | PA {u[1]}°→{w[1]}° | D9 bound {steps[w[0]]} bins")
            ax.legend()
            fig.colorbar(im,ax=ax,shrink=.7)
            save(fig,folder/"temporal_edge_detail.png")

    filenames=[]
    for i in np.flatnonzero(np.isin(pairs,KEYS[day])):
        fig=plt.figure(figsize=(15,9),layout="constrained")
        layout=fig.add_gridspec(2,3)
        ax=[fig.add_subplot(layout[j//3,j%3],projection="3d" if j==5 else None) for j in range(6)]
        base(ax[0],data.frame(i))
        if current[i]:
            detection(ax[0],data.states[i],data.meta,guides=False)
        ax[0].set_title("RD | cyan=motion core, region colors=basin extent"+("" if current[i] else " | P04 unavailable"))
        for labels,size,alpha,is_core in ((broader,2,.45,False),(core,3,.8,True)):
            pa,b=np.nonzero(labels[i])
            x,y=pa_r_to_xy(pa,r[b],data.geometry.sx,data.geometry.sy)
            if len(x):
                ax[0].scatter(x,y,c="cyan" if is_core else [color(g) for g in labels[i,pa,b]],s=size,alpha=alpha)
        im=polar(ax[1],np.where(v[i],p[i],np.nan),r,scale,"Original absolute RET")
        fig.colorbar(im,ax=ax[1],shrink=.7)
        polar(ax[2],np.where(v[i],p[i],np.nan),r,scale,"C2-hybrid support | core white")
        for group in np.unique(broader[i][broader[i]>0]):
            pa,b=np.where(broader[i]==group)
            ax[2].scatter(pa,r[b],c=[color(group)],s=4)
            pa,b=np.where(core[i]==group)
            ax[2].scatter(pa,r[b],c="white",s=2)
            mid=len(pa)//2
            if len(pa):
                ax[2].text(pa[mid],r[b[mid]],str(group),color="white",fontsize=7)
        region_map(ax[3],t,field,angular,angular_top)
        ax[3].axvline(t[i],color="black")
        ax[3].set_title("Retrospective C2 provisional IDs")
        probe_pa=24 if day=="20240510" else 110
        d8.show_time(ax[4],t,np.where(v[:,probe_pa],p[:,probe_pa],np.nan),
                     d8.centers_edges(r),z["qc"],scale)
        fr,rad=np.nonzero(broader[:,probe_pa])
        lo,hi=max(0,i-5),min(len(p)-1,i+4)
        selected=(fr>=lo)&(fr<=hi)
        fr,rad=fr[selected],rad[selected]
        if len(fr):
            ax[4].scatter(t[fr],r[rad],s=7,c=[color(g) for g in broader[fr,probe_pa,rad]])
        ax[4].axvline(t[i],color="white")
        ax[4].set(xlim=(t[lo],t[hi]),title=f"Radius–Time | PA {probe_pa}°",ylabel="Radius px")
        t3,pa3,rad3=np.nonzero(broader[lo:i+1])
        stride=max(1,len(t3)//2500)
        tt,pp,rr=t3[::stride]+lo,pa3[::stride],rad3[::stride]
        if len(tt):
            ax[5].scatter((t[tt]-t[lo])*24,pp,r[rr],s=2,c=[color(g) for g in broader[tt,pp,rr]])
        ax[5].set(xlabel="Local hours",ylabel="PA",zlabel="Radius px",ylim=(0,359),zlim=(r[0],r[-1]),
                  title="3D support through current frame")
        fig.suptitle(data.header(i))
        path=folder/f"Pair{pairs[i]:03}_review.png"
        save(fig,path)
        filenames.append(path)
    export(filenames,folder,"representative")

def synthetic_failure(folder,case,p,cfg,r):
    key=int(np.argmax((p>0.1).sum(axis=(0,2))))
    pa_active=np.flatnonzero((p>0.1).any(axis=(0,2)))
    low,high=pa_active.min(),pa_active.max()
    fig,axs=plt.subplots(2,4,figsize=(15,7),layout="constrained")
    for column,variant in enumerate(("C0_26","C1_neighborPA","C2_core","C3_ratio25")):
        a,b=axs[:,column]
        y=cfg[variant][0]
        a.imshow(p[:,key].T,origin="lower",aspect="auto",cmap="gray",
                  extent=(-.5,len(p)-.5,r[0]-.5,r[-1]+.5))
        t,rr=np.nonzero(y[:,key])
        if len(t):
            a.scatter(t,r[rr],s=12,c=[color(group) for group in y[t,key,rr]])
        a.set(title=f"{variant} | PA {key}°",xlabel="Observation",ylabel="Radius px")
        rep=representative(y,p)
        t,pa=np.nonzero(rep)
        if len(t):
            b.scatter(t,pa,s=18,c=[color(group) for group in rep[t,pa]])
        b.set(xlim=(-.5,len(p)-.5),ylim=(low-1,high+1),xlabel="Observation",ylabel="PA (deg)")
    fig.suptitle(case)
    save(fig,folder/(case.replace(" ","_")+".png"))
