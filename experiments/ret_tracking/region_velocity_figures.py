"""Velocity temporal edge and region diagnostics."""
import numpy as np
from matplotlib import pyplot as plt, dates as mdates

from experiments.ret_tracking import run_d8_evidence_volume as d8
from experiments.ret_tracking.region_velocity_audit import colors, polar_ids, rd, D13
from experiments.ret_tracking.region_figures import polar, save
from experiments.ret_tracking.render_d6_angular_tracking import export


def render_velocity(folder,z,data,fields,broad,current):
    p,v,r,pairs,ns=[z[k] for k in ("evidence","spatial_valid","radius_px","pair_index","timestamp_ns")]
    time=mdates.date2num(ns.astype("datetime64[ns]"))
    hour=(time-time[0])*24
    vmax=float(p[v].max())
    with np.load(D13/"20101212"/"membership.npz") as old:
        a=old["coordinates"]
        competitive=np.zeros(p.shape,np.int32)
        membership=np.full(p.shape,np.nan,np.float32)
        competitive[tuple(a.T)]=old["s0.8_n12_owner"]
        membership[tuple(a.T)]=old["s0.8_n12_top"]
    control,raw,joint,fallback=fields.values()
    fig=plt.figure(figsize=(15,9),layout="constrained")
    for i,(title,field) in enumerate((("V0",control),("V1",competitive),("V5A matched q",raw),
                                      ("V5B matched",joint),("V5B explicit J fallback",fallback),
                                      ("V5B hybrid extent",broad))):
        ax=fig.add_subplot(2,3,i+1,projection="3d")
        f,pa,b=np.nonzero(field)
        step=max(1,len(f)//8000)
        f,pa,b=f[::step],pa[::step],b[::step]
        if len(f):
            ax.scatter(hour[f],pa,r[b],c=colors(field[f,pa,b]),s=3)
        ax.set(title=title,xlabel="UTC elapsed (h)",ylabel="PA",zlabel="Radius px",ylim=(0,359),
               xlim=(0,hour[-1]),zlim=(r[0],r[-1]))
    save(fig,folder/"comparison_3d.png")

    with np.load(folder/"retrospective_temporal_affinities.npz") as arr:
        src=arr["source"]
        dst=arr["target"]
        ok=(pairs[src[:,0]]==38)&(pairs[dst[:,0]]==39)
        ids=np.flatnonzero(ok)
        wanted=ids[np.isfinite(arr["joint_band"][ids])]
        fig,axs=plt.subplots(2,2,figsize=(13,9),layout="constrained")
        im=axs[0,0].scatter(arr["required"][wanted],arr["joint_band"][wanted],c=arr["jaccard"][wanted],s=4,vmin=0,vmax=1)
        axs[0,0].set(xlabel="Required km/s",ylabel="Joint displacement support")
        fig.colorbar(im,ax=axs[0,0],label="Neighborhood Jaccard")
        axs[0,1].scatter(arr["src_dominant"][wanted],arr["dst_dominant"][wanted],c=arr["joint_band"][wanted],s=5,vmin=0,vmax=1)
        axs[0,1].set(xlabel="Source dominant km/s",ylabel="Target dominant km/s")
        frame=np.flatnonzero(pairs==39)[0]
        polar_ids(axs[1,0],np.where(v[frame-1],p[frame-1],np.nan),r,vmax,"Sources | Pair 38")
        polar_ids(axs[1,1],np.where(v[frame],p[frame],np.nan),r,vmax,"Targets | Pair 39")
        retained=wanted[np.minimum(arr["jaccard"][wanted],arr["joint_band"][wanted])>=.5]
        partial=wanted[::max(1,len(wanted)//400)]
        for ax,co in ((axs[1,0],src),(axs[1,1],dst)):
            ax.scatter(co[partial,1],r[co[partial,2]],s=10,color="orange",label="Candidate endpoints (sample)")
            if len(retained):
                ax.scatter(co[retained,1],r[co[retained,2]],s=6,color="cyan",label="V5B ≥0.5")
            ax.legend(fontsize=7)
        fig.suptitle("Pair 38→39 | measurable temporal edges only")
        save(fig,folder/"Pair038_039_velocity_links.png")

    def panels(i,animation=True):
        fig=plt.figure(figsize=(15,9),layout="constrained")
        gs=fig.add_gridspec(2,3)
        ax=[fig.add_subplot(gs[k//3,k%3],projection="3d" if k==5 else None) for k in range(6)]
        rd(ax[0],data,i,"Canonical RD | fallback hybrid IDs",broad[i],True)
        polar_ids(ax[1],np.where(v[i],p[i],np.nan),r,vmax,"V0 core IDs",control[i],True)
        polar_ids(ax[2],np.where(v[i],p[i],np.nan),r,vmax,"V5B matched core IDs",joint[i],True)
        polar_ids(ax[3],np.where(v[i],p[i],np.nan),r,vmax,"V5B explicit fallback IDs",fallback[i],True)
        im=polar(ax[4],membership[i],r,1,"V1 winning membership (before abstention)")
        fig.colorbar(im,ax=ax[4],shrink=.7)
        lo=max(i-5,0)
        f,pa,b=np.nonzero(fallback[lo:i+1])
        stride=max(1,len(f)//4000)
        f,pa,b=f[::stride]+lo,pa[::stride],b[::stride]
        if len(f):
            ax[5].scatter(hour[f],pa,r[b],c=colors(fallback[f,pa,b]),s=5)
        ax[5].set(xlabel="UTC elapsed h",ylabel="PA",zlabel="Radius px",ylim=(0,359),zlim=(r[0],r[-1]),title="3D fallback | observed through frame")
        fig.suptitle(data.header(i)+" | colors per actual ID within each method")
        return fig

    out=[]
    for i in np.flatnonzero((pairs>=34)&(pairs<=44)):
        path=folder/f"Pair{pairs[i]:03}_review.png"
        save(panels(i),path)
        out.append(path)
    export(out,folder,"representative")
    i=int(np.flatnonzero(pairs==36)[0])
    save(panels(i,False),folder/"Pair036_method_comparison.png")
