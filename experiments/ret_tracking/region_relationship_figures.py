"""Whole-region and exact D14 path visualizations."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, dates as mdates

from experiments.ret_tracking.region_velocity_audit import colors,polar_ids,rd
from experiments.ret_tracking.region_connectivity import extend_extent
from experiments.ret_tracking.region_figures import save,KEYS
from experiments.ret_tracking.render_d6_angular_tracking import export


def render(folder,day,z,data,fields,basin):
    p,v,r,pair,ns=[z[k] for k in ("evidence","spatial_valid","radius_px","pair_index","timestamp_ns")]
    hours=(ns-ns[0])/3.6e12
    scale=p[v].max()
    core=fields[.5]
    hybrid,_=extend_extent(core,basin)
    fig=plt.figure(figsize=(15,5),layout="constrained")
    for j,level in enumerate((.5,.8,.9)):
        y=fields[level]
        ax=fig.add_subplot(1,3,j+1,projection="3d")
        f,pa,b=np.nonzero(y)
        if len(f):
            ax.scatter(hours[f],pa,r[b],c=colors(y[f,pa,b]),s=4)
        ax.set(xlabel="Elapsed UTC hours",ylabel="PA",zlabel="Radius px",ylim=(0,359),title=f"D13 affinity {level:g}")
    save(fig,folder/"region_relationships_3d.png")
    probe=36 if day=="20101212" else 124 if day=="20240503" else 134
    k=int(np.flatnonzero(pair==probe)[0])
    if day=="20101212":
        fig,axs=plt.subplots(2,3,figsize=(15,8),layout="constrained")
        flat=axs.ravel()
        rd(flat[0],data,k,"Canonical RD and P04")
        polar_ids(flat[1],np.where(v[k],p[k],np.nan),r,scale,"Absolute RET")
        polar_ids(flat[2],np.where(v[k],p[k],np.nan),r,scale,"Core IDs",core[k],True)
        rd(flat[3],data,k,"Hybrid extent",hybrid[k],True)
        for region in np.unique(core[k][core[k]>0]):
            a=core[k]==region
            pa=np.flatnonzero(a.any(axis=1))
            flat[4].scatter(pa,np.full(len(pa),region),c=colors(np.full(len(pa),region)),s=5)
            for angle in pa:
                b=np.flatnonzero(a[angle])
                flat[5].plot([angle,angle],r[[b[0],b[-1]]],color=colors([region])[0],lw=.8)
        flat[4].set(xlabel="Occupied PA",ylabel="Numerical ID",xlim=(0,359))
        flat[5].set(title="Radial envelope per occupied PA",xlabel="PA",ylabel="Radius px",xlim=(0,359))
        fig.suptitle(data.header(k))
        save(fig,folder/"Pair036_region_relationships.png")

    rel=pd.read_csv(folder/"candidate_relationships.csv")
    t=pd.read_csv(folder/"angular_timeseries.csv")
    if day=="20101212":
        primary=rel.query("level==.5 and a==3 and b==4").hypothesis.tolist()
        if not primary:
            primary=rel.query("level==.5 and a==4 and b==3").hypothesis.tolist()
        chosen=t[t.hypothesis.isin(primary)]
    else:
        rows=rel.query("level==.5").sort_values("common_observations",ascending=False)
        chosen=t[t.hypothesis.isin(rows.hypothesis.head(1))]
    fig,axs=plt.subplots(3,1,figsize=(11,8),sharex=True,layout="constrained")
    for name,x in chosen.groupby("hypothesis"):
        axs[0].plot(x.pair,x.angular_jaccard,"o-",label=f"{name} Jaccard")
        axs[0].plot(x.pair,x.angular_overlap,"s-",label=f"{name} overlap")
        axs[1].plot(x.pair,x.angular_distance_bins,"o-",label="PA distance")
        axs[2].plot(x.pair,x.angular_gap_ratio,"o-",label="shared-radial angular valley")
        axs[2].plot(x.pair,x.combined_gap_ratio,"o-",label="combined-radius angular valley")
    for ax in axs:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    axs[2].set_xlabel("Pair")
    save(fig,folder/"region_overlap_timeseries.png")

    fig,axs=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    y=core[k]
    polar_ids(axs[0],np.where(v[k],p[k],np.nan),r,scale,"Absolute RET and .5 region IDs",y,True)
    y=fields[.9][k]
    polar_ids(axs[1],np.where(v[k],p[k],np.nan),r,scale,"Possible subdivision | .9",y,True)
    save(fig,folder/"region_valley_diagnostics.png")
    fig,axs=plt.subplots(1,3,figsize=(14,5),layout="constrained")
    for ax,level in zip(axs,(.3,.5,.9)):
        polar_ids(ax,np.where(v[k],p[k],np.nan),r,scale,f"Partition at affinity {level:g}",fields[level][k],True)
    save(fig,folder/"merge_split_comparison.png")

    picks=range(34,45) if day=="20101212" else KEYS[day]
    images=[]
    for i in np.flatnonzero(np.isin(pair,list(picks))):
        fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
        rd(axs[0,0],data,i,"Original RD | .5 hybrid extent",hybrid[i],True)
        polar_ids(axs[0,1],np.where(v[i],p[i],np.nan),r,scale,"Absolute RET and .5 core",core[i],True)
        polar_ids(axs[1,0],np.where(v[i],p[i],np.nan),r,scale,".9 candidate subdivisions",fields[.9][i],True)
        for name,x in chosen.groupby("hypothesis"):
            axs[1,1].plot(x.pair,x.angular_overlap,"o-",label=f"PA overlap {name}")
        axs[1,1].axvline(pair[i],color="gray")
        axs[1,1].set(xlabel="Pair",ylim=(-.03,1.03),title="Observed overlap | missing frames blank")
        if axs[1,1].get_legend_handles_labels()[0]:
            axs[1,1].legend(fontsize=7)
        fig.suptitle(data.header(i))
        path=folder/f"Pair{pair[i]:03}_review.png"
        save(fig,path);images.append(path)
    export(images,folder,"representative")


def render_path(folder,z,points):
    df=pd.DataFrame(points)
    fig=plt.figure(figsize=(15,8),layout="constrained")
    for i,(name,x) in enumerate(df.groupby("method")):
        ax=fig.add_subplot(2,3,3*i+1,projection="3d")
        f,pa,r=x.pair,x.pa,x.radius_px
        ax.plot(f,pa,r,".-",color="cyan")
        ax.set(title=f"{name} exact BFS path",xlabel="Pair",ylabel="PA",zlabel="Radius px")
        ax=fig.add_subplot(2,3,3*i+2)
        pair=36
        k=int(np.flatnonzero(z["pair_index"]==pair)[0])
        p=z["evidence"][k]
        polar_ids(ax,np.where(z["spatial_valid"][k],p,np.nan),z["radius_px"],p.max(),"Pair 36 path vertices")
        a=x[x.pair==36]
        ax.scatter(a.pa,a.radius_px,color="cyan",s=10)
        ax=fig.add_subplot(2,3,3*i+3)
        ax.plot(x.step,x.incoming_affinity,label="Edge affinity")
        twin=ax.twinx();twin.plot(x.step,x.absolute_ret,color="tab:orange")
        ax.set(xlabel="BFS path step",ylabel="Affinity",ylim=(.45,1.03))
        twin.set_ylabel("Original RET")
    save(fig,folder/"Pair036_d14_merge_path.png")


def render_synthetic(folder):
    df=pd.read_csv(folder/"synthetic_validation.csv")
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout="constrained")
    for ax,k in zip(axes.ravel(),("angular_jaccard","angular_overlap","temporal_overlap","angular_valley","radial_valley","stable_radial_order")):
        for label,x in df.groupby("truth_relationship"):
            val=x[k].dropna()
            if len(val):
                ax.hist(val,bins=16,alpha=.5,label=f"{label} ({len(val)})")
        ax.set_title(k)
    if axes[0,0].get_legend_handles_labels()[0]:
        axes[0,0].legend(fontsize=7)
    save(fig,folder/"synthetic_region_discrimination.png")
