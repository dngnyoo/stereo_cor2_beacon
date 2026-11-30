"""Saved-volume diagnostics for the shared local-coherence graph policy."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from experiments.ret_tracking import run_d9_spatiotemporal_ridges as d9
from experiments.ret_tracking.region_connectivity import bridges_and_articulation, connected, extend_extent, graph, radial_pair_links, scatter
from experiments.ret_tracking.run_d10_motion_evidence import DAYS, qualified_paths
from experiments.ret_tracking.render_d2i_visualization_v2 import base, detection
from experiments.ret_tracking.render_d6_angular_tracking import export
from experiments.ret_tracking.region_figures import KEYS, color, polar, region_map, representative, save
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy

OUT=d9.OUT.parent/"ret_d12_local_motion_coherence"
D11=d9.OUT.parent/"ret_d11_spatiotemporal_region_tracking"/"v02"
D10=d9.OUT.parent/"ret_d10_motion_supported_angular_evidence"/"v04"


def equivalent(a,b):
    np.testing.assert_array_equal(a>0,b>0)
    aa,bb=a[a>0],b[b>0]
    pairs=np.unique(np.column_stack((aa,bb)),axis=0)
    assert len(pairs)==len(np.unique(aa))==len(np.unique(bb))


def verify_baseline(root):
    rows=[]
    audit=pd.read_csv(D10/"input_audit.csv")
    archive=d9.OUT/"v01"
    summary=pd.read_csv(archive/"path_summary.csv").query("method=='R1' and setting==2 and n>=3 and outward_over_one_bin")
    points=pd.read_csv(archive/"r1_path_points.csv")
    for day in DAYS:
        old=D11/day
        settings=pd.read_csv(old/"input_audit.csv")
        segment=settings.segment.to_numpy()
        steps=settings.max_outward_bins.to_numpy()
        with np.load(d9.BASE/day/"evidence_volume.npz") as vol, np.load(D10/day/"motion_supported_evidence.npz") as m, np.load(old/"candidate_region_masks.npz") as expected:
            p,v,pairs,ns=[vol[k] for k in ("evidence","spatial_valid","pair_index","timestamp_ns")]
            np.testing.assert_array_equal(m["pair"],pairs)
            subset=summary.query("date==@num",local_dict={"num":int(day)})
            paths,_=qualified_paths(subset,points[points.path_id.isin(subset.path_id)],pairs,ns.astype("datetime64[ns]"),p,v,
                                    audit.query("date==@num",local_dict={"num":int(day)}).accepted.to_numpy(),segment)
            core=np.unpackbits(m["mask_h2"][0,1],axis=-1,count=p.shape[-1]).astype(bool)
            basin=np.unpackbits(m["mask_h2"][0,4],axis=-1,count=p.shape[-1]).astype(bool)
            identity=radial_pair_links(paths[2.],core,segment)
            c2=graph(core,p,segment,steps,"out",True,identity)
            k=c2.links[:,3]
            with np.load(old/"core_graph_edges.npz") as e:
                np.testing.assert_array_equal(c2.coords[c2.links[:,0]],e["source"])
                np.testing.assert_array_equal(c2.coords[c2.links[:,1]],e["target"])
                np.testing.assert_array_equal(k,e["kind"])
            final={}
            for name,links in (("C1_neighborPA",c2.links[k!=2]),("C2_core",c2.links)):
                n,ids=connected(c2,links)
                y=scatter(c2,ids)
                equivalent(y,expected["retrospective_"+name])
                final[name]=y
                rows.append(dict(date=day,method=name,regions=n,edges=len(links),membership_equivalent=True,edge_equal=True))
            y,conflict=extend_extent(final["C2_core"],basin)
            equivalent(y,expected["retrospective_C2_hybrid"])
            rows.append(dict(date=day,method="C2_hybrid",regions=len(np.unique(y[y>0])),edges=len(c2.links),
                             membership_equivalent=True,edge_equal=True,conflicts=len(conflict)))
    pd.DataFrame(rows).to_csv(root/"baseline_equivalence.csv",index=False)


def baseline_check(folder,day,results):
    rows=[]
    with np.load(D11/day/"candidate_region_masks.npz") as prev:
        for timing,variants in results.items():
            for name,old in (("L0_C1","C1_neighborPA"),("L0_C2","C2_core"),("L0_C2_hybrid","C2_hybrid")):
                a=variants[name][0]; b=prev[timing+"_"+old]
                if timing=="causal":
                    np.testing.assert_array_equal(a,b)
                else:
                    equivalent(a,b)
                rows.append(dict(timing=timing,method=name,voxel_count=int((a>0).sum()),match=True))
    pd.DataFrame(rows).to_csv(folder/"baseline_replay.csv",index=False)


def diagnostics(folder,timing,pair,p,g,links,radial,selected,stats,motion,boundaries,coherent):
    source,target=g.coords[links[:,:2].T]
    rows=[]
    # Full local data and masks kept in compact arrays for reproducible comparisons.
    data=dict(source=source,target=target,**motion)
    data.update({f"w{width}_{k}":x.astype(np.float32) for width,fields in stats.items() for k,x in fields.items()})
    data.update({name:mask for name,mask in selected.items()})
    np.savez_compressed(folder/f"{timing}_temporal_candidates.npz",**data)
    radial_source,radial_dest=g.coords[radial[:,:2].T]
    radial_rows=pd.DataFrame(dict(pair=pair[radial_source[:,0]],pa=radial_source[:,1],
        source_bin=radial_source[:,2],dest_bin=radial_dest[:,2],original=True,coherence_pass=coherent))
    radial_rows.to_csv(folder/f"{timing}_radial_identity_edges.csv",index=False)
    if timing=="retrospective":
        quantiles=[]
        for width, fields in stats.items():
            for k,values in {**fields,**motion}.items():
                finite=values[np.isfinite(values)]
                if len(finite):
                    median,p10,p90=np.quantile(finite,[.5,.1,.9])
                    quantiles.append(dict(window=width,metric=k,n=len(finite),median=median,p10=p10,p90=p90))
        pd.DataFrame(quantiles).to_csv(folder/"candidate_distribution.csv",index=False)
        spatial=g.links[g.links[:,3]==0]
        bridge_summary=[]
        for name,redges in (("L0_C2",radial),("L3_joint",radial[:0]),
                           ("L3_coherent_identity",radial[coherent]),("L4_coverage",radial[:0])):
            e=np.concatenate((spatial,links[selected[name]],redges))
            coords=[tuple(map(int,row)) for row in e[:,:2]]
            bridges,articulation=bridges_and_articulation(len(g.coords),coords)
            ratios=[]
            kind_count=np.zeros(3,int)
            for (a,b),k in zip(coords,e[:,3]):
                if tuple(sorted((a,b))) in bridges:
                    u,w=p[tuple(g.coords[a])],p[tuple(g.coords[b])]
                    ratios.append(min(u,w)/max(u,w))
                    kind_count[k]+=1
            bridge_summary.append(dict(variant=name,bridges=len(bridges),articulation=len(articulation),
                weak_below_ratio25=int((np.asarray(ratios)<.25).sum()),spatial=kind_count[0],
                temporal=kind_count[1],radial_identity=kind_count[2]))
        pd.DataFrame(bridge_summary).to_csv(folder/"bridge_summary.csv",index=False)
    if timing=="retrospective":
        spatial=g.links[g.links[:,3]==0]
        accepted=selected["L3_joint"]
        seed=np.concatenate((spatial,links[selected["L2_mutual1"]]))
        _,subregions=connected(g,seed)
        a,b=links[:,:2].T
        distinct=subregions[a]!=subregions[b]
        keys=np.sort(np.column_stack((subregions[a],subregions[b])),axis=1)
        cross=pd.DataFrame(dict(region_a=keys[distinct,0],region_b=keys[distinct,1],
                                source=a[distinct],destination=b[distinct],frame=target[distinct,0],
                                local=accepted[distinct]))
        records=[]
        for (i,j), group in cross.groupby(["region_a","region_b"]):
            yes=group[group.local]
            if yes.empty:
                continue
            records.append(dict(region_a=i,region_b=j,unique_source=yes.source.nunique(),
                                unique_destination=yes.destination.nunique(),transitions=yes.frame.nunique(),
                                source_fraction=yes.source.nunique()/group.source.nunique(),
                                destination_fraction=yes.destination.nunique()/group.destination.nunique()))
        pd.DataFrame(records).to_csv(folder/"retrospective_cross_transition_support.csv",index=False)
    if boundaries:
        f=pd.DataFrame(boundaries)
        f.insert(0,"pair",pair[f.frame])
        f.to_csv(folder/f"{timing}_region_connection_support.csv",index=False)
    for name,active in selected.items():
        for t in np.unique(target[:,0]):
            sample=target[:,0]==t
            use=sample & active
            row=dict(pair_from=pair[t-1],pair_to=pair[t],variant=name,candidates=int(sample.sum()),accepted=int(use.sum()),
                     q_tested=int(np.isfinite(motion["q"][use]).sum()),
                     q_agreement=int((abs(motion["q"][use]-motion["dr"][use])<=.5).sum()))
            for k,value in {**stats[5],**motion}.items():
                vals=value[use]
                vals=vals[np.isfinite(vals)]
                row[k+"_median"]=float(np.median(vals)) if len(vals) else np.nan
            rows.append(row)
    pd.DataFrame(rows).to_csv(folder/f"{timing}_transition_summary.csv",index=False)


def synthetic_edges(audit,truth,p=None):
    g,links,selected=audit
    coords={tuple(coord):event for event,series in truth.items() if event>0 for coord in series}
    a,b=g.coords[links[:,:2].T]
    left=np.array([coords.get(tuple(x),0) for x in a],int)
    right=np.array([coords.get(tuple(x),0) for x in b],int)
    exact_same=(left>0)&(left==right)
    conflict=(left>0)&(right>0)&(left!=right)
    by_location={}
    truth_mask=np.zeros_like(p,bool)
    for event,series in truth.items():
        if event<=0 or not series:
            continue
        f,pa,bins=np.array(series).T
        for t,k,j in series:
            by_location.setdefault((event,t,k),set()).add(j)
        for delta in (-2,-1,0,1,2):
            truth_mask[f,pa,(bins+delta).clip(0,p.shape[-1]-1)] = True
    displacement_error=np.full(len(a),np.nan)
    for j in np.flatnonzero(left):
        reference=by_location.get((left[j],b[j,0],b[j,1]))
        if reference:
            displacement_error[j]=min(abs(b[j,2]-x) for x in reference)
    truth_mass=p[truth_mask].sum(dtype=float)
    false_mass=p[~truth_mask].sum(dtype=float)
    vals=p[tuple(g.coords.T)]
    truth_vertex=truth_mask[tuple(g.coords.T)]
    results={}
    for name,mask in selected.items():
        reg=np.isfinite(displacement_error)&mask
        results[name]=dict(exact_truth_center_edges=int((exact_same&mask).sum()),
             cross_truth_center_edges=int((conflict&mask).sum()),
             without_two_center_labels=int((mask&~(exact_same|conflict)).sum()),
             displacement_truth_edges=int(reg.sum()),
             displacement_error_bins=float(displacement_error[reg].mean()) if reg.any() else np.nan,
             truth_mass_retained=vals[truth_vertex].sum(dtype=float)/truth_mass if truth_mass>0 else np.nan,
             off_truth_mass_retained=vals[~truth_vertex].sum(dtype=float)/false_mass if false_mass>0 else np.nan)
    return results


def failure(folder,case,p,cfg,r):
    fig,axs=plt.subplots(2,4,figsize=(14,7),layout="constrained")
    pa=int(np.argmax((p>.1).sum(axis=(0,2))))
    choices=("L0_C2","L2_mutual1","L3_joint","L4_coverage")
    for j,k in enumerate(choices):
        z=cfg[k][0]
        axs[0,j].imshow(p[:,pa].T,origin="lower",aspect="auto",cmap="gray",extent=(0,len(p),r[0],r[-1]))
        f,b=np.nonzero(z[:,pa])
        axs[0,j].scatter(f+.5,r[b],c=[color(x) for x in z[f,pa,b]],s=10)
        axs[0,j].set(title=k,ylabel="Radius px")
        f,a=np.nonzero(z.any(axis=2))
        ids=representative(z,p)
        axs[1,j].scatter(f,a,c=[color(x) for x in ids[f,a]],s=12)
        axs[1,j].set(xlabel="Frame",ylabel="PA")
    fig.suptitle(case)
    save(fig,folder/(case.replace(" ","_")+".png"))


def figures(folder,day,data,z,results,current,steps,segment):
    from matplotlib import dates
    p,v,r,ns,pairs=[z[k] for k in ("evidence","spatial_valid","radius_px","timestamp_ns","pair_index")]
    t=dates.date2num(ns.astype("datetime64[ns]"))
    retrospective=results["retrospective"]
    causal=results["causal"]
    choices=("L0_C2","L1_local3","L2_mutual3","L3_joint","L3_coherent_identity","L4_coverage")
    vmax=float(p[v].max())
    cmap={}
    old=retrospective["L0_C2"][0]
    for name in choices:
        y=retrospective[name][0]
        cmap[name]={}
        for group in np.unique(y[y>0]):
            members=old[y==group]
            counts=np.bincount(members[members>0])
            cmap[name][int(group)]=int(counts.argmax()) if len(counts) else int(group)
    fig=plt.figure(figsize=(13,9),layout="constrained")
    for i,name in enumerate(choices):
        y=retrospective[name][0]
        ax=fig.add_subplot(2,3,i+1,projection="3d")
        f,pa,b=np.nonzero(y)
        stride=max(1,len(f)//10000)
        f,pa,b=f[::stride],pa[::stride],b[::stride]
        ax.scatter((t[f]-t[0])*24,pa,r[b],c=[color(cmap[name][int(x)]) for x in y[f,pa,b]],s=2)
        ax.set(title=name,xlabel="UTC elapsed hours",ylabel="PA (deg)",zlabel="Radius px",
               xlim=(0,(t[-1]-t[0])*24),ylim=(0,359),zlim=(r[0],r[-1]))
    save(fig,folder/"comparison_3d.png")

    names=("L0_C2","L3_coherent_identity","L4_coverage")
    fig,axs=plt.subplots(3,2,figsize=(13,10),layout="constrained")
    for row,name in zip(axs,names):
        for ax,configs,title in zip(row,(retrospective,causal),("Retrospective","Causal")):
            y=configs[name][0]
            field=representative(y,p)
            angular=np.where(y>0,p,0).sum(axis=2)
            region_map(ax,t,field,angular,max(float(angular.max()),1.))
            ax.set_title(f"{title} | {name}")
    save(fig,folder/"causal_comparison.png")

    folder_edges=folder/"retrospective_temporal_candidates.npz"
    pair_key=39 if day=="20101212" else 124 if day=="20240503" else 134
    with np.load(folder_edges) as n:
        temporal_figure(folder,day,p,v,r,pairs,pair_key,n)

    filenames=[]
    graph_name="L3_coherent_identity"
    core=retrospective[graph_name][0]
    broad=retrospective[graph_name+"_hybrid"][0]
    field=representative(core,p)
    angular=np.where(core>0,p,0).sum(axis=2)
    for i in np.flatnonzero(np.isin(pairs,KEYS[day])):
        fig=plt.figure(figsize=(14,9),layout="constrained")
        layout=fig.add_gridspec(2,3)
        ax=[fig.add_subplot(layout[j//3,j%3],projection="3d" if j==5 else None) for j in range(6)]
        base(ax[0],data.frame(i))
        if current[i]:
            detection(ax[0],data.states[i],data.meta,guides=False)
        else:
            ax[0].set_title("Original RD | P04 unavailable")
        for y,col in ((broad,"broad"),(core,"core")):
            pa,b=np.nonzero(y[i])
            x,yy=pa_r_to_xy(pa,r[b],data.geometry.sx,data.geometry.sy)
            ax[0].scatter(x,yy,c="cyan" if col=="core" else [color(g) for g in y[i,pa,b]],s=3,alpha=.55)
        for a,name,y in ((ax[1],"D11 L0 core",old),(ax[2],"L3 coherent identity | hybrid",broad)):
            polar(a,np.where(v[i],p[i],np.nan),r,vmax,name)
            pa,b=np.nonzero(y[i])
            a.scatter(pa,r[b],c=[color(k) for k in y[i,pa,b]],s=4)
        region_map(ax[3],t,field,angular,max(float(angular.max()),1.))
        ax[3].axvline(t[i],color="black")
        c=causal[graph_name][0]
        region_map(ax[4],t,representative(c,p),np.where(c>0,p,0).sum(axis=2),max(float(angular.max()),1.))
        ax[4].axvline(t[i],color="black")
        ax[3].set_title("Retrospective IDs")
        ax[4].set_title("Causal IDs as published")
        lo=max(0,i-5)
        f,pa,b=np.nonzero(broad[lo:i+1])
        stride=max(1,len(f)//2800)
        f,pa,b=f[::stride]+lo,pa[::stride],b[::stride]
        ax[5].scatter((t[f]-t[lo])*24,pa,r[b],s=2,c=[color(g) for g in broad[f,pa,b]])
        ax[5].set(xlabel="Hours",ylabel="PA",zlabel="Px",ylim=(0,359),zlim=(r[0],r[-1]),title="3D through current observation")
        fig.suptitle(data.header(i)+" | cyan core; colored extent; magenta P04")
        path=folder/f"Pair{pairs[i]:03}_review.png"
        save(fig,path)
        filenames.append(path)
    export(filenames,folder,"representative")
    if day=="20101212":
        bridge_figure(folder,p,v,r,pairs)
        reference_figure(folder)


def temporal_figure(folder,day,p,v,r,pairs,key,n):
    from matplotlib.patches import Rectangle
    a,b=n["source"],n["target"]
    eligible=np.flatnonzero(pairs[b[:,0]]==key)
    if not len(eligible):
        eligible=np.flatnonzero(n["L3A_5"])
    if not len(eligible):
        eligible=np.arange(len(a))
    if not len(eligible):
        return
    ids,counts=np.unique(a[eligible],axis=0,return_counts=True)
    frame,pa,rad=ids[counts.argmax()]
    candidates=np.flatnonzero((a==[frame,pa,rad]).all(axis=1))
    f=frame+1
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax,i,title in zip(axs[0],(frame,f),("Source","Target")):
        polar(ax,np.where(v[i],p[i],np.nan),r,float(p[v].max()),f"{title} Pair {pairs[i]}")
        ax.set_xlim(max(0,pa-15),min(359,pa+15))
        ax.set_ylim(max(r[0],r[rad]-15),min(r[-1],max(r[b[candidates,2]])+12))
    axs[0,0].scatter(pa,r[rad],c="cyan",marker="x")
    step=float(np.median(np.diff(r)))
    axs[0,0].add_patch(Rectangle((pa-2.5,r[rad]-2.5*step),5,5*step,fill=False,color="cyan"))
    chosen=candidates[np.argmax(np.nan_to_num(n["w5_jaccard"][candidates],nan=-1))]
    dst_pa,dst_rad=b[chosen,1:]
    axs[0,1].add_patch(Rectangle((dst_pa-2.5,r[dst_rad]-2.5*step),5,5*step,
                                 fill=False,color="cyan",label="Shifted 5 × 5"))
    for k in (False,True):
        idx=candidates[n["L3_joint"][candidates]==k]
        axs[0,1].scatter(b[idx,1],r[b[idx,2]],s=12,c="lime" if k else "orange",
                         label="Retained" if k else "Rejected")
    axs[0,1].legend()
    fig.suptitle(f"{day} | source PA {pa}°, r={r[rad]:.1f} px | candidate radial displacements")
    xx=n["dr"][candidates]
    axs[1,0].scatter(xx,n["w5_jaccard"][candidates],s=11,label="Binary Jaccard")
    axs[1,0].scatter(xx,n["w5_cosine"][candidates],s=11,label="Cosine")
    expected=n["r1"][candidates[0]]
    if np.isfinite(expected):
        axs[1,0].axvline(expected,color="black",ls="--",label="R1 displacement")
    axs[1,0].set(xlabel="Radial bins",ylabel="Similarity")
    axs[1,0].legend(fontsize=8)
    sel=(b[:,0]==f)&n["L3_joint"]
    ix=np.flatnonzero(sel)[::3]
    if len(ix):
        dp=(b[ix,1]-a[ix,1]+1)%360-1
        axs[1,1].quiver(a[ix,1],r[a[ix,2]],dp,r[b[ix,2]]-r[a[ix,2]],n["fraction"][ix],
                        angles="xy",scale_units="xy",scale=1,width=.002)
    axs[1,1].set(xlim=(0,359),ylim=(r[0],r[-1]),title="Collective radial/PA translation",xlabel="PA",ylabel="Radius px")
    save(fig,folder/"local_motion_neighborhoods.png")


def bridge_figure(folder,p,v,r,pairs):
    i=int(np.flatnonzero(pairs==49)[0])
    edges=pd.read_csv(folder/"retrospective_radial_identity_edges.csv")
    row=edges.query("pair==49 and pa==46 and source_bin==32 and dest_bin==82")
    fig,ax=plt.subplots(figsize=(8,6),layout="constrained")
    polar(ax,np.where(v[i],p[i],np.nan),r,float(p[v].max()),"Pair 49 | D11 radial identity bridge")
    ax.plot([46,46],r[[32,82]],"o--",color="cyan",
            label="Retained by coherence" if row.coherence_pass.any() else "Rejected by coherence")
    ax.set(xlim=(20,75))
    ax.legend()
    save(fig,folder/"Pair049_identity_bridge.png")


def reference_figure(folder):
    t=pd.read_csv(folder/"reference_overlap.csv")
    q=t.query("timing=='retrospective' and 34<=pair<=44")
    variants=("L0_C2","L3_coherent_identity","L3_coherent_identity_hybrid","L4_coverage")
    fig,axs=plt.subplots(3,1,figsize=(12,8),layout="constrained")
    for ax,truth in zip(axs,("outer","trailing","T10")):
        for variant in variants:
            sel=q[(q.variant==variant)&(q.reference==truth)]
            ax.plot(sel.pair,sel.dominant_mass/sel.mass,"o-",ms=3,label=variant)
        ax.set(title=truth,ylabel="Dominant ID mass / input")
    axs[0].legend(fontsize=8,ncol=2)
    axs[-1].set_xlabel("Pair")
    save(fig,folder/"reference_identity_comparison.png")
