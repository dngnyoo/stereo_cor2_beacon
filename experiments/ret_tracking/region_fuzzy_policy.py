"""Fuzzy policy for the shared RET region experiment."""
import hashlib
import json
import subprocess
from collections import defaultdict
from time import perf_counter
import resource

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d9_spatiotemporal_ridges as d9
from experiments.ret_tracking.fuzzy_connectivity import (
    adjacency, competitive, maximum_forest, support_weights, widest,
)
from experiments.ret_tracking.local_motion import choices, identity_support
from experiments.ret_tracking.region_connectivity import causal, connected, extend_extent, graph, radial_pair_links, scatter
from experiments.ret_tracking.region_coherence_io import D10, D11, equivalent
from experiments.ret_tracking.run_d10_motion_evidence import DAYS, circular_extent, qualified_paths
from experiments.ret_tracking.d10_motion_masks import confirmation

OUT=d9.OUT.parent/"ret_d13_fuzzy_connectedness"
D12=d9.OUT.parent/"ret_d12_local_motion_coherence"/"v02"
LEVELS=(0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1)
PRIMARY="F1_S1_R2"
SEEDS=((.8,3,12),(.9,3,12),(.8,3,30))
CAUSAL_LEVELS=(.2,.5,.8)


def write(folder,name,rows):
    pd.DataFrame(rows).to_csv(folder/f"{name}.csv",index=False)


def stats(folder,start):
    (folder/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
         peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")


def load(day):
    with np.load(d9.BASE/day/"evidence_volume.npz") as vol, np.load(D10/day/"motion_supported_evidence.npz") as m:
        z=dict(vol)
        core=np.unpackbits(m["mask_h2"],axis=-1,count=z["evidence"].shape[-1]).astype(bool)
        np.testing.assert_array_equal(z["timestamp_ns"],m["timestamp_ns"])
        np.testing.assert_array_equal(z["pair_index"],m["pair"])
        np.testing.assert_array_equal(z["radius_px"],m["radius_px"])
        current=m["patch_available"]
    audit=pd.read_csv(D12/day/"input_audit.csv")
    ns,pair,p,valid=[z[k] for k in ("timestamp_ns","pair_index","evidence","spatial_valid")]
    seg=audit.segment.to_numpy()
    assert not np.any(core & ~(valid & (p>0))) and not core[:,:,seg<0].any()
    np.testing.assert_array_equal(pd.to_datetime(audit.timestamp,utc=True).to_numpy(dtype="datetime64[ns]"),ns.astype("datetime64[ns]"))
    archive=d9.OUT/"v01"
    num=int(day)
    summary=pd.read_csv(archive/"path_summary.csv").query("date==@num and method=='R1' and setting==2 and n>=3 and outward_over_one_bin")
    points=pd.read_csv(archive/"r1_path_points.csv")
    paths,_=qualified_paths(summary,points[points.path_id.isin(summary.path_id)],pair,ns.astype("datetime64[ns]"),
                            p,valid,audit.accepted.to_numpy(),seg)
    return z,core,current,audit,paths[2.]


def archived_graph(day,z,core,audit,paths,timing):
    p=z["evidence"]
    seg=audit.segment.to_numpy()
    steps=audit.max_outward_bins.to_numpy()
    if timing=="causal":
        paths=[(name,pa,f[j:],b[j:]) for name,pa,f,b in paths for j in [confirmation(b)]]
    identity=radial_pair_links(paths,core,seg)
    g=graph(core,p,seg,steps,"out",True,identity)
    temporal=g.links[g.links[:,3]==1]
    rd=g.links[g.links[:,3]==2]
    with np.load(D12/day/f"{timing}_temporal_candidates.npz") as a:
        np.testing.assert_array_equal(g.coords[temporal[:,0]],a["source"])
        np.testing.assert_array_equal(g.coords[temporal[:,1]],a["target"])
        cols=a["w5_jaccard"],a["fraction"],a["w5_intersection"]
        local={k:a[k] for k in ("L0_C1","L0_C2","L1_local3","L3_joint","L3_coherent_identity","L4_coverage")}
        cosine=a["w5_cosine"]
    rad=pd.read_csv(D12/day/f"{timing}_radial_identity_edges.csv")
    pairs=z["pair_index"]
    a,b=g.coords[rd[:,:2].T]
    np.testing.assert_array_equal(np.column_stack((pairs[a[:,0]],a[:,1],a[:,2],b[:,2])),
                                  rad[["pair","pa","source_bin","dest_bin"]].to_numpy())
    radial_pass=rad.coherence_pass.to_numpy(bool)
    maps,extra=support_weights(g,p,timing,seg,temporal,*cols,radial_pass)
    return g,maps,extra,local,radial_pass,cosine


def baseline(day,z,g,local,radial_pass,basin):
    space=g.links[g.links[:,3]==0]
    temporal=g.links[g.links[:,3]==1]
    radial=g.links[g.links[:,3]==2]
    rows=[]
    with np.load(D11/day/"core_graph_edges.npz") as old:
        np.testing.assert_array_equal(old["source"],g.coords[g.links[:,0]])
        np.testing.assert_array_equal(old["target"],g.coords[g.links[:,1]])
        np.testing.assert_array_equal(old["kind"],g.links[:,3])
    with np.load(D12/day/"candidate_region_masks.npz") as a, np.load(D11/day/"candidate_region_masks.npz") as b:
        for name,mask in local.items():
            r=radial if name=="L0_C2" else radial[radial_pass] if name=="L3_coherent_identity" else radial[:0]
            n,ids=connected(g,np.concatenate((space,temporal[mask],r)))
            y=scatter(g,ids)
            equivalent(y,a["retrospective_"+name])
            if name in ("L0_C1","L0_C2"):
                equivalent(y,b["retrospective_"+{"L0_C1":"C1_neighborPA","L0_C2":"C2_core"}[name]])
            if name=="L0_C2":
                hybrid,_=extend_extent(y,basin)
                equivalent(hybrid,b["retrospective_C2_hybrid"])
            rows.append(dict(method=name,regions=n,edges=len(space)+int(mask.sum())+len(r),equivalent=True))
    return rows


def labels_at(g,forest,w,level):
    indices=forest[:,0]
    return connected(g,g.links[indices[w[indices]>=level]])[1]


def affinity_rows(g,maps,cosine):
    rows=[]
    for name,w in {**maps,"cosine":cosine}.items():
        for kind in (0,1,2):
            if name=="cosine" and kind!=1:
                continue
            vals=w if name=="cosine" else w[g.links[:,3]==kind]
            x=vals[np.isfinite(vals)]
            q=np.quantile(x,[.1,.5,.9]) if len(x) else [np.nan]*3
            rows.append(dict(method=name,kind=kind,total=len(vals),missing=len(vals)-len(x),
                             zero=int((x==0).sum()),p10=q[0],median=q[1],p90=q[2]))
    return rows


def groups(ids):
    order=np.argsort(ids,kind="stable")
    return np.split(order,np.flatnonzero(np.diff(ids[order]))+1) if len(order) else []


def summarize(g,p,ids):
    mass=p[tuple(g.coords.T)]
    rows=[]
    for idx in groups(ids):
        if len(idx)==1:
            j=idx[0]
            t=g.coords[j,0]
            rows.append(dict(region=int(ids[j]),voxels=1,first_frame=t,last_frame=t,
                             observations=1,angular_extent_deg=1,core_mass=mass[j]))
            continue
        t,pa,r=g.coords[idx].T
        active=np.zeros(360,bool)
        active[pa]=True
        rows.append(dict(region=int(ids[idx[0]]),voxels=len(idx),first_frame=t.min(),last_frame=t.max(),
            observations=len(np.unique(t)),angular_extent_deg=circular_extent(active),core_mass=mass[idx].sum(dtype=float)))
    return rows


def seeded(g,fs,w,p,basin,folder):
    neighbors=adjacency(len(g.coords),g.links[fs[:,0]],w[fs[:,0]])
    fields,seed_rows,membership={},[],[]
    for threshold,minimum_frames,minimum_size in SEEDS:
        key=f"s{threshold:g}_n{minimum_size}"
        ids=labels_at(g,fs,w,threshold)
        seeds=[]
        for idx in groups(ids):
            nframes=len(np.unique(g.coords[idx,0]))
            chosen=len(idx)>=minimum_size and nframes>=minimum_frames
            if chosen:
                seeds.append(idx)
            seed_rows.append(dict(setting=key,component=int(ids[idx[0]]),first_frame=int(g.coords[idx,0].min()),
                voxels=len(idx),observations=nframes,selected=chosen,seed=len(seeds) if chosen else 0))
        winner,top,second=competitive(neighbors,seeds)
        tie=(top>0)&(abs(top-second)<=1e-7)
        ambiguity=(second>0)&(top-second<=.05)
        accepted=(top>=.2)&~ambiguity
        ownership=np.where(accepted,winner,0)
        dense=scatter(g,ownership)
        broader,conflicts=extend_extent(dense,basin)
        # A basin with unresolved core vertices cannot inherit a unique ID.
        unresolved=(g.index>=0)&(dense==0)
        for t,pa in np.argwhere(unresolved.any(axis=2)):
            b=np.flatnonzero(basin[t,pa])
            for run in np.split(b,np.flatnonzero(np.diff(b)>1)+1):
                if len(run) and unresolved[t,pa,run].any():
                    broader[t,pa,run]=dense[t,pa,run]
        weight_dense=scatter(g,top)
        for t,pa in np.argwhere((broader>0).any(axis=2)):
            idx=np.flatnonzero(broader[t,pa])
            boundaries=(np.diff(idx)>1)|(np.diff(broader[t,pa,idx])!=0)
            for run in np.split(idx,np.flatnonzero(boundaries)+1):
                if not len(run):
                    continue
                # Each added contiguous interval belongs to one unambiguous seed.
                vals=top[g.index[t,pa,run][dense[t,pa,run]>0]]
                if len(vals):
                    weight_dense[t,pa,run[~(g.index[t,pa,run]>=0)]]=vals.min()
        fields[key]=(dense,broader,top,second,winner,tie,ambiguity,weight_dense)
        membership.append(dict(setting=key,seeds=len(seeds),voxels=len(top),positive=int((top>0).sum()),
            absolute_assigned=int((top>=.2).sum()), tied=int(tie.sum()),ambiguous=int(ambiguity.sum()),unassigned=int((ownership==0).sum()),
            core_mass=p[dense>0].sum(dtype=float),hybrid_mass=p[broader>0].sum(dtype=float),
            basin_conflicts=len(conflicts)))
    if folder is not None:
        write(folder,"seed_extraction",seed_rows)
        write(folder,"competitive_summary",membership)
    return fields,membership


def references(g,ids,p,owners,py,px,method,level,pairs):
    dense=scatter(g,ids)
    patchid=py*owners.shape[2]+px
    out=[]
    for f in range(len(dense)):
        for k,ref in (("outer",(7,8)),("trailing",(9,)),("T10",(10,))):
            footprint=np.isin(owners[f],ref)[py,px]&(p[f]>0)
            if not footprint.any():
                continue
            q=dense[f][footprint].astype(int)
            val=p[f][footprint]
            masses=np.bincount(q,weights=val)
            if len(masses)>1:
                win=1+int(np.argmax(masses[1:]))
                contribution=masses[win]
            else:
                win=0
                contribution=0
            out.append(dict(method=method,level=level,frame=f,pair=pairs[f],reference=k,winner=win,
                input_mass=val.sum(dtype=float),kept_mass=val[q>0].sum(dtype=float),winner_mass=contribution,
                patch_input=len(np.unique(patchid[footprint])),
                patch_kept=len(np.unique(patchid[footprint][q>0]))))
    return out


def synthetic_case(p,valid,support,paths,segment,steps,timing,truth,figure=None):
    ident=radial_pair_links(paths,support["A"],segment)
    g=graph(support["A"],p,segment,steps,"out",True,ident)
    temp,sel,diag,motion,_=choices(g,p,valid,support["A"],paths,None)
    radial=g.links[g.links[:,3]==2]
    coh=identity_support(g,radial,temp[sel["L3A_5"]])
    maps,_=support_weights(g,p,timing,segment,temp,diag[5]["jaccard"],motion["fraction"],diag[5]["intersection"],coh)
    out=[]
    truth={k:np.asarray(v,int) for k,v in truth.items() if k>0 and len(v)}
    truth_label=np.zeros(len(g.coords),int)
    for event,points in truth.items():
        ids=g.index[tuple(points.T)]
        truth_label[ids[ids>=0]]=event
    a,b=truth_label[temp[:,:2]].T
    keep_same=(a>0)&(a==b)
    cross=(a>0)&(b>0)&(a!=b)
    for name,w in maps.items():
        fs=maximum_forest(len(g.coords),g.links,w)
        for level in (0,.2,.5,.8,1):
            labels=labels_at(g,fs,w,level)
            def calc(values):
                associations=[set(values[truth_label==k])-{0} for k in truth]
                seen=set()
                merges=set()
                for region in associations:
                    merges.update(seen&region)
                    seen.update(region)
                return dict(regions=len(set(values)-{0}),fragmentation=sum(max(0,len(x)-1) for x in associations),
                            false_merges=len(merges),missed=sum(not x for x in associations))
            wtemp=w[g.links[:,3]==1]
            out.append(dict(method=name,level=level,**calc(labels),truth_events=len(truth),
                 same_edge_count=int(keep_same.sum()), cross_edge_count=int(cross.sum()),
                 same_edge_affinity=float(np.nanmedian(wtemp[keep_same])) if keep_same.any() else np.nan,
                 cross_edge_affinity=float(np.nanmedian(wtemp[cross])) if cross.any() else np.nan))
        # Seed comparisons are intentionally run after the hierarchy.
        if name==PRIMARY:
            fields,membership=seeded(g,fs,w,p,support["B"],None)
            if figure is not None:
                from experiments.ret_tracking.region_fuzzy_figures import render_synthetic
                render_synthetic(figure,p,g,fields)
            for row in membership:
                dense=fields[row["setting"]][0]
                out.append(dict(method=row["setting"],level=np.nan,**calc(dense[tuple(g.coords.T)]),
                    seeds=row["seeds"],ambiguous=row["ambiguous"],unassigned=row["unassigned"]))
    return out


def connection_support(g,w,ids,forest):
    a,b=g.links[:,:2].T
    observed=np.isfinite(w)&(w>0)
    cross=observed&(ids[a]!=ids[b])
    ids_pair=np.sort(np.column_stack((ids[a[cross]],ids[b[cross]])),axis=1)
    table=pd.DataFrame(dict(left=ids_pair[:,0],right=ids_pair[:,1],edge=np.flatnonzero(cross)))
    internal=defaultdict(list)
    for i in np.flatnonzero(observed&~cross):
        internal[int(ids[a[i]])].append(w[i])
    tree=adjacency(len(g.coords),g.links[forest[:,0]],w[forest[:,0]])
    starts={int(ids[idx[0]]):idx for idx in groups(ids)}
    rows=[]
    for (i,j),df in table.groupby(["left","right"]):
        e=df.edge.to_numpy()
        vertices=np.unique(g.links[e,:2])
        x=vertices[ids[vertices]==i]
        y=vertices[ids[vertices]==j]
        tt=g.links[e,3]==1
        bottleneck=widest(tree,starts[i])[starts[j]].max(initial=0)
        rows.append(dict(region_a=i,region_b=j,maximum_direct_affinity=w[e].max(),strongest_path_bottleneck=bottleneck,
            cross_median=np.median(w[e]),internal_a=np.median(internal[i]) if internal[i] else np.nan,
            internal_b=np.median(internal[j]) if internal[j] else np.nan,unique_source=len(x),
            unique_destination=len(y),distinct_pa=len(np.unique(g.coords[vertices,1])),
            transitions=len(np.unique(g.links[e[tt],2])),edges=len(e)))
    return rows


def run_day(root,day):
    started=perf_counter()
    folder=root/day
    folder.mkdir()
    z,m,current,audit,paths=load(day)
    p=z["evidence"]
    audit.to_csv(folder/"input_audit.csv",index=False)
    zpa=d9.Inputs(day)
    st=d9.load_st0_volume(day)
    np.testing.assert_array_equal(pd.to_datetime(st["ts_str"],utc=True),zpa.times)
    py,px=d9.polar_patch_addresses(z["radius_px"],zpa.geometry.sx,zpa.geometry.sy)
    patch=zpa.states[:,py,px]==1
    ref_rows,all_stats,sweep,regions=[],[],[],[]
    g,maps,extra,local,rpass,cos=archived_graph(day,z,m[0,1],audit,paths,"retrospective")
    write(folder,"baseline_equivalence",baseline(day,z,g,local,rpass,m[0,4]))
    coords=g.coords
    np.savez_compressed(folder/"edge_affinities.npz",coordinates=coords,edges=g.links,cosine=cos,**maps,**extra)
    all_stats.extend(dict(timing="retrospective",**row) for row in affinity_rows(g,maps,cos))
    forests={}
    chosen_fields={}
    reference=day==DAYS[0]
    i,pa,b=coords.T
    stv=st["vol_ev"].transpose(0,2,1)[i,pa,b]
    stgood=st["vol_val"].transpose(0,2,1)[i,pa,b]
    np.savez_compressed(folder/"core_observation_support.npz",coordinates=coords,st0=stv,st0_valid=stgood,
                        patch=patch[i,pa,b],patch_available=current[i])
    for name,w in maps.items():
        fs=maximum_forest(len(coords),g.links,w)
        forests[name]=fs
        steps=w[fs[:,0]]
        uniques,counts=np.unique(steps,return_counts=True)
        offset=np.cumsum(counts[::-1])[::-1]
        # Each step corresponds to all merges tied at that affinity.
        write(folder,f"merge_levels_{name}",[dict(level=x,merges=n,components=len(coords)-k)
                                              for x,n,k in zip(uniques,counts,offset)])
        windows=list(LEVELS)
        if name==PRIMARY and reference and len(uniques):
            # Add actual merge values from the widest observed plateaux,
            # selected from the graph alone, independently of reference labels.
            ends=np.r_[0.,uniques,1.]
            for j in np.argsort(-np.diff(ends))[:5]:
                windows.extend((float(ends[j]),float(ends[j+1])))
        for level in sorted(set(windows)):
            ids=labels_at(g,fs,w,level)
            sweep.append(dict(method=name,level=level,components=len(np.unique(ids)),vertices=len(ids),
                  retained_core_mass=p[tuple(coords.T)].sum(dtype=float)))
            if name==PRIMARY and level in (0,.2,.5,.8):
                chosen_fields[level]=ids
            regions.extend(dict(method=name,level=level,**row,
                 duration_sec=(z["timestamp_ns"][row["last_frame"]]-z["timestamp_ns"][row["first_frame"]])/1e9)
                 for row in summarize(g,p,ids))
            if reference:
                ref_rows.extend(references(g,ids,p,zpa.owners[1],py,px,name,level,z["pair_index"]))
        if name==PRIMARY:
            ids=labels_at(g,fs,w,.8)
            write(folder,"cross_region_affinity",connection_support(g,w,ids,fs))
            if reference:
                a,b=g.coords[g.links[:,:2].T]
                take=(z["pair_index"][a[:,0]]==49)&(a[:,1]==46)&(a[:,2]==32)&(b[:,2]==82)&(g.links[:,3]==2)
                write(folder,"pair49_radial_bridge",[dict(method=k,affinity=float(x[take][0]) if take.any() else np.nan)
                                                    for k,x in maps.items()])
    np.savez_compressed(folder/"maximum_spanning_forests.npz",**forests)
    write(folder,"threshold_sweep",sweep)
    write(folder,"threshold_regions",regions)
    fields,membership=seeded(g,forests[PRIMARY],maps[PRIMARY],p,m[0,4],folder)
    packed={"coordinates":coords}
    for level,ids in chosen_fields.items():
        packed[f"hierarchy_{level:g}"]=ids
    for key,(core,broad,top,second,winner,tie,ambiguity,wm) in fields.items():
        fid=np.flatnonzero(broad.ravel()>0)
        packed.update({f"{key}_top":top,f"{key}_second":second,f"{key}_margin":top-second,
            f"{key}_candidate":winner,f"{key}_tie":tie,f"{key}_ambiguous":ambiguity,
            f"{key}_owner":core[tuple(coords.T)],f"{key}_basin_flat":fid,
            f"{key}_basin_owner":broad.ravel()[fid],f"{key}_basin_membership":wm.ravel()[fid]})
        if reference:
            ref_rows.extend(references(g,core[tuple(coords.T)],p,zpa.owners[1],py,px,key,0,z["pair_index"]))
            # Same footprint analysis including expanded evidence.
            from types import SimpleNamespace
            cc=np.column_stack(np.nonzero(broad))
            aug=SimpleNamespace(coords=cc,index=g.index)
            # Scatter needs matching supported-coordinate index, so use an
            # explicit range map for the expanded observations.
            ii=np.full(broad.shape,-1,np.int32)
            ii[tuple(cc.T)]=np.arange(len(cc))
            aug.index=ii
            ref_rows.extend(references(aug,broad[tuple(cc.T)],p,zpa.owners[1],py,px,key+"_hybrid",0,z["pair_index"]))
    np.savez_compressed(folder/"membership.npz",**packed)
    gc,cm,ex,_,_,cosc=archived_graph(day,z,m[1,1],audit,paths,"causal")
    all_stats.extend(dict(timing="causal",**row) for row in affinity_rows(gc,cm,cosc))
    write(folder,"affinity_statistics",all_stats)
    snapshots={"coordinates":gc.coords}
    np.savez_compressed(folder/"causal_edge_affinities.npz",coordinates=gc.coords,edges=gc.links,**cm,**ex)
    crows=[]
    joins=[]
    for level in CAUSAL_LEVELS:
        w=cm[PRIMARY]
        use=np.isfinite(w)&(w>0)&(w>=level)
        ids,events=causal(gc,gc.links[use])
        snapshots[f"published_{level:g}"]=ids
        if reference:
            ref_rows.extend(references(gc,ids,p,zpa.owners[1],py,px,"causal_"+PRIMARY,level,z["pair_index"]))
        first={}
        for label,f in zip(ids,gc.coords[:,0]):
            first.setdefault(int(label),int(f))
        for label,f in first.items():
            crows.append(dict(level=level,published_id=label,first_pair=z["pair_index"][f],
                              first_utc=pd.Timestamp(z["timestamp_ns"][f],tz="UTC")))
        joins.extend(dict(level=level,pair=z["pair_index"][f],prior_id=a,absorbed=b,kind=k)
                     for f,a,b,k in events)
    np.savez_compressed(folder/"causal_snapshots.npz",**snapshots)
    if reference:
        write(folder,"reference_evaluation",ref_rows)
    write(folder,"causal_emergence",crows)
    write(folder,"causal_identity_conflicts",joins)
    conf=[]
    for name,pa,f,b in paths:
        j=confirmation(b)
        conf.append(dict(path=name,pa=pa,first_pair=z["pair_index"][f[0]],confirmation_pair=z["pair_index"][f[j]],
                         d10_delay_seconds=(z["timestamp_ns"][f[j]]-z["timestamp_ns"][f[0]])/1e9))
    write(folder,"d10_confirmation",conf)
    from experiments.ret_tracking.region_fuzzy_figures import render
    render(folder,day,z,zpa,current,g,maps,chosen_fields,fields,gc,snapshots)
    stats(folder,started)


def graph_controls(folder):
    graph_cases={
        "weak_bridge":([[0,1],[1,2],[2,3]],[.95,.2,.95]),
        "redundant_bridges":([[0,1],[1,2],[2,3],[0,3]],[.95,.2,.95,.35]),
        "misleading_strong":([[0,1],[1,2],[2,3]],[.95,.92,.95]),
        "alternative_paths":([[0,1],[0,2],[2,1],[1,3]],[.1,.6,.7,.4]),
        "equal_membership":([[0,1],[2,1],[1,3]],[.5,.5,.2]),
        "weak_trailing":([[0,1],[1,2],[2,3]],[.95,.45,.9]),
        "seed_fragmentation":([[0,1],[1,2],[2,3]],[.91,.79,.93]),
        "circular_PA":([[0,1],[1,2],[2,3]],[.7,.85,.6]),
        "temporal_gap":([[0,1],[2,3]],[.9,.9]),
    }
    rows=[]
    for name,(edge,w) in graph_cases.items():
        edge=np.asarray(edge)
        w=np.asarray(w,np.float32)
        tree=maximum_forest(4,edge,w)
        full=adjacency(4,edge,w)
        forest=adjacency(4,edge[tree[:,0]],w[tree[:,0]])
        for i in range(4):
            np.testing.assert_allclose(widest(full,[i]),widest(forest,[i]),rtol=0,atol=0)
        win,top,second=competitive(forest,[[0],[3]])
        rows.extend(dict(case=name,vertex=i,from_seed_0=widest(forest,[0])[i],
                         winner=win[i],top=top[i],second=second[i],margin=top[i]-second[i])
                    for i in range(4))
    write(folder,"graph_controls",rows)
    from experiments.ret_tracking.region_fuzzy_figures import render_controls
    render_controls(folder,graph_cases)


def configure(root):
    from experiments.ret_tracking.region_experiment import sha
    from pathlib import Path
    base=Path(__file__).parent
    files=[base/f for f in ("region_experiment.py","fuzzy_connectivity.py","region_fuzzy_policy.py","region_fuzzy_figures.py",
                           "ret_experiment.py","region_connectivity.py","local_motion.py")]
    inputs=[D12/"artifacts.sha256",D11/"artifacts.sha256",d9.OUT/"v01"/"r1_path_points.csv",d9.OUT/"v01"/"path_summary.csv"]
    for day in DAYS:
        inputs.extend((d9.BASE/day/"evidence_volume.npz",D10/day/"motion_supported_evidence.npz",
                       D12/day/"retrospective_temporal_candidates.npz",D12/day/"causal_temporal_candidates.npz"))
    main=base.parents[2]/"stereo_cor2_clean"
    inputs.extend(main/rel for rel in ("cme_pipeline/stages/segmentation/visualization.py","cme_pipeline/tracking_comparison.py"))
    revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    checkpoint=subprocess.check_output(["git","rev-parse","ret-d12-verified^{}"],text=True).strip()
    command=f"python -m experiments.ret_tracking.ret_experiment regions --policy fuzzy --run-id {root.name}"
    result=dict(revision=revision,verified_d12=checkpoint,primary=PRIMARY,levels=LEVELS,seed_settings=SEEDS,
                causal_levels=CAUSAL_LEVELS,relative_min=.2,ambiguity_margin=.05,
                hashes={str(x):sha(x) for x in files+inputs},
                reproduction=[f"{command} --stage {stage}" for stage in ("synthetic",*DAYS,"assemble")])
    (root/"configuration.json").write_text(json.dumps(result,indent=2)+"\n")
