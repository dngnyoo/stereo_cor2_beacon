"""D13 hierarchy-derived region relationship diagnostics for the shared runner."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d9_spatiotemporal_ridges as d9
from experiments.ret_tracking.region_fuzzy_policy import load,archived_graph,baseline,labels_at,stats,write,PRIMARY,references
from experiments.ret_tracking.region_connectivity import extend_extent,scatter
from experiments.ret_tracking.region_velocity_audit import D13,D14
from experiments.ret_tracking.region_relationships import frame_descriptors,endpoint_counts,hypotheses,group_conflicts,merge_tree,bottleneck
from experiments.ret_tracking.run_d10_motion_evidence import DAYS,circular_extent

OUT=d9.OUT.parent/"ret_d16_region_merge_split"
D15=d9.OUT.parent/"ret_d15_velocity_aware_association"/"v03"
LEVELS=(.3,.5,.7,.8,.9)


def config(root):
    from experiments.ret_tracking.region_experiment import sha
    here=Path(__file__).parent
    inputs=[D13/"artifacts.sha256",D14/"artifacts.sha256",D15/"artifacts.sha256"]
    for day in DAYS:
        inputs.extend((d9.BASE/day/"evidence_volume.npz",D13/day/"maximum_spanning_forests.npz",
                       D13/day/"edge_affinities.npz",D13/day/"membership.npz"))
    code=[here/f for f in ("region_experiment.py","region_relationship_policy.py","region_relationships.py",
                           "region_relationship_figures.py","region_bridge_path.py")]
    main=here.parents[2]/"stereo_cor2_clean"
    inputs.extend(main/f for f in ("cme_pipeline/stages/segmentation/visualization.py","cme_pipeline/tracking_comparison.py"))
    result=dict(revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        checkpoint=subprocess.check_output(["git","rev-parse","ret-d15-verified^{}"],text=True).strip(),
        levels=LEVELS,minimum_hypothesis_voxels=2,
        candidate_scope="siblings from neighboring levels or different parents with overlapping/adjacent frame intervals; cross-segment edges never joined",
        hashes={str(x):sha(x) for x in inputs+code})
    (root/"configuration.json").write_text(json.dumps(result,indent=2)+"\n")


def median(x):
    xx=np.asarray(x,float)
    xx=xx[np.isfinite(xx)]
    return np.median(xx) if len(xx) else np.nan


def describe(folder,day,z,g,weights,forest,labels_by_level,m,paths,data,audit):
    p,v,r,ns,pairs=[z[k] for k in ("evidence","spatial_valid","radius_px","timestamp_ns","pair_index")]
    times=(ns-ns[0])/1e9
    spatial_ok=audit.segment.to_numpy()
    coords=g.coords
    selected_coords=tuple(coords.T)
    py,px=d9.polar_patch_addresses(r,data.geometry.sx,data.geometry.sy)
    patch=data.states[:,py,px]==1
    current=(z["qc"]=="VALID")&(spatial_ok>=0)
    reference_rows=[]
    motion_rows=[]
    st=d9.load_st0_volume(day)
    se=st["vol_ev"].transpose(0,2,1)
    sv=st["vol_val"].transpose(0,2,1)
    np.testing.assert_array_equal(pd.to_datetime(st["ts_str"],utc=True),data.times)
    edge_a,edge_b=g.links[:,:2].T
    tree=merge_tree(len(coords),forest,weights)
    pair_rows, radial_rows, relation, definitions, angular_rows, connections=[] ,[] ,[] ,[] ,[] ,[]
    dense_fields={}
    for n,(level,ids) in enumerate(labels_by_level.items()):
        dy=scatter(g,ids)
        dense_fields[level]=dy
        broad,_=extend_extent(dy,m)
        if day==DAYS[0]:
            reference_rows.extend(references(g,ids,p,data.owners[1],py,px,"core",level,pairs))
            from types import SimpleNamespace
            broad_i=np.full(g.index.shape,-1,np.int32)
            broad_i[broad>0]=np.arange((broad>0).sum(),dtype=np.int32)
            broad_g=SimpleNamespace(index=broad_i)
            reference_rows.extend(references(broad_g,broad[broad>0],p,data.owners[1],py,px,"basin",level,pairs))
        group={int(k):np.flatnonzero(ids==k) for k in np.unique(ids)}
        limit=int(ids.max(initial=0))+1
        ia,ib=ids[edge_a],ids[edge_b]
        encoded=np.minimum(ia,ib)*limit+np.maximum(ia,ib)
        order=np.argsort(encoded,kind="stable")
        edge_groups={int(encoded[v[0]]):v for v in
                     np.split(order,np.flatnonzero(np.diff(encoded[order]))+1) if len(v)}
        empty=np.empty(0,int)
        internal={k:median(weights[edge_groups.get(k*limit+k,empty)]) for k in group}
        visible={k:np.unique(coords[ix,0]) for k,ix in group.items()}
        track_map=defaultdict(set)
        for path_id,pa,f,b in paths:
            for j in range(1,len(f)):
                ca,cb=dy[f[j-1],pa,b[j-1]],dy[f[j],pa,b[j]]
                if ca==cb and ca>0:
                    track_map[int(ca)].add((int(f[j]),int(pa),int(b[j]-b[j-1])))
                    motion_rows.append(dict(level=level,region=ca,path=path_id,pa=pa,pair_start=pairs[f[j-1]],
                        pair_end=pairs[f[j]],radius_start=r[b[j-1]],radius_end=r[b[j]],
                        elapsed_s=times[f[j]]-times[f[j-1]]))
        broad_mass=np.bincount(broad.ravel(),weights=p.ravel())
        for k,idx in group.items():
            ts=visible[k]
            t,a,b=coords[idx].T
            mass=p[t,a,b]
            unique_pa=np.zeros(360,bool)
            unique_pa[a]=True
            angle=np.radians(a)
            centroid=np.degrees(np.arctan2(np.dot(mass,np.sin(angle)),np.dot(mass,np.cos(angle))))%360
            definitions.append(dict(level=level,region=k,voxel_count=len(idx),core_mass=mass.sum(dtype=float),
                 basin_mass=broad_mass[k],
                 first_pair=pairs[ts[0]],last_pair=pairs[ts[-1]],first_utc=pd.Timestamp(ns[ts[0]],tz="UTC"),
                 last_utc=pd.Timestamp(ns[ts[-1]],tz="UTC"),observations=len(ts),duration_s=times[ts[-1]]-times[ts[0]],
                 pa_count=unique_pa.sum(),occupied_extent_deg=circular_extent(unique_pa),centroid_pa=centroid,
                 r1_steps=len(track_map[k]),r1_positive_steps=sum(x[2]>0 for x in track_map[k]),
                 r1_median_radial_step_bins=median([x[2] for x in track_map[k]]),
                 r1_median_radial_bins_per_hour=median([3600*x[2]/(times[x[0]]-times[x[0]-1]) for x in track_map[k]]),
                 patch_mass=mass[patch[t,a,b]&current[t]].sum(dtype=float) if current[t].any() else np.nan,
                 st0_mass=se[t,a,b][sv[t,a,b]].sum(dtype=float)))
            if len(idx)>1:
                for j in ts:
                    hit=t==j
                    pa=np.unique(a[hit])
                    angles=np.zeros(360,bool)
                    angles[pa]=True
                    runs=int((angles & ~np.roll(angles,1)).sum()) or 1
                    angular_rows.append(dict(level=level,region=k,pair=pairs[j],occupied_pa=pa.tolist(),
                        runs=runs,extent=circular_extent(angles),inner_px=r[b[hit].min()],outer_px=r[b[hit].max()]))
        for (a,b,left,right) in hypotheses(ids,ids if n==0 else list(labels_by_level.values())[n-1],coords[:,0]):
            ta,tb=visible[a],visible[b]
            if not np.intersect1d(spatial_ok[ta],spatial_ok[tb]).size:
                continue
            common=np.intersect1d(ta,tb)
            if len(common)==0 and left!=right and min(abs(ta.max()-tb.min()),abs(tb.max()-ta.min()))>1:
                continue
            name=f"{level:g}_{a}_{b}"
            time_rows=[]
            rad=[]
            for t in common:
                x,y=dy[t]==a,dy[t]==b
                row,radial=frame_descriptors(x,y,p[t],v[t],r)
                point=dict(hypothesis=name,level=level,a=a,b=b,pair=pairs[t],utc=pd.Timestamp(ns[t],tz="UTC"))
                time_rows.append(row)
                pair_rows.append(dict(**point,**row))
                rad.extend(radial)
                radial_rows.extend(dict(**point,**item) for item in radial)
            e=edge_groups.get(a*limit+b,empty)
            conn=g.links[e]
            w=weights[e]
            measure=np.isfinite(w)&(w>0)
            direct=conn[measure].copy()
            orient=ids[direct[:,0]]==b
            direct[orient,:2]=direct[orient,:2][:,::-1]
            info=endpoint_counts(direct,coords)
            potential=conn.copy()
            orient=ids[potential[:,0]]==b
            potential[orient,:2]=potential[orient,:2][:,::-1]
            totals=endpoint_counts(potential,coords)
            # Within either child all connecting affinities meet the cut.
            # Any representative therefore yields the cross-child bottleneck.
            strength=bottleneck(tree,group[a][0],group[b][0])
            connections.append(dict(hypothesis=name,**info,measured_zero=int((w==0).sum()),
                unavailable=int((~np.isfinite(w)).sum()),internal_a=internal[a],internal_b=internal[b],
                median_cross=median(w[measure]),max_direct=w[measure].max(initial=0),strongest_path=strength,possible_edge_count=len(conn),
                source_coverage=info["unique_left"]/totals["unique_left"] if totals["unique_left"] else np.nan,
                destination_coverage=info["unique_right"]/totals["unique_right"] if totals["unique_right"] else np.nan,
                spatial=int((direct[:,3]==0).sum()),temporal=int((direct[:,3]==1).sum()),radial=int((direct[:,3]==2).sum())))
            rr=[x["radial_order"] for x in rad]
            relation.append(dict(hypothesis=name,level=level,a=a,b=b,parent_a=left,parent_b=right,
                hypothesis_kind="nested subdivision" if left==right else "competing components",
                common_observations=len(common),onset_difference_s=times[tb[0]]-times[ta[0]],
                duration_a_s=times[ta[-1]]-times[ta[0]],duration_b_s=times[tb[-1]]-times[tb[0]],
                interval_separation_s=max(0,times[ta[0]]-times[tb[-1]],times[tb[0]]-times[ta[-1]]),
                temporal_jaccard=len(common)/len(np.union1d(ta,tb)),temporal_overlap=len(common)/min(len(ta),len(tb)),
                stable_radial_order=max(rr.count(1),rr.count(-1))/len(rr) if len(rr) else np.nan,
                angular_min=np.min([q["angular_overlap"] for q in time_rows]) if time_rows else np.nan,
                **{key:median([q[key] for q in time_rows]) for key in (
                    "angular_jaccard","angular_overlap","weighted_jaccard","weighted_overlap","angular_gap_bins","angular_distance_bins",
                    "angular_gap_ratio","combined_gap_ratio")},
                radial_gap_ratio=median([x["gap_ratio"] for x in rad]),
                a_r1_steps=len(track_map[a]),b_r1_steps=len(track_map[b]),
                decision="unresolved"))
    for name,rows in (("candidate_regions",definitions),("angular_support",angular_rows),
                      ("candidate_relationships",relation),("angular_timeseries",pair_rows),
                      ("radial_valleys",radial_rows),("cross_region_connection",connections),("region_motion",motion_rows)):
        write(folder,name,rows)
    if reference_rows:
        write(folder,"reference_overlap",reference_rows)
    np.savez_compressed(folder/"candidate_coordinates_and_labels.npz",coordinates=coords,
                         absolute_evidence=p[selected_coords],**{f"level_{x:g}":a for x,a in labels_by_level.items()})
    return dense_fields


def primary(root,day):
    start=perf_counter()
    folder=root/day
    folder.mkdir()
    z,m,current,audit,paths=load(day)
    p=z["evidence"]
    g,w,_,local,radial,_=archived_graph(day,z,m[0,1],audit,paths,"retrospective")
    weights=w[PRIMARY]
    with np.load(D13/day/"maximum_spanning_forests.npz") as f, np.load(D13/day/"membership.npz") as previous:
        forest=f[PRIMARY]
        for level in (0,.2,.5,.8):
            np.testing.assert_array_equal(labels_at(g,forest,weights,level),previous[f"hierarchy_{level:g}"])
        if day==DAYS[0]:
            i=int(np.flatnonzero(z["pair_index"]==36)[0])
            np.testing.assert_array_equal(np.unique(previous["hierarchy_0.5"][g.coords[:,0]==i],return_counts=True),[[3,4],[288,30]])
            assert not previous["s0.8_n12_ambiguous"][g.coords[:,0]==i].any()
    levels=set(LEVELS)
    if day==DAYS[0]:
        levels.update(pd.read_csv(D13/day/f"merge_levels_{PRIMARY}.csv").level.iloc[:3])
    label={float(k):labels_at(g,forest,weights,k) for k in sorted(levels)}
    write(folder,"baseline_equivalence",baseline(day,z,g,local,radial,m[0,4]))
    data=d9.Inputs(day)
    data.radius=z["radius_px"]
    dense=describe(folder,day,z,g,weights,forest,label,m[0,4],paths,data,audit)
    from experiments.ret_tracking.region_relationship_figures import render
    render(folder,day,z,data,dense,m[0,4])
    stats(folder,start)


def bridge(root):
    from experiments.ret_tracking.region_bridge_path import recover
    from experiments.ret_tracking.direct_fuzzy import membership
    from experiments.ret_tracking.region_relationship_figures import render_path
    start=perf_counter()
    folder=root/"d14_path"
    folder.mkdir()
    day=DAYS[0]
    with np.load(d9.BASE/day/"evidence_volume.npz") as z:
        z=dict(z)
    p=z["evidence"]
    a=pd.read_csv(D14/day/"input_audit.csv")
    s=a.segment.to_numpy()
    valid=z["spatial_valid"]&(s>=0)[:,None,None]
    active=valid&(p>0)
    mu=membership(p,valid,1,"rational").astype(np.float32)
    arrays=defaultdict(list)
    for f in sorted((D14/day/"motion_chunks").glob("*.npz")):
        with np.load(f) as data:
            for k in ("dp","dr","best"):
                arrays[k].append(data[k])
    dp,dr,j=(np.concatenate(arrays[k]) for k in ("dp","dr","best"))
    i=int(np.flatnonzero(z["pair_index"]==36)[0])
    with np.load(D13/day/"membership.npz") as d, np.load(D14/day/"direct_membership_and_regions.npz") as original:
        where=tuple(d["coordinates"].T)
        dense=np.zeros(p.shape,np.int32)
        dense[where]=d["hierarchy_0.5"]
        source=np.zeros_like(active)
        target=source.copy()
        source[i]=dense[i]==3
        target[i]=dense[i]==4
        coords=tuple(original["coordinates"].T)
        points,report=[],[]
        for name,mode in (("E4B_overlap",1),("E4C_joint",2)):
            prior=np.zeros(p.shape,np.int32)
            prior[coords]=original[name]
            shared=np.intersect1d(prior[source],prior[target])
            shared=shared[shared>0]
            rows=recover(p,mu,active,dp,dr,j,s,source&np.isin(prior,shared),
                         target&np.isin(prior,shared),mode)
            if len(shared):
                assert rows
            for number,((t,pa,b),kind,weight) in enumerate(rows):
                points.append(dict(method=name,step=number,frame=t,pair=z["pair_index"][t],
                    utc=pd.Timestamp(z["timestamp_ns"][t],tz="UTC"),pa=pa,radial_bin=b,
                    radius_px=z["radius_px"][b],absolute_ret=p[t,pa,b],incoming_affinity=weight,
                    incoming_kind="root" if kind<0 else "temporal" if kind else "spatial",d14_id=prior[t,pa,b]))
            report.append(dict(method=name,path_exists=bool(rows),vertices=len(rows),
                spatial=sum(kind==0 for _,kind,_ in rows),temporal=sum(kind==1 for _,kind,_ in rows),
                bottleneck=min((w for _,k,w in rows if k>=0),default=np.nan),
                leaves_pair36=any(t!=i for (t,_,_),_,_ in rows),shared_d14_components=shared.tolist()))
    write(folder,"d14_path_vertices",points)
    write(folder,"d14_path_summary",report)
    render_path(folder,z,points)
    stats(folder,start)


def synthetic_case(p,valid,paths,support,seg,steps,timing,truth,case,r):
    from experiments.ret_tracking.region_connectivity import graph,radial_pair_links
    from experiments.ret_tracking.local_motion import choices,identity_support
    from experiments.ret_tracking.fuzzy_connectivity import support_weights,maximum_forest
    g=graph(support["A"],p,seg,steps,"out",True,radial_pair_links(paths,support["A"],seg))
    temporal,selection,d,move,_=choices(g,p,valid,support["A"],paths,None)
    rr=g.links[g.links[:,3]==2]
    identity=identity_support(g,rr,temporal[selection["L3A_5"]])
    maps,_=support_weights(g,p,timing,seg,temporal,d[5]["jaccard"],move["fraction"],d[5]["intersection"],identity)
    w=maps[PRIMARY]
    forest=maximum_forest(len(g.coords),g.links,w)
    label=np.zeros(len(g.coords),int)
    for k,points in truth.items():
        if k<=0 or not points:
            continue
        ids=g.index[tuple(np.asarray(points).T)]
        label[ids[ids>=0]]=k
    rows=[]
    low=labels_at(g,forest,w,.5)
    for level in (.5,.8,.9):
        ids=labels_at(g,forest,w,level)
        y=scatter(g,ids)
        for a,b,pa,pb in hypotheses(ids,low,g.coords[:,0]):
            av=np.unique(label[ids==a]); bv=np.unique(label[ids==b])
            av=av[av>0]; bv=bv[bv>0]
            if len(av)!=1 or len(bv)!=1:
                kind="ambiguous"
            else:
                kind="same" if av[0]==bv[0] else "independent"
            af=np.unique(g.coords[ids==a,0]); bf=np.unique(g.coords[ids==b,0])
            frames=np.intersect1d(af,bf)
            xx=[]
            rr=[]
            for t in frames:
                desc,radial=frame_descriptors(y[t]==a,y[t]==b,p[t],valid[t],r)
                xx.append(desc)
                rr.extend(radial)
            rows.append(dict(case=case,level=level,region_a=a,region_b=b,parent_a=pa,parent_b=pb,truth_relationship=kind,
                 common_observations=len(frames), temporal_overlap=len(frames)/min(len(af),len(bf)),
                 angular_jaccard=median([x["angular_jaccard"] for x in xx]),
                 angular_overlap=median([x["angular_overlap"] for x in xx]),
                 angular_distance=median([x["angular_distance_bins"] for x in xx]),
                 angular_valley=median([x["angular_gap_ratio"] for x in xx]),
                 radial_valley=median([x["gap_ratio"] for x in rr]),
                 stable_radial_order=median([abs(x["radial_order"]) for x in rr])))
    return rows


def group_audit(root):
    import itertools
    start=perf_counter()
    folder=root/"group_audit"
    folder.mkdir()
    rows=[]
    # Transparent set-theoretic extremes, inspected after synthetic distributions.
    # These are stress-test proposals, not production decisions.
    for day in DAYS:
        table=pd.read_csv(root/day/"candidate_relationships.csv")
        for lev,x in table.groupby("level"):
            m=x[(x.common_observations>=2)&(x.angular_min>0)&(x.angular_overlap>=.5)]
            s=x[(x.common_observations>=2)&(x.angular_overlap==0)&(x.angular_distance_bins>=2)]
            merge=list(zip(m.a,m.b))
            split=list(zip(s.a,s.b))
            groups=group_conflicts(merge,split)
            for ids,against in groups:
                matches={tuple(sorted(edge)) for edge in merge}
                allpairs=list(itertools.combinations(ids,2))
                missing=sum(edge not in matches for edge in allpairs)
                rows.append(dict(date=day,level=lev,members=ids,incompatible=against,
                    missing_or_nonmerge_pairs=missing,decision="unresolved" if against or missing else "merge supported (diagnostic)"))
            write(folder,f"{day}_{lev:g}_pair_proposals",[
                dict(a=a,b=b,proposal=typ) for typ,edges in (("merge",merge),("split",split)) for a,b in edges])
    manual=group_conflicts([(1,2),(2,3)],[(1,3)])
    assert manual==[([1,2,3],[(1,3)])]
    rows.append(dict(date="synthetic chain",level=0,members=[1,2,3],incompatible=[(1,3)],
                     missing_or_nonmerge_pairs=1,decision="unresolved"))
    write(folder,"group_consistency",rows)
    stats(folder,start)
