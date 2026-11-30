"""Configuration-driven direct 3D experiment for archived RET volumes."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import resource
import subprocess
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d9_spatiotemporal_ridges as d9
from experiments.ret_tracking.d9_outward_ridges import max_step
from experiments.ret_tracking.d10_motion_masks import confirmation, masks
from experiments.ret_tracking.region_connectivity import (
    bridges_and_articulation, causal, connected, extend_extent, graph, radial_pair_links, scatter, strengths,
)
from experiments.ret_tracking.run_d10_motion_evidence import DAYS, circular_extent, qualified_paths

OUT = d9.OUT.parent / "ret_d11_spatiotemporal_region_tracking"
D10 = d9.OUT.parent / "ret_d10_motion_supported_angular_evidence" / "v04"
SETTINGS = {
    "C0_6": ("A","6",False,False,0),
    "C0_26": ("A","26",True,False,0),
    "C1_samePA": ("A","out",False,False,0),
    "C1_neighborPA": ("A","out",True,False,0),
    "C2_core": ("A","out",True,True,0),
    "C3_ratio10": ("A","out",True,True,.1),
    "C3_ratio25": ("A","out",True,True,.25),
    "C1_basin": ("B","out",True,False,0),
    "C2_basin": ("B","out",True,True,0),
}

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")


def table(folder, name, rows):
    pd.DataFrame(rows).to_csv(folder/f"{name}.csv", index=False)


def tracking(p, support, paths, segment, steps, timing, q_steps=None, audit=False):
    results, summaries, merges, conflicts, bridge_rows, edge_specs = {}, [], [], [], [], []
    identity = radial_pair_links(paths,support["A"],segment)
    for variant,(base,mode,pa_motion,extra,limit) in SETTINGS.items():
        if timing=="causal" and variant not in ("C0_26","C1_neighborPA","C2_core","C3_ratio25"):
            continue
        g=graph(support[base],p,segment,steps,mode,pa_motion,identity if extra else (),q_steps)
        ratio=strengths(g,p)
        keep=ratio>=limit
        links=g.links[keep]
        count, retrospect=connected(g,links)
        ids,joins=causal(g,links) if timing=="causal" else (retrospect,[])
        y=scatter(g,ids)
        results[variant]=(y,)
        kinds=links[:,3]
        accepted_ratio=ratio[keep]
        summaries.append(dict(timing=timing,variant=variant,voxels=len(g.coords),regions=count,
            published_ids=len(np.unique(ids)), edges=len(links),spatial_edges=int((kinds==0).sum()),
            temporal_edges=int((kinds==1).sum()),identity_edges=int((kinds==2).sum()),
            temporal_candidates=g.temporal_candidates,q_tested=g.q_tested,q_rounding_agreement=g.q_agree,
            strength_rejected=int((~keep).sum()), median_ratio=float(np.median(accepted_ratio)) if len(links) else None,
            faint_edges=int((accepted_ratio<.25).sum()), merge_conflicts=len(joins)))
        merges.extend(dict(variant=variant,frame=t,survivor=i,absorbed=j,edge_kind=k) for t,i,j,k in joins)
        if audit and timing=="retrospective" and variant=="C2_core":
            candidates=[tuple(map(int,edge)) for edge in links[:,:2]]
            bridges, articulation = bridges_and_articulation(len(g.coords), candidates)
            arc=np.array([tuple(sorted(edge)) in bridges for edge in candidates])
            edge_specs=[(g.coords[links[:,0]],g.coords[links[:,1]],kinds,ratio,arc)]
            for k in np.flatnonzero(arc):
                a,b,f,kind=links[k]
                ta,pa,ra=g.coords[a]
                tb,pb,rb=g.coords[b]
                bridge_rows.append(dict(frame_a=ta,frame_b=tb,pa_a=pa,pa_b=pb,bin_a=ra,bin_b=rb,
                    kind=kind,ratio=ratio[k],left_articulation=a in articulation,right_articulation=b in articulation,
                    region=ids[a]))
            summaries[-1].update(bridges=len(bridges),articulation_voxels=len(articulation),
                                 faint_bridges=int(np.sum(arc & (ratio<.25))))
    y, clashes=extend_extent(results["C2_core"][0],support["B"])
    results["C2_hybrid"]=(y,)
    summaries.append(dict(summaries[[x["variant"] for x in summaries].index("C2_core")],variant="C2_hybrid",
                          voxels=int((y>0).sum()),extent_conflicts=len(clashes)))
    conflicts.extend(dict(frame=t,pa=pa,first_bin=a,last_bin=b,ids=str(ids),withheld_voxels=n)
                     for t,pa,a,b,ids,n in clashes)
    return results,summaries,merges,conflicts,bridge_rows,edge_specs
def references(folder, pair, result, p, valid, owners, py, px):
    grid_id = py*owners.shape[2]+px
    rows = []
    for timing, variants in result.items():
        for variant, (labels, *_) in variants.items():
            for i, n in enumerate(pair):
                for name, ids in (("outer",(7,8)), ("trailing",(9,)), ("T10",(10,))):
                    ref = np.isin(owners[i],ids)[py,px] & valid[i] & (p[i]>0)
                    if not ref.any():
                        continue
                    groups = labels[i][ref]
                    grid, vals = grid_id[ref], p[i][ref]
                    counts = defaultdict(float)
                    for group, value in zip(groups, vals):
                        if group:
                            counts[int(group)] += value
                    dominant = max(counts, key=lambda k: (counts[k],-k)) if counts else 0
                    rows.append(dict(timing=timing, variant=variant, pair=n, reference=name, dominant=dominant,
                        mass=vals.sum(dtype=float), kept=vals[groups>0].sum(dtype=float),
                        dominant_mass=counts.get(dominant,0), sampled_patches=np.unique(grid).size,
                        covered_patches=np.unique(grid[groups>0]).size,
                        dominant_patches=np.unique(grid[(groups==dominant)&(groups>0)]).size))
    table(folder,"reference_overlap",rows)




def region_tables(folder, timing, result, p, pair, ns, r, patch, current, st, stvalid, tracks):
    rows, trajectory = [], []
    for variant,(y,) in result.items():
        ridges=defaultdict(set)
        for path,pa,fr,bins in tracks:
            for frame,group in zip(fr,y[fr,pa,bins]):
                if group:
                    ridges[int(group)].add((path,int(frame)))
        t,pa,b = np.nonzero(y)
        ids=y[t,pa,b]
        order=np.argsort(ids,kind="stable")
        for idx in np.split(order,np.flatnonzero(np.diff(ids[order]))+1):
            if not len(idx):
                continue
            ti,pi,bi=t[idx],pa[idx],b[idx]
            group=int(ids[idx[0]])
            pa_set=np.zeros(360,bool)
            pa_set[pi]=True
            lead, inner, mass, curr = [], [], [], []
            supported = np.unique(ti)
            for i in supported:
                use=ti==i
                x,k=pi[use],bi[use]
                val=p[i,x,k]
                lead.append(r[k.max()])
                inner.append(r[k.min()])
                mass.append(val.sum(dtype=float))
                curr.append(val[patch[i,x,k]].sum(dtype=float) if current[i] else np.nan)
                trajectory.append(dict(variant=variant,region=group,frame=i,pair=pair[i],utc=pd.Timestamp(ns[i],tz="UTC"),
                    voxels=len(x),pa_bins=len(np.unique(x)), inner_px=inner[-1],outer_px=lead[-1],
                    mass=mass[-1], patch_mass=curr[-1],st0_mass=st[i,x,k][stvalid[i,x,k]].sum(dtype=float)))
            start,end=supported[0],supported[-1]
            rows.append(dict(variant=variant,region=group,start_pair=pair[start],end_pair=pair[end],
                start_utc=pd.Timestamp(ns[start],tz="UTC"),end_utc=pd.Timestamp(ns[end],tz="UTC"),observations=len(supported),
                duration_s=(ns[end]-ns[start])/1e9,angular_extent_deg=circular_extent(pa_set),voxels=len(idx),
                net_outer_px=lead[-1]-lead[0],net_inner_px=inner[-1]-inner[0],mass=sum(mass),
                r1_paths=len({x for x,_ in ridges[group]}),
                r1_frames=len({x for _,x in ridges[group]}),
                patch_mass=np.nansum(curr) if np.isfinite(curr).any() else np.nan, temporal_gaps=int((np.diff(supported)>1).sum())))
    table(folder,f"{timing}_regions",rows)
    table(folder,f"{timing}_region_trajectories",trajectory)


def q_diagnostic(day, z, seconds, rsun):
    metadata=json.loads((d9.BASE/"volume_metadata.json").read_text())["days"][day]["q_mapping"]
    idx={n:i for i,n in enumerate(z["pair_index"])}
    modes=[None]*len(idx)
    for entry in metadata:
        i=idx[entry["pair"]]
        if i==len(idx)-1:
            continue
        with np.load(entry["path"]) as q:
            np.testing.assert_array_equal(z["radius_px"],q["radius_px"])
            field=np.nan_to_num(q["q_out"],nan=0)
            vel=q["velocity_kms"][field.argmax(axis=-1)]
            mode=d9.kms_to_px_per_sec(vel,rsun)*(seconds[i+1]-seconds[i])/np.median(np.diff(z["radius_px"]))
            modes[i]=np.where((field.max(axis=-1)>0)&z["spatial_valid"][i],mode,np.nan)
    return modes


def real(root, day, policy="direct"):
    start=perf_counter()
    folder=root/day
    folder.mkdir()
    with np.load(d9.BASE/day/"evidence_volume.npz") as a, np.load(D10/day/"motion_supported_evidence.npz") as b:
        z=dict(a)
        saved=np.unpackbits(b["mask_h2"],axis=-1,count=z["evidence"].shape[-1]).astype(bool)
        np.testing.assert_array_equal(b["pair"],z["pair_index"])
        np.testing.assert_array_equal(b["timestamp_ns"],z["timestamp_ns"])
        np.testing.assert_array_equal(b["radius_px"],z["radius_px"])
        original_current=b["patch_available"]
        modes=b["modes"].tolist()
    p,v,ns,pair,r=[z[k] for k in ("evidence","spatial_valid","timestamp_ns","pair_index","radius_px")]
    time=(ns-ns[0])/1e9
    audit=pd.read_csv(D10/"input_audit.csv").query("date==@num",local_dict={"num":int(day)})
    segment=audit.segment.to_numpy()
    np.testing.assert_array_equal(audit.pair,pair)
    np.testing.assert_array_equal(pd.to_datetime(audit.timestamp,utc=True).to_numpy(dtype="datetime64[ns]"),ns.astype("datetime64[ns]"))
    assert not np.any(saved & ~(v & (p>0))) and not saved[:,:,segment<0].any()
    archive=d9.OUT/"v01"
    summary=pd.read_csv(archive/"path_summary.csv").query("date==@num and method=='R1' and setting==2 and n>=3 and outward_over_one_bin",
                                                        local_dict={"num":int(day)})
    points=pd.read_csv(archive/"r1_path_points.csv")
    paths,_=qualified_paths(summary,points[points.path_id.isin(summary.path_id)],pair,
                              ns.astype("datetime64[ns]"),p,v,audit.accepted.to_numpy(),segment)
    confirmations=[]
    for path,pa,f,b in paths[2.]:
        k=confirmation(b)
        confirmations.append(dict(path=path,pa=pa,first_pair=pair[f[0]],confirmation_pair=pair[f[k]],
             first_utc=pd.Timestamp(ns[f[0]],tz="UTC"),confirmation_utc=pd.Timestamp(ns[f[k]],tz="UTC"),
             delay_s=time[f[k]]-time[f[0]],last_pair=pair[f[-1]]))
    table(folder,"causal_motion_confirmations",confirmations)
    data=d9.Inputs(day)
    st=d9.load_st0_volume(day)
    np.testing.assert_array_equal(pd.to_datetime(st["ts_str"],utc=True),data.times)
    py,px=d9.polar_patch_addresses(r,data.geometry.sx,data.geometry.sy)
    patch=data.states[:,py,px]==1
    stv,stv_good=st["vol_ev"].transpose(0,2,1),st["vol_val"].transpose(0,2,1)
    steps=np.array([0]+[max_step(r,dt,st["rsun_px"],float(d9.V_GRID_KMS.max())) for dt in np.diff(time)])
    qsteps=q_diagnostic(day,z,time,st["rsun_px"])
    results,statistics,arrays={},[],{}
    audit.assign(max_outward_bins=steps, q_source_available=[x is not None for x in qsteps]).to_csv(folder/"input_audit.csv",index=False)
    raw_rows=[]
    for i in range(len(pair)):
        raw=v[i] & (p[i]>0) & (segment[i]>=0)
        near=0
        if i and segment[i]>=0 and segment[i]==segment[i-1]:
            near=int(np.sum(raw & v[i-1] & (p[i-1]>0)))
        raw_rows.append(dict(pair=pair[i], positive_voxels=int(raw.sum()), mass=p[i][raw].sum(dtype=float),
                             exact_next_adjacency_from_prior=near))
    table(folder,"unmasked_d8_control",raw_rows)
    for k,timing in enumerate(("retrospective","causal")):
        tracks=[]
        for path,pa,f,b in paths[2.]:
            j=confirmation(b) if k else 0
            tracks.append((path,pa,f[j:],b[j:]))
        support={key:saved[k,modes.index(mode)] for key,mode in (("A","M2A1"),("B","M2B"))}
        if policy == "coherence":
            from experiments.ret_tracking.local_motion import evaluate
            from experiments.ret_tracking.region_coherence_io import diagnostics
            result, stats, merges, conflicts, _ = evaluate(
                p,v,support,tracks,segment,steps,timing,qsteps,
                lambda *args: diagnostics(folder,timing,pair,p,*args))
        else:
            result, stats, merges, conflicts, bridges, edge_specs=tracking(
                p,support,tracks,segment,steps,timing,qsteps if k==0 else None,audit=True)
        results[timing]=result
        statistics.extend(stats)
        for variant,(y,) in result.items():
            assert not np.any((y>0) & ~(v & (p>0)))
            arrays[f"{timing}_{variant}"]=y
        table(folder,f"{timing}_merge_events",[dict(frame=i["frame"],pair=pair[i["frame"]],
            utc=pd.Timestamp(ns[i["frame"]],tz="UTC"),**{key:value for key,value in i.items() if key!="frame"}) for i in merges])
        table(folder,f"{timing}_basin_conflicts",conflicts)
        if k==0 and policy=="direct":
            table(folder,"bridges",bridges)
            a,b,kind,ratios,bridge=edge_specs[0]
            np.savez_compressed(folder/"core_graph_edges.npz",source=a,target=b,kind=kind,ratio=ratios,bridge=bridge)
            temporal=a[kind==1],b[kind==1]
            diagnostics=[]
            core=result["C2_core"][0]>0
            for i in range(1,len(pair)):
                u,w=temporal
                take=w[:,0]==i
                src=u[take,1:]
                dst=w[take,1:]
                dr=dst[:,1]-src[:,1]
                possible=sum(np.dot(core[i-1].sum(axis=1),np.roll(core[i].sum(axis=1), ang)) for ang in (-1,0,1))
                diagnostics.append(dict(pair_start=pair[i-1],pair_end=pair[i],elapsed_s=time[i]-time[i-1],
                    gap_or_qc_break=segment[i]!=segment[i-1] or segment[i]<0,
                    permitted_bins=steps[i],naive_local_PA_pairs=int(possible),accepted=int(take.sum()),
                    rejected=int(possible-take.sum()), accepted_nonlocal=int((dr>1).sum()),
                    max_destinations=int(np.unique(src,axis=0,return_counts=True)[1].max(initial=0))))
            table(folder,"temporal_edge_diagnostics",diagnostics)
        region_tables(folder,timing,result,p,pair,ns,r,patch,original_current,stv,stv_good,tracks)
    np.savez_compressed(folder/"candidate_region_masks.npz",**arrays,pair=pair,radius_px=r,timestamp_ns=ns)
    table(folder,"configuration_comparison",statistics)
    if day==DAYS[0]:
        references(folder,pair,results,p,v,data.owners[1],py,px)
    from experiments.ret_tracking.region_figures import figures
    if policy=="coherence":
        from experiments.ret_tracking.region_coherence_io import baseline_check, figures as comparison
        baseline_check(folder,day,results)
        comparison(folder,day,data,z,results,original_current,steps,segment)
    else:
        figures(folder,day,data,z,results,original_current,steps,segment)
    dump(folder/"runtime.json",dict(seconds=perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))


def synthetic(folder, policy="direct"):
    start=perf_counter()
    cases=("single surface","wide PA","two angular peaks","outer and trailing","angular expansion",
           "brightness variation","slow repeated bins","rapid outward","separated independent",
           "nearby independent","weak bridge","same PA independent","sequential same PA","stationary",
           "inward","noise","wrap","temporary missing","long gap","different PA velocities")
    if policy in ("coherence","fuzzy","direct_fuzzy","velocity","relationships"):
        cases += ("accelerating", "decelerating", "brightness decay", "brightness increase",
                  "weak near strong", "redundant bridge", "correlated noise", "persistent tails")
    if policy=="direct_fuzzy":
        cases += ("weak coherent CME","strong isolated peak","diffuse positive bridge",
                  "below ridge threshold","identical projected evidence")
    if policy=="velocity":
        from experiments.ret_tracking.region_velocity_policy import SYNTH_EXTRA
        cases += SYNTH_EXTRA
    if policy=="relationships":
        cases += ("narrow trailing","delayed trailing")
    rows=[]
    for case in cases:
        mapping={"slow repeated bins":"slow repeated bins","stationary":"stationary","inward":"inward",
                 "noise":"noise","sequential same PA":"sequential distinct","temporary missing":"temporary missing",
                 "long gap":"long gap","outer and trailing":"outer trailing","same PA independent":"outer trailing",
                 "accelerating":"accelerating","weak near strong":"weak near strong","persistent tails":"persistent tails","identical projected evidence":"outer trailing","strong isolated peak":"noise","strong q background":"noise","narrow trailing":"outer trailing","delayed trailing":"outer trailing"}
        times,r,p0,truth,available=d9.synth_scene(mapping.get(case,"constant"))
        p=np.zeros((len(times),360,len(r)),np.float32)
        current_truth=defaultdict(list)
        j=np.arange(len(times))
        if case in ("separated independent","nearby independent","weak bridge","redundant bridge","diffuse positive bridge","similar velocity independent"):
            angular=[range(35,40),range(60,65) if case=="separated independent" else range(40,45) if case in ("nearby independent","similar velocity independent") else range(41,46) if case!="diffuse positive bridge" else range(46,51)]
            for event, sector in enumerate(angular,1):
                for pa in sector:
                    center=(35+3*j) if event==1 else (43+2*j)
                    add_truth(p,current_truth,event,pa,center,np.full(len(j),7.),r,available)
            if case=="diffuse positive bridge":
                p[:,39:47,28:75]+=.15
            if case in ("weak bridge","redundant bridge"):
                add_truth(p,defaultdict(list),0,40,39+2.5*j,np.full(len(j),2.4),r,available)
                if case=="redundant bridge":
                    add_truth(p,defaultdict(list),0,40,43+2.5*j,np.full(len(j),2.4),r,available)
        elif case in ("noise","correlated noise","strong isolated peak","strong q background"):
            p[:,40]=p0
            if case=="strong isolated peak":
                p[:]=0
                p[4,40,35]=20
            if case=="correlated noise":
                rng=np.random.default_rng(91)
                for i in range(len(j)):
                    center=rng.integers(25,60)
                    p[i,38:43,center:center+3]=4

        else:
            angles=range(36,45) if case in ("wide PA","two angular peaks","angular expansion","brightness variation","different PA velocities") else (358,359,0,1) if case=="wrap" else (39,40,41)
            if case in ("narrow trailing","delayed trailing"):
                angles=range(35,46)
            for pa in angles:
                for k,(center,amplitude) in enumerate(truth):
                    event=k+1 if case in ("same PA independent","sequential same PA","identical projected evidence") else 1
                    if case in ("stationary","inward"):
                        event=0
                    center=center.copy()
                    amplitude=amplitude.copy()
                    if case in ("narrow trailing","delayed trailing") and k==1:
                        if pa not in (39,40,41):
                            continue
                        if case=="delayed trailing":
                            amplitude[:3]=0
                    if case=="weak coherent CME":
                        amplitude[:]=.75
                    if case=="below ridge threshold":
                        amplitude*=np.linspace(1,.11,len(j))
                    if case=="decelerating":
                        center=32+6*j-.24*j*j
                    if case=="brightness decay":
                        amplitude*=1-.85*j/j[-1]
                    if case=="brightness increase":
                        amplitude*=.2+.8*j/j[-1]
                    if case=="rapid outward":
                        center=32+6*j
                    if case=="different PA velocities":
                        center=center+(pa-40)*j*.14
                    if case=="angular expansion":
                        amplitude[j<abs(pa-40)]=0
                    if case=="brightness variation":
                        amplitude*=np.clip((pa-35)/8,.25,1)
                    if case=="two angular peaks":
                        amplitude*=1 if pa in (37,43) else .45
                    add_truth(p,current_truth,event,pa,center,amplitude,r,available)
                    if case=="persistent tails":
                        for i in range(1,len(p)):
                            p[i,pa]+=.7*p[i-1,pa]
        gap=np.r_[False,np.diff(times)>1.5*np.median(np.diff(times))]
        parts=list(d9.segments(times,available,np.zeros(len(times),bool),gap))
        seg=np.full(len(times),-1)
        for k, part in enumerate(parts):
            seg[part]=k
        valid=np.broadcast_to(available[:,None,None],p.shape)
        paths=[]
        for pa in np.flatnonzero(p.any(axis=(0,2))):
            candidates={i:[(b,p[i,pa,b]) for b in d9.radial_peaks(p[i,pa],valid[i,pa]) if p[i,pa,b]>=2]
                        for i in range(len(p))}
            for part in parts:
                for obs,_ in d9.sequential(candidates,part,r,times,8.,2000.):
                    f,b=np.array(obs).T
                    if confirmation(b) is not None:
                        paths.append((len(paths),int(pa),f,b))
        masks_out,_,_=masks(p,valid,paths,valid,available)
        steps=np.array([0]+[max_step(r,dt,8.,2000.) for dt in np.diff(times)])
        for k,timing in enumerate(("retrospective","causal")):
            tracks=[]
            for path,pa,f,b in paths:
                use=confirmation(b) if k else 0
                tracks.append((path,pa,f[use:],b[use:]))
            support={"A":masks_out[k,1],"B":masks_out[k,4]}
            edge_truth={}
            if policy=="relationships":
                if k==0:
                    from experiments.ret_tracking.region_relationship_policy import synthetic_case as relationship_case
                    rows.extend(relationship_case(p,valid,tracks,support,seg,steps,timing,current_truth,case,r))
                continue
            if policy=="velocity":
                if k==0:
                    from experiments.ret_tracking.region_velocity_policy import synthetic_case as velocity_case
                    rows.extend(velocity_case(p,valid,support,tracks,seg,steps,timing,current_truth,case,times,r))
                continue
            if policy=="direct_fuzzy":
                if k==0:
                    from experiments.ret_tracking.region_direct_evidence import synthetic_case as direct_case
                    rows.extend(direct_case(p,valid,support,seg,steps,current_truth,case,folder))
                continue
            if policy=="fuzzy":
                from experiments.ret_tracking.region_fuzzy_policy import synthetic_case
                failure = folder/f"{case.replace(' ','_')}_fuzzy.png" if k==0 and case in (
                    "same PA independent","outer and trailing","weak bridge","redundant bridge","correlated noise") else None
                rows.extend(dict(case=case,timing=timing,**row) for row in
                            synthetic_case(p,valid,support,tracks,seg,steps,timing,current_truth,failure))
                continue
            if policy=="coherence":
                from experiments.ret_tracking.local_motion import evaluate
                from experiments.ret_tracking.region_coherence_io import synthetic_edges
                cfg,stats,_,_,audit=evaluate(p,valid,support,tracks,seg,steps,timing)
                edge_truth=synthetic_edges(audit,current_truth,p)
            else:
                cfg,stats,*_=tracking(p,support,tracks,seg,steps,timing)
            for stat in stats:
                variant=stat["variant"]
                field=cfg[variant][0]
                associations={event:set(field[tuple(np.array(voxels).T)])-{0}
                              for event,voxels in current_truth.items() if event>0}
                merged=set()
                all_ids=set()
                for ids in associations.values():
                    merged.update(ids & all_ids)
                    all_ids.update(ids)
                total=sum(len(v) for event,v in current_truth.items() if event>0)
                supported=sum(np.count_nonzero(field[tuple(np.array(v).T)]) for event,v in current_truth.items() if event>0)
                rows.append(dict(case=case,**stat,**edge_truth.get(variant,{}),truth_events=len(associations),
                    fragmentation=sum(max(len(x)-1,0) for x in associations.values()),
                    merged_ids=len(merged),missed=sum(not x for x in associations.values()),
                    truth_points=total,retained_truth_points=supported,background_ids=stat["published_ids"]-len(all_ids)))
            if k==0 and case in ("rapid outward","weak bridge","same PA independent","brightness variation","noise","redundant bridge","brightness decay","brightness increase","correlated noise"):
                from experiments.ret_tracking.region_figures import synthetic_failure
                if policy=="coherence":
                    from experiments.ret_tracking.region_coherence_io import failure
                    failure(folder,case,p,cfg,r)
                else:
                    synthetic_failure(folder,case,p,cfg,r)
    table(folder,"synthetic_validation",rows)
    dump(folder/"runtime.json",dict(seconds=perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))


def add_truth(p, truth, event, pa, center, amplitude, radius, available):
    p[:,pa]+=amplitude[:,None]*np.exp(-.5*((radius[None,:]-center[:,None])/1.15)**2)
    for t in np.flatnonzero((amplitude>0)&available):
        truth[event].append((int(t),pa,int(np.abs(radius-center[t]).argmin())))


def configure(root, policy="direct"):
    revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    checkpoint=subprocess.check_output(["git","rev-parse","ret-d10-verified^{}"],text=True).strip()
    source=Path(__file__).parent
    files=[source/f for f in ("region_connectivity.py","region_experiment.py","region_figures.py","ret_experiment.py")]
    if policy=="coherence":
        files.extend(source/f for f in ("local_motion.py","region_coherence_io.py"))
    inputs=[d9.BASE/"volume_metadata.json",d9.OUT/"v01"/"path_summary.csv",d9.OUT/"v01"/"r1_path_points.csv",
            D10/"input_audit.csv"]
    for day in DAYS:
        inputs.extend((d9.BASE/day/"evidence_volume.npz",D10/day/"motion_supported_evidence.npz"))
    if policy=="coherence":
        from experiments.ret_tracking.region_coherence_io import D11
        inputs.append(D11/"artifacts.sha256")
        main=source.parents[2]/"stereo_cor2_clean"
        for rel in ("cme_pipeline/stages/segmentation/visualization.py","cme_pipeline/tracking_comparison.py"):
            inputs.append(main/rel)
        checkpoint=subprocess.check_output(["git","rev-parse","ret-d11-verified^{}"],text=True).strip()
    dump(root/"configuration.json",dict(revision=revision,checkpoint=checkpoint, settings=SETTINGS if policy=="direct" else
         {"windows":[3,5,7],"top_k":[1,3],"binary_minimum":[2,.25],"cosine_minimum":.8,
          "consensus":[[3,1/3],[5,.5]],"boundary_minimum":[3,2,.25]},policy=policy,
         height=2,coordinates="time, PA, radius",velocity_kms=[0,float(d9.V_GRID_KMS.max())],
         identity_rule="two consecutive shared frames of archived concurrent distinct R1 paths; connect at the second frame",
         hashes={str(x):sha(x) for x in files+inputs},reproduction=[
            f"python -m experiments.ret_tracking.ret_experiment regions --policy {policy} --run-id {root.name} --stage {stage}"
            for stage in ("synthetic",*DAYS,"assemble")]))


def assemble(root,extra_stages=(),include_chunks=False):
    for stage in ("synthetic",*extra_stages,*DAYS):
        if not (root/stage/"runtime.json").exists():
            raise ValueError(f"Incomplete stage: {stage}")
    with ZipFile(root/"diagnostic_pngs.zip","x",ZIP_DEFLATED) as z:
        for path in sorted(root.rglob("*.png")):
            z.write(path,path.relative_to(root))
    with ZipFile(root/"diagnostic_pngs.zip") as z:
        assert z.testzip() is None
    stats={stage:json.loads((root/stage/"runtime.json").read_text()) for stage in ("synthetic",*extra_stages,*DAYS)}
    if include_chunks:
        stats.update({str(path.relative_to(root)):json.loads(path.read_text()) for path in root.glob("*/motion_chunks/*runtime.json")})
    dump(root/"runtime.json",dict(stages=stats,total_stage_seconds=sum(x["seconds"] for x in stats.values()),
         peak_rss_mib=max(x["peak_rss_mib"] for x in stats.values())))
    paths=sorted(x for x in root.rglob("*") if x.is_file() and x.name!="artifacts.sha256")
    with (root/"artifacts.sha256").open("x") as manifest:
        for path in paths:
            manifest.write(f"{sha(path)}  {path.relative_to(root)}\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--stage",choices=("setup","render","comparison","synthetic","audit","q_audit","bounded","motion","bridge","group_audit",*DAYS,"assemble"),required=True)
    parser.add_argument("--policy",choices=("direct","coherence","fuzzy","direct_fuzzy","velocity","relationships","tracking","minimal_fuzzy"),default="direct")
    parser.add_argument("--date",choices=DAYS)
    parser.add_argument("--chunk",type=int)
    parser.add_argument("--configuration",choices=("D13-L","D13-M","D13-H"))
    parser.add_argument("--mode",choices=("retrospective","causal"))
    parser.add_argument("--comparison",choices=("retrospective","causal","causal_retrospective","a5b","sensitivity_retrospective","sensitivity_causal"))
    args=parser.parse_args()
    policy=args.policy
    if policy=="minimal_fuzzy":
        from experiments.ret_tracking.region_minimal_policy import dispatch
        dispatch(args)
        return
    if policy=="tracking":
        from experiments.ret_tracking.region_tracking_output import OUT as dest, configure as tracking_config, day_outputs, assemble_tracking
        root=dest/args.run_id
        if args.stage=="setup":
            root.mkdir(parents=True)
            tracking_config(root)
        elif args.stage in DAYS:
            day_outputs(root,args.stage)
        elif args.stage in ("render","comparison"):
            from experiments.ret_tracking.region_tracking_figures import render_variant, render_comparison
            if args.stage=="render":
                if not all((args.date,args.configuration,args.mode)):
                    parser.error("render requires --date, --configuration and --mode")
                render_variant(root,args.date,args.configuration,args.mode)
            else:
                if not all((args.date,args.comparison)):
                    parser.error("comparison requires --date and --comparison")
                render_comparison(root,args.date,args.comparison)
        elif args.stage=="assemble":
            assemble_tracking(root)
        else:
            parser.error("invalid tracking stage")
        return
    if policy=="relationships":
        from experiments.ret_tracking.region_relationship_policy import OUT as dest,config,primary,bridge,group_audit
        from experiments.ret_tracking.region_relationship_figures import render_synthetic
        root=dest/args.run_id
        if args.stage=="20101212":
            root.mkdir(parents=True)
            config(root)
            primary(root,args.stage)
        elif args.stage=="bridge":
            if not (root/DAYS[0]/"runtime.json").exists():
                raise ValueError("Complete primary descriptor inspection first")
            bridge(root)
        elif args.stage=="synthetic":
            if not (root/"d14_path"/"runtime.json").exists():
                raise ValueError("Complete D14 path reconstruction first")
            folder=root/"synthetic"
            folder.mkdir()
            synthetic(folder,policy)
            render_synthetic(folder)
        elif args.stage=="group_audit":
            group_audit(root)
        elif args.stage=="assemble":
            assemble(root,extra_stages=("d14_path","group_audit"))
        else:
            if not (root/"synthetic"/"runtime.json").exists():
                raise ValueError("Complete synthetic discrimination first")
            primary(root,args.stage)
        return
    if policy=="velocity":
        from experiments.ret_tracking.region_velocity_audit import OUT as velocity_out, run_audit
        from experiments.ret_tracking.region_velocity_q import run_q
        from experiments.ret_tracking.region_velocity_policy import configure as velocity_config, real as velocity_real
        root=velocity_out/args.run_id
        if args.stage=="audit":
            root.mkdir(parents=True)
            velocity_config(root)
            run_audit(root)
        elif args.stage=="q_audit":
            if not (root/"audit"/"runtime.json").exists():
                raise ValueError("Complete Pair036 audit first")
            run_q(root)
        elif args.stage=="synthetic":
            if not (root/"q_audit"/"runtime.json").exists():
                raise ValueError("Complete q archive audit first")
            folder=root/"synthetic"
            folder.mkdir()
            synthetic(folder,policy)
        elif args.stage=="assemble":
            assemble(root,extra_stages=("audit","q_audit"))
        else:
            if not (root/"synthetic"/"runtime.json").exists():
                raise ValueError("Complete synthetic controls first")
            velocity_real(root,args.stage)
        return
    if policy=="direct_fuzzy":
        from experiments.ret_tracking.region_direct_evidence import OUT as direct_out, config, audit_archive, bounds, motion_chunk, full_day
        root=direct_out/args.run_id
        if args.stage=="synthetic":
            root.mkdir(parents=True)
            config(root)
            audit_archive(root)
            folder=root/"synthetic"
            folder.mkdir()
            synthetic(folder,policy)
        elif args.stage=="bounded":
            if not (root/"synthetic"/"runtime.json").exists():
                raise ValueError("Complete synthetic validation first")
            bounds(root)
        elif args.stage=="motion":
            if not (root/"bounded"/"runtime.json").exists() or args.date is None or args.chunk is None:
                raise ValueError("Complete bounded diagnostics and specify --date and --chunk")
            motion_chunk(root,args.date,args.chunk)
        elif args.stage=="assemble":
            assemble(root,extra_stages=("bounded",),include_chunks=True)
        else:
            full_day(root,args.stage)
        return
    if policy=="fuzzy":
        from experiments.ret_tracking.region_fuzzy_policy import OUT as target
    elif policy=="coherence":
        from experiments.ret_tracking.region_coherence_io import OUT as target
    else:
        target=OUT
    root=target/args.run_id
    if args.stage=="synthetic":
        root.mkdir(parents=True)
        if policy=="fuzzy":
            from experiments.ret_tracking.region_fuzzy_policy import configure as fuzzy_config, graph_controls
            fuzzy_config(root)
        else:
            configure(root,policy)
        if policy=="coherence":
            from experiments.ret_tracking.region_coherence_io import verify_baseline
            verify_baseline(root)
        folder=root/"synthetic"
        folder.mkdir()
        if policy=="fuzzy":
            graph_controls(folder)
        synthetic(folder,policy)
    elif args.stage=="assemble":
        assemble(root)
    else:
        if not (root/"synthetic"/"runtime.json").exists():
            raise ValueError("Run synthetic validation first")
        if args.stage!=DAYS[0] and not (root/DAYS[0]/"runtime.json").exists():
            raise ValueError("Run the representative date first")
        if policy=="fuzzy":
            from experiments.ret_tracking.region_fuzzy_policy import run_day
            run_day(root,args.stage)
        else:
            real(root,args.stage,policy)


if __name__=="__main__":
    main()
