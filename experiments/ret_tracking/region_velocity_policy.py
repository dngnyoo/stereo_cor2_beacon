"""Velocity-aware policy for the shared RET regions entry point."""
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d9_spatiotemporal_ridges as d9
from experiments.ret_tracking.local_motion import choices, identity_support
from experiments.ret_tracking.region_connectivity import causal, connected, extend_extent, graph, radial_pair_links, scatter
from experiments.ret_tracking.region_fuzzy_policy import archived_graph, baseline, load, stats, write, references
from experiments.ret_tracking.region_velocity_audit import OUT, D13, D14
from experiments.ret_tracking.region_velocity_q import archive
from experiments.ret_tracking.run_d10_motion_evidence import DAYS
from experiments.ret_tracking.velocity_affinity import metrics, policies, required

LEVELS=(0.,.2,.5,.6,.8,.9)
MAIN="F1_S1_R2"
PLOT_NAMES=("V0_full","V5A_joint_band","V5B_joint_band","V5B_joint_band_J_fallback")
TEMPORAL_KEYS=("src_band","dst_band","joint_band","profile_abs","profile_shape")
SYNTH_EXTRA=("multi velocity peaks","weak velocity signal","q missing","strong q background","similar velocity independent")


def configure(root):
    from experiments.ret_tracking.region_experiment import sha
    here=Path(__file__).parent
    src=[here/name for name in ("region_experiment.py","ret_experiment.py","velocity_affinity.py","region_velocity_audit.py",
                                "region_velocity_q.py","region_velocity_policy.py","region_velocity_figures.py")]
    files=[D13/"artifacts.sha256",D14/"artifacts.sha256"]
    meta=json.loads((d9.BASE/"volume_metadata.json").read_text())["days"]
    for day in DAYS:
        files.extend([d9.BASE/day/"evidence_volume.npz",D13/day/"edge_affinities.npz",
                      D13/day/"candidate_region_masks.npz" if (D13/day/"candidate_region_masks.npz").exists()
                      else D13/day/"membership.npz"])
        files.extend(Path(entry["path"]) for entry in meta[day]["q_mapping"])
    main=here.parents[2]/"stereo_cor2_clean"
    files.extend(main/f for f in ("cme_pipeline/stages/segmentation/visualization.py","cme_pipeline/tracking_comparison.py"))
    settings=dict(revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        checkpoint=subprocess.check_output(["git","rev-parse","ret-d14-verified^{}"],text=True).strip(),
        levels=LEVELS,method="D13 F1_S1_R2 motion core, separate spatial and radial strengths",
        fallback="Only V5B_joint_band_J_fallback retains D13 Jaccard on unavailable joint q",
        stages=["audit","q_audit","synthetic",*DAYS,"assemble"],
        hashes={str(f):sha(f) for f in src+files})
    (root/"configuration.json").write_text(json.dumps(settings,indent=2)+"\n")


def positive(w,level):
    return np.isfinite(w)&(w>0)&(w>=level)


def summaries(z,g,temporal,vals,j,pair):
    a,b=g.coords[temporal[:,:2].T]
    rows=[]
    for f in np.unique(b[:,0]):
        i=b[:,0]==f
        if not (vals["src_q_frame"][i]|vals["dst_q_frame"][i]).any():
            continue
        for name,x in {"jaccard":j,**vals}.items():
            x=x[i]
            if name.endswith("_q_frame"):
                continue
            avail=x[np.isfinite(x)]
            q=np.quantile(avail,[.1,.5,.9]) if len(avail) else [np.nan]*3
            rows.append(dict(from_pair=pair[f-1],to_pair=pair[f],metric=name,candidates=len(x),
                available=len(avail),zero=int((avail==0).sum()),p10=q[0],median=q[1],p90=q[2]))
    return rows


def real(root,day):
    start=perf_counter()
    folder=root/day
    folder.mkdir()
    z,m,current,audit,paths=load(day)
    q,qinfo,rsun=archive(day,z)
    p=z["evidence"]
    radius=z["radius_px"]
    pairs=z["pair_index"]
    times=(z["timestamp_ns"]-z["timestamp_ns"][0])/1e9
    audit.to_csv(folder/"input_audit.csv",index=False)
    data=d9.Inputs(day)
    data.radius=radius
    st=d9.load_st0_volume(day)
    np.testing.assert_array_equal(pd.to_datetime(st["ts_str"],utc=True),data.times)
    sy,sx=d9.polar_patch_addresses(radius,data.geometry.sx,data.geometry.sy)
    mode_records, refs, shifts, joins, equivalence=[],[],[],[],[]
    fields=None
    saved={}
    for k,timing in enumerate(("retrospective","causal")):
        g,maps,extra,local,rpass,_=archived_graph(day,z,m[k,1],audit,paths,timing)
        w=maps[MAIN]
        mask=g.links[:,3]==1
        temporal=g.links[mask]
        source,target=g.coords[temporal[:,:2].T]
        j=w[mask]
        vals=metrics(g.coords,temporal,radius,times,q,rsun)
        available=vals["src_q_frame"]|vals["dst_q_frame"]
        patches=data.states[:,sy,sx]==1
        i,a,b=g.coords.T
        sv=st["vol_val"].transpose(0,2,1)
        se=st["vol_ev"].transpose(0,2,1)
        np.savez_compressed(folder/f"{timing}_core_observation_support.npz",coordinates=g.coords,patch=patches[i,a,b],
                            patch_available=current[i],st0=se[i,a,b],st0_valid=sv[i,a,b])
        keep=available if day!=DAYS[0] else np.ones(len(temporal),bool)
        np.savez_compressed(folder/f"{timing}_temporal_affinities.npz",source=source[keep],target=target[keep],jaccard=j[keep],
                           **{name:x[keep] for name,x in vals.items()})
        shifts.extend(dict(timing=timing,**x) for x in summaries(z,g,temporal,vals,j,pairs))
        wpol=policies(j,temporal,vals)
        if k==0:
            equivalence=baseline(day,z,g,local,rpass,m[0,4])
            with np.load(D13/day/"edge_affinities.npz") as original:
                np.testing.assert_array_equal(w,original[MAIN])
        if day!=DAYS[0]:
            # One-step diagnostics only. The D13 comparison on the equivalent
            # edge subset has the same denominator as each velocity variant.
            for name,value in wpol.items():
                if name not in ("V0_full","V5B_joint_band_J_fallback"):
                    measured=np.isfinite(value)&available
                    for lev in LEVELS:
                        mode_records.append(dict(timing=timing,method=name,level=lev,
                            temporal_edges=int((positive(value,lev)&available).sum()),available=int(measured.sum()),
                            all_candidate_edges=len(temporal),scope="q-available interval edges only"))
            continue
        e0=g.links[~mask]
        fixed=w[~mask]
        for name,value in wpol.items():
            for level in LEVELS:
                ts=positive(value,level)
                rr=positive(fixed,level)
                links=np.concatenate((e0[rr],temporal[ts]))
                n,ids=connected(g,links)
                degree=np.bincount(temporal[ts,0],minlength=len(g.coords))
                rec=dict(timing=timing,method=name,level=level,scope="core; missing excluded except explicit fallback",
                    vertices=len(g.coords),components=n,temporal_edges=int(ts.sum()),available=int(np.isfinite(value).sum()),
                    all_candidate_edges=len(temporal),max_destinations=int(degree.max(initial=0)),
                    spatial_edges=int((e0[rr,3]==0).sum()),radial_edges=int((e0[rr,3]==2).sum()))
                ids_now=ids
                if timing=="causal":
                    ids_now,events=causal(g,links)
                    rec["prior_id_conflicts"]=len(events)
                    if level==.5:
                        joins.extend(dict(method=name,pair=pairs[f],survivor=a,absorbed=b,kind=c) for f,a,b,c in events)
                mode_records.append(rec)
                if level in (.3,.5,.8,.9):
                    refs.extend(references(g,ids_now,p,data.owners[1],sy,sx,f"{timing}:{name}",level,pairs))
                if level in (.5,.8):
                    saved[f"{timing}_{name}_{level:g}"]=ids_now
                if timing=="retrospective" and name=="V0_full" and level in (0,.2,.5,.8):
                    with np.load(D13/day/"membership.npz") as old:
                        np.testing.assert_array_equal(ids,old[f"hierarchy_{level:g}"])
        saved[f"{timing}_coordinates"]=g.coords
        if k==0:
            fields={name:scatter(g,saved[f"retrospective_{name}_0.5"]) for name in PLOT_NAMES}
            c=fields["V5B_joint_band_J_fallback"]
            broad,conflicts=extend_extent(c,m[0,4])
            idx=np.flatnonzero(broad.ravel())
            saved.update(fallback_hybrid_flat_index=idx,fallback_hybrid_owner=broad.ravel()[idx])
            write(folder,"hybrid_conflicts",[dict(frame=t,pa=a,lo=b,hi=c,ids=ids,withheld=n) for t,a,b,c,ids,n in conflicts])
    write(folder,"baseline_equivalence",equivalence)
    write(folder,"velocity_affinity_summary",shifts)
    write(folder,"hierarchy_comparison",mode_records)
    if day==DAYS[0]:
        write(folder,"reference_overlap",refs)
        write(folder,"causal_identity_conflicts",joins)
        np.savez_compressed(folder/"region_memberships.npz",pair=pairs,**saved)
        from experiments.ret_tracking.region_velocity_figures import render_velocity
        render_velocity(folder,z,data,fields,broad,current)
    stats(folder,start)


def synthetic_q(p,truth,times,r,case,rsun):
    """Controlled triangular channels driven by the synthetic trajectory.

    This is a simulator response, with broad and competing peaks. The
    association function receives the resulting spectra, never the truth.
    """
    vel=np.arange(20,2001,20)
    result=np.empty((*p.shape,len(vel)),np.float32)
    background=np.maximum(0,1-abs(vel-320)/180)
    if case=="strong q background":
        background=.35+.65*background
    for t in range(len(p)):
        result[t]=p[t,:,:,None]*background
    for event,nodes in truth.items():
        prev={}
        for t,a,b in nodes:
            earlier=prev.get(a)
            prev[a]=(t,b)
            if earlier is None or earlier[0]!=t-1:
                continue
            speed=required(r[earlier[1]],r[b],times[t]-times[t-1],rsun)
            if case=="similar velocity independent":
                speed=required(0,3,times[t]-times[t-1],rsun)
            speed=np.clip(speed,20,2000)
            peak=np.maximum(0,1-abs(vel-speed)/100)
            extra=np.maximum(0,1-abs(vel-800)/120)
            if case in ("multi velocity peaks","weak velocity signal"):
                peak=np.maximum(peak*(.18 if case=="weak velocity signal" else 1),.65*extra)
            for t0,x in ((t-1,earlier[1]),(t,b)):
                positions=slice(max(0,x-2),x+3)
                result[t0,a,positions]=p[t0,a,positions,None]*peak
    keep=range(len(p)) if case!="q missing" else range(0,len(p),3)
    return {i:result[i] for i in keep}


def synthetic_case(p,valid,support,paths,seg,steps,timing,truth,case,times,r):
    ident=radial_pair_links(paths,support["A"],seg)
    g=graph(support["A"],p,seg,steps,"out",True,ident)
    temporal,selected,stats,motion,_=choices(g,p,valid,support["A"],paths,None)
    allmet=metrics(g.coords,temporal,r,times,synthetic_q(p,truth,times,r,case,8.),8.)
    # Match D13 primary definitions including distinct radial affinity.
    from experiments.ret_tracking.fuzzy_connectivity import support_weights
    radial=g.links[g.links[:,3]==2]
    coh=identity_support(g,radial,temporal[selected["L3A_5"]])
    maps,_=support_weights(g,p,timing,seg,temporal,stats[5]["jaccard"],motion["fraction"],stats[5]["intersection"],coh)
    mask=g.links[:,3]==1
    j=maps[MAIN][mask]
    wpol=policies(j,temporal,allmet)
    fixed=g.links[~mask]
    weight=maps[MAIN][~mask]
    association={}
    truth_at=np.zeros(len(g.coords),int)
    for k,series in truth.items():
        if k>0 and series:
            q=g.index[tuple(np.asarray(series).T)]
            q=q[q>=0]
            association[k]=q
            truth_at[q]=k
    a,b=truth_at[temporal[:,:2]].T
    correct=(a>0)&(a==b)
    wrong=(a>0)&(b>0)&(a!=b)
    rows=[]
    for method,w in wpol.items():
        for level in (.2,.5,.8):
            use=positive(w,level)
            edges=np.concatenate((fixed[positive(weight,level)],temporal[use]))
            n,ids=connected(g,edges)
            found=[set(ids[q]) for q in association.values()]
            seen=set()
            merged=set()
            for current in found:
                merged.update(seen&current)
                seen.update(current)
            rows.append(dict(case=case,timing=timing,method=method,level=level,components=n,
                temporal_edges=int(use.sum()),true_center_edges=int((use&correct).sum()),
                false_center_edges=int((use&wrong).sum()),truth_events=len(found),
                fragmentation=sum(max(0,len(x)-1) for x in found),false_merges=len(merged),missed=sum(not x for x in found),
                true_affinity=median(w[correct]),false_affinity=median(w[wrong])))
    return rows


def median(x):
    x=x[np.isfinite(x)]
    return np.median(x) if len(x) else np.nan
