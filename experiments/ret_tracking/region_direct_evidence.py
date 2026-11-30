"""Direct continuous evidence policy for the shared regions entry point."""
import json
import resource
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d9_spatiotemporal_ridges as d9
from experiments.ret_tracking.direct_fuzzy import lattice_labels, membership, transition
from experiments.ret_tracking.d10_motion_masks import MODES
from experiments.ret_tracking.region_fuzzy_policy import load, stats, write
from experiments.ret_tracking.region_coherence_io import D10, D11
from experiments.ret_tracking.run_d10_motion_evidence import DAYS

OUT=d9.OUT.parent/"ret_d14_direct_fuzzy_evidence"
D13=d9.OUT.parent/"ret_d13_fuzzy_connectedness"/"v02"
MAPS=("linear","rational","exponential")
SCALES=(.5,1.,2.,5.)
LEVELS=(0.,.2,.5,.8)
METHODS={"E4A_evidence":0,"E4B_overlap":1,"E4C_joint":2,"E4B_collective":3}
REP={"20101212":(15,32,33,34,36,38,39,40,42,44,49),"20240503":(100,121,124),"20240510":(120,132,134,137)}
EMPTY=np.empty((0,6),np.float32)


def config(root):
    from experiments.ret_tracking.region_experiment import sha
    base=Path(__file__).parent
    files=[base/f for f in ("region_experiment.py","region_direct_evidence.py","direct_fuzzy.py","region_direct_figures.py","ret_experiment.py")]
    inputs=[D13/"artifacts.sha256",D11/"artifacts.sha256",D10/"input_audit.csv"]
    for day in DAYS:
        inputs.extend((d9.BASE/day/"evidence_volume.npz",D10/day/"motion_supported_evidence.npz",D13/day/"baseline_equivalence.csv"))
    main=base.parents[2]/"stereo_cor2_clean"
    inputs.extend(main/f for f in ("cme_pipeline/stages/segmentation/visualization.py","cme_pipeline/tracking_comparison.py"))
    cfg=dict(revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
             checkpoint=subprocess.check_output(["git","rev-parse","ret-d13-verified^{}"],text=True).strip(),
             hashes={str(x):sha(x) for x in files+inputs},mapping_scales=SCALES,levels=LEVELS,
             primary="rational scale 1",window=5,comparison_methods=METHODS,chunk_frames=22,
             reproduction=dict(entry="python -m experiments.ret_tracking.ret_experiment regions --policy direct_fuzzy",
                 stages=["synthetic","bounded","motion for each --date and --chunk",*DAYS,"assemble"],
                 chunk_counts=dict(zip(DAYS,(3,7,7)))) ,
             temporal_storage="All physically admissible positive-endpoint pairs scored; only source best stored for E4 graph, exact two-frame control retained.")
    (root/"configuration.json").write_text(json.dumps(cfg,indent=2)+"\n")


def audit_archive(root):
    rows=[]
    pooled=[]
    for day in DAYS:
        archive=D13/day/"input_audit.csv"
        audit=pd.read_csv(archive)
        with np.load(d9.BASE/day/"evidence_volume.npz") as x:
            p=x["evidence"]
            v=x["spatial_valid"]&(audit.segment.to_numpy()>=0)[:,None,None]
        active=v&(p>0)
        pooled.append(p[active])
        offsets=3*(audit.max_outward_bins.to_numpy()+1)
        candidate_upper=0
        for t in range(1,len(p)):
            if audit.segment.iloc[t]==audit.segment.iloc[t-1]>=0:
                candidate_upper+=int(active[t-1].sum())*offsets[t]
        count=int(active.sum())
        rows.append(dict(date=day,positive_vertices=count,valid_zero=int((v&(p==0)).sum()),
                         upper_temporal_candidates=candidate_upper,upper_spatial_edges=4*count,
                         materialized_16b_candidate_gib=(candidate_upper+4*count)*16/2**30,
                         streamed_main_fields_mib=p.size*32/2**20))
    write(root,"scalability_preflight",rows)
    x=np.concatenate(pooled)
    vals=np.quantile(x,[0,.1,.5,.9,.95,.99,1])
    write(root,"pooled_absolute_evidence",[dict(quantile=q,value=float(v),count=len(x))
                                          for q,v in zip((0,.1,.5,.9,.95,.99,1),vals)])


def selected_arrays(day,z,audit,paths,mask):
    v=z["spatial_valid"]&(audit.segment.to_numpy()>=0)[:,None,None]
    p=z["evidence"]
    original=v&(p>0)
    ridge=np.zeros_like(original)
    for _,pa,f,b in paths:
        ridge[f,pa,b]=True
    np.testing.assert_array_equal(ridge,mask[MODES.index("M1")])
    raw_sum=d9.d8.projections(p,z["spatial_valid"])[0][0]
    np.testing.assert_array_equal(raw_sum,z["radial_sum"])
    baseline={"positive":original,"R1_qualified":ridge}
    baseline.update({k:mask[MODES.index(k)] for k in ("M1","M2A1","M2A2","M2A4","M2B")})
    d13=pd.read_csv(D13/day/"baseline_equivalence.csv")
    assert d13.equivalent.all()
    with np.load(D13/day/"edge_affinities.npz") as old:
        np.testing.assert_array_equal(np.column_stack(np.nonzero(baseline["M2A1"])),old["coordinates"])
    return baseline,v


def loss_audit(folder,day,z,baseline,valid,patch,available,owner):
    rows, refs=[],[]
    p=z["evidence"]
    radii=z["radius_px"]
    ns=z["timestamp_ns"]
    for name,active in baseline.items():
        frames=np.flatnonzero(active.any(axis=(1,2)))
        for t,mask in enumerate(active):
            pa,b=np.nonzero(mask)
            x=p[t][mask]
            current=mask&patch[t]
            range_=radii[b]
            row=dict(mode=name,pair=z["pair_index"][t],voxels=len(x),mass=x.sum(dtype=float),pa_bins=len(np.unique(pa)),
                     radius_bins=len(np.unique(b)),min_radius=range_.min() if len(x) else np.nan,
                     max_radius=range_.max() if len(x) else np.nan,maximum=x.max(initial=0),
                     p50=np.median(x) if len(x) else np.nan,p95=np.quantile(x,.95) if len(x) else np.nan,
                     current_patch_mass=p[t][current].sum(dtype=float) if available[t] else np.nan,
                     current_patch_voxels=int(current.sum()) if available[t] else np.nan,
                     invalid_or_excluded=int((~valid[t]).sum()),observed_zero=int((valid[t]&(p[t]==0)).sum()),
                     first_supported_pair=z["pair_index"][frames[0]] if len(frames) else None,
                     last_supported_pair=z["pair_index"][frames[-1]] if len(frames) else None,
                     observed_duration_s=(ns[frames[-1]]-ns[frames[0]])/1e9 if len(frames) else 0)
            rows.append(row)
            if day==DAYS[0]:
                for label,number in (("outer",(7,8)),("trailing",(9,)),("T10",(10,))):
                    select=np.isin(owner[t],number)&valid[t]&(p[t]>0)
                    part=select&mask
                    if select.any():
                        rad=np.nonzero(part)[1]
                        refs.append(dict(mode=name,pair=z["pair_index"][t],reference=label,
                            original_mass=p[t][select].sum(dtype=float),retained_mass=p[t][part].sum(dtype=float),
                            voxels=int(part.sum()),outer_px=radii[rad].max() if len(rad) else np.nan,
                            reaches_last_valid_radius=int((part & (np.arange(mask.shape[1])==
                                (mask.shape[1]-1-valid[t,:,::-1].argmax(axis=1))[:,None])).sum())))
    write(folder,"evidence_loss_audit",rows)
    if refs:
        write(folder,"reference_evidence_audit",refs)


def mappings(folder,p,valid,baseline):
    rows=[]
    order=np.argsort(p[baseline["positive"]])
    for kind in MAPS:
        for scale in SCALES:
            mu=membership(p,valid,scale,kind)
            for domain in ("positive","M2A1","M2B"):
                mask=baseline[domain]
                vals=mu[mask]
                mass=p[mask]
                ix=np.minimum((vals*10).astype(int),9)
                counts=np.bincount(ix,minlength=10)
                sums=np.bincount(ix,weights=mass,minlength=10)
                monotone=bool(np.all(np.diff(vals[order])>=0)) if domain=="positive" else None
                for i in range(10):
                    rows.append(dict(mapping=kind,scale=scale,domain=domain,bin_lower=i/10,bin_upper=(i+1)/10,
                                     voxels=counts[i],absolute_mass=sums[i],rank_nondecreasing=monotone))
    write(folder,"membership_distributions",rows)


def compute_motion(p,valid,segment,steps,first=0,last=None):
    end=len(p) if last is None else last
    n=end-first
    mu=membership(p,valid,1,"rational").astype(np.float32)
    shape=(n,*p.shape[1:])
    best=np.full(shape,-1,np.float32)
    incoming=best.copy()
    dp=np.zeros(shape,np.int8)
    dr=np.full(shape,-1,np.int16)
    support=np.zeros(shape,np.int8)
    votes=support.copy()
    c=np.full(shape,np.nan,np.float32)
    weighted=c.copy()
    metrics=[]
    for t in range(first,end):
        if t==0 or segment[t]<0 or segment[t-1]!=segment[t] or not (p[t-1]>0).any() or not (p[t]>0).any():
            continue
        j=t-first
        score,inc,a,r,s,count,f,w,nc,_=transition(mu[t-1],mu[t],valid[t-1],valid[t],steps[t])
        best[j],incoming[j],dp[j],dr[j],support[j],votes[j]=score,inc,a,r,s,count
        c[j],weighted[j]=np.where(r>=0,f,np.nan),np.where(r>=0,w,np.nan)
        finite=r>=0
        metrics.append(dict(frame=t,candidates=nc,chosen=int(finite.sum()),inbound=int((inc>=0).sum()),
            median_delta_r=np.median(r[finite]) if finite.any() else np.nan,
            median_neighbor_support=np.median(s[finite]) if finite.any() else np.nan,
            median_unique_votes=np.median(count[finite]) if finite.any() else np.nan,
            median_collective_unweighted=np.median(f[finite]) if finite.any() else np.nan,
            median_collective_weighted=np.median(w[finite]) if finite.any() else np.nan))
    # Per-frame edge arrays are indexed by DESTINATION frame; the source
    # displacement field refers to the previous observation's coordinates.
    return dict(best=best,incoming=incoming,dp=dp,dr=dr,support=support,votes=votes,
                collective=c,weighted=weighted),metrics


def graph_eval(folder,p,valid,segment,steps,mu,array,baseline,day,owner=None):
    rows=[]
    refs=[]
    fields={}
    dp=np.roll(array["dp"],-1,axis=0)
    dr=np.roll(array["dr"],-1,axis=0)
    dr[-1]=-1
    motion=np.roll(array["best"],-1,axis=0)
    collective=np.roll(array["collective"],-1,axis=0)
    for domain in ("positive","M2B","M2A1"):
        active=baseline[domain]
        index=np.full(p.shape,-1,np.int32)
        index[active]=np.arange(active.sum(),dtype=np.int32)
        vals=p[active]
        for key,method in METHODS.items():
            weight=np.nan_to_num(collective,nan=0) if method==3 else motion
            for lev in LEVELS:
                labels,edges=lattice_labels(index,mu,p,dp,dr,weight,segment,steps,lev,method,EMPTY)
                counts=np.bincount(labels)
                mass=np.bincount(labels,weights=vals)
                rows.append(dict(domain=domain,method=key,level=lev,vertices=len(labels),edges=edges,
                    components=int((counts>0).sum()),largest_vertices=counts.max(initial=0),
                    largest_mass=mass.max(initial=0),retained_mass=vals.sum(dtype=float)))
                if domain=="positive" and lev==.5:
                    dense=np.zeros(p.shape,np.int32)
                    dense[active]=labels+1
                    fields[key]=dense
                    if owner is not None:
                        for t in range(len(p)):
                            for ref,n in (("outer",(7,8)),("trailing",(9,)),("T10",(10,))):
                                refmask=np.isin(owner[t],n)&active[t]
                                if refmask.any():
                                    bins=np.bincount(dense[t][refmask],weights=p[t][refmask])
                                    refs.append(dict(method=key,frame=t,pair=t+1,reference=ref,dominant=np.argmax(bins),
                                                     total_mass=bins.sum(),dominant_mass=bins.max()))
    if folder is not None:
        write(folder,"connectivity_sweep",rows)
        if refs:
            write(folder,"connectivity_reference_overlap",refs)
    return fields,rows


def q_audit(folder,day,z):
    from scipy.signal import find_peaks
    meta=json.loads((d9.BASE/"volume_metadata.json").read_text())["days"][day]["q_mapping"]
    rows,profiles=[],[]
    marks=set(REP[day])
    for entry in meta:
        pair=entry["pair"]
        t=int(np.flatnonzero(z["pair_index"]==pair)[0])
        with np.load(entry["path"]) as x:
            q=x["q_out"]
            valid=x["valid"]
            velocity=x["velocity_kms"]
            np.testing.assert_array_equal(z["radius_px"],x["radius_px"])
            np.testing.assert_array_equal(z["spatial_valid"][t],valid)
        qv=q[valid]
        max_q=np.nan_to_num(q,nan=0).max(axis=2)
        error=np.max(abs(max_q[valid]-z["evidence"][t][valid]),initial=0)
        rows.append(dict(pair=pair,timestamp=pd.Timestamp(z["timestamp_ns"][t],tz="UTC"),
                         channels=len(velocity),minimum_kms=velocity.min(),maximum_kms=velocity.max(),
                         valid_voxels=valid.sum(),minimum=np.nanmin(qv),maximum=np.nanmax(qv),
                         negative_channels=int((qv<0).sum()),projected_max_error=error,source=entry["path"]))
        if pair in marks:
            for pa in ((40,100,110,120) if day=="20101212" else (24,110)):
                b=int(max_q[pa].argmax())
                if not valid[pa,b]:
                    continue
                profile=np.nan_to_num(q[pa,b],nan=0)
                modes=sorted(find_peaks(np.r_[-np.inf,profile,-np.inf])[0]-1,
                             key=lambda j:-profile[j])
                for k,x in enumerate(profile):
                    profiles.append(dict(pair=pair,pa=pa,radius_px=z["radius_px"][b],velocity_kms=velocity[k],
                       evidence=x,dominant_kms=velocity[profile.argmax()],
                       secondary_kms=velocity[modes[1]] if len(modes)>1 else np.nan,
                       positive_channels=int((profile>0).sum()),over_half_max_channels=int((profile>=.5*profile.max()).sum()) if profile.max()>0 else 0))
    if rows:
        write(folder,"velocity_archive_audit",rows)
    if profiles:
        write(folder,"velocity_profiles",profiles)


def support_audit(folder,z,baseline,valid,arrays,patch,current,st,stvalid,owner):
    p=z["evidence"]
    mu=membership(p,valid,1,"rational")
    motion=np.where(arrays["incoming"]>=0,arrays["incoming"],np.nan)
    good=baseline["positive"]
    both=np.isfinite(motion)&good
    mu_min=np.minimum(mu,motion)
    product=mu*motion
    rows,refs=[],[]
    for t in range(len(p)):
        for domain in ("positive","M2A1","M2B","outside_M2B"):
            mask=(good[t]&~baseline["M2B"][t]) if domain=="outside_M2B" else baseline[domain][t]
            measure=mask&both[t]
            ratio_mask=mask&current[t]
            ret=p[t]
            rows.append(dict(pair=z["pair_index"][t],domain=domain,positive_voxels=int(mask.sum()),
                available_motion=int(measure.sum()),unavailable_motion_mass=ret[mask&~both[t]].sum(dtype=float),
                ret_mass=ret[mask].sum(dtype=float),
                current_patch_mass=ret[ratio_mask&patch[t]].sum(dtype=float) if current[t] else np.nan,
                current_st0_mass=st[t][mask&stvalid[t]].sum(dtype=float),
                motion_on_patch=np.nanmedian(motion[t][measure&patch[t]]) if (measure&patch[t]).any() and current[t] else np.nan,
                motion_outside_patch=np.nanmedian(motion[t][measure&~patch[t]]) if (measure&~patch[t]).any() and current[t] else np.nan,
                median_motion=np.median(motion[t][measure]) if measure.any() else np.nan,
                median_min=np.median(mu_min[t][measure]) if measure.any() else np.nan,
                median_product=np.median(product[t][measure]) if measure.any() else np.nan))
        if owner is not None:
            for label,num in (("outer",(7,8)),("trailing",(9,)),("T10",(10,))):
                hit=np.isin(owner[t],num)&good[t]
                if not hit.any():
                    continue
                for name,field in (("evidence",mu),("motion",motion),("min",mu_min),("product",product)):
                    yes=hit&np.isfinite(field[t])
                    x=field[t][yes]
                    refs.append(dict(pair=z["pair_index"][t],reference=label,mode=name,available=int(yes.sum()),
                              total=int(hit.sum()),median=np.median(x) if len(x) else np.nan,
                              input_mass=p[t][hit].sum(dtype=float),
                              mass_at_half=p[t][yes&(field[t]>=.5)].sum(dtype=float)))
    write(folder,"continuous_motion_summary",rows)
    if refs:
        write(folder,"continuous_reference_support",refs)
    return mu,motion,mu_min,product


def bounds(root):
    from experiments.ret_tracking.region_direct_figures import render_bounded
    started=perf_counter()
    folder=root/"bounded"
    folder.mkdir()
    day=DAYS[0]
    z,m,current,audit,paths=load(day)
    baseline,valid=selected_arrays(day,z,audit,paths,m[0])
    sl=slice(31,49)
    p=z["evidence"][sl]
    v=valid[sl]
    segment=audit.segment.to_numpy()[sl]
    steps=audit.max_outward_bins.to_numpy()[sl]
    arrays,metrics=compute_motion(p,v,segment,steps)
    write(folder,"motion_edge_counts",metrics)
    mu=membership(p,v,1,"rational").astype(np.float32)
    _,table=graph_eval(folder,p,v,segment,steps,mu,arrays,{k:x[sl] for k,x in baseline.items()},day)
    # Compare all Jaccard-supported transitions against storage-pruned top-1
    # on the same full-PA Pair 38→39 two-frame dataset.
    i=38-32
    a=mu[i:i+2]
    pv=p[i:i+2]
    vv=v[i:i+2]
    result=transition(a[0],a[1],vv[0],vv[1],steps[i+1],retain_all=True)
    best,inc,dp,dr,*_=result
    x,y=vv.shape[1:]
    ident=np.full(a.shape,-1,np.int32)
    active=vv&(pv>0)
    ident[active]=np.arange(active.sum())
    ext=np.concatenate([np.column_stack((np.zeros(len(q[0]),np.float32),*q))
                        for q in result[-1]]).astype(np.float32)
    m2=np.stack((best,np.full((x,y),-1,np.float32)))
    d2=np.stack((dr,np.full((x,y),-1,np.int16)))
    pp=np.stack((dp,np.zeros((x,y),np.int8)))
    rows=[]
    for method in (1,2):
        for level in LEVELS:
            for name,dd,extra in (("top1",d2,EMPTY),("unpruned",np.full_like(d2,-1),ext)):
                ids,edges=lattice_labels(ident,a,pv,pp,dd,m2,segment[i:i+2],steps[i:i+2],level,method,extra)
                rows.append(dict(pair_from=38,pair_to=39,method=method,level=level,storage=name,
                                 vertices=len(ids),raw_candidates=result[-2],edges=edges,
                                 components=len(np.unique(ids)),
                                 largest=np.bincount(ids).max(initial=0)))
    write(folder,"unpruned_comparison",rows)
    render_bounded(folder,p,v,mu,arrays,z["radius_px"],z["pair_index"][sl])
    stats(folder,started)


CHUNK=22


def motion_chunk(root,day,number):
    started=perf_counter()
    folder=root/day/"motion_chunks"
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f"chunk_{number:02}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    archive=pd.read_csv(D13/day/"input_audit.csv")
    with np.load(d9.BASE/day/"evidence_volume.npz") as z:
        p=z["evidence"]
        s=archive.segment.to_numpy()
        v=z["spatial_valid"]&(s>=0)[:,None,None]
    first=number*CHUNK
    end=min(first+CHUNK,len(p))
    if first<0 or first>=end:
        raise ValueError("Invalid chunk")
    arrays,rows=compute_motion(p,v,s,archive.max_outward_bins.to_numpy(),first,end)
    np.savez_compressed(dest,first=first,last=end,**arrays)
    write(folder,f"chunk_{number:02}_counts",rows)
    (folder/f"chunk_{number:02}_runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-started,
         peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))+"\n")


def full_day(root,day):
    from experiments.ret_tracking.region_direct_figures import render
    started=perf_counter()
    folder=root/day
    if (folder/"runtime.json").exists():
        raise FileExistsError(folder/"runtime.json")
    z,m,current,audit,paths=load(day)
    baseline,valid=selected_arrays(day,z,audit,paths,m[0])
    p=z["evidence"]
    clips=[]
    count=[]
    for first in range(0,len(p),CHUNK):
        i=first//CHUNK
        with np.load(folder/"motion_chunks"/f"chunk_{i:02}.npz") as a:
            assert a["first"]==first and a["last"]==min(first+CHUNK,len(p))
            clips.append({k:a[k] for k in ("best","incoming","dp","dr","support","votes","collective","weighted")})
        try:
            count.append(pd.read_csv(folder/"motion_chunks"/f"chunk_{i:02}_counts.csv"))
        except pd.errors.EmptyDataError:
            pass
    arrays={k:np.concatenate([x[k] for x in clips]) for k in clips[0]}
    pd.concat(count,ignore_index=True).to_csv(folder/"motion_edge_counts.csv",index=False)
    audit.to_csv(folder/"input_audit.csv",index=False)
    data=d9.Inputs(day)
    st=d9.load_st0_volume(day)
    np.testing.assert_array_equal(pd.to_datetime(st["ts_str"],utc=True),data.times)
    py,px=d9.polar_patch_addresses(z["radius_px"],data.geometry.sx,data.geometry.sy)
    patch=data.states[:,py,px]==1
    owner=data.owners[1][:,py,px] if day==DAYS[0] else None
    loss_audit(folder,day,z,baseline,valid,patch,current,owner)
    mappings(folder,p,valid,baseline)
    mu,motion,minimum,product=support_audit(folder,z,baseline,valid,arrays,patch,current,
                                            st["vol_ev"].transpose(0,2,1),st["vol_val"].transpose(0,2,1),owner)
    fields,_=graph_eval(folder,p,valid,audit.segment.to_numpy(),audit.max_outward_bins.to_numpy(),mu,arrays,baseline,day,owner)
    # Sparse only for level-0.5 candidate IDs and original supported voxels.
    coords=np.column_stack(np.nonzero(baseline["positive"]))
    flat=tuple(coords.T)
    np.savez_compressed(folder/"direct_membership_and_regions.npz",coordinates=coords,
       evidence_membership=mu[flat],motion_membership=motion[flat],minimum=minimum[flat],product=product[flat],
       **{k:x[flat] for k,x in fields.items()},shape=p.shape,pair=z["pair_index"])
    q_audit(folder,day,z)
    render(folder,day,z,data,current,baseline,mu,motion,minimum,product,fields)
    stats(folder,started)


def synthetic_case(p,valid,support,segment,steps,truth,case,folder):
    started=perf_counter()
    # Motion in the original full circular grid. For sparse synthetic PA
    # sectors only, rotate to the largest empty gap and crop unused angles
    # with a five-bin halo; no positive voxel is removed by this computation.
    active=np.flatnonzero(p.any(axis=(0,2)))
    synthetic_p=p
    synthetic_v=valid
    shift=0
    if len(active):
        cut=np.diff(np.r_[active,active[0]+p.shape[1]]).argmax()
        gap=np.diff(np.r_[active,active[0]+p.shape[1]])[cut]
        if gap>12:
            start=int(active[(cut+1)%len(active)])
            shift=(5-start)%p.shape[1]
            n=p.shape[1]-gap+11
            synthetic_p=np.roll(p,shift,axis=1)[:,:n].copy()
            synthetic_v=np.roll(valid,shift,axis=1)[:,:n].copy()
    v=synthetic_v&(segment>=0)[:,None,None]
    arrays,_=compute_motion(synthetic_p,v,segment,steps)
    orig_shape=p.shape
    if synthetic_p.shape!=orig_shape:
        append=orig_shape[1]-synthetic_p.shape[1]
        for key,x in arrays.items():
            fill=-1 if key in ("best","incoming","dr") else np.nan if key in ("collective","weighted") else 0
            arrays[key]=np.roll(np.pad(x,((0,0),(0,append),(0,0)),constant_values=fill),-shift,axis=1)
    v=valid&(segment>=0)[:,None,None]
    truth_voxels=np.zeros(p.shape,bool)
    truth_events={}
    for event,points in truth.items():
        if event<=0 or not points:
            continue
        f,pa,b=np.asarray(points).T
        truth_events[event]=(f,pa,b)
        for j in range(-2,3):
            truth_voxels[f,pa,(b+j).clip(0,p.shape[-1]-1)]=True
    expected={}
    dr=np.roll(arrays["dr"],-1,axis=0)
    dp=np.roll(arrays["dp"],-1,axis=0)
    for event,(f,pa,b) in truth_events.items():
        by_location={}
        for t,a,r in zip(f,pa,b):
            by_location.setdefault((t,a),[]).append(r)
        for t,a,r in zip(f,pa,b):
            proposal=dr[t,a,r]
            if t+1>=len(p) or proposal<0:
                continue
            targets=by_location.get((t+1,(a+dp[t,a,r])%p.shape[1]),[])
            if targets:
                expected[t,a,r]=min(abs(r+proposal-x) for x in targets)
    mu=membership(p,v,1,"rational").astype(np.float32)
    valid_motion=arrays["incoming"]>=0
    out=[]
    for name,mask in (("positive",v&(p>0)),("M2B",support["B"]),("M2A1",support["A"])):
        index=np.full(p.shape,-1,np.int32)
        index[mask]=np.arange(mask.sum())
        for key,method in METHODS.items():
            for level in (.2,.5,.8):
                field=arrays["collective"] if method==3 else arrays["best"]
                w=np.nan_to_num(np.roll(field,-1,axis=0),nan=0)
                labels,n=lattice_labels(index,mu,p,dp,dr,w,segment,steps,level,method,EMPTY)
                dense=np.zeros(p.shape,np.int32)
                dense[mask]=labels+1
                # Report truth reach on full graph and within membership cuts separately.
                sets=[set(dense[points])-{0} for points in truth_events.values()]
                common=set()
                all_=set()
                for ids in sets:
                    common.update(ids&all_)
                    all_.update(ids)
                denominator=p[v&truth_voxels].sum(dtype=float)
                false=p[v&~truth_voxels].sum(dtype=float)
                out.append(dict(case=case,domain=name,method=key,level=level,edges=n,regions=len(np.unique(labels)),
                    missed=sum(not x for x in sets),fragmentation=sum(max(len(x)-1,0) for x in sets),
                    merges=len(common),noise_regions=len(np.unique(labels))-len(all_),
                    truth_retention=p[mask&truth_voxels].sum(dtype=float)/denominator if denominator else np.nan,
                    off_truth_retention=p[mask&~truth_voxels].sum(dtype=float)/false if false else np.nan,
                    observed_motion_truth_fraction=(mask&truth_voxels&valid_motion).sum()/max(1,(mask&truth_voxels).sum()),
                    expected_comparisons=len(expected), displacement_error=np.mean(list(expected.values())) if expected else np.nan,
                    seconds=perf_counter()-started))
    if case in ("weak coherent CME","strong isolated peak","diffuse positive bridge",
                "below ridge threshold","persistent tails","identical projected evidence"):
        from experiments.ret_tracking.region_direct_figures import render_synthetic
        render_synthetic(folder/(case.replace(" ","_")+".png"),p,support,mu,arrays)
    return out
