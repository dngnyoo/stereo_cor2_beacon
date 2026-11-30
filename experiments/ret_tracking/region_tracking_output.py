"""D13 identity replay and lossless spatial output adapter."""
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d9_spatiotemporal_ridges as d9
from experiments.ret_tracking.region_connectivity import causal, extend_extent, scatter
from experiments.ret_tracking.region_fuzzy_policy import load,archived_graph,labels_at,stats,write,PRIMARY
from experiments.ret_tracking.st1_velocity_aligned_engine import px_per_sec_to_kms
from experiments.ret_tracking.region_velocity_audit import D13
from experiments.ret_tracking.run_d10_motion_evidence import DAYS
from experiments.ret_tracking.d10_motion_masks import confirmation

OUT=d9.OUT.parent/"ret_d13_end_to_end_tracking"
D16=d9.OUT.parent/"ret_d16_region_merge_split"/"v03"
LEVELS={"D13-L":.3,"D13-M":.5,"D13-H":.8}
MODES=("retrospective","causal")
E1=d9.OUT.parent/"ret_e1_pipeline_catalog_validation"
A5B=dict(zip(DAYS,("pilot01","matrix01","matrix02")))


def configure(root):
    from experiments.ret_tracking.region_experiment import sha
    src=Path(__file__).parent
    paths=[src/k for k in ("region_experiment.py","region_tracking_output.py","region_tracking_figures.py")]
    paths.extend((D16/"artifacts.sha256",D13/"artifacts.sha256",D16/"configuration.json"))
    main=src.parents[2]/"stereo_cor2_clean"
    paths.extend(main/k for k in ("cme_pipeline/stages/segmentation/visualization.py","cme_pipeline/tracking_comparison.py"))
    for day in DAYS:
        paths.extend((d9.BASE/day/"evidence_volume.npz",D13/day/"membership.npz",D13/day/"causal_edge_affinities.npz"))
    cfg=dict(source=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        checkpoint=subprocess.check_output(["git","rev-parse","ret-d16-verified^{}"],text=True).strip(),
        levels=LEVELS,affinity=PRIMARY,modes=MODES,
        patch_adapter="Nearest polar cell at a valid north-up pixel center. Patch gets ID only when all positive owned pixels agree and no basin-conflict pixel intersects it.",
        hashes={str(k):sha(k) for k in paths})
    (root/"configuration.json").write_text(json.dumps(cfg,indent=2)+"\n")


def inverse_raster(radius,sx,sy):
    y,x=np.indices((256,256),dtype=float)
    dx=x-sx
    dy=y-sy
    pa=np.floor((np.degrees(np.arctan2(-dx,dy))%360)+.5).astype(int)%360
    r=np.hypot(dx,dy)
    boundaries=(radius[:-1]+radius[1:])/2
    radial=np.searchsorted(boundaries,r)
    in_range=(r>=radius[0]-(radius[1]-radius[0])/2)&(r<=radius[-1]+(radius[-1]-radius[-2])/2)
    return pa,radial,in_range


def basin_adapter(core,basin):
    wide,clashes=extend_extent(core,basin)
    conflict=np.zeros_like(basin,bool)
    for t,pa,first,last,ids,n in clashes:
        conflict[t,pa,first:last+1]=core[t,pa,first:last+1]==0
    return wide,conflict,clashes


def patch_frame(geometry,conflict,detected,valid):
    """Exclusive detected-P04 output. Mixed support is kept as an audit status."""
    out=np.zeros_like(detected,np.int32)
    audit=[]
    for y,x in zip(*np.nonzero(detected)):
        region=geometry[y*4:y*4+4,x*4:x*4+4]
        c=conflict[y*4:y*4+4,x*4:x*4+4]
        ok=valid[y*4:y*4+4,x*4:x*4+4]
        ids,counts=np.unique(region[ok&(region>0)],return_counts=True)
        mixed=len(ids)>1 or c[ok].any()
        owner=int(ids[0]) if len(ids)==1 and not mixed else 0
        out[y,x]=owner
        status="ambiguity" if mixed else "assigned" if owner else "no support"
        audit.append(dict(patch_id=int(64*y+x),patch_row=int(y),patch_col=int(x),track=owner,
            valid_pixels=int(ok.sum()),candidate_ids=ids.tolist(),pixels_per_candidate=counts.tolist(),
            basin_conflict_pixels=int(c[ok].sum()),status=status))
    return out,audit


def arc(pa):
    pa=np.unique(pa)
    gap=np.diff(np.r_[pa,pa[0]+360])
    j=int(gap.argmax())
    return int(pa[(j+1)%len(pa)]),int(pa[j]),int(360-gap[j])


def measure(track,core,wide,p,r,patch,ambiguous,candidate_patches,valid,ns,pair,rsun,previous):
    z=np.where(core==track)
    a,b=z
    if not len(a):
        return None
    mass=p[z]
    start,end,width=arc(a)
    ang=np.radians(a)
    x,y=np.dot(mass,np.cos(ang)),np.dot(mass,np.sin(ang))
    cpa=np.degrees(np.arctan2(y,x))%360 if np.hypot(x,y)>1e-10 else np.nan
    radial_mass=np.bincount(b,weights=mass,minlength=len(r))
    cumul=np.cumsum(radial_mass)
    quantiles=r[np.searchsorted(cumul,cumul[-1]*np.array([.1,.5,.9]))]
    leading=int(b.max())
    candidates=a[b==leading]
    front_pa=int(candidates[0] if np.isnan(cpa) else candidates[np.argmin(abs((candidates-cpa+180)%360-180))])
    outer=len(r)-1-valid[a,::-1].argmax(axis=1)
    rad=float(r[leading])
    speed=np.nan
    if previous is not None and pair==previous[0]+1:
        speed=float(px_per_sec_to_kms((rad-previous[2])/((ns-previous[1])/1e9),rsun))
    return dict(track=track,core_voxels=len(a),hybrid_voxels=int((wide==track).sum()),core_mass=mass.sum(dtype=float),
        hybrid_mass=p[wide==track].sum(dtype=float),patches=int((patch==track).sum()),candidate_patches=candidate_patches,
        ambiguous_patches=ambiguous,occupied_pa=np.unique(a).tolist(),cpa=cpa,left_pa=start,right_pa=end,width_deg=width,
        min_radius_px=r[b.min()],max_radius_px=rad,p10_px=quantiles[0],p50_px=quantiles[1],p90_px=quantiles[2],
        front_pa=front_pa,front_radius_rsun=rad/rsun,fov_boundary_voxels=int((b==outer).sum()),
        adjacent_observed_front_speed_kms=speed)


def a5b_reference(day,data):
    from experiments.ret_tracking.region_experiment import sha
    root=E1/A5B[day]/day
    source=root/"B0"/"owners.npy"
    if not source.exists():
        return None,None
    inputs=json.loads((root/"input_equivalence.json").read_text())
    actual=[data.pre/k for k in ("01_rd_manifest.csv","north_up_RD_DNs_per_second.npy","north_up_pair_valid_masks.npy","target_wcs_header.txt")]
    actual.extend(data.det_dir/k for k in ("patch_state_p04.npy","frame_detection_summary.csv","detection_metadata.json"))
    for path in actual:
        expect=inputs.get(str(path))
        if expect is None:
            match=[v for k,v in inputs.items() if Path(k).name==path.name]
            expect=match[0] if len(match)==1 else None
        if expect!=sha(path):
            return None,dict(comparison="unavailable",reason="input hashes disagree",file=str(path),source=str(source))
    a=np.load(source)
    if a.shape!=data.states.shape or ((a>0)&(data.states!=1)).any():
        return None,dict(comparison="unavailable",reason="owner grid parity failed",source=str(source))
    return a,dict(comparison="E1 B0 A5b, archived ownership before recovery",source=str(source),sha256=sha(source),matching_inputs=True)


def day_outputs(root,day):
    started=perf_counter()
    folder=root/day
    folder.mkdir()
    z,m,current,audit,paths=load(day)
    p,v,r,ns,pair=[z[k] for k in ("evidence","spatial_valid","radius_px","timestamp_ns","pair_index")]
    audit.to_csv(folder/"input_audit.csv",index=False)
    d=d9.Inputs(day)
    d.radius=r
    np.testing.assert_array_equal(d.times.to_numpy(dtype="datetime64[ns]"),ns.astype("datetime64[ns]"))
    rp,rb,grid=inverse_raster(r,d.geometry.sx,d.geometry.sy)
    rsun=float(json.loads((d9.BASE/"volume_metadata.json").read_text())["days"][day]["rsun_px"])
    compare,a5b=a5b_reference(day,d)
    (folder/"a5b_reference.json").write_text(json.dumps(a5b,indent=2)+"\n")
    parity=[]
    old_summary=pd.read_csv(D13/day/"threshold_sweep.csv")
    for k,timing in enumerate(MODES):
        g,w,_,local,radial,_=archived_graph(day,z,m[k,1],audit,paths,timing)
        w=w[PRIMARY]
        if k==0:
            with np.load(D13/day/"maximum_spanning_forests.npz") as f:
                forest=f[PRIMARY]
        last_frame=len(pair)-1
        for key,level in LEVELS.items():
            dest=folder/key/timing
            dest.mkdir(parents=True)
            if timing=="retrospective":
                labels=labels_at(g,forest,w,level)
                merges=[]
                expected=old_summary[(old_summary.method==PRIMARY)&np.isclose(old_summary.level,level)].components
                assert len(expected)==1 and len(np.unique(labels))==expected.iloc[0]
                if level in (.5,.8):
                    with np.load(D13/day/"membership.npz") as a:
                        np.testing.assert_array_equal(labels,a[f"hierarchy_{level:g}"])
                if day=="20101212" and level in (.5,.8):
                    frame=np.flatnonzero(pair==36)[0]
                    values=np.unique(labels[g.coords[:,0]==frame],return_counts=True)
                    np.testing.assert_array_equal(values,[[3,4] if level==.5 else [8,9],[288,30]])
            else:
                labels,merges=causal(g,g.links[np.isfinite(w)&(w>0)&(w>=level)])
                if level in (.5,.8):
                    with np.load(D13/day/"causal_snapshots.npz") as a:
                        np.testing.assert_array_equal(labels,a[f"published_{level:g}"])
            core=scatter(g,labels)
            hybrid,conflict,clashes=basin_adapter(core,m[k,4])
            assert np.array_equal(core[core>0],hybrid[core>0]) and not np.any((hybrid>0)&~m[k,4])
            parity.append(dict(configuration=key,mode=timing,level=level,ids=len(np.unique(labels)),passed=True,
                check="D13 sweep count and saved IDs where available" if k==0 else
                      "exact archived causal snapshot" if level in (.5,.8) else "original causal replay at requested new cut"))
            ccart=np.zeros((len(pair),256,256),np.int32)
            hcart=np.zeros_like(ccart)
            conflicts=np.zeros(ccart.shape,bool)
            pg=np.zeros(d.states.shape,np.int32)
            measures=[]
            patches=[]
            frames=[]
            seen={}
            histories={}
            ambiguity_patches=[]
            for t in range(len(pair)):
                val=(grid&d.valid[t]&v[t,rp,rb])
                ccart[t]=np.where(val,core[t,rp,rb],0)
                hcart[t]=np.where(val,hybrid[t,rp,rb],0)
                conflicts[t]=val&conflict[t,rp,rb]
                detected=d.states[t]==1
                uid,per_patch=patch_frame(hcart[t],conflicts[t],detected,d.valid[t])
                ps=np.zeros(uid.shape,bool)
                for item in per_patch:
                    item.update(frame=t,pair=pair[t],utc=d.times.iloc[t])
                    ps[item["patch_row"],item["patch_col"]]=item["status"]=="ambiguity"
                ambiguity_patches.append(ps)
                pg[t]=uid
                patches.extend(per_patch)
                ids=np.unique(core[t][core[t]>0])
                for track in ids:
                    row=measure(track,core[t],hybrid[t],p[t],r,uid,
                        sum(track in item["candidate_ids"] and item["status"]=="ambiguity" for item in per_patch),
                        sum(track in item["candidate_ids"] for item in per_patch),v[t],ns[t],pair[t],rsun,seen.get(track))
                    row.update(frame=t,pair=pair[t],utc=d.times.iloc[t])
                    histories.setdefault(int(track),[]).append(row)
                    measures.append(row)
                    seen[track]=(pair[t],ns[t],row["max_radius_px"])
                supported=m[k,4,t]
                frames.append(dict(frame=t,pair=pair[t],utc=d.times.iloc[t],qc=z["qc"][t],subset=d.subset(t),
                    gap=bool(audit.gap.iloc[t]),observation_available=bool(z["observation_available"][t]),
                    active=len(ids),provisional_ids=ids.tolist(),detected_patches=int(detected.sum()),assigned_patches=int((uid>0).sum()),
                    unassigned_patches=int((detected&(uid==0)).sum()),ambiguous_patches=int(ps.sum()),
                    core_mass=p[t][core[t]>0].sum(dtype=float),hybrid_mass=p[t][hybrid[t]>0].sum(dtype=float),
                    accepted_ret_mass=p[t][v[t]].sum(dtype=float) if audit.accepted.iloc[t] else 0.,
                    unassigned_ret_mass=p[t][v[t]&(hybrid[t]==0)].sum(dtype=float) if audit.accepted.iloc[t] else 0.,
                    unassigned_basin_mass=p[t][supported&(hybrid[t]==0)].sum(dtype=float),
                    basin_conflict_px=int(conflicts[t].sum()),conflicting_polar_voxels=int(conflict[t].sum())))
            # D10 causal confirmation denotes qualifying motion paths, not physical CME confirmation.
            aliases={b:a for _,a,b,_ in merges}
            identity=[]
            catalog=[]
            for track,history in sorted(histories.items()):
                ts=np.array([t["frame"] for t in history])
                first,last=history[0],history[-1]
                canon=track
                while canon in aliases:
                    canon=aliases[canon]
                motion=[]
                for _,pa,f,bins in paths:
                    j=confirmation(bins)
                    if core[f[j],pa,bins[j]]==track:
                        motion.append((pair[f[0]],pair[f[j]]))
                row=dict(track=track,canonical_alias=canon,first_support_pair=first["pair"],
                    first_support_utc=first["utc"],first_published_pair=first["pair"] if k else None,
                    first_motion_input_pair=min((a for a,b in motion),default=None),
                    motion_confirmation_pair=min((b for a,b in motion),default=None),
                    last_support_pair=last["pair"],last_support_utc=last["utc"],observations=len(ts),
                    duration_s=(ns[ts[-1]]-ns[ts[0]])/1e9,missing_inside=int((np.diff(ts)-1).sum()),
                    resumed_intervals=int((np.diff(ts)>1).sum()),core_mass=sum(i["core_mass"] for i in history),
                    hybrid_mass=sum(i["hybrid_mass"] for i in history),patch_instances=sum(i["patches"] for i in history),
                    last_fov_contacts=last["fov_boundary_voxels"],ends_at_archive_edge=ts[-1]==last_frame)
                catalog.append(row)
                identity.append(dict(track=track,canonical_alias=canon,first_published_pair=row["first_published_pair"],
                                     first_support_pair=row["first_support_pair"],last_support_pair=row["last_support_pair"]))
            for name,table in (("track_catalog",catalog),("track_measurements",measures),("identity_aliases",identity),
                    ("frame_summary",frames),("patch_ownership",patches)):
                write(dest,name,table)
            pd.DataFrame([(f,pair[f],a,b,k) for f,a,b,k in merges],
                         columns=["frame","pair","survivor","absorbed","edge_kind"]).to_csv(dest/"merge_events.csv",index=False)
            pd.DataFrame(clashes,columns=["frame","pa","first_bin","last_bin","track_candidates","withheld_bins"]).to_csv(dest/"basin_conflicts.csv",index=False)
            np.savez_compressed(dest/"ownership.npz",pair=pair,timestamp_ns=ns,core_polar=core,hybrid_polar=hybrid,
                conflict_polar=conflict,core_cartesian=ccart,hybrid_cartesian=hcart,conflict_cartesian=conflicts,
                unassigned_cartesian=d.valid&(hcart==0),detected_p04=d.states==1,patch_owners=pg,
                patch_ambiguity=np.asarray(ambiguity_patches))
    write(folder,"baseline_parity",parity)
    stats(folder,started)


def assemble_tracking(root):
    from experiments.ret_tracking.region_experiment import sha
    rows=[]
    summaries=[]
    resources=[]
    for day in DAYS:
        folder=root/day
        counts=len(pd.read_csv(folder/"input_audit.csv"))
        resources.append(json.loads((folder/"runtime.json").read_text()))
        for key in LEVELS:
            for timing in MODES:
                dest=folder/key/timing
                resources.append(json.loads((dest/"render_runtime.json").read_text()))
                rows.append(verify_bundle(dest,"tracking",counts,day,key,timing))
                frame=pd.read_csv(dest/"frame_summary.csv")
                catalog=pd.read_csv(dest/"track_catalog.csv")
                merge=pd.read_csv(dest/"merge_events.csv")
                included=frame.subset=="EVALUATION"
                summaries.append(dict(date=day,configuration=key,mode=timing,provisional_ids=len(catalog),
                    active_peak=frame.active.max(),frames_with_support=int((frame.active>0).sum()),
                    merge_events=len(merge),resumed_ids=int((catalog.resumed_intervals>0).sum()),
                    last_support_fov_ids=int((catalog.last_fov_contacts>0).sum()),
                    assigned_patches=int(frame.assigned_patches.sum()),detected_patches=int(frame.detected_patches.sum()),
                    evaluated_assigned=int(frame.loc[included,"assigned_patches"].sum()),
                    evaluated_detected=int(frame.loc[included,"detected_patches"].sum()),
                    ambiguity=int(frame.ambiguous_patches.sum()),unassigned=int(frame.unassigned_patches.sum()),
                    accepted_ret_mass=frame.accepted_ret_mass.sum(),unassigned_ret_mass=frame.unassigned_ret_mass.sum(),
                    withheld_basin_mass=frame.unassigned_basin_mass.sum(),core_mass=frame.core_mass.sum(),
                    hybrid_mass=frame.hybrid_mass.sum()))
        for k in (*MODES,"causal_retrospective","a5b"):
            dest=folder/"comparisons"/k
            if k=="a5b" and (dest/"unavailable.txt").exists():
                rows.append(dict(date=day,configuration=k,mode="comparison",status="unavailable"))
                continue
            resources.append(json.loads((dest/"runtime.json").read_text()))
            rows.append(verify_bundle(dest,"comparison",counts,day,k,"comparison"))
    write(root,"export_verification",rows)
    write(root,"benchmark_summary",summaries)
    (root/"runtime.json").write_text(json.dumps(dict(stages=len(resources),
       total_stage_seconds=sum(x["seconds"] for x in resources),peak_rss_mib=max(x["peak_rss_mib"] for x in resources)),indent=2)+"\n")
    with (root/"artifacts.sha256").open("x") as f:
        for p in sorted(x for x in root.rglob("*") if x.is_file() and x.name!="artifacts.sha256"):
            f.write(f"{sha(p)}  {p.relative_to(root)}\n")


def verify_bundle(dest,name,counts,day,key,timing):
    from zipfile import ZipFile
    from PIL import Image
    paths=sorted((dest/"frames").glob("Pair*.png"))
    assert len(paths)==counts
    with ZipFile(dest/f"{name}.zip") as z,Image.open(dest/f"{name}.gif") as g:
        assert len(z.namelist())==counts==g.n_frames and z.testzip() is None
        assert set(z.namelist())=={x.name for x in paths}
    return dict(date=day,configuration=key,mode=timing,frames=counts,status="verified")
