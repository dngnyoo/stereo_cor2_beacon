"""Compare frozen I0/I1/I3 ownership with main A5b on shared Detection products."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter, process_time
import traceback

import numpy as np
import pandas as pd

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.context import PipelineContext
from cme_pipeline.core.stage import TrackingOutput
from cme_pipeline.live_tracking_input import load_live_tracking_input
from cme_pipeline.stages.association.v01_identity_association import IdentityAssociationStage
from cme_pipeline.stages.gates.pre_tracking_component_size import filter_small_components
from cme_pipeline.stages.gates.v01_birth_radius_gate import FamilyBirthRadiusGateStage
from cme_pipeline.stages.gates.v01_family_size_gate import FamilySizeGateStage
from cme_pipeline.stages.recovery.v02_apply_after_gates import ApplyRecoveryAfterGatesStage
from cme_pipeline.stages.segmentation.cme_catalog import build_cme_catalog
from cme_pipeline.stages.segmentation.v01_island_first_segmentation import IslandFirstSegmentationStage
from cme_pipeline.stages.tracking.adapter import adapt_tracking_output
from cme_pipeline.stages.tracking.registry import get_tracking_stage
from cme_pipeline.utils.geometry import minimal_circular_enclosing_arc
from experiments.ret_tracking.run_d2i_patch_ownership import DETECTION, OUT as D2I, ROOT
from experiments.ret_tracking.run_d2g_real_data_diagnostic import load_st0_volume

MAIN = ROOT.parent/"stereo_cor2_clean"
OUT = D2I.parent/"ret_e1_pipeline_catalog_validation"
METHODS={"B0":"a5b","B1":"I0","B2":"I1","B3":"I3"}
BASE_PARAMS=dict(max_missed_frames=1,terminate_on_qc=True,outward_gate_enabled=True,outward_gate_tolerance_px=4.)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def cfg_for(day,directory):
    cfg=PipelineConfig()
    cfg.repo_root=str(ROOT)
    cfg.output_base_dir=str(directory.parent)
    cfg.run_name=directory.name
    cfg.date_str=int(day)
    cfg.detection.method="d4"
    cfg.detection.denoiser="gaussian"
    cfg.tracking.method="a5b"
    cfg.tracking.parameters=BASE_PARAMS.copy()
    cfg.association.method="identity"
    cfg.birth_gate.max_birth_radius_px=30.
    cfg.size_gate.min_detected_patches=10
    cfg.size_gate.min_observed_pairs=3
    cfg.size_gate.size_qualified_persistence=True
    cfg.size_gate.consecutive_size_qualified=True
    cfg.recovery.method="signed_dynamic_pa"
    cfg.recovery.radial_window_px=13.35
    cfg.recovery.pa_margin_deg=5.
    cfg.recovery.gaussian_sigma=1.
    cfg.segmentation.method="island_first"
    cfg.segmentation.min_island_area_px=16
    cfg.segmentation.max_hole_fill_px=16
    cfg.segmentation.occulter_r_min_px=22.
    cfg.segmentation.fov_r_max_px=122.5
    return cfg


def adapt_ret(det, owners, states, method):
    if owners.shape!=det.patch_activation_grid4.shape or np.any((owners>0)&~det.patch_activation_grid4):
        raise ValueError("RET owner outside original detected patch grid")
    rows=[]
    for rec in states.itertuples():
        expected=det.frame_cache[rec.frame]
        if int(expected["pair_idx"])!=rec.pair or pd.Timestamp(expected["timestamp"])!=pd.Timestamp(rec.timestamp):
            raise ValueError("RET archive pair or timestamp differs from detector")
        mask=owners[rec.frame]==rec.track_id
        if mask.any() and not rec.observed:
            raise ValueError("Predicted owner")
        radii=det.geometry.patch_rad[mask]
        pa=det.geometry.patch_pa[mask]
        arc=minimal_circular_enclosing_arc(pa)
        front=float(radii.max()) if len(radii) else np.nan
        rows.append(dict(pair_index=rec.pair,timestamp=rec.timestamp,track_id=rec.track_id,
                         state="OBSERVED" if rec.observed else "PREDICTED_ONLY",ret_state=rec.state,
                         central_pa=rec.cpa_d2_deg,tracked_cpa=rec.cpa_d2_deg,pa_min=arc["arc_start"],
                         pa_max=arc["arc_end"],radial_front=front,front_radius=front,
                         r_min=float(radii.min()) if len(radii) else np.nan,num_patches=int(mask.sum()),
                         leading_front_state="OBSERVED" if len(radii) else "UNAVAILABLE",
                         ret_velocity_mode_kms=rec.v_score_kms))
    df=pd.DataFrame(rows)
    allowed={(r.frame,r.track_id) for r in states.itertuples() if r.observed}
    assert all((i,tid) in allowed for i,grid in enumerate(owners) for tid in np.unique(grid) if tid>0)
    result=TrackingOutput(manifest_df=det.manifest_df,track_states_df=df,
                          patch_component_labels=det.raw_component_labels,
                          patch_activation_grid4=det.patch_activation_grid4,frame_cache=det.frame_cache,
                          geometry=det.geometry,total_tracks=df.track_id.nunique(),
                          track_ownership_masks=owners,tracking_method=method,dataset_metadata=det.dataset_metadata)
    return adapt_tracking_output(result,max_birth_radius_px=30.)


def timed(times,name,fn):
    t,c=perf_counter(),process_time()
    result=fn()
    times[name]={"wall":perf_counter()-t,"cpu":process_time()-c}
    return result


def run(day,attempt):
    root=OUT/attempt/day
    root.mkdir(parents=True,exist_ok=False)
    det_dir=(ROOT/DETECTION[day]).resolve()
    meta=json.loads((det_dir/"detection_metadata.json").read_text())
    pre=Path(meta["input_dir"])
    provenance={str(p):digest(p) for p in (
        *[pre/name for name in ("01_rd_manifest.csv","north_up_RD_DNs_per_second.npy",
                                "north_up_pair_valid_masks.npy","target_wcs_header.txt")],
        *[det_dir/name for name in ("detection_metadata.json","frame_detection_summary.csv",
                                    "patch_state_p04.npy","patch_component_labels.npy")])}
    (root/"input_equivalence.json").write_text(json.dumps(provenance,indent=2))
    times={}
    det=timed(times,"shared_load",lambda:load_live_tracking_input(det_dir))
    target=det.manifest_df.warmup_or_eval.eq("EVALUATION").to_numpy()
    # Production recovery/catalog geometry. Match the archived standard configurations.
    det.geometry.occulter_inner_radius_px=16.326
    rsun=load_st0_volume(day)["rsun_px"]
    det.geometry.rsun_px=float(rsun)
    det.manifest_df.to_csv(root/"observation_manifest.csv",index=False)
    archive=pd.read_csv(D2I/"tables"/f"{day}_tracks.csv.gz")
    baseline=OUT/"external"/day
    daily=[]
    for b,method in METHODS.items():
        directory=root/b
        cfg=cfg_for(day,directory)
        ctx=PipelineContext(cfg)
        stage="tracking"
        mt={}
        try:
            if b=="B0":
                detected=filter_small_components(det,min_component_patches=8)
                tracked=timed(mt,"tracking",lambda:get_tracking_stage("a5b").run(detected,cfg,ctx))
                tracked=adapt_tracking_output(tracked,max_birth_radius_px=30.)
                ref_run={"20240503":"20240503_full_002","20240510":"20240510_full_001"}.get(day)
                if ref_run:
                    path=ROOT/"runs"/ref_run/"stage_runs/03_tracking/03_tracking/data/arrays/track_ownership_masks.npy"
                    (directory/"B0_archived_equivalence.json").write_text(json.dumps(dict(exact=bool(
                        np.array_equal(tracked.track_ownership_masks,np.load(path,mmap_mode="r"))),
                        reference=str(path))))
            else:
                owners=np.load(D2I/"arrays"/f"{day}_{method}_track_ownership_masks.npy",mmap_mode="r")
                tracked=timed(mt,"adapter",lambda:adapt_ret(det,owners,archive[archive.method.eq(method)],f"RET-{method}"))
            owners=tracked.track_ownership_masks
            assert not np.any((owners>0)&~det.patch_activation_grid4)
            np.save(directory/"owners.npy",owners)
            tracked.track_states_df.to_csv(directory/"track_states.csv",index=False)
            stage="gates"
            def gates():
                association=IdentityAssociationStage().run(tracked,cfg,ctx)
                birth=FamilyBirthRadiusGateStage().run(association,cfg,ctx)
                size=FamilySizeGateStage().run(birth,cfg,ctx)
                return association,birth,size
            association,birth,size=timed(mt,"gates",gates)
            size.size_gate_decisions_df.to_csv(directory/"gate_decisions.csv",index=False)
            family={f"rec_{fid}":np.isin(owners,association.family_members[fid]) for fid in size.admitted_family_ids}
            original=np.isin(owners,size.admitted_track_ids)
            sizes=dict(birth=len(birth.birth_gated_family_ids),admitted=len(size.admitted_family_ids),
                       pre_recovery=int(original[target].sum()))
            for recovery in ("OFF","ON"):
                stage=f"{recovery}:recovery"
                dest=directory/recovery
                rcfg=cfg_for(day,dest)
                rctx=PipelineContext(rcfg)
                rt={}
                try:
                    if recovery=="ON":
                        rec=timed(rt,"recovery",lambda:ApplyRecoveryAfterGatesStage().run(size,rcfg,rctx))
                    else:
                        # Existing RET integration uses the canonical post-recovery payload with unchanged owners.
                        rec=replace(size,recovered_patch_masks=original,family_recovered_patch_masks=family,
                                    total_recovered_patches=int(original.sum()))
                    np.save(dest/"recovery_union.npy",rec.recovered_patch_masks)
                    stage=f"{recovery}:segmentation"
                    segmented=timed(rt,"segmentation",lambda:IslandFirstSegmentationStage().run(rec,rcfg,rctx))
                    stage=f"{recovery}:catalog"
                    events,frames=timed(rt,"catalog",lambda:build_cme_catalog(segmented))
                    frames.to_csv(dest/"cme_frame_measurements.csv",index=False)
                    events.to_csv(dest/"cme_event_catalog.csv",index=False)
                    np.savez_compressed(dest/"segmentation_families.npz",**segmented.family_pixel_masks)
                    daily.append(dict(date=day,configuration=b,recovery=recovery,status="COMPLETED",stage=stage,
                        detected=int(det.patch_activation_grid4[target].sum()),assigned=int((owners[target]>0).sum()),
                        raw_tracks=int(tracked.total_tracks),**sizes,
                        recovered_new=int((rec.recovered_patch_masks[target]&~original[target]).sum()),
                        post_recovery=int(rec.recovered_patch_masks[target].sum()),
                        segmented_pixels=sum(int(mask[target].sum()) for mask in segmented.family_pixel_masks.values()),
                        events=len(events)))
                except Exception:
                    (dest/"failure.log").write_text(traceback.format_exc())
                    daily.append(dict(date=day,configuration=b,recovery=recovery,status="FAILED",stage=stage))
                mt[recovery]=rt
        except Exception:
            (directory/"failure.log").write_text(traceback.format_exc())
            daily.extend(dict(date=day,configuration=b,recovery=r,status="FAILED",stage=stage) for r in ("OFF","ON"))
        times[b]=mt
        print(day,b,[(r["recovery"],r["status"],r["stage"]) for r in daily if r["configuration"]==b],flush=True)
    pd.DataFrame(daily).to_csv(root/"daily_pipeline_summary.csv",index=False)
    (root/"runtime.json").write_text(json.dumps(dict(stages=times,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2))


if __name__=="__main__":
    import cme_pipeline
    if not Path(cme_pipeline.__file__).resolve().is_relative_to(MAIN):
        raise SystemExit("Put the protected main first in PYTHONPATH")
    p=argparse.ArgumentParser()
    p.add_argument("day",choices=list(DETECTION))
    p.add_argument("--attempt",required=True)
    args=p.parse_args()
    run(args.day,args.attempt)
