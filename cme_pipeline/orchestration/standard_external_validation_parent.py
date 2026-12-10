"""Stage 09 multi-catalog validation of immutable Stage 08 products."""
from __future__ import annotations
import json
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

from cme_pipeline.core.run_layout import prepare_stage_run, check_stage_destination
from cme_pipeline.core.run_layout import initialize_run, complete_stage, _hash_file
from cme_pipeline.orchestration.standard_runner import _revision, _context, _params, _stage_outputs
from cme_pipeline.orchestration.standard_seeds_validation_parent import resolve_catalog_parent
from cme_pipeline.stages.validation.external_reference_acquisition import acquisition_settings, prepare

from cme_pipeline.stages.validation.reference_paths import KEYS, references
from cme_pipeline.stages.validation.external_evaluation import evaluate

NAMES = ("SEEDS", "CACTus", "MVCC")
OPTIONS = {"method", "catalogs", "visualization", "seeds_frames_csv",
           "cactus_events_csv", "mvcc_frames_csv", "mvcc_events_csv",
           "max_time_delta_sec", "min_mean_iou", "min_common_frames",
           "cactus_min_iou", "mvcc_max_time_delta_sec", "mvcc_min_mean_iou", "acquisition", "mvcc_assume_ht_rsun_deg", "global_frames", "global_profiles", "event_time_pa"}
MATCH_COLUMNS = ["catalog", "catalog_event_id", "event_id", "angular_iou", "metric"]


def parameters(config):
    settings = _params(config, "validation")
    if set(settings) - OPTIONS:
        raise ValueError(f"Unknown validation settings: {sorted(set(settings)-OPTIONS)}")
    acquisition_settings(settings)
    from cme_pipeline.stages.validation.standard_global_validation import settings_for
    settings_for(settings)
    from cme_pipeline.stages.validation.standard_profile_validation import profile_settings
    profile_settings(settings)
    from cme_pipeline.stages.validation.standard_time_pa_validation import time_pa_settings
    time_pa_settings(settings)
    if not isinstance(settings.get("mvcc_assume_ht_rsun_deg",False),bool):
        raise ValueError("mvcc_assume_ht_rsun_deg must be boolean")
    catalogs = settings.get("catalogs")
    if not isinstance(catalogs, (list,tuple)) or not catalogs or any(x not in NAMES for x in catalogs) or len(set(catalogs)) != len(catalogs):
        raise ValueError("Specify unique validation.catalogs from SEEDS, CACTus, MVCC")
    date = str(config.data["experiment"]["date"])
    datetime.strptime(date,"%Y%m%d")
    common = settings.get("min_common_frames",1)
    if isinstance(common,bool) or not isinstance(common,int) or common<1:
        raise ValueError("Invalid min_common_frames")
    for key, default, low, high in (
        ("max_time_delta_sec",900,0,None), ("min_mean_iou",.1,0,1),
        ("cactus_min_iou",0,0,1), ("mvcc_max_time_delta_sec",60,0,None),
        ("mvcc_min_mean_iou",.1,0,1)):
        x=float(settings.get(key,default))
        if not math.isfinite(x) or x<low or (high is not None and x>high) or (key in ("min_mean_iou","mvcc_min_mean_iou") and x==0):
            raise ValueError(f"Invalid {key}")
    return settings, catalogs, date


def execute_external(config, *, input_run, until, run_dir,
                         visualize=None, unified=False):
    if until!="validation":
        raise ValueError("Catalog input supports --until validation only")
    mode=config.vis_mode("validation",visualize)
    settings,catalogs,date=parameters(config)
    output = check_stage_destination(
        run_dir, "validation", unified=unified
    )
    profile_enabled=settings.get('global_profiles') is not None
    if profile_enabled:
        parent,meta,seg_root,frames_file,events,frames,observations,seg=resolve_catalog_parent(
            config,input_run,include_observations=True,include_segmentation=True)
    else:
        parent,meta,seg_root,frames_file,events,frames,observations=resolve_catalog_parent(
            config,input_run,include_observations=True)
    results={}
    reports={}
    combined=[]
    sources={}
    global_paths={}
    for name in catalogs:
        effective,acquisition=prepare(name,date,settings)
        paths,reason=references(effective,name,date)
        if acquisition["status"] in ("SOURCE_UNAVAILABLE","ACQUISITION_FAILED"):
            paths=None
            reason=acquisition["reason"]
        if paths is None:
            reports[name]={"status":("ACQUISITION_FAILED" if acquisition["status"]=="ACQUISITION_FAILED" else "REFERENCE_UNAVAILABLE"),"reason":reason,
                           "acquisition":acquisition,
                           "matched_events":None,"mean_matched_angular_iou":None}
            continue
        if name == "MVCC":
            provenance = paths["mvcc_frames_csv"].with_name("provenance.json")
            if provenance.is_file():
                repair = json.loads(provenance.read_text())
                if repair.get("repair_policy") == "verified_2011_source_anomalies_v1":
                    raise ValueError("Audited MVCC repair cache requires continuous coverage-aware validation")
        global_paths[name]=paths
        sources[name]={key:{"path":str(p),"sha256":_hash_file(p)} for key,p in paths.items()}
        if name=="SEEDS" and pd.read_csv(paths["seeds_frames_csv"]).empty:
            reports[name]={"status":"NO_EVALUABLE_REFERENCE","matched_events":0,
                           "mean_matched_angular_iou":None,"references":sources[name],
                           "acquisition":acquisition}
            continue
        tables,unified,report=evaluate(name,paths,settings,date,frames_file,frames,observations)
        report["acquisition"]=acquisition
        report["references"]=sources[name]
        results[name]=tables
        reports[name]=report
        combined.append(unified)
    global_result=None
    if settings.get("global_frames") is not None:
        from cme_pipeline.stages.validation.standard_global_validation import evaluate_global
        global_result=evaluate_global(pd.read_csv(frames_file),observations,global_paths,date,settings)
    profile_result=None
    if profile_enabled:
        from cme_pipeline.stages.validation.standard_profile_validation import evaluate_profiles
        profile_result=evaluate_profiles(seg,global_result[0],global_paths.get('MVCC'),settings,float(config.data['catalog']['rsun_px']))
        if profile_result[1]['sources']:
            sources['MVCC'].update(profile_result[1]['sources'])
    time_result=None
    if settings.get('event_time_pa') is not None:
        from cme_pipeline.stages.validation.standard_time_pa_validation import evaluate_time_pa
        time_result=evaluate_time_pa(pd.read_csv(frames_file),global_paths,date,settings)
        if time_result[3]['sources']:
            sources['Gottingen']=time_result[3]['sources']
    # No scientific output is written before all available references validate.
    prepare_stage_run(output, "validation", config.data,_revision(),{
        "mode":"explicit_input_run","input_run":str(parent),"input_stage":"catalog",
        "segmentation_ancestor":str(seg_root),"catalog_outputs":meta["outputs"],
        "external_references":sources,"upstream_recomputed":False}, unified=unified)
    ctx=_context(output,"validation")
    outputs={}
    if "MVCC" in results:
        obs_path=ctx.tables_dir/"observation_manifest.csv"
        observations.to_csv(obs_path,index=False)
        outputs["observation_manifest"]=obs_path
    for name,tables in results.items():
        folder=ctx.tables_dir/name.lower()
        folder.mkdir(parents=True,exist_ok=False)
        for label,table in tables.items():
            path=folder/(label+".csv")
            table.to_csv(path,index=False)
            outputs[name.lower()+"_"+label]=path
        path=folder/"summary.json"
        path.write_text(json.dumps(reports[name],indent=2,allow_nan=False)+"\n")
        outputs[name.lower()+"_summary"]=path
    merged=pd.concat(combined,ignore_index=True) if combined else pd.DataFrame(columns=MATCH_COLUMNS)
    match_path=ctx.tables_dir/"catalog_matches.csv"
    merged.to_csv(match_path,index=False)
    summary_path=ctx.run_dir/"summary.json"
    summary={"date":date,"input_catalog_run":str(parent),"upstream_recomputed":False,
             "catalogs":reports,"note":"Independent catalog metrics; no pooled mean. Unavailable is not zero."}
    if global_result is not None:
        table,report=global_result
        path=ctx.tables_dir/"global_frame_scores.csv"
        table.to_csv(path,index=False)
        outputs["global_frame_scores"]=path
        summary["global_frames"]=report
    if profile_result is not None:
        table,report=profile_result
        path=ctx.tables_dir/'global_profile_scores.csv'
        table.to_csv(path,index=False)
        outputs['global_profile_scores']=path
        summary['global_profiles']=report
    if time_result is not None:
        for name,table in zip(('event_time_pa_summary','event_time_pa_pairs','gottingen_input_audit'),time_result[:3]):
            path=ctx.tables_dir/(name+'.csv')
            table.to_csv(path,index=False)
            outputs[name]=path
        summary['event_time_pa']=time_result[3]
    summary_path.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    outputs.update(catalog_matches=match_path,evaluation_metrics=summary_path)
    if mode!="off":
        from cme_pipeline.diagnostics.external_validation_visualization import render
        outputs.update(render(config,seg_root,observations,results,reports,sources,frames_file,
                              output/"09_validation/visualizations",mode))
        if global_result is not None or time_result is not None:
            from cme_pipeline.diagnostics.standard_global_report import render_global
            outputs.update(render_global(config,seg_root,observations,pd.read_csv(frames_file),global_paths,global_result,profile_result,time_result,output/"09_validation/visualizations/global",mode))
    complete_stage(output,"validation",{"parent_run":str(parent),
        "height_time":meta["outputs"]["height_time"]["path"]},
        _stage_outputs(output,outputs),"external_catalogs:independent_angular_iou",settings)
    return output
