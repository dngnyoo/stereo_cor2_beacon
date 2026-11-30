"""Freeze local catalog references and run the main Stage 09 evaluators."""
import argparse
import json
from pathlib import Path
import shutil
from time import perf_counter
import traceback

import numpy as np
import pandas as pd

from cme_pipeline.standard_external_validation_parent import evaluate
from scripts.validate_seeds import _read_detection_frames, _read_seeds
from experiments.ret_tracking.run_e1_pipeline_catalog_validation import MAIN, OUT, digest

CATALOG = MAIN.parent/"stereo_cor2_catalog/data/catalogs"
SETTINGS=dict(max_time_delta_sec=900,min_mean_iou=.1,min_common_frames=1,cactus_min_iou=0,
              mvcc_max_time_delta_sec=60,mvcc_min_mean_iou=.1)


def freeze(day):
    dest=OUT/"external"/day
    dest.mkdir(parents=True,exist_ok=True)
    sources={
        "seeds_frames_csv":MAIN/"data/catalogs/seeds"/day/"seeds_frames.csv",
        "cactus_events_csv":CATALOG/"cactus/normalized"/day/"cactus_events.csv",
    }
    if day=="20101212":
        for name in ("frames","events"):
            sources[f"mvcc_{name}_csv"]=CATALOG/"mvcc/normalized"/day/f"mvcc_{name}.csv"
    supplements={
        "seeds_events": MAIN/"data/catalogs/seeds"/day/"seeds_events.csv",
        "seeds_source": MAIN/"data/catalogs/seeds/details"/day/"details_provenance.json",
        "cactus_source":CATALOG/"cactus/raw"/day[:4]/day[4:6]/"source_provenance.json",
        "cactus_normalization":CATALOG/"cactus/normalized"/day/"source_provenance.json",
    }
    if day=="20101212":
        supplements["mvcc_source"]=CATALOG/"mvcc/normalized"/day/"provenance.json"
    provenance=[]
    paths={}
    for key,src in {**sources,**supplements}.items():
        if not src.is_file():
            provenance.append(dict(key=key,source=str(src),status="UNAVAILABLE"))
            continue
        filename=dest/f"{key}{src.suffix}"
        if not filename.exists():
            shutil.copyfile(src,filename)
        sha=digest(filename)
        assert sha==digest(src),key
        if key in sources:
            paths[key]=filename
        provenance.append(dict(key=key,source=str(src),snapshot=str(filename),status="AVAILABLE",sha256=sha))
    (dest/"provenance.json").write_text(json.dumps(provenance,indent=2))
    return paths,dest


def compare(day,attempt):
    root=OUT/attempt/day
    paths,external=freeze(day)
    obs=pd.read_csv(root/"observation_manifest.csv")
    avail=obs[obs.usable_detection & obs.warmup_or_eval.eq("EVALUATION")]
    times=pd.to_datetime(avail.end_time,utc=True)
    outputs=[]
    matrices=[]
    geometry=[]
    kinematics=[]
    avail_rows=[]
    for name,keys in {"SEEDS":["seeds_frames_csv"],"CACTus":["cactus_events_csv"],
                     "MVCC":["mvcc_frames_csv","mvcc_events_csv"]}.items():
        ready=all(k in paths for k in keys)
        avail_rows.append(dict(date=day,catalog=name,status="AVAILABLE" if ready else "UNAVAILABLE",
                               reason="" if ready else ("Outside published coverage" if name=="MVCC" and day!="20101212"
                                                         else "Missing frozen reference")))
    for row in pd.read_csv(root/"daily_pipeline_summary.csv").itertuples():
        dest=root/row.configuration/row.recovery
        for cat,keys in {"SEEDS":["seeds_frames_csv"],"CACTus":["cactus_events_csv"],
                        "MVCC":["mvcc_frames_csv","mvcc_events_csv"]}.items():
            meta=dict(date=day,configuration=row.configuration,recovery=row.recovery,catalog=cat)
            if row.status!="COMPLETED" or not all(k in paths for k in keys):
                outputs.append(dict(**meta,status="UNAVAILABLE" if row.status=="COMPLETED" else "PIPELINE_FAILED"))
                continue
            folder=dest/"validation"/cat
            folder.mkdir(parents=True,exist_ok=True)
            started=perf_counter()
            try:
                framefile=dest/"cme_frame_measurements.csv"
                frames=_read_detection_frames(framefile)
                evt=pd.read_csv(dest/"cme_event_catalog.csv").set_index("event_id")
                selected={key:paths[key] for key in keys}
                n_available=None
                if cat=="SEEDS":
                    ref=_read_seeds(paths[keys[0]])
                    use=ref.timestamp_utc.map(lambda ts:bool(((times-ts).abs().dt.total_seconds()<=900).any()))
                    filtered=ref.assign(seeds_timestamp=ref.timestamp_utc,is_evaluable=use)
                    file=external/"seeds_observation_aligned.csv"
                    filtered.to_csv(file,index=False)
                    selected[keys[0]]=file
                    geom=ref[use].groupby("parent_event_id").agg(cpa=("seeds_bpa","first"),
                                                               width=("seeds_width","median"),
                                                               observed=("timestamp_utc","min"))
                elif cat=="CACTus":
                    ref=pd.read_csv(paths[keys[0]])
                    start=pd.to_datetime(ref.onset_utc,utc=True)
                    end=start+pd.to_timedelta(ref.liftoff_duration_hours,unit="h")
                    n_available=sum(bool(((times>=a)&(times<=b)).any()) for a,b in zip(start,end))
                    geom=ref.set_index("catalog_event_id").rename(columns={"cpa_deg":"cpa","angular_width_deg":"width"})
                else:
                    ref=pd.read_csv(paths[keys[0]])
                    geom=ref.groupby("catalog_event_id").agg(cpa=("cpa_deg","first"),width=("angular_width_deg","median"),
                                                            observed=("timestamp_utc","min"))
                tables,matches,summary=evaluate(cat,selected,SETTINGS,day,framefile,frames,avail)
                for label,table in tables.items():
                    table.to_csv(folder/f"{label}.csv",index=False)
                (folder/"summary.json").write_text(json.dumps(summary,indent=2,default=str))
                pairs=tables["event_pair_scores"]
                if cat=="SEEDS":
                    cand=pairs[pairs.eligible_match].rename(columns={"seeds_event_id":"catalog_event_id",
                        "detected_event_id":"event_id","mean_angular_iou":"angular_iou"})
                    denom,n_pred=summary["seeds_evaluable_events"],summary["detected_events_in_evaluation_window"]
                elif cat=="CACTus":
                    cand=pairs[pairs.angular_iou>0]
                    denom,n_pred=n_available,summary["detected_events"]
                else:
                    cand=pairs[pairs.mean_angular_iou>=.1].rename(columns={"mean_angular_iou":"angular_iou"})
                    denom,n_pred=summary["evaluable_events"],summary["detected_events_in_evaluation_window"]
                count=len(matches)
                c_ref=cand.groupby("catalog_event_id").size()
                c_pred=cand.groupby("event_id").size()
                output=dict(**meta,status="COMPLETED",evaluable_reference=denom,generated=len(evt),
                            considered_predictions=n_pred,matches=count,unmatched_reference=denom-count,
                            unmatched_predictions=n_pred-count,recall=count/denom if denom else np.nan,
                            precision=count/n_pred if n_pred else np.nan,
                            f1=2*count/(denom+n_pred) if denom+n_pred else np.nan,
                            mean_iou=summary["mean_matched_angular_iou"],fragmented=int((c_ref>1).sum()),
                            merged=int((c_pred>1).sum()),candidate_fragments_mean=float(c_ref.mean()),
                            matched_reference_fragments_mean=float(c_ref.reindex(matches.catalog_event_id).mean()),
                            match_seconds=perf_counter()-started)
                outputs.append(output)
                for c in cand.itertuples():
                    matrices.append(dict(**meta,reference_id=c.catalog_event_id,event_id=c.event_id,iou=c.angular_iou))
                for match in matches.itertuples():
                    event=evt.loc[match.event_id]
                    gr=geom.loc[match.catalog_event_id]
                    cpa=(float(event.cpa_deg)-float(gr.cpa)+180)%360-180
                    geometry.append(dict(**meta,reference_id=match.catalog_event_id,event_id=match.event_id,
                                         cpa_error=cpa,width_error=event.angular_width_deg-gr.width,
                                         angular_iou=match.angular_iou,
                                         onset_diff_min=((pd.Timestamp(event.first_observed_time)-pd.Timestamp(gr.observed)).total_seconds()/60
                                                         if cat in ("SEEDS","MVCC") else np.nan),
                                         predicted_duration_min=event.duration_min))
                    speed=event.plane_of_sky_speed_km_s
                    reference_speed=np.nan
                    if cat=="SEEDS":
                        source=pd.read_csv(external/"seeds_events.csv")
                        val=source.loc[source.event_id.eq(match.catalog_event_id),"SPEED"]
                        if len(val): reference_speed=float(val.iloc[0])
                    elif cat=="CACTus":
                        reference_speed=float(gr.median_speed_km_s)
                    kinematics.append(dict(**meta,reference_id=match.catalog_event_id,event_id=match.event_id,
                                           predicted_front_speed=speed,speed_quality=event.speed_quality,
                                           catalog_reported_speed=reference_speed,
                                           compatible_for_numeric_error=False))
            except Exception:
                (folder/"failure.log").write_text(traceback.format_exc())
                outputs.append(dict(**meta,status="VALIDATION_FAILED"))
    for label,values in (("external_catalog_metrics",outputs),("potential_many_to_many_matches",matrices),
                         ("geometry_errors",geometry),("kinematic_errors",kinematics),
                         ("external_catalog_availability",avail_rows)):
        pd.DataFrame(values).to_csv(root/f"{label}.csv",index=False)
    print(day,pd.DataFrame(outputs).groupby(["catalog","status"]).size().to_dict(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("day")
    p.add_argument("--attempt",required=True)
    args=p.parse_args()
    compare(args.day,args.attempt)
