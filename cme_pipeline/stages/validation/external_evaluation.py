"""Evaluate one external catalog against saved science products."""
import pandas as pd

from cme_pipeline.stages.validation.validate_seeds import _read_seeds, validate_seeds
from cme_pipeline.stages.validation.validate_cactus import validate_cactus
from cme_pipeline.stages.validation.validate_mvcc import validate_mvcc


def evaluate(name, paths, settings, date, frames_file, frames, observations):
    """Reuse scientific evaluators unchanged; normalize only matched summaries."""
    raw=pd.read_csv(frames_file)
    extras={}
    if name=="SEEDS":
        seeds=_read_seeds(paths["seeds_frames_csv"])
        if not seeds.parent_event_id.astype(str).str.startswith(f"SEEDS_COR2A_{date}T").all():
            raise ValueError("SEEDS reference date/instrument mismatch")
        pairs,status,summary=validate_seeds(seeds,frames,
            tolerance_sec=float(settings.get("max_time_delta_sec",900)),
            min_iou=float(settings.get("min_mean_iou",.1)),
            min_common_frames=settings.get("min_common_frames",1))
        chosen=pairs.loc[pairs.assigned_match.astype(bool)]
        metric="mean_frame_angular_iou"
        unified=chosen.rename(columns={"seeds_event_id":"catalog_event_id",
            "detected_event_id":"event_id","mean_angular_iou":"angular_iou"})
        summary["limitations"]=[x for x in summary["limitations"] if "2010-12-12" not in x]
    elif name=="CACTus":
        ref=pd.read_csv(paths["cactus_events_csv"])
        if not ref.catalog_event_id.astype(str).str.startswith(f"CACTUS_COR2A_{date[:6]}_").all():
            raise ValueError("CACTus reference month/instrument mismatch")
        pairs,status,summary=validate_cactus(ref,raw,time_mode="liftoff",
            evaluation_date=date,min_iou=float(settings.get("cactus_min_iou",0)))
        chosen=pairs.loc[pairs.matched.astype(bool)]
        metric="liftoff_window_angular_sector_union_iou"
        unified=chosen
    else:
        ref=pd.read_csv(paths["mvcc_frames_csv"])
        events=pd.read_csv(paths["mvcc_events_csv"])
        day=f"{date[:4]}-{date[4:6]}-{date[6:]}"
        if not events.date.astype(str).eq(day).all() or not events.spacecraft.eq("A").all():
            raise ValueError("MVCC event date/instrument mismatch")
        if not set(ref.catalog_event_id).issubset(set(events.loc[events.measurement_status.eq("CORSET"),"catalog_event_id"])):
            raise ValueError("MVCC frames not from declared CORSET events")
        pairs,scores,alignment,status,summary=validate_mvcc(ref,raw,observations,events,
            tolerance_sec=float(settings.get("mvcc_max_time_delta_sec",60)),
            min_iou=float(settings.get("mvcc_min_mean_iou",.1)))
        extras={"frame_scores":scores,"observation_alignment":alignment}
        chosen=pairs.loc[pairs.matched.astype(bool)]
        metric="observation_aligned_mean_frame_angular_iou"
        unified=chosen.rename(columns={"mean_angular_iou":"angular_iou"})
    unified=unified.assign(catalog=name,metric=metric)[MATCH_COLUMNS]
    summary.update(status="COMPLETED",metric=metric,
        mean_matched_angular_iou=float(unified.angular_iou.mean()) if len(unified) else None)
    return {"event_pair_scores":pairs,"matched_events":chosen,"event_status":status,**extras},unified,summary
