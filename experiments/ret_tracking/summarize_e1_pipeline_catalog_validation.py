"""Aggregate archived E1 variants without recomputing scientific stages."""
import argparse
import json
from pathlib import Path
import numpy as np

import pandas as pd

from experiments.ret_tracking.run_e1_pipeline_catalog_validation import METHODS, OUT, cfg_for, digest


def summarize(runs, summary_id):
    out = OUT/"tables"/summary_id
    out.mkdir(parents=True,exist_ok=False)
    combined = {}

    def append(name, frame):
        combined.setdefault(name, []).append(frame)

    for day, attempt in runs:
        root = OUT/attempt/day
        daily = pd.read_csv(root/"daily_pipeline_summary.csv",dtype={"date":str})
        append("daily_pipeline_summary",daily)
        off = daily[daily.recovery.eq("OFF")]
        append("tracking_summary",off[["date","configuration","detected","assigned","raw_tracks"]])
        append("recovery_summary",daily[["date","configuration","recovery","pre_recovery","post_recovery","recovered_new"]])
        append("segmentation_summary",daily[["date","configuration","recovery","segmented_pixels","events"]])
        manifest = json.loads((root/"input_equivalence.json").read_text())
        append("input_equivalence",pd.DataFrame([
            dict(date=day,path=path,sha256=sha,current_exact=digest(Path(path))==sha,
                 configurations="B0 B1 B2 B3",recovery="OFF ON") for path,sha in manifest.items()]))
        for name in ("external_catalog_availability","external_catalog_metrics","potential_many_to_many_matches",
                     "geometry_errors","kinematic_errors","global_catalog_metrics","aligned_front_kinematics"):
            append(name,pd.read_csv(root/f"{name}.csv",dtype={"date":str}))
        runtime=json.loads((root/"runtime.json").read_text())
        for row in daily.itertuples():
            if row.status!="COMPLETED":
                continue
            b,r=row.configuration,row.recovery
            meta=dict(date=day,configuration=b,recovery=r)
            dest=root/b/r
            cfg=cfg_for(day,dest)
            append("configuration_manifest",pd.DataFrame([dict(**meta,attempt=attempt,
                 tracking=METHODS[b],case="shared upstream frozen detection",
                 batch_size_gate=cfg.size_gate.min_detected_patches,
                 consecutive=cfg.size_gate.min_observed_pairs,max_birth_radius_px=cfg.birth_gate.max_birth_radius_px)]))
            events=pd.read_csv(dest/"cme_event_catalog.csv")
            append("generated_catalog_events",events.assign(**meta))
            matches=pd.read_csv(root/"geometry_errors.csv")
            append("event_matches",matches[matches.configuration.eq(b)&matches.recovery.eq(r)])
            gates=pd.read_csv(root/b/"gate_decisions.csv")
            if r=="OFF":
                append("gate_rejection_summary",gates.assign(date=day,configuration=b))
            inc=runtime["stages"][b]
            metrics={**{k:v for k,v in inc.items() if k not in ("OFF","ON")},**inc[r]}
            latest=dest/"validation/main_stage09/summary.json"
            val=json.loads(latest.read_text())["seconds"] if latest.exists() else np.nan
            append("runtime_summary",pd.DataFrame([dict(**meta,peak_rss_mib_process=runtime["peak_rss_mib"],
                 shared_load_wall=runtime["stages"]["shared_load"]["wall"],
                 incremental_wall=sum(v["wall"] for v in metrics.values()),
                 incremental_cpu=sum(v["cpu"] for v in metrics.values()),stage09_wall=val,
                 result_bytes=sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()),
                 **{f"{k}_{unit}":value for k,v in metrics.items() for unit,value in v.items()})]))
    combined["fragmentation_summary"]=[
        f[["date","configuration","recovery","catalog","fragmented","merged","candidate_fragments_mean",
           "matched_reference_fragments_mean"]] for f in combined["external_catalog_metrics"]]
    for name, frames in combined.items():
        pd.concat(frames,ignore_index=True).to_csv(out/f"{name}.csv",index=False)
    metrics = pd.concat(combined["external_catalog_metrics"],ignore_index=True)
    pool = (metrics[metrics.status.eq("COMPLETED")]
            .groupby(["catalog","configuration","recovery"],as_index=False)
            [["matches","evaluable_reference","considered_predictions"]].sum())
    denominator = pool.evaluable_reference+pool.considered_predictions
    pool["f1"] = 2*pool.matches/denominator.where(denominator>0)
    pool.to_csv(out/"pooled_catalog_metrics.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--summary-id",required=True)
    p.add_argument("run",nargs="+",help="DATE:ATTEMPT")
    args=p.parse_args()
    summarize([value.split(":",1) for value in args.run],args.summary_id)
