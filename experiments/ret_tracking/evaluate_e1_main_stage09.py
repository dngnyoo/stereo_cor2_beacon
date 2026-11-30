"""Apply current main Stage 09 metrics to saved E1 predictions and frozen references."""
import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from time import perf_counter

import numpy as np
import pandas as pd

from cme_pipeline import standard_external_validation_parent as stage09
from cme_pipeline.live_tracking_input import load_live_tracking_input
from cme_pipeline.standard_global_validation import evaluate_global
from cme_pipeline.standard_profile_validation import evaluate_profiles
from cme_pipeline.standard_time_pa_validation import evaluate_time_pa
from scripts.validate_seeds import _read_detection_frames

from experiments.ret_tracking.evaluate_e1_catalogs import CATALOG, SETTINGS, compare, freeze
from experiments.ret_tracking.measure_e1_aligned_fronts import measure
from experiments.ret_tracking.run_e1_pipeline_catalog_validation import DETECTION, MAIN, OUT, ROOT, digest, load_st0_volume


def frozen_extra(source, dest):
    if not dest.exists():
        shutil.copyfile(source, dest)
    if digest(source) != digest(dest):
        raise ValueError(f"Reference hash mismatch for {dest}")
    return {"source": str(source), "snapshot": str(dest), "sha256": digest(dest)}


def run(day, attempt, revision):
    if not Path(stage09.__file__).resolve().is_relative_to(MAIN):
        raise RuntimeError("Stage 09 must resolve to protected main")
    compare(day, attempt)
    measure(OUT/attempt/day, day)
    paths, frozen = freeze(day)
    refs = {name: {key:value for key,value in paths.items() if key.startswith(name.lower())}
            for name in ("SEEDS", "CACTus", "MVCC")}
    refs = {name:files for name,files in refs.items() if files}
    provenance = {}
    settings = dict(SETTINGS, global_frames={}, event_time_pa={})
    if "MVCC" in refs:
        provenance["edges"] = frozen_extra(CATALOG/"mvcc/normalized"/day/"mvcc_leading_edges.csv",
                                           frozen/"mvcc_leading_edges.csv")
        provenance["gottingen"] = frozen_extra(MAIN/"data/catalogs/gottingen/gottingen_best_cmes_2007_2011.csv",
                                               frozen/"gottingen_best_cmes_2007_2011.csv")
        settings.update(global_profiles={}, mvcc_assume_ht_rsun_deg=True,
                        event_time_pa={"gottingen_csv":provenance["gottingen"]["snapshot"]})
        det = load_live_tracking_input(ROOT/DETECTION[day])
        rsun = float(load_st0_volume(day)["rsun_px"])
        track = SimpleNamespace(geometry=det.geometry, manifest_df=det.manifest_df, frame_cache=det.frame_cache)
        size = SimpleNamespace(birth_gate_output=SimpleNamespace(association_output=SimpleNamespace(tracking_output=track)))
    root = OUT/attempt/day
    manifest = pd.read_csv(root/"observation_manifest.csv")
    summary = []
    for row in pd.read_csv(root/"daily_pipeline_summary.csv").itertuples():
        if row.status != "COMPLETED":
            continue
        dest = root/row.configuration/row.recovery
        output = dest/"validation"/"main_stage09"
        output.mkdir(parents=True,exist_ok=False)
        raw = pd.read_csv(dest/"cme_frame_measurements.csv")
        started = perf_counter()
        global_rows, global_summary = evaluate_global(raw, manifest, refs, day, settings)
        time_summary, time_matches, audit, time_meta, _ = evaluate_time_pa(raw,refs,day,settings)
        global_rows.to_csv(output/"global_frame_scores.csv",index=False)
        time_summary.to_csv(output/"event_time_pa_summary.csv",index=False)
        time_matches.to_csv(output/"event_time_pa_pairs.csv",index=False)
        audit.to_csv(output/"gottingen_source_audit.csv",index=False)
        profile_meta = None
        if "MVCC" in refs:
            with np.load(dest/"segmentation_families.npz") as saved:
                union = np.zeros((len(manifest),256,256),bool)
                for key in saved.files:
                    union |= saved[key]
            seg = SimpleNamespace(size_gate_output=size, final_pixel_segmentation_union=union)
            profile,profile_meta = evaluate_profiles(seg,global_rows,refs["MVCC"],settings,rsun)
            profile.to_csv(output/"global_profile_scores.csv",index=False)
        (output/"summary.json").write_text(json.dumps(dict(main_revision=revision,module=str(stage09.__file__),
            global_frames=global_summary,event_time_pa=time_meta,profiles=profile_meta,
            extra_provenance=provenance,seconds=perf_counter()-started),indent=2))
        for entry in global_summary["results"]:
            summary.append(dict(date=day,configuration=row.configuration,recovery=row.recovery,**entry))
    pd.DataFrame(summary).to_csv(root/"global_catalog_metrics.csv",index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("day")
    p.add_argument("--attempt",required=True)
    p.add_argument("--main-revision",required=True)
    a = p.parse_args()
    run(a.day,a.attempt,a.main_revision)
