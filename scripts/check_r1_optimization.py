"""Run original and optimized R1 on the same verified frozen Gates input.
Compare all logical outputs exactly before using optimized recovery for science.
Separate process benchmarking is recommended for peak RSS.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from cme_pipeline.core.standard_config import StandardConfig
from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.sparse_masks import masks_equal
from cme_pipeline.orchestration.standard_recovery_parent import resolve_gates_parent
from cme_pipeline.stages.recovery.v03_a5b_ownership_recovery import A5bOwnershipPARecoveryRunner
from cme_pipeline.stages.recovery.v04_optimized_a5b_ownership_recovery import OptimizedA5bOwnershipPARecoveryRunner

def compare(a,b):
    for key in ("union_mask","shared_ownership_masks"):
        np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
    for key in ("track_final_masks","track_provisional_masks","track_allocated_masks","track_removed_conn_masks","track_roi_masks"):
        x,y=getattr(a,key),getattr(b,key)
        assert x.keys()==y.keys(),key
        for t in x:
            assert masks_equal(x[t],y[t]),(key,t)
    for key in ("dynamic_patch_history","track_frame_records","contested_records"):
        assert getattr(a,key)==getattr(b,key),key

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gates",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inner-radius-px",type=float,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    snap=args.gates/"config_snapshot.json"
    config=StandardConfig(snap,json.loads(snap.read_text()))
    _,_,assoc,_,_,tracks,_,_=resolve_gates_parent(config,args.gates)
    tr=assoc.tracking_output
    tr.geometry.occulter_inner_radius_px=args.inner_radius_px
    cfg=PipelineConfig()
    cfg.recovery.radial_window_px=13.35
    cfg.recovery.pa_margin_deg=5.0
    cfg.recovery.gaussian_sigma=1.0
    cfg.recovery.min_pa_width_deg=8.0
    timings={}
    results=[]
    for key,runner in [("original",A5bOwnershipPARecoveryRunner),("optimized",OptimizedA5bOwnershipPARecoveryRunner)]:
        print("Running",key,flush=True)
        start=perf_counter()
        results.append(runner(tr,cfg).run_with_details(tracks))
        timings[key]=perf_counter()-start
        print(key,timings[key],flush=True)
    compare(*results)
    report={"exact_equivalence":True,"tracks":len(tracks),"frames":len(tr.manifest_df),"patches":int(results[0].union_mask.sum()),"seconds":timings,"speedup":timings["original"]/timings["optimized"],"optimized_profile_seconds":results[1].profile_seconds}
    (args.out/"parity.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
