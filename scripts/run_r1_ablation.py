"""Run a recovery-only ablation against a completed continuous baseline."""
import argparse
import json
from pathlib import Path
from cme_pipeline.core.stage_lineage import completed_stage_runs
from time import monotonic
import numpy as np
from cme_pipeline.core.standard_config import StandardConfig
from cme_pipeline.core.run_layout import verify_stage
from cme_pipeline.standard_recovery_parent import execute_from_gates
from cme_pipeline.standard_segmentation_parent import execute_from_recovery
from cme_pipeline.standard_catalog_parent import execute_from_segmentation
from cme_pipeline.standard_seeds_validation_parent import execute_from_catalog

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inner-radius-px",type=float,required=True)
    p.add_argument("--optimized",action="store_true")
    a=p.parse_args()
    base=a.baseline.resolve()
    out=a.out.resolve()
    if out.is_relative_to(base) or base.is_relative_to(out):raise ValueError("Output must be separate from baseline")
    summary=json.loads((base/"full_run_summary.json").read_text())
    if summary["status"]!="COMPLETED":raise ValueError("Baseline incomplete")
    roots=completed_stage_runs(base)
    for name in ("gates","recovery","segmentation","catalog","validation"):verify_stage(roots[name],name)
    snapshot=roots["validation"]/"config_snapshot.json"
    cfg=StandardConfig(snapshot,json.loads(snapshot.read_text()))
    if cfg.method("recovery")!="identity":raise ValueError("Expected identity baseline")
    if cfg.method("association")!="identity":raise ValueError("Expected identity association")
    cfg.data["recovery"]={"method":"signed_dynamic_pa_a5b_ownership","inner_radius_px":a.inner_radius_px,"radial_window_px":13.35,"pa_margin_deg":5.0,"gaussian_sigma":1.0,"min_pa_width_deg":8.0}
    if a.optimized: cfg.data["recovery"]["method"] += "_optimized"
    out.mkdir(parents=True,exist_ok=False)
    (out/"config_snapshot.json").write_text(json.dumps(cfg.data,indent=2)+"\n")
    report={"baseline":str(base),"status":"RUNNING","steps":[]}
    def save(): (out/"ablation_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    save()
    parent=roots["gates"]
    try:
        for num,name,runner in [(6,"recovery",execute_from_gates),(7,"segmentation",execute_from_recovery),(8,"catalog",execute_from_segmentation),(9,"validation",execute_from_catalog)]:
            target=out/"stage_runs"/f"{num:02d}_{name}"
            print(f"[{num:02d}] {name}",flush=True)
            started=monotonic()
            runner(cfg,input_run=parent,until=name,run_dir=target,visualize="off")
            verify_stage(target,name)
            report["steps"].append({"stage":name,"run":str(target),"seconds":monotonic()-started})
            save()
            parent=target
        for name,key in [("recovery","recovered_patch_masks"),("segmentation","pixel_masks")]:
            old_meta=verify_stage(roots[name],name)
            new_root=next(Path(r["run"]) for r in report["steps"] if r["stage"]==name)
            new_meta=verify_stage(new_root,name)
            old=np.load(roots[name]/old_meta["outputs"][key]["path"],mmap_mode="r")
            new=np.load(new_root/new_meta["outputs"][key]["path"],mmap_mode="r")
            if old.shape!=new.shape:raise ValueError("Baseline and R1 shape mismatch")
            report[name]={"baseline":int(old.sum()),"r1":int(new.sum()),"added":int(np.count_nonzero(new&~old)),"removed":int(np.count_nonzero(old&~new))}
        report["status"]="COMPLETED"
        save()
    except Exception as e:
        report["status"]="FAILED"
        report["error"]=repr(e)
        save()
        raise

if __name__=="__main__":main()
