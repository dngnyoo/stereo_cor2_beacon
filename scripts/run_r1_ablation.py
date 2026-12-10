"""Run an R1 recovery comparison using the canonical pipeline."""
import argparse
import json
from pathlib import Path

import numpy as np

from cme_pipeline.core.standard_config import StandardConfig
from cme_pipeline.core.stage_lineage import StageArtifacts
from cme_pipeline.core.run_layout import _write_json
from cme_pipeline.orchestration.standard_unified_orchestrator import run_from_parent_unified


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--inner-radius-px", type=float, required=True)
    p.add_argument("--optimized", action="store_true")
    p.add_argument("--until", choices=("catalog", "validation"), default="validation")
    a = p.parse_args()
    base, out = a.baseline.resolve(), a.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    if out.is_relative_to(base) or base.is_relative_to(out):
        raise ValueError("Output must be separate from baseline")
    if json.loads((base / "full_run_summary.json").read_text())["status"] != "COMPLETED":
        raise ValueError("Baseline incomplete")
    readers = {name: StageArtifacts(base, name) for name in
               ("association", "filtering", "recovery", "segmentation", "catalog")}
    final = StageArtifacts(base, a.until)
    cfg = StandardConfig(base / "config_snapshot.json", final.config_snapshot())
    if cfg.method("recovery") != "identity" or cfg.method("association") != "identity":
        raise ValueError("Expected identity recovery and association")
    cfg.data["experiment"]["name"] = out.name
    cfg.data["execution"] = dict(until=a.until, input_run=str(base), input_stage="filtering")
    cfg.data["visualization"] = {"default": "off"}
    cfg.data["recovery"] = dict(
        method="ownership_based", implementation="optimized" if a.optimized else "reference",
        inner_radius_px=a.inner_radius_px, radial_window_px=13.35,
        pa_margin_deg=5.0, gaussian_sigma=1.0, min_pa_width_deg=8.0,
    )
    report = dict(baseline=str(base), status="RUNNING", steps=[])
    try:
        run_from_parent_unified(cfg, input_run=base, input_stage="filtering",
                                until=a.until, run_dir=out, visualize="off")
        full = json.loads((out / "full_run_summary.json").read_text())
        report["source_revision"] = full["source_revision"]
        report["steps"] = [
            dict(stage=g["stages"][0], run=str(out), seconds=g["elapsed_seconds"])
            for g in full["execution_groups"]
        ]
        for name, key in (("recovery", "recovered_patch_masks"), ("segmentation", "pixel_masks")):
            old = np.load(readers[name].path(key), mmap_mode="r")
            new = np.load(StageArtifacts(out, name).path(key), mmap_mode="r")
            if old.shape != new.shape:
                raise ValueError("Baseline and R1 shape mismatch")
            report[name] = dict(baseline=int(old.sum()), r1=int(new.sum()),
                                added=int(np.count_nonzero(new & ~old)),
                                removed=int(np.count_nonzero(old & ~new)))
        report["status"] = "COMPLETED"
        _write_json(out / "ablation_summary.json", report)
    except Exception as exc:
        report.update(status="FAILED", error=repr(exc))
        if (out / "run_manifest.json").is_file():
            _write_json(out / "ablation_summary.json", report)
        raise


if __name__ == "__main__":
    main()
