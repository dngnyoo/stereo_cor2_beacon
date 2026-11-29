"""Recover only a failed P16 QC checkpoint into a fresh immutable run."""
import argparse
import json
from pathlib import Path
import shutil

from cme_pipeline.core.run_layout import initialize_run, complete_stage, verify_stage, _hash_file
from cme_pipeline.standard_runner import _revision, finalize_detection
from cme_pipeline.p16_qc_tracking_input import run as apply_spatial_qc

def recover_detection(config, failed_full_run, destination):
    failed = Path(failed_full_run).resolve()
    summary = json.loads((failed/"full_run_summary.json").read_text())
    if summary.get("status") != "FAILED" or "doesn't match format" not in summary.get("error",""):
        raise ValueError("Expected failed timestamp-format checkpoint")
    src = failed/"stage_runs/01_02_preprocessing_detection"
    manifest = json.loads((src/"run_manifest.json").read_text())
    if manifest["stages"]["preprocessing"] != "COMPLETED" or manifest["stages"]["detection"] != "NOT_RUN":
        raise ValueError("Expected completed preprocessing and unregistered detection")
    if json.loads((src/"config_snapshot.json").read_text()) != config.data:
        raise ValueError("Recovery config differs from original run")
    premeta = verify_stage(src,"preprocessing")
    pre_src = (src/premeta["outputs"]["manifest"]["path"]).parent
    raw_src = src/"02_detection/data/raw"
    metrics_src = src/"02_detection/data/p16_spatial_diagnostics"
    meta = json.loads((raw_src/"detection_metadata.json").read_text())
    if meta.get("status") != "DETECTION_READY_TRACKING_NOT_RUN" or meta.get("detector") != "d4":
        raise ValueError("Raw detection not finalized")
    if Path(meta["input_dir"]).resolve() != pre_src.resolve():
        raise ValueError("Raw detection references different preprocessing")
    exp = config.data["experiment"]
    if meta.get("evaluation_start_date") != exp["start_date"] or meta.get("evaluation_end_date") != exp["end_date"]:
        raise ValueError("Period mismatch")
    det = config.data["detection"]
    qc = det["qc"]
    if qc.get("normalized_weighted_tile_variance_min") is None:
        raise ValueError("P16 QC must be configured")
    required = [raw_src/n for n in ("patch_state_p04.npy","patch_component_labels.npy",
                "frame_detection_summary.csv","detection_metadata.json")]
    required.append(metrics_src/"p16_spatial_metrics.csv")
    hashes = {str(p.relative_to(src)):_hash_file(p) for p in required}
    dst = Path(destination).resolve()
    initialize_run(dst, config.data, _revision(), dict(mode="explicit_failed_p16_checkpoint",
        source_run=str(src), source_revision=manifest["source_revision"],
        failed_full_run=str(failed), failed_summary_sha256=_hash_file(failed/"full_run_summary.json"),
        raw_checkpoint_hashes=hashes, preprocessing_outputs=premeta["outputs"],
        preprocessing_recomputed=False,d4_recomputed=False,p16_metrics_recomputed=False))
    shutil.copytree(src/"01_preprocessing", dst/"01_preprocessing", symlinks=True)
    # Register only after verifying copied bytes against the original verified metadata.
    pre_outputs = {k:v["path"] for k,v in premeta["outputs"].items()}
    for k,v in premeta["outputs"].items():
        if _hash_file(dst/v["path"]) != v["sha256"]:
            raise ValueError(f"Copied preprocessing differs: {k}")
    complete_stage(dst,"preprocessing",premeta["inputs"],pre_outputs,
                   premeta["implementation"],premeta["parameters"])
    target = dst/"02_detection/data"
    target.mkdir(parents=True)
    raw = target/"raw"
    shutil.copytree(raw_src,raw)
    shutil.copytree(metrics_src,target/"p16_spatial_diagnostics")
    for rel,digest in hashes.items():
        if _hash_file(dst/rel) != digest:
            raise ValueError(f"Copied checkpoint differs: {rel}")
    # Relocate only the raw detector's input path, never scientific values.
    meta["input_dir"] = str((dst/pre_outputs["manifest"]).parent)
    (raw/"detection_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    metrics = target/"p16_spatial_diagnostics/p16_spatial_metrics.csv"
    print("Reusing verified preprocessing and saved D4/P16 artifacts; applying QC",flush=True)
    detector = apply_spatial_qc(raw,metrics,target/"qc",date=exp["date"],
                               cutoff=float(qc["normalized_weighted_tile_variance_min"]))
    finalize_detection(dst,pre_outputs,target,raw,detector,det,qc,metrics,True,exp["date"])
    verify_stage(dst,"detection")
    return dst

def main():
    from cme_pipeline.core.standard_config import StandardConfig
    from cme_pipeline.standard_full_orchestrator import run_full_continuous
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--failed-run",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    run_full_continuous(StandardConfig.load(a.config),until="validation",
                        run_dir=a.output,visualize="off",failed_p16_checkpoint=a.failed_run)

if __name__=="__main__":
    main()
