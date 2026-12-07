"""Single-command full standard Run, preserving immutable internal stage Runs.

The orchestration is deliberately sequential: every completed child is the
explicit input of the next and is verified through its saved stage manifest.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from cme_pipeline.core.standard_stages import STAGES
from cme_pipeline.core.run_layout import verify_stage
from cme_pipeline.standard_runner import execute_to_gates, _revision
from cme_pipeline.standard_unified_orchestrator import _apply_verified_geometry, _ensure_seeds


@dataclass(frozen=True)
class Step:
    stage: str
    parent_stage: str | None


STEPS = (
    Step("detection", None),
    Step("tracking", "detection"),
    Step("association", "tracking"),
    Step("gates", "association"),
    Step("recovery", "gates"),
    Step("segmentation", "recovery"),
    Step("catalog", "segmentation"),
    Step("validation", "catalog"),
)


def run_full_standard(config, *, until: str, run_dir, visualize=None):
    """Create exactly one top-level Run with immutable child-stage lineage."""
    from cme_pipeline.standard_upstream_parent import execute_from_detection
    from cme_pipeline.standard_upstream_parent import execute_from_tracking
    from cme_pipeline.standard_upstream_parent import execute_from_association
    from cme_pipeline.standard_recovery_parent import execute_from_gates
    from cme_pipeline.standard_segmentation_parent import execute_from_recovery
    from cme_pipeline.standard_catalog_parent import execute_from_segmentation
    from cme_pipeline.standard_seeds_validation_parent import execute_from_catalog
    from cme_pipeline.standard_full_visualization import render_full_stage

    if until not in {stage.name.value for stage in STAGES}:
        raise ValueError(f"Unknown stage {until}")
    if "start_date" in config.data["experiment"]:
        return run_full_continuous(config, until=until, run_dir=run_dir, visualize=visualize)
    mode = config.vis_mode("preprocessing", visualize)
    # Stage-specific overrides are read for each stage; "all" means all
    # evaluation-date frames where frame-oriented graphics are applicable.
    target = Path(run_dir).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"Top-level Run already exists: {target}")
    if until in ("preprocessing", "detection"):
        raise ValueError("Full orchestration is for 03-09; use normal Stage 01-02 runner")
    if "preprocessed_dir" in (config.data.get("input") or {}) and (
            config.data.get("catalog") or {}).get("rsun_px") is None:
        raise ValueError("Imported RD requires explicit verified catalog.rsun_px")
    target.mkdir(parents=True)
    children = target / "stage_runs"
    children.mkdir()
    summary = {
        "date": str(config.data["experiment"]["date"]),
        "source_revision": _revision(),
        "target_stage": until,
        "status": "RUNNING",
        "run_layout": "single_top_level_run_with_immutable_explicit_parent_stage_runs",
        "steps": [],
    }

    def save():
        (target / "full_run_summary.json").write_text(
            json.dumps(summary, indent=2, default=str) + "\n")

    save()
    try:
        first = children / "01_02_preprocessing_detection"
        execute_to_gates(config, until="detection", run_dir=first, visualize="off",
                         p16_visualize=config.vis_mode("detection", visualize))
        verify_stage(first, "preprocessing")
        verify_stage(first, "detection")
        for name in ("preprocessing", "detection"):
            row = {"stage": name, "run": str(first), "status": "COMPLETED"}
            render_full_stage(config, name, first, target, visualize)
            summary["steps"].append(row)
            save()
        if until == "detection":
            summary["status"] = "COMPLETED"
            save()
            return target
        _apply_verified_geometry(config, first)
        if until == "validation" and (config.data.get("validation") or {}).get("method", "seeds") == "seeds":
            _ensure_seeds(config)
        runners = {
            "tracking": execute_from_detection,
            "association": execute_from_tracking,
            "gates": execute_from_association,
            "recovery": execute_from_gates,
            "segmentation": execute_from_recovery,
            "catalog": execute_from_segmentation,
            "validation": execute_from_catalog,
        }
        parent = first
        for step in STEPS[1:]:
            stage = step.stage
            ordinal = next(x.ordinal for x in STAGES if x.name.value == stage)
            child = children / f"{ordinal:02d}_{stage}"
            external = stage == "validation" and config.method("validation") == "external_catalogs"
            child_mode = config.vis_mode(stage, visualize) if external else "off"
            runners[stage](config, input_run=parent, until=stage, run_dir=child,
                           visualize=child_mode)
            verify_stage(child, stage)
            render_full_stage(config, stage, child, target, visualize)
            summary["steps"].append({
                "stage": stage, "run": str(child),
                "parent_run": str(parent), "status": "COMPLETED"
            })
            save()
            parent = child
            if stage == until:
                break
        summary["status"] = "COMPLETED"
        save()
        return target
    except Exception as exc:
        summary["status"] = "FAILED"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        save()
        raise


def run_full_continuous(config, *, until, run_dir, visualize=None, failed_p16_checkpoint=None):
    """Orchestrate the already validated continuous explicit-parent path."""
    from time import monotonic
    from cme_pipeline.standard_upstream_parent import execute_from_detection
    from cme_pipeline.standard_recovery_parent import execute_from_gates
    from cme_pipeline.standard_segmentation_parent import execute_from_recovery
    from cme_pipeline.standard_catalog_parent import execute_from_segmentation
    from cme_pipeline.standard_seeds_validation_parent import execute_from_catalog

    stages = ("recovery", "segmentation", "catalog", "validation")
    if until not in stages:
        raise ValueError("Continuous full orchestration supports recovery through validation")
    info = config.data.get("input") or {}
    audited = bool(info.get("e12_archive_csv") and info.get("e12_phase_csv"))
    auto_e12 = info.get("calibration_method") == "secchi_idl_e12" and not audited
    if not (info.get("raw_dir") or audited or auto_e12):
        raise ValueError("CPE requires local raw_dir or E12 input")
    if (audited or auto_e12) and failed_p16_checkpoint is not None:
        raise ValueError("E12 audited input does not support legacy P16 checkpoint recovery")
    if config.data.get("catalog", {}).get("rsun_px") is not None:
        raise ValueError("CPE requires per-observation geometry, not scalar rsun_px")
    if until == "validation" and config.method("validation") != "external_catalogs":
        raise ValueError("CPE requires external_catalogs validation")
    target = Path(run_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=False)
    children = target / "stage_runs"
    children.mkdir()
    exp = config.data["experiment"]
    summary = dict(date=exp["date"], evaluation_start_date=exp["start_date"],
                   evaluation_end_date=exp["end_date"], source_revision=_revision(),
                   target_stage=until, status="RUNNING", steps=[],
                   run_layout="continuous_explicit_parent_stage_runs",
                   visualization_policy="validation only; upstream science runs with visualization off")
    if failed_p16_checkpoint is not None:
        summary["recovered_from_failed_p16_checkpoint"] = str(Path(failed_p16_checkpoint).resolve())
        summary["preprocessing_d4_p16_metrics_recomputed"] = False
    started = monotonic()
    def save():
        summary["elapsed_seconds"] = monotonic() - started
        (target / "full_run_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    def record(names, root, parent, began):
        for name in names:
            verify_stage(root, name)
            summary["steps"].append(dict(stage=name, run=str(root),
                parent_run=str(parent) if parent else None, status="COMPLETED"))
        summary.setdefault("execution_groups", []).append(dict(stages=list(names),
            run=str(root), elapsed_seconds=monotonic()-began))
        save()
        print("COMPLETED:", ", ".join(names), flush=True)
    save()
    try:
        first = children / "01_02_preprocessing_detection"
        began = monotonic()
        print("[01-02] Preprocessing and detection" + (" checkpoint recovery" if failed_p16_checkpoint else ""), flush=True)
        if failed_p16_checkpoint is None:
            execute_to_gates(config, until="detection", run_dir=first, visualize="off",
                             p16_visualize="off")
        else:
            from scripts.recover_cpe_p16_checkpoint import recover_detection
            recover_detection(config, failed_p16_checkpoint, first)
        record(("preprocessing", "detection"), first, None, began)
        gates = children / "03_05_tracking_association_gates"
        began = monotonic()
        print("[03-05] Tracking, association and gates", flush=True)
        execute_from_detection(config, input_run=first, until="gates",
                               run_dir=gates, visualize="off")
        record(("tracking", "association", "gates"), gates, first, began)
        parent = gates
        runners = (execute_from_gates, execute_from_recovery,
                   execute_from_segmentation, execute_from_catalog)
        for ordinal, stage, runner in zip(range(6, 10), stages, runners):
            child = children / f"{ordinal:02d}_{stage}"
            began = monotonic()
            print(f"[{ordinal:02d}] {stage}", flush=True)
            runner(config, input_run=parent, until=stage, run_dir=child,
                   visualize=config.vis_mode(stage, visualize) if stage=="validation" else "off")
            record((stage,), child, parent, began)
            parent = child
            if stage == until:
                break
        summary["status"] = "COMPLETED"
        save()
        return target
    except Exception as exc:
        summary["status"] = "FAILED"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        save()
        raise
