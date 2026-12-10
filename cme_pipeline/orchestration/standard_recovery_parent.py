"""Stage 06: Recovery from an explicit standard Filtering Run.

Only the saved Filtering decisions determine admitted families. No Detection,
Tracking, Association, Birth Filter or Size Filter computation is repeated.
"""
from __future__ import annotations

from cme_pipeline.core.algorithm_names import canonical_method, stage_statuses

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.sparse_masks import SparseFrameMask, save_sparse_masks
from cme_pipeline.core.run_layout import prepare_stage_run, check_stage_destination, initialize_run, complete_stage, verify_stage, stage_config, stage_provenance
from cme_pipeline.core.stage import BirthFilterOutput, SizeFilterOutput
from cme_pipeline.orchestration.standard_upstream_parent import resolve_association_parent
from cme_pipeline.orchestration.standard_runner import _revision, _context, _params, _stage_outputs
from cme_pipeline.stages.recovery.recovery_stage import RecoveryStage


def validate_saved_gate_decisions(summary: pd.DataFrame, saved_ids: dict,
                                  association, *, config) -> tuple[list[str], list[int]]:
    """Check saved pure Gate decision integrity, never recompute the Gates."""
    needed = {"family_id", "status", "anchor_count", "max_detected_patches"}
    if not needed.issubset(summary.columns):
        raise ValueError("Missing required saved Filtering summary columns")
    if summary.family_id.isna().any() or summary.family_id.duplicated().any():
        raise ValueError("Missing or duplicate Gate Family IDs")
    if not summary.status.isin(("ADMITTED", "REJECTED")).all():
        raise ValueError("Invalid saved Filtering statuses")
    expected = set(association.family_members)
    if set(summary.family_id.astype(str)) != expected:
        raise ValueError("Gate Family set differs from saved Association")
    admitted = sorted(summary.loc[summary.status == "ADMITTED", "family_id"].astype(str))
    ids = sorted(str(x) for x in saved_ids.get("family_ids", []))
    if admitted != ids:
        raise ValueError("Saved admitted Family IDs disagree with Gate summary")
    tracks = sorted({tid for fid in admitted for tid in association.family_members[fid]})
    if sorted(saved_ids.get("track_ids", [])) != tracks:
        raise ValueError("Saved admitted track IDs disagree with Gate summary")
    return admitted, tracks


def resolve_filtering_parent(config, input_run):
    parent = Path(input_run).expanduser().resolve()
    if not parent.is_dir():
        raise FileNotFoundError(parent)
    run_manifest = json.loads((parent / "run_manifest.json").read_text())
    if stage_statuses(run_manifest).get("filtering") != "COMPLETED":
        raise ValueError("Input Run has no completed Filtering stage")
    filtering_stage = verify_stage(parent, "filtering")
    if filtering_stage["implementation"] != "birth+consecutive_size_qualified":
        raise ValueError("Only existing pure birth/consecutive-size Gates supported")
    old = stage_config(parent, "filtering")
    if str(old["experiment"]["date"]) != str(config.data["experiment"]["date"]):
        raise ValueError("Filtering parent date mismatch")
    if (old.get("filtering") or {}) != _params(config, "filtering"):
        raise ValueError("Filtering parameters changed; create a new Filtering Run first")

    provenance = stage_provenance(parent, "filtering")
    if (run_manifest.get("schema_version", 1) == 1
            and "start_date" in config.data["experiment"]
            and all(stage_statuses(run_manifest).get(name) == "COMPLETED"
                    for name in ("tracking", "association", "filtering"))
            and provenance.get("input_stage") == "detection"):
        association_root = parent
    elif provenance.get("input_stage") != "association" or not provenance.get("input_run"):
        raise ValueError(
            "Initial Recovery adapter requires a Filtering-only Run with explicit "
            "Association parent; other Filtering lineage types are not yet supported"
        )
    else:
        association_root = Path(provenance["input_run"]).expanduser().resolve()
    assoc_parent, assoc_stage, tracking_root, tracking_stage, detector_root, assoc = (
        resolve_association_parent(config, association_root)
    )
    if assoc_parent != association_root:
        raise ValueError("Association provenance mismatch")
    if set(assoc.family_members) != set(assoc.track_to_family.values()):
        raise ValueError("Association Family mapping inconsistent")

    def filtering_path(key):
        file = (parent / filtering_stage["outputs"][key]["path"]).resolve()
        if not file.is_relative_to(parent):
            raise ValueError("Gate output escapes parent")
        return file

    summary = pd.read_csv(filtering_path("gate_decisions"))
    saved_ids = json.loads(filtering_path("admitted_family_ids").read_text())
    admitted, tracks = validate_saved_gate_decisions(summary, saved_ids, assoc, config=config)
    qualified = pd.read_csv(filtering_path("qualified_pair_ranges"))
    if set(qualified.family_id.astype(str)) != set(summary.family_id.astype(str)):
        raise ValueError("Qualified range Family set differs from Gate summary")
    if "size_qualified_pairs" not in summary or "size_qualified_pairs" not in qualified:
        raise ValueError("Saved qualified pairs missing")
    compare = summary.set_index("family_id")["size_qualified_pairs"].sort_index()
    other = qualified.set_index("family_id")["size_qualified_pairs"].sort_index()
    if not compare.equals(other):
        raise ValueError("Qualified pairs disagree with Gate summary")
    return parent, filtering_stage, assoc, summary, admitted, tracks, tracking_root, detector_root


def identity_masks(association, admitted, *, sparse=False):
    """Exact admitted ownership; no dilation, interpolation or reassignment."""
    owners = np.asarray(association.tracking_output.track_ownership_masks)
    if owners.ndim != 3 or owners.shape[1:] != (64, 64) or not np.issubdtype(owners.dtype, np.integer):
        raise ValueError("Invalid saved ownership")
    families = {}
    union = np.zeros(owners.shape, dtype=bool)
    if sparse:
        track_families = {}
        for fid in admitted:
            families["rec_" + fid] = SparseFrameMask(owners.shape)
            for tid in association.family_members[fid]:
                track_families.setdefault(tid, set()).add(fid)
        for i, frame in enumerate(owners):
            active = set()
            for tid in np.unique(frame):
                active.update(track_families.get(tid, ()))
            for fid in sorted(active):
                mask = np.isin(frame, association.family_members[fid])
                if np.any(union[i] & mask):
                    raise ValueError("Overlapping admitted ownership")
                families["rec_" + fid][i] = mask
                union[i] |= mask
        return union, families
    for fid in admitted:
        mask = np.isin(owners, association.family_members[fid])
        if np.any(union & mask):
            raise ValueError("Overlapping admitted ownership")
        families["rec_" + fid] = mask
        union |= mask
    return union, families


def execute_from_filtering(config, *, input_run, until, run_dir,
                       visualize=None, unified=False):
    if until != "recovery":
        raise ValueError("Filtering input supports --until recovery only")
    if config.vis_mode("recovery", visualize) != "off":
        raise NotImplementedError("Recovery visualization is not integrated")
    settings = _params(config, "recovery")
    method = config.implementation_method("recovery")
    if method == "identity":
        if set(settings) - {"method", "visualization"}:
            raise ValueError("Identity Recovery accepts no expansion parameters")
    elif method in ("signed_dynamic_pa", "signed_dynamic_pa_a5b_ownership", "signed_dynamic_pa_a5b_ownership_optimized"):
        permitted = {"method", "inner_radius_px", "radial_window_px", "pa_margin_deg",
                     "gaussian_sigma", "visualization"}
        if method in ("signed_dynamic_pa_a5b_ownership", "signed_dynamic_pa_a5b_ownership_optimized"):
            permitted.add("min_pa_width_deg")
            if not math.isfinite(float(settings.get("min_pa_width_deg", 8.0))) or float(settings.get("min_pa_width_deg", 8.0)) <= 0:
                raise ValueError("Invalid recovery.min_pa_width_deg")
        unknown = set(settings) - permitted
        if unknown:
            raise ValueError(f"Unsupported Recovery parameters: {sorted(unknown)}")
        if "inner_radius_px" not in settings:
            raise ValueError("recovery.inner_radius_px is mandatory; verify the physical occulter radius")
        for field in ("inner_radius_px", "radial_window_px", "pa_margin_deg"):
            val = float(settings.get(field, {"radial_window_px": 13.35, "pa_margin_deg": 5.0}.get(field)))
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"Invalid recovery.{field}: {val}")
        if float(settings.get("gaussian_sigma", 1.0)) != 1.0:
            raise ValueError("Only Gaussian sigma 1.0 loader is currently supported")

    else:
        raise ValueError(f"Unsupported Recovery method: {method}")

    parent, stage, assoc, saved_summary, admitted, tracks, tracking_root, detector_root = (
        resolve_filtering_parent(config, input_run)
    )
    dest = check_stage_destination(
        run_dir, "recovery", unified=unified
    )
    cfg = PipelineConfig()
    cfg.date_str = int(config.data["experiment"]["date"])
    cfg.recovery.method = method
    cfg.recovery.radial_window_px = float(settings.get("radial_window_px", 13.35))
    cfg.recovery.pa_margin_deg = float(settings.get("pa_margin_deg", 5.0))
    cfg.recovery.gaussian_sigma = 1.0
    cfg.birth_gate.max_birth_radius_px = float(
        _params(config, "filtering").get("birth_max_radius_px", 30)
    )
    cfg.size_gate.min_detected_patches = int(
        (_params(config, "filtering").get("persistence") or {}).get("min_detected_patches", 10)
    )
    # This geometry field is explicitly unset by load_live_tracking_input.
    if method in ("signed_dynamic_pa", "signed_dynamic_pa_a5b_ownership", "signed_dynamic_pa_a5b_ownership_optimized"):
        assoc.tracking_output.geometry.occulter_inner_radius_px = float(settings["inner_radius_px"])
    birth_pass = sorted(
        saved_summary.loc[saved_summary.anchor_count.astype(int) > 0, "family_id"].astype(str)
    )
    birth = BirthFilterOutput(
        association_output=assoc,
        birth_gated_family_ids=birth_pass,
        max_birth_radius_px=cfg.birth_gate.max_birth_radius_px,
    )
    size = SizeFilterOutput(
        birth_gate_output=birth, admitted_family_ids=admitted,
        admitted_track_ids=tracks, family_summary_df=saved_summary,
        size_gate_decisions_df=saved_summary[
            ["family_id", "status", "rejection_reason"]
        ].copy(),
        min_detected_patches=cfg.size_gate.min_detected_patches,
    )
    prepare_stage_run(dest, "recovery", config.data, _revision(), {
        "mode": "explicit_input_run", "input_run": str(parent),
        "input_stage": "filtering",
        "tracking_ancestor": str(tracking_root),
        "detection_ancestor": str(detector_root),
        "gate_outputs": stage["outputs"],
        "gate_decisions_recomputed": False,
    }, unified=unified)
    ctx = _context(dest, "recovery")
    mask = ctx.arrays_dir / "recovered_patch_masks_pipeline_b_full_day.npy"
    family_file = ctx.arrays_dir / "family_recovered_patch_masks.npz"
    if method == "identity":
        sparse = "start_date" in config.data["experiment"]
        union, families = identity_masks(assoc, admitted, sparse=sparse)
        np.save(mask, union)
        if sparse:
            save_sparse_masks(family_file, families)
        else:
            np.savez_compressed(family_file, **families)
        total = int(union.sum())
    elif method in ("signed_dynamic_pa_a5b_ownership", "signed_dynamic_pa_a5b_ownership_optimized"):
        from cme_pipeline.stages.recovery.ownership_based_reference import ReferenceOwnershipRecoveryRunner
        from cme_pipeline.stages.recovery.recovery_adapter import save_ownership_recovery
        cfg.recovery.min_pa_width_deg = float(settings.get("min_pa_width_deg", 8.0))
        if method.endswith("_optimized"):
            from cme_pipeline.stages.recovery.ownership_based import OwnershipBasedRecoveryRunner
            runner = OwnershipBasedRecoveryRunner(assoc.tracking_output, cfg)
        else:
            runner = ReferenceOwnershipRecoveryRunner(assoc.tracking_output, cfg)
        result = runner.run_with_details(tracks)
        total = save_ownership_recovery(result, assoc, admitted, tracks, ctx.arrays_dir)
    else:
        result = RecoveryStage().run(size, cfg, ctx)
        total = int(result.total_recovered_patches)
    summary_path = ctx.run_dir / "recovery_summary.json"
    summary_path.write_text(json.dumps({
        "source_gates_run": str(parent),
        "source_tracking_run": str(tracking_root),
        "source_detection_run": str(detector_root),
        "gate_decisions_recomputed": False,
        "method": canonical_method("recovery", method),
        **({"implementation": "reference"} if method == "signed_dynamic_pa_a5b_ownership" else {}),
        "parameters": settings,
        "admitted_families": admitted,
        "recovered_patches_all_frames": total,
    }, indent=2) + "\n")
    outputs = _stage_outputs(dest, {
        "recovered_patch_masks": mask,
        "recovery_metrics": summary_path,
        "family_recovered_patch_masks": family_file,
    })
    if method.startswith("signed_dynamic_pa_a5b_ownership"):
        for key, name in {"recovered_track_ownership":"recovery_ownership_masks.npy","r1_track_frames":"r1_track_frames.csv","r1_contested_patches":"r1_contested_patches.csv","r1_profile":"r1_profile.json"}.items():
            path = ctx.arrays_dir / name
            if path.exists(): outputs[key] = str(path.resolve().relative_to(dest))
    complete_stage(dest, "recovery", {
        "parent_run": str(parent),
        "admitted_family_ids": stage["outputs"]["admitted_family_ids"]["path"],
    }, outputs, method + ":apply_after_filtering", settings)
    return dest


resolve_gates_parent = resolve_filtering_parent
execute_from_gates = execute_from_filtering
