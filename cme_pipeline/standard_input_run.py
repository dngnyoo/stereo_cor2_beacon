"""Run new Tracking/Association/Gates against one explicitly selected Detection Run.

This adapter NEVER searches old runs, resumes or modifies its input. It uses
verified parent Stage 02 outputs, records their SHA-256 provenance, and writes
only Stage 03 onward in a fresh output Run. It does not re-run D4.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.standard_config import StandardConfig
from cme_pipeline.core.standard_stages import stages_until
from cme_pipeline.core.run_layout import prepare_stage_run, check_stage_destination, begin_internal_stage
from cme_pipeline.core.run_layout import initialize_run, verify_stage, complete_stage, stage_config
from cme_pipeline.standard_runner import _revision, _context, _params, execute_gates, execute_tracking, execute_association
from cme_pipeline.stages.tracking.registry import get_tracking_spec


def resolve_detection_parent(config: StandardConfig, parent: str | Path) -> tuple[Path, Path, dict]:
    """Check declared parent artifacts and scientific compatibility before creating output."""
    root = Path(parent).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    manifest = json.loads((root / "run_manifest.json").read_text())
    if manifest["stages"].get("detection") != "COMPLETED":
        raise ValueError("Input Run has no completed Detection stage")
    metadata = verify_stage(root, "detection")
    if metadata["implementation"] != "d4" or config.method("detection") != "d4":
        raise ValueError("Input Run detector and selected detector must both be D4")
    # The parent's immutable detection settings are authoritative. No silent
    # scientific changes while reusing a result already computed elsewhere.
    if metadata["parameters"] != _params(config, "detection"):
        raise ValueError("Detection config differs from parent Run; create a new Detection Run")
    parent_cfg = stage_config(root, "detection")
    if str(parent_cfg["experiment"]["date"]) != str(config.data["experiment"]["date"]):
        raise ValueError("Parent Run and requested experiment date disagree")
    for key in ("start_date", "end_date"):
        if parent_cfg["experiment"].get(key) != config.data["experiment"].get(key):
            raise ValueError("Parent Run and requested evaluation period disagree")
    active = (root / metadata["outputs"]["patch_activation"]["path"]).resolve()
    if not active.is_relative_to(root) or not active.is_file():
        raise ValueError("Invalid input Detection file path")
    detector = active.parent
    detector_meta = json.loads((detector / "detection_metadata.json").read_text())
    if str(detector_meta["requested_date"]) != str(config.data["experiment"]["date"]):
        raise ValueError("Detector metadata date mismatch")
    for config_key, meta_key in (("start_date", "evaluation_start_date"),
                                 ("end_date", "evaluation_end_date")):
        if config.data["experiment"].get(config_key) != detector_meta.get(meta_key):
            raise ValueError("Detector metadata period mismatch")
    if detector_meta.get("detector") != "d4":
        raise ValueError("Parent detector is not D4")
    return root, detector, metadata


def execute_from_detection(
    config: StandardConfig, *, input_run: str | Path, until: str,
    run_dir: str | Path, visualize: str | None = None,
    unified: bool = False,
) -> Path:
    selected = stages_until(until)
    if not 3 <= len(selected) <= 5:
        raise ValueError("Detection input supports --until tracking, association, or gates")
    for stage in selected[2:]:
        if config.vis_mode(stage.name.value, visualize) != "off":
            raise NotImplementedError("Non-off visualization is not yet integrated")
    parent, detector_dir, parent_meta = resolve_detection_parent(config, input_run)
    run = check_stage_destination(
        run_dir, "tracking", unified=unified
    )
    if run == parent and not unified:
        raise ValueError("Output must differ from parent input Run")

    tr = _params(config, "tracking")
    method = config.method("tracking")
    if method not in ("a3", "a4", "a5b", "a5b_nr2"):
        raise ValueError("Supported input-run Tracking methods: a3, a4, a5b, a5b_nr2")
    params = tr.get("parameters") or {}
    if not isinstance(params, dict):
        raise ValueError("tracking.parameters must be a mapping")
    spec = get_tracking_spec(method)
    bad = set(params) - spec.supported_parameters
    if bad:
        raise ValueError(f"Unsupported {method} tracking parameters: {sorted(bad)}")
    pre = tr.get("pre_size") or {"enabled": True, "connectivity": 8, "min_component_patches": 8}
    if not isinstance(pre, dict) or pre.get("connectivity", 8) != 8:
        raise ValueError("Pre-size must be a mapping with connectivity 8")
    if int(pre.get("min_component_patches", 8)) < 1:
        raise ValueError("Invalid pre-size minimum")
    if config.method("association") != "identity":
        raise ValueError("Only Identity Association supported")
    if config.method("gates") != "consecutive_size_qualified":
        raise ValueError("Only consecutive size-qualified gate supported")
    gates = _params(config, "gates")
    if (gates.get("outward_split") or {}).get("enabled", False):
        raise ValueError("Outward Split excluded from standard baseline")
    pers = gates.get("persistence") or {}
    if pers.get("method", "consecutive_size_qualified") != "consecutive_size_qualified":
        raise ValueError("Unsupported persistence method")

    # Preserve parent's file hashes in child provenance, not copied upstream data.
    provenance = {
        "mode": "explicit_input_run",
        "input_run": str(parent),
        "input_stage": "detection",
        "input_outputs": parent_meta["outputs"],
        "input_source_revision": json.loads((parent / "run_manifest.json").read_text()).get("source_revision"),
    }
    revision = _revision()
    prepare_stage_run(
        run, "tracking", config.data,
        revision, provenance, unified=unified,
    )
    cfg = PipelineConfig()
    cfg.date_str = int(config.data["experiment"]["date"])
    cfg.detection.method = "d4"
    cfg.detection.denoiser = "gaussian"
    cfg.tracking.method = method
    cfg.tracking.parameters = dict(params)
    cfg.association.method = "identity"
    cfg.birth_gate.max_birth_radius_px = float(gates.get("birth_max_radius_px", 30))
    cfg.size_gate.min_detected_patches = int(pers.get("min_detected_patches", 10))
    cfg.size_gate.min_observed_pairs = int(pers.get("min_observed_pairs", 3))
    cfg.size_gate.size_qualified_persistence = True
    cfg.size_gate.consecutive_size_qualified = True

    result, track_files = execute_tracking(
        run, config, cfg, detector_dir, pre,
        {"patch_activation": parent_meta["outputs"]["patch_activation"]["path"],
         "parent_run": str(parent)},
        {"parent_run": str(parent),
         **({"evaluation_start_date": config.data["experiment"]["start_date"],
             "evaluation_end_date": config.data["experiment"]["end_date"]}
            if "start_date" in config.data["experiment"] else {})},
    )
    if len(selected) == 3:
        return run

    begin_internal_stage(
        run, "association", "tracking",
        config.data, revision, unified=unified,
    )

    associated, assoc_files = execute_association(
        run, config, cfg, result, {"track_states": track_files["track_states"]},
    )
    if len(selected) == 4:
        return run

    begin_internal_stage(
        run, "gates", "association",
        config.data, revision, unified=unified,
    )

    execute_gates(run, config, cfg, associated, {"family_membership": assoc_files["family_membership"]})
    return run
