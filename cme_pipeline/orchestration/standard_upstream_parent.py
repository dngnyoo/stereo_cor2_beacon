"""Restore verified upstream artifacts and execute Tracking, Association and Gates from saved parents."""
from __future__ import annotations
from cme_pipeline.core.algorithm_names import execution_method

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.standard_config import StandardConfig
from cme_pipeline.core.standard_stages import stages_until
from cme_pipeline.core.run_layout import (
    prepare_stage_run, check_stage_destination, begin_internal_stage,
    verify_stage, stage_config, stage_provenance,
)
from cme_pipeline.core.stage import TrackingOutput, AssociationOutput
from cme_pipeline.orchestration.standard_runner import (
    _revision, _params, execute_tracking, execute_association, execute_filtering,
)
from cme_pipeline.stages.tracking.live_tracking_input import load_live_tracking_input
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
    if metadata["implementation"] != "d4" or config.implementation_method("detection") != "d4":
        raise ValueError("The parent and requested detector must both use the detection method")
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
    if execution_method("detection", detector_meta.get("detector", "")) != "d4":
        raise ValueError("Parent detector does not use the detection method")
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
    method = config.implementation_method("tracking")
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
    if config.implementation_method("association") != "identity":
        raise ValueError("Only Identity Association supported")
    if config.implementation_method("filtering") != "consecutive_size_qualified":
        raise ValueError("Only consecutive size-qualified gate supported")
    filtering = _params(config, "filtering")
    if (filtering.get("outward_split") or {}).get("enabled", False):
        raise ValueError("Outward Split excluded from standard baseline")
    pers = filtering.get("persistence") or {}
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
    cfg.birth_gate.max_birth_radius_px = float(filtering.get("birth_max_radius_px", 30))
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
        run, "filtering", "association",
        config.data, revision, unified=unified,
    )

    execute_filtering(run, config, cfg, associated, {"family_membership": assoc_files["family_membership"]})
    return run


def resolve_tracking_parent(config, input_run):
    parent = Path(input_run).expanduser().resolve()
    if not parent.is_dir():
        raise FileNotFoundError(parent)
    manifest = json.loads((parent / "run_manifest.json").read_text())
    if manifest["stages"].get("tracking") != "COMPLETED":
        raise ValueError("Input Run has no completed Tracking stage")
    meta = verify_stage(parent, "tracking")
    old = stage_config(parent, "tracking")
    if str(old["experiment"]["date"]) != str(config.data["experiment"]["date"]):
        raise ValueError("Tracking input date mismatch")
    if (old.get("tracking") or {}) != _params(config, "tracking"):
        raise ValueError("Parent Tracking configuration differs from this experiment")
    if meta["implementation"] != config.implementation_method("tracking"):
        raise ValueError("Parent Tracking method mismatch")
    origin = stage_provenance(parent, "tracking")
    if manifest["stages"].get("detection") == "COMPLETED":
        detection_run = parent
    elif origin.get("input_stage") == "detection" and origin.get("input_run"):
        detection_run = Path(origin["input_run"]).resolve()
    else:
        raise ValueError("Missing verifiable Detection ancestor")
    det_root, det_dir, _ = resolve_detection_parent(config, detection_run)
    def output(key):
        p = (parent / meta["outputs"][key]["path"]).resolve()
        if not p.is_relative_to(parent):
            raise ValueError("Artifact path escapes parent Run")
        return p
    provenance = json.loads(output("tracking_provenance").read_text())
    if (str(provenance.get("requested_date")) != str(config.data["experiment"]["date"])
            or execution_method("tracking", provenance.get("method", "")) != config.implementation_method("tracking")
            or Path(provenance["detection_dir"]).resolve() != det_dir):
        raise ValueError("Tracking metadata incompatible with its Detection ancestor")
    observed = pd.read_csv(output("track_states"))
    owned = np.load(output("track_ownership"))
    detected = load_live_tracking_input(det_dir)
    saved_dir = output("track_ownership").parent
    registered_inputs = {
        "tracking_input_activation",
        "tracking_input_component_labels",
        "tracking_observation_manifest",
    }
    present_inputs = registered_inputs.intersection(meta["outputs"])

    if present_inputs and present_inputs != registered_inputs:
        raise ValueError("Incomplete registered Tracking input artifacts")

    if present_inputs:
        active_path = output("tracking_input_activation")
        labels_path = output("tracking_input_component_labels")
    else:
        # Backward compatibility for original E12 runs.
        active_path = saved_dir / "tracking_input_activation_p04.npy"
        labels_path = saved_dir / "tracking_input_component_labels.npy"
    if not active_path.is_file() or not labels_path.is_file():
        raise ValueError("Parent missing original post-pre-size tracking inputs")
    active = np.load(active_path).astype(bool)
    labels = np.load(labels_path)
    if (active.shape != detected.patch_activation_grid4.shape
            or labels.shape != detected.raw_component_labels.shape
            or owned.shape != labels.shape):
        raise ValueError("Tracking input shapes disagree with Detection")
    usable = detected.manifest_df["usable_detection"].astype(bool).to_numpy()
    if (np.any(active & ~detected.patch_activation_grid4)
            or np.any((labels[usable] > 0) != active[usable])
            or np.any(active[~usable])
            or np.any(labels[~usable] != -1)
            or np.any((owned > 0) & ~active)):
        raise ValueError("Saved tracking input inconsistent with Detection")
    required_states = {"state", "track_id", "pair_index", "birth_r_min_px"}
    total_tracks = int(provenance["total_tracks"])
    if (not required_states.issubset(observed.columns)
            or not observed["pair_index"].isin(detected.manifest_df["pair_index"]).all()
            or (observed.empty and (total_tracks != 0 or owned.any()))
            or (not observed.empty and total_tracks == 0)):
        raise ValueError("Invalid Tracking state rows")
    detected = replace(detected, patch_activation_grid4=active,
                       raw_component_labels=labels.astype(np.int32))
    tracking = TrackingOutput(
        manifest_df=detected.manifest_df,
        track_states_df=observed,
        patch_component_labels=detected.raw_component_labels,
        patch_activation_grid4=detected.patch_activation_grid4,
        frame_cache=detected.frame_cache,
        geometry=detected.geometry,
        total_tracks=int(provenance["total_tracks"]),
        track_ownership_masks=np.asarray(owned, dtype=np.int32),
        tracking_method=config.implementation_method("tracking"),
        tracking_parameters=provenance.get("parameters"),
        dataset_metadata=detected.dataset_metadata,
    )
    return parent, tracking, meta, det_root, (active_path, labels_path)


def execute_from_tracking(config, *, input_run, until, run_dir,
                          visualize=None, unified=False):
    order = stages_until(until)
    if len(order) not in (4, 5):
        raise ValueError("Tracking input supports association or gates only")
    for item in order[3:]:
        if config.vis_mode(item.name.value, visualize) != "off":
            raise NotImplementedError("Visualization is not integrated")
    if config.implementation_method("association") != "identity" or config.implementation_method("filtering") != "consecutive_size_qualified":
        raise ValueError("Only Identity/Consecutive-Qualified Gates supported")
    filtering = _params(config, "filtering")
    if (filtering.get("outward_split") or {}).get("enabled", False):
        raise ValueError("Outward Split is excluded")
    pers = filtering.get("persistence") or {}
    if pers.get("method", "consecutive_size_qualified") != "consecutive_size_qualified":
        raise ValueError("Unsupported gate persistence method")
    parent, tracking, parent_meta, detection_run, extra = resolve_tracking_parent(config, input_run)
    target = check_stage_destination(
        run_dir, "association", unified=unified
    )
    from cme_pipeline.core.run_layout import _hash_file
    extra_hashes = {file.name: {"path": str(file.relative_to(parent)), "sha256": _hash_file(file)}
                    for file in extra}
    cfg = PipelineConfig()
    cfg.date_str = int(config.data["experiment"]["date"])
    cfg.tracking.method = config.implementation_method("tracking")
    cfg.association.method = "identity"
    cfg.birth_gate.max_birth_radius_px = float(filtering.get("birth_max_radius_px", 30))
    cfg.size_gate.min_detected_patches = int(pers.get("min_detected_patches", 10))
    cfg.size_gate.min_observed_pairs = int(pers.get("min_observed_pairs", 3))
    cfg.size_gate.size_qualified_persistence = True
    cfg.size_gate.consecutive_size_qualified = True
    revision = _revision()
    prepare_stage_run(target, "association", config.data, revision, {
        "mode": "explicit_input_run", "input_run": str(parent),
        "input_stage": "tracking", "detection_ancestor": str(detection_run),
        "input_outputs": parent_meta["outputs"], "extra_inputs": extra_hashes,
    }, unified=unified)
    assoc, outputs = execute_association(
        target, config, cfg, tracking, {"parent_run": str(parent)},
    )
    if len(order) == 4:
        return target
    begin_internal_stage(
        target, "filtering", "association",
        config.data, revision, unified=unified,
    )

    execute_filtering(target, config, cfg, assoc, {"family_membership": outputs["family_membership"]})
    return target


def restore_association(membership: pd.DataFrame, edges: pd.DataFrame,
                        tracking, *, birth_radius_px: float) -> AssociationOutput:
    """Restore canonical identity membership and gate-dependent anchor eligibility.

    Family identity comes *only* from stored Association output. Gate anchors
    are evaluated from original observed birth_r_min_px against the current
    gate threshold, so threshold experiments do not re-run Association.
    """
    required = {"pair_index", "track_id", "family_id", "is_solar_root_anchor",
                "membership_status", "link_type"}
    if not required.issubset(membership.columns):
        raise ValueError("Saved Association membership has missing columns")
    if membership[list(("pair_index", "track_id"))].duplicated().any():
        raise ValueError("Duplicate pair/track membership")
    observed = tracking.track_states_df
    observed = observed.loc[observed["state"] == "OBSERVED", ["pair_index", "track_id"]].copy()
    saved_keys = membership[["pair_index", "track_id"]].copy()
    if (len(saved_keys) != len(observed)
            or set(map(tuple, saved_keys.to_numpy())) != set(map(tuple, observed.to_numpy()))):
        raise ValueError("Association observations differ from verified Tracking states")
    if not membership["link_type"].eq("DIRECT_IDENTITY_MAPPING").all():
        raise ValueError("Only stored Identity Association memberships are supported")
    family_members = {}
    track_to_family = {}
    for tid, group in membership.groupby("track_id", sort=True):
        tid = int(tid)
        fids = group["family_id"].unique().tolist()
        expected = f"FAM_T{tid:02d}"
        if fids != [expected]:
            raise ValueError(f"Non-canonical or inconsistent identity family for track {tid}")
        track_to_family[tid] = expected
        family_members[expected] = [tid]
        recorded_anchors = group["is_solar_root_anchor"].unique().tolist()
        if len(recorded_anchors) != 1 or not isinstance(recorded_anchors[0], (bool, np.bool_)):
            raise ValueError(f"Inconsistent saved anchor flag for track {tid}")
    if not np.isfinite(birth_radius_px) or birth_radius_px <= 0:
        raise ValueError("birth_max_radius_px must be finite and positive")
    family_anchors = {}
    first = tracking.track_states_df.loc[
        tracking.track_states_df["state"] == "OBSERVED"
    ].sort_values(["track_id", "pair_index"]).groupby("track_id").first()
    if "birth_r_min_px" not in first.columns:
        raise ValueError("Tracking state lacks birth_r_min_px; cannot evaluate birth Gate")
    for tid, family in track_to_family.items():
        rmin = float(first.loc[tid, "birth_r_min_px"])
        if np.isfinite(rmin) and rmin <= birth_radius_px:
            family_anchors[family] = [tid]
    return AssociationOutput(
        tracking_output=tracking,
        recovery_output=None,
        track_to_family=track_to_family,
        family_members=family_members,
        family_anchors=family_anchors,
        edges_df=edges,
        track_membership_df=membership,
        candidate_family_count=len(family_members),
    )


def resolve_association_parent(config, input_run):
    parent = Path(input_run).expanduser().resolve()
    if not parent.is_dir():
        raise FileNotFoundError(parent)
    manifest = json.loads((parent / "run_manifest.json").read_text())
    if manifest["stages"].get("association") != "COMPLETED":
        raise ValueError("Input Run has no completed Association stage")
    stage = verify_stage(parent, "association")
    if stage.get("implementation") != "identity" or config.implementation_method("association") != "identity":
        raise ValueError("Only saved Identity Association is currently supported")
    old = stage_config(parent, "association")
    if str(old["experiment"]["date"]) != str(config.data["experiment"]["date"]):
        raise ValueError("Association Run date mismatch")
    if (old.get("association") or {}) != _params(config, "association"):
        raise ValueError("Association configuration changed; create a new Association Run")

    origin = stage_provenance(parent, "association")
    if manifest["stages"].get("tracking") == "COMPLETED":
        tracking_parent = parent
    elif origin.get("input_stage") == "tracking" and origin.get("input_run"):
        tracking_parent = Path(origin["input_run"]).resolve()
    else:
        raise ValueError("Association Run has no verifiable Tracking ancestor")
    tracking_root, tracking, tracking_meta, detection_root, extra = resolve_tracking_parent(
        config, tracking_parent
    )

    def artifact(key):
        item = stage["outputs"][key]
        file = (parent / item["path"]).resolve()
        if not file.is_relative_to(parent):
            raise ValueError("Association artifact outside its Run")
        return file

    membership = pd.read_csv(artifact("family_membership"))
    edges = pd.read_csv(artifact("association_decisions"))
    gate_radius = float((_params(config, "filtering")).get("birth_max_radius_px", 30.0))
    association = restore_association(
        membership, edges, tracking, birth_radius_px=gate_radius
    )
    # The saved anchor flag represents the *original* association threshold,
    # and must agree with original tracking birth radii. The new Gate threshold
    # is applied separately above, enabling parameter sweeps.
    original_radius = float((old.get("filtering") or {}).get("birth_max_radius_px", 30.0))
    original_anchor_ids = {
        tid for tid, group in membership.groupby("track_id")
        if bool(group["is_solar_root_anchor"].iloc[0])
    }
    recorded = restore_association(membership, edges, tracking,
                                   birth_radius_px=original_radius)
    inferred = {tid for ids in recorded.family_anchors.values() for tid in ids}
    if original_anchor_ids != inferred:
        raise ValueError("Saved Association anchor flags do not match source Tracking radii")
    return parent, stage, tracking_root, tracking_meta, detection_root, association


def execute_from_association(config, *, input_run, until, run_dir,
                             visualize=None, unified=False):
    if len(stages_until(until)) != 5:
        raise ValueError("Association input currently supports --until gates only")
    if config.vis_mode("filtering", visualize) != "off":
        raise NotImplementedError("Gate visualization is not integrated")
    filtering = _params(config, "filtering")
    if config.implementation_method("filtering") != "consecutive_size_qualified":
        raise ValueError("Only consecutive-size-qualified Gates supported")
    if (filtering.get("outward_split") or {}).get("enabled", False):
        raise ValueError("Outward split is not part of the baseline")
    persistence = filtering.get("persistence") or {}
    if persistence.get("method", "consecutive_size_qualified") != "consecutive_size_qualified":
        raise ValueError("Unsupported persistence method")
    parent, stage, tracking_root, tracking_meta, detection_root, assoc = resolve_association_parent(
        config, input_run
    )
    output = check_stage_destination(
        run_dir, "filtering", unified=unified
    )
    cfg = PipelineConfig()
    cfg.date_str = int(config.data["experiment"]["date"])
    cfg.association.method = "identity"
    cfg.birth_gate.max_birth_radius_px = float(filtering.get("birth_max_radius_px", 30.0))
    cfg.size_gate.min_detected_patches = int(persistence.get("min_detected_patches", 10))
    cfg.size_gate.min_observed_pairs = int(persistence.get("min_observed_pairs", 3))
    cfg.size_gate.size_qualified_persistence = True
    cfg.size_gate.consecutive_size_qualified = True
    if cfg.size_gate.min_detected_patches < 1 or cfg.size_gate.min_observed_pairs < 1:
        raise ValueError("Filtering persistence thresholds must be >=1")
    prepare_stage_run(output, "filtering", config.data, _revision(), {
        "mode": "explicit_input_run",
        "input_run": str(parent),
        "input_stage": "association",
        "tracking_ancestor": str(tracking_root),
        "detection_ancestor": str(detection_root),
        "input_outputs": stage["outputs"],
        "tracking_outputs": tracking_meta["outputs"],
    }, unified=unified)
    execute_filtering(output, config, cfg, assoc, {
        "parent_run": str(parent),
        "family_membership": stage["outputs"]["family_membership"]["path"],
    })
    return output
