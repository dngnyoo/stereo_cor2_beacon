"""Read-only discovery of verified stage artifacts across Run layouts."""
import json
from pathlib import Path

from cme_pipeline.core.algorithm_names import stage_name, stage_statuses
from cme_pipeline.core.run_layout import verify_stage, stage_config, _saved_metadata_path
from cme_pipeline.core.standard_stages import STAGE_BY_NAME


def _load_run_summary(root):
    """Read grouped Full Run or completed historical R1 ablation."""
    full = root / "full_run_summary.json"
    ablation = root / "ablation_summary.json"

    if full.is_file():
        return json.loads(full.read_text())

    if ablation.is_file():
        summary = json.loads(ablation.read_text())

        if summary.get("status") != "COMPLETED":
            raise ValueError(f"Incomplete ablation Run: {root}")

        # Historical ablation steps were appended only after
        # successful verification and have no status field.
        return {
            **summary,
            "steps": [
                {**row, "status": "COMPLETED"}
                for row in summary.get("steps", [])
            ],
        }

    raise FileNotFoundError(f"No Run summary in {root}")


def _summary_stage_root(root, stage):
    """Resolve a completed stage recorded in a grouped Run."""
    summary = _load_run_summary(root)

    rows = [
        row for row in summary.get("steps", [])
        if stage_name(row.get("stage")) == stage
        and row.get("status") == "COMPLETED"
    ]

    if len(rows) != 1:
        raise ValueError(
            f"Expected one completed {stage} record in {root}"
        )

    child = Path(rows[0]["run"]).expanduser()

    if not child.is_absolute():
        child = root / child

    child = child.resolve()

    if child == root or not child.is_relative_to(root):
        raise ValueError(
            f"Stage Run escapes its grouped Run: {child}"
        )

    return child


def _parent_scope(manifest, inherited_limit=None):
    """Resolve external parent and its maximum inheritable Stage."""
    provenance = manifest.get("input_provenance") or {}
    parent = provenance.get("input_run")
    limit = inherited_limit

    if parent and manifest.get("schema_version") == 2:
        stage = stage_name(provenance.get("input_stage"))

        if stage not in STAGE_BY_NAME:
            raise ValueError("V2 parent requires a valid input_stage")

        ordinal = STAGE_BY_NAME[stage].ordinal

        limit = (
            ordinal if limit is None
            else min(limit, ordinal)
        )

    return parent, limit


def resolve_stage_run(root, stage):
    """Find the nearest verified stage in a Run or explicit ancestry."""
    stage = stage_name(stage)
    if stage not in STAGE_BY_NAME:
        raise ValueError(f"Unknown stage: {stage}")

    current = Path(root).expanduser().resolve()
    seen = set()
    max_inherited_ordinal = None

    while True:
        if (max_inherited_ordinal is not None
                and STAGE_BY_NAME[stage].ordinal > max_inherited_ordinal):
            raise ValueError(
                f"Stage {stage} exceeds inherited parent scope"
            )

        if current in seen:
            raise ValueError(
                f"Cyclic input_run provenance: {current}"
            )

        seen.add(current)
        manifest_path = current / "run_manifest.json"

        if not manifest_path.is_file():
            summary = _load_run_summary(current)
            local = [
                row for row in summary.get("steps", [])
                if stage_name(row.get("stage")) == stage
                and row.get("status") == "COMPLETED"
            ]

            if local:
                current = _summary_stage_root(current, stage)
                continue

            if (current / "ablation_summary.json").is_file():
                if STAGE_BY_NAME[stage].ordinal > STAGE_BY_NAME["filtering"].ordinal:
                    raise ValueError(
                        f"No completed {stage} in ablation Run {current}"
                    )

                baseline = Path(summary["baseline"]).expanduser()

                if not baseline.is_absolute():
                    raise ValueError("Expected absolute baseline Run")

                current = baseline.resolve()
                continue

            raise ValueError(
                f"No completed {stage} in grouped Run {current}"
            )

        manifest = json.loads(manifest_path.read_text())

        if stage_statuses(manifest).get(stage) == "COMPLETED":
            verify_stage(current, stage)
            return current

        parent, max_inherited_ordinal = _parent_scope(
            manifest, max_inherited_ordinal
        )

        if not parent:
            raise ValueError(
                f"No completed {stage} in ancestry of {root}"
            )

        parent = Path(parent).expanduser()

        if not parent.is_absolute():
            raise ValueError(
                f"Expected absolute parent run path: {parent}"
            )

        current = parent.resolve()


def resolve_artifact(root, stage, key):
    """Return the authoritative verified path for a registered output."""
    stage_root = resolve_stage_run(root, stage)

    metadata_path = (
        stage_root
        / STAGE_BY_NAME[stage].folder
        / "metadata.json"
    )

    metadata = json.loads(metadata_path.read_text())

    if key not in metadata["outputs"]:
        raise KeyError(f"Unregistered artifact: {stage}/{key}")

    path = (
        stage_root / metadata["outputs"][key]["path"]
    ).resolve()

    if not path.is_relative_to(stage_root):
        raise ValueError(
            f"Artifact path escapes Stage Run: {path}"
        )

    return path


def completed_stage_runs(root, *, include_ancestry=False):
    """List completed Stage roots without reading large science arrays."""
    root = Path(root).expanduser().resolve()
    current = root
    seen = set()
    available = {}
    max_inherited_ordinal = None

    while True:
        if current in seen:
            raise ValueError(f"Cyclic run ancestry: {current}")

        seen.add(current)
        manifest_path = current / "run_manifest.json"

        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())

            for stage, status in stage_statuses(manifest).items():
                if stage in STAGE_BY_NAME and status == "COMPLETED":
                    if (max_inherited_ordinal is None
                            or STAGE_BY_NAME[stage].ordinal <= max_inherited_ordinal):
                        available.setdefault(stage, current)

            if not include_ancestry:
                break

            parent, max_inherited_ordinal = _parent_scope(
                manifest, max_inherited_ordinal
            )

            if not parent:
                break

            parent = Path(parent).expanduser()

            if not parent.is_absolute():
                raise ValueError(
                    f"Expected absolute parent run path: {parent}"
                )

            current = parent.resolve()
            continue

        summary = _load_run_summary(current)
        for stage in STAGE_BY_NAME:
            if (max_inherited_ordinal is not None
                    and STAGE_BY_NAME[stage].ordinal > max_inherited_ordinal):
                continue

            rows = [
                row for row in summary.get("steps", [])
                if stage_name(row.get("stage")) == stage
                and row.get("status") == "COMPLETED"
            ]

            if rows:
                child = _summary_stage_root(current, stage)
                available.setdefault(stage, child)

        if (include_ancestry
                and (current / "ablation_summary.json").is_file()):
            gates_ordinal = STAGE_BY_NAME["filtering"].ordinal

            max_inherited_ordinal = (
                gates_ordinal if max_inherited_ordinal is None
                else min(max_inherited_ordinal, gates_ordinal)
            )

            baseline = Path(summary["baseline"]).expanduser()

            if not baseline.is_absolute():
                raise ValueError("Expected absolute baseline Run")

            current = baseline.resolve()
            continue

        break

    return {
        stage: available[stage]
        for stage in STAGE_BY_NAME
        if stage in available
    }


def resolve_input_run(root, until, *, continuous=False):
    """Select a verified parent from a grouped Full Run.

    Explicit standalone Run inputs retain the original CLI policy.
    """
    until = stage_name(until)
    root = Path(root).expanduser().resolve()

    if (root / "run_manifest.json").is_file():
        return root

    if not (root / "full_run_summary.json").is_file():
        raise FileNotFoundError(root / "run_manifest.json")

    if continuous:
        required = {
            "tracking": "detection",
            "association": "detection",
            "filtering": "detection",
            "recovery": "filtering",
            "segmentation": "recovery",
            "catalog": "segmentation",
            "validation": "catalog",
        }
    else:
        required = {
            "tracking": "detection",
            "association": "tracking",
            "filtering": "association",
            "recovery": "filtering",
            "segmentation": "recovery",
            "catalog": "segmentation",
            "validation": "catalog",
        }

    if until not in required:
        raise ValueError(f"Unsupported parent target: {until}")

    parent_stage = required[until]
    parent = resolve_stage_run(root, parent_stage)

    manifest = json.loads(
        (parent / "run_manifest.json").read_text()
    )

    # Existing runners dispatch according to the latest completed stage.
    # Do not silently select a grouped child beyond the requested parent.
    completed = [
        stage for stage in STAGE_BY_NAME
        if stage_statuses(manifest).get(stage) == "COMPLETED"
    ]

    if not completed or completed[-1] != parent_stage:
        raise ValueError(
            f"Grouped Run cannot expose {parent_stage} as an "
            f"independent parent. Completed stages: {completed}. "
            "Use an explicit compatible partial Run."
        )

    return parent


class StageArtifacts:
    """Verified read-only snapshot of one completed Stage."""

    LEGACY_TRACKING_OUTPUTS = {
        "tracking_observation_manifest":
            ("tables", "live_observation_manifest.csv"),
        "tracking_input_activation":
            ("arrays", "tracking_input_activation_p04.npy"),
        "tracking_input_component_labels":
            ("arrays", "tracking_input_component_labels.npy"),
    }

    def __init__(self, root, stage):
        self.stage = stage_name(stage)
        self.root = resolve_stage_run(root, stage)

        # Read the original metadata after resolve_stage_run verifies its files.
        self.metadata = json.loads(_saved_metadata_path(self.root, self.stage).read_text())

    def path(self, key):
        outputs = self.metadata["outputs"]

        if key not in outputs:
            raise KeyError(
                f"Unregistered artifact: {self.stage}/{key}"
            )

        path = (
            self.root / outputs[key]["path"]
        ).resolve()

        if not path.is_relative_to(self.root):
            raise ValueError(f"Artifact escapes Run: {path}")

        return path

    def historical_tracking_path(self, key):
        """Compatibility for pre-F11-C4 Tracking outputs.

        Legacy unregistered files lack an original metadata SHA256.
        """
        if self.stage != "tracking":
            raise ValueError("Expected Tracking Stage")

        if key not in self.LEGACY_TRACKING_OUTPUTS:
            raise KeyError(key)

        if key in self.metadata["outputs"]:
            return self.path(key)

        import warnings

        warnings.warn(
            f"Historical unregistered Tracking artifact: {key}; "
            "original metadata hash unavailable",
            RuntimeWarning,
            stacklevel=2,
        )

        folder, name = self.LEGACY_TRACKING_OUTPUTS[key]

        path = (
            self.root / STAGE_BY_NAME["tracking"].folder
            / "data" / folder / name
        ).resolve()

        if not path.is_relative_to(self.root):
            raise ValueError(f"Artifact escapes Run: {path}")

        if not path.is_file():
            raise FileNotFoundError(path)

        return path

    def config_snapshot(self):
        return stage_config(self.root, self.stage)
