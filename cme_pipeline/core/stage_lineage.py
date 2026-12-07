"""Read-only discovery of verified stage artifacts across Run layouts."""
import json
from pathlib import Path

from cme_pipeline.core.run_layout import verify_stage
from cme_pipeline.core.standard_stages import STAGE_BY_NAME


def _summary_stage_root(root, stage):
    """Resolve a completed stage recorded in a grouped Full Run."""
    summary = json.loads(
        (root / "full_run_summary.json").read_text()
    )

    rows = [
        row for row in summary.get("steps", [])
        if row.get("stage") == stage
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
            f"Stage Run escapes its Full Run: {child}"
        )

    return child


def resolve_stage_run(root, stage):
    """Find the nearest verified stage in a Run or explicit ancestry."""
    if stage not in STAGE_BY_NAME:
        raise ValueError(f"Unknown stage: {stage}")

    current = Path(root).expanduser().resolve()
    seen = set()

    while True:
        if current in seen:
            raise ValueError(
                f"Cyclic input_run provenance: {current}"
            )

        seen.add(current)
        manifest_path = current / "run_manifest.json"

        if not manifest_path.is_file():
            summary_path = current / "full_run_summary.json"

            if not summary_path.is_file():
                raise FileNotFoundError(manifest_path)

            current = _summary_stage_root(current, stage)
            continue

        manifest = json.loads(manifest_path.read_text())

        if manifest["stages"].get(stage) == "COMPLETED":
            verify_stage(current, stage)
            return current

        parent = (
            manifest.get("input_provenance") or {}
        ).get("input_run")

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

    while True:
        if current in seen:
            raise ValueError(f"Cyclic run ancestry: {current}")

        seen.add(current)
        manifest_path = current / "run_manifest.json"

        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())

            for stage, status in manifest["stages"].items():
                if stage in STAGE_BY_NAME and status == "COMPLETED":
                    available.setdefault(stage, current)

            if not include_ancestry:
                break

            parent = (
                manifest.get("input_provenance") or {}
            ).get("input_run")

            if not parent:
                break

            parent = Path(parent).expanduser()

            if not parent.is_absolute():
                raise ValueError(
                    f"Expected absolute parent run path: {parent}"
                )

            current = parent.resolve()
            continue

        summary_path = current / "full_run_summary.json"

        if not summary_path.is_file():
            raise FileNotFoundError(manifest_path)

        summary = json.loads(summary_path.read_text())
        for stage in STAGE_BY_NAME:
            rows = [
                row for row in summary.get("steps", [])
                if row.get("stage") == stage
                and row.get("status") == "COMPLETED"
            ]

            if rows:
                child = _summary_stage_root(current, stage)
                available.setdefault(stage, child)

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
    root = Path(root).expanduser().resolve()

    if (root / "run_manifest.json").is_file():
        return root

    if not (root / "full_run_summary.json").is_file():
        raise FileNotFoundError(root / "run_manifest.json")

    if continuous:
        required = {
            "tracking": "detection",
            "association": "detection",
            "gates": "detection",
            "recovery": "gates",
            "segmentation": "recovery",
            "catalog": "segmentation",
            "validation": "catalog",
        }
    else:
        required = {
            "tracking": "detection",
            "association": "tracking",
            "gates": "association",
            "recovery": "gates",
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
        if manifest["stages"].get(stage) == "COMPLETED"
    ]

    if not completed or completed[-1] != parent_stage:
        raise ValueError(
            f"Grouped Run cannot expose {parent_stage} as an "
            f"independent parent. Completed stages: {completed}. "
            "Use an explicit compatible partial Run."
        )

    return parent
