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
