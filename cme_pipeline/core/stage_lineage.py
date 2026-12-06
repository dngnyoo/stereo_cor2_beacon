"""Read-only stage discovery through explicit standard Run ancestry."""
import json
from pathlib import Path

from cme_pipeline.core.run_layout import verify_stage
from cme_pipeline.core.standard_stages import STAGE_BY_NAME


def resolve_stage_run(root, stage):
    """Find the nearest completed stage, following only recorded parent runs."""
    if stage not in STAGE_BY_NAME:
        raise ValueError(f"Unknown stage: {stage}")
    current = Path(root).expanduser().resolve()
    seen = set()
    while True:
        if current in seen:
            raise ValueError(f"Cyclic input_run provenance: {current}")
        seen.add(current)
        manifest = json.loads((current / "run_manifest.json").read_text())
        if manifest["stages"].get(stage) == "COMPLETED":
            verify_stage(current, stage)
            return current
        parent = (manifest.get("input_provenance") or {}).get("input_run")
        if not parent:
            raise ValueError(f"No completed {stage} in ancestry of {root}")
        parent = Path(parent).expanduser()
        if not parent.is_absolute():
            raise ValueError(f"Expected absolute parent run path: {parent}")
        current = parent.resolve()
