"""Sequential orchestration of the canonical nine-stage V2 Run."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from time import monotonic

from cme_pipeline.core.run_layout import (
    verify_stage,
    fail_stage,
    _write_json,
)
from cme_pipeline.core.standard_stages import (
    STAGES,
    STAGE_BY_NAME,
)
from cme_pipeline.standard_runner import (
    execute_to_gates,
    _revision,
)
from cme_pipeline.standard_full_orchestrator import (
    _apply_verified_geometry,
    _ensure_seeds,
)
from cme_pipeline.standard_recovery_parent import (
    execute_from_gates,
)
from cme_pipeline.standard_segmentation_parent import (
    execute_from_recovery,
)
from cme_pipeline.standard_catalog_parent import (
    execute_from_segmentation,
)
from cme_pipeline.standard_seeds_validation_parent import (
    execute_from_catalog,
)


def run_full_unified(config, *, until, run_dir, visualize=None):
    """Execute a fresh V2 Run from preprocessing."""
    return _run(config, until=until, run_dir=run_dir)


def run_from_parent_unified(
    config, *, input_run, input_stage, until, run_dir, visualize=None,
):
    """Reuse a completed parent prefix and execute the remaining stages."""
    return _run(
        config, until=until, run_dir=run_dir,
        input_run=input_run, input_stage=input_stage,
    )


def _run(config, *, until, run_dir, input_run=None, input_stage=None):
    from cme_pipeline.core.stage_lineage import (
        resolve_stage_run, completed_stage_runs,
    )
    from cme_pipeline.standard_upstream_parent import execute_from_detection
    from cme_pipeline.standard_upstream_parent import execute_from_tracking
    from cme_pipeline.standard_upstream_parent import execute_from_association

    if until not in STAGE_BY_NAME:
        raise ValueError(f"Unknown Stage: {until}")

    branching = input_stage is not None
    last = STAGE_BY_NAME[until].ordinal
    first = 0
    if branching:
        if input_stage not in (
            "detection", "tracking", "association", "gates",
            "recovery", "segmentation", "catalog",
        ):
            raise ValueError(f"Unsupported input Stage: {input_stage}")
        first = STAGE_BY_NAME[input_stage].ordinal
        if first >= last:
            raise ValueError("Target Stage must follow input Stage")

    config = copy.deepcopy(config)
    target = Path(run_dir).expanduser().resolve()
    if target.exists():
        raise FileExistsError(target)

    parent = resolve_stage_run(input_run, input_stage) if branching else None
    if parent is not None and target.is_relative_to(parent):
        raise ValueError("Output Run must be separate from parent")

    exp = config.data["experiment"]
    continuous = "start_date" in exp
    if continuous:
        if config.data.get("catalog", {}).get("rsun_px") is not None:
            raise ValueError("CPE requires per-observation geometry")
        if until == "validation" and config.method("validation") != "external_catalogs":
            raise ValueError("CPE requires external_catalogs validation")

    started = monotonic()
    summary = {
        "date": str(exp["date"]),
        "source_revision": _revision(),
        "target_stage": until,
        "status": "RUNNING",
        "run_layout": (
            "unified_explicit_parent_v2" if branching
            else "unified_stage_directories_v2"
        ),
        "steps": [],
        "execution_groups": [],
    }
    if branching:
        summary.update(input_run=str(parent), input_stage=input_stage)
    if continuous:
        summary.update(
            evaluation_start_date=exp["start_date"],
            evaluation_end_date=exp["end_date"],
        )

    def save():
        summary["elapsed_seconds"] = monotonic() - started
        if (target / "run_manifest.json").is_file():
            _write_json(target / "full_run_summary.json", summary)

    def record(names, began, previous):
        for i, name in enumerate(names):
            verify_stage(target, name)
            source = previous if i == 0 else target
            summary["steps"].append({
                "stage": name,
                "run": str(target),
                "parent_run": str(source) if source is not None else None,
                "status": "COMPLETED",
            })
        summary["execution_groups"].append({
            "stages": names,
            "run": str(target),
            "elapsed_seconds": monotonic() - began,
        })
        save()
        print("COMPLETED:", ", ".join(names), flush=True)

    runners = {
        "tracking": execute_from_detection,
        "association": execute_from_tracking,
        "gates": execute_from_association,
        "recovery": execute_from_gates,
        "segmentation": execute_from_recovery,
        "catalog": execute_from_segmentation,
        "validation": execute_from_catalog,
    }

    try:
        next_ordinal = first + 1
        if not branching:
            end = min(last, 5)
            began = monotonic()
            execute_to_gates(
                config, until=STAGES[end - 1].name.value,
                run_dir=target, visualize="off",
                p16_visualize="off", unified=True,
            )
            record([s.name.value for s in STAGES[:end]], began, None)
            parent = target
            next_ordinal = end + 1

        if last >= 8 and not continuous:
            preprocessing = (
                resolve_stage_run(input_run, "preprocessing")
                if branching else target
            )
            _apply_verified_geometry(config, preprocessing)
        if until == "validation" and not continuous and (
            config.data.get("validation") or {}
        ).get("method", "seeds") == "seeds":
            _ensure_seeds(config)

        while next_ordinal <= last:
            stage = STAGES[next_ordinal - 1].name.value
            end = min(5, last) if next_ordinal in (3, 4) else next_ordinal
            began = monotonic()
            if not branching:
                print(f"[{next_ordinal:02d}] {stage}", flush=True)
            runners[stage](
                config, input_run=parent,
                until=STAGES[end - 1].name.value,
                run_dir=target, visualize="off", unified=True,
            )
            record(
                [s.name.value for s in STAGES[next_ordinal - 1:end]],
                began, parent,
            )
            parent = target
            next_ordinal = end + 1

        expected = {s.name.value for s in STAGES[first:last]}
        actual = set(completed_stage_runs(target))
        if actual != expected:
            raise ValueError(f"Unexpected local stages: {actual}")

        summary["status"] = "COMPLETED"
        save()
        return target

    except Exception as exc:
        manifest_path = target / "run_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            for stage, status in manifest["stages"].items():
                if status == "RUNNING":
                    fail_stage(target, stage, exc)
        summary["status"] = "FAILED"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        save()
        raise
