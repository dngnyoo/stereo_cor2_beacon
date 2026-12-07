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


def run_full_unified(
    config, *, until, run_dir, visualize=None,
):
    """Create one V2 Run and execute its selected stages sequentially.

    Scientific calculations are delegated to the existing Stage writers.
    """
    if until not in STAGE_BY_NAME:
        raise ValueError(f"Unknown Stage: {until}")

    config = copy.deepcopy(config)

    target = Path(run_dir).expanduser().resolve()

    if target.exists():
        raise FileExistsError(target)

    exp = config.data["experiment"]
    continuous = "start_date" in exp
    ordinal = STAGE_BY_NAME[until].ordinal

    if continuous:
        if config.data.get("catalog", {}).get("rsun_px") is not None:
            raise ValueError(
                "CPE requires per-observation geometry"
            )

        if until == "validation" and (
            config.method("validation") != "external_catalogs"
        ):
            raise ValueError(
                "CPE requires external_catalogs validation"
            )

    started = monotonic()

    summary = {
        "date": str(exp["date"]),
        "source_revision": _revision(),
        "target_stage": until,
        "status": "RUNNING",
        "run_layout": "unified_stage_directories_v2",
        "steps": [],
        "execution_groups": [],
    }

    if continuous:
        summary.update(
            evaluation_start_date=exp["start_date"],
            evaluation_end_date=exp["end_date"],
        )

    def save():
        summary["elapsed_seconds"] = monotonic() - started

        if (target / "run_manifest.json").is_file():
            _write_json(
                target / "full_run_summary.json",
                summary,
            )

    def record(names, began):
        for name in names:
            verify_stage(target, name)

            summary["steps"].append({
                "stage": name,
                "run": str(target),
                "parent_run": (
                    None if name == "preprocessing"
                    else str(target)
                ),
                "status": "COMPLETED",
            })

        summary["execution_groups"].append({
            "stages": list(names),
            "run": str(target),
            "elapsed_seconds": monotonic() - began,
        })

        save()

        print(
            "COMPLETED:", ", ".join(names),
            flush=True,
        )

    try:
        upstream = (
            until if ordinal <= 5 else "gates"
        )

        began = monotonic()

        execute_to_gates(
            config,
            until=upstream,
            run_dir=target,
            visualize="off",
            p16_visualize="off",
            unified=True,
        )

        record(
            [
                s.name.value
                for s in STAGES[:min(ordinal, 5)]
            ],
            began,
        )

        if ordinal >= 8 and not continuous:
            _apply_verified_geometry(config, target)

        if until == "validation" and (
            not continuous
            and (config.data.get("validation") or {}).get(
                "method", "seeds"
            ) == "seeds"
        ):
            _ensure_seeds(config)

        runners = (
            ("recovery", execute_from_gates),
            ("segmentation", execute_from_recovery),
            ("catalog", execute_from_segmentation),
            ("validation", execute_from_catalog),
        )

        for stage, runner in runners:
            if STAGE_BY_NAME[stage].ordinal > ordinal:
                break

            began = monotonic()

            print(
                f"[{STAGE_BY_NAME[stage].ordinal:02d}] {stage}",
                flush=True,
            )

            runner(
                config,
                input_run=target,
                until=stage,
                run_dir=target,
                visualize="off",
                unified=True,
            )

            record([stage], began)

        summary["status"] = "COMPLETED"
        save()

        return target

    except Exception as exc:
        manifest_path = target / "run_manifest.json"

        if manifest_path.is_file():
            manifest = json.loads(
                manifest_path.read_text()
            )

            for stage, status in manifest["stages"].items():
                if status == "RUNNING":
                    fail_stage(target, stage, exc)

        summary["status"] = "FAILED"
        summary["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

        save()

        raise



def run_from_parent_unified(
    config, *, input_run, input_stage, until,
    run_dir, visualize=None,
):
    """Execute new stages after an explicitly selected parent Stage.

    The parent Run remains immutable. Only newly executed stages
    are stored in the output V2 Run.
    """
    from cme_pipeline.core.stage_lineage import (
        resolve_stage_run,
        completed_stage_runs,
    )
    from cme_pipeline.standard_input_run import (
        execute_from_detection,
    )
    from cme_pipeline.standard_tracking_parent import (
        execute_from_tracking,
    )
    from cme_pipeline.standard_association_parent import (
        execute_from_association,
    )

    supported = (
        "detection", "tracking", "association",
        "gates", "recovery", "segmentation", "catalog",
    )

    if input_stage not in supported:
        raise ValueError(
            f"Unsupported input Stage: {input_stage}"
        )

    if until not in STAGE_BY_NAME:
        raise ValueError(f"Unknown target Stage: {until}")

    first_ordinal = STAGE_BY_NAME[input_stage].ordinal
    last_ordinal = STAGE_BY_NAME[until].ordinal

    if first_ordinal >= last_ordinal:
        raise ValueError(
            "Target Stage must follow input Stage"
        )

    config = copy.deepcopy(config)

    target = Path(run_dir).expanduser().resolve()

    if target.exists():
        raise FileExistsError(target)

    parent = resolve_stage_run(input_run, input_stage)

    if target == parent or target.is_relative_to(parent):
        raise ValueError(
            "Output Run must be separate from parent"
        )

    exp = config.data["experiment"]
    continuous = "start_date" in exp

    if continuous:
        if config.data.get("catalog", {}).get("rsun_px") is not None:
            raise ValueError(
                "CPE requires per-observation geometry"
            )

        if until == "validation" and (
            config.method("validation") != "external_catalogs"
        ):
            raise ValueError(
                "CPE requires external_catalogs validation"
            )

    started = monotonic()

    summary = {
        "date": str(exp["date"]),
        "source_revision": _revision(),
        "target_stage": until,
        "status": "RUNNING",
        "run_layout": "unified_explicit_parent_v2",
        "input_run": str(parent),
        "input_stage": input_stage,
        "steps": [],
        "execution_groups": [],
    }

    if continuous:
        summary.update(
            evaluation_start_date=exp["start_date"],
            evaluation_end_date=exp["end_date"],
        )

    def save():
        summary["elapsed_seconds"] = monotonic() - started

        if (target / "run_manifest.json").is_file():
            _write_json(
                target / "full_run_summary.json",
                summary,
            )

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
        if last_ordinal >= 8 and not continuous:
            preprocessing = resolve_stage_run(
                input_run, "preprocessing"
            )
            _apply_verified_geometry(
                config, preprocessing
            )

        if until == "validation" and (
            not continuous
            and (config.data.get("validation") or {}).get(
                "method", "seeds"
            ) == "seeds"
        ):
            _ensure_seeds(config)

        next_ordinal = first_ordinal + 1

        while next_ordinal <= last_ordinal:
            stage = STAGES[next_ordinal - 1].name.value

            # Preserve integrated upstream execution where possible.
            end_ordinal = (
                min(5, last_ordinal)
                if next_ordinal in (3, 4)
                else next_ordinal
            )

            end_stage = STAGES[end_ordinal - 1].name.value

            began = monotonic()

            runners[stage](
                config,
                input_run=parent,
                until=end_stage,
                run_dir=target,
                visualize="off",
                unified=True,
            )

            names = [
                s.name.value
                for s in STAGES[
                    next_ordinal - 1:end_ordinal
                ]
            ]

            for name in names:
                verify_stage(target, name)

                summary["steps"].append({
                    "stage": name,
                    "run": str(target),
                    "parent_run": str(
                        parent if name == names[0]
                        else target
                    ),
                    "status": "COMPLETED",
                })

            summary["execution_groups"].append({
                "stages": names,
                "run": str(target),
                "elapsed_seconds": monotonic() - began,
            })

            print(
                "COMPLETED:", ", ".join(names),
                flush=True,
            )

            save()

            parent = target
            next_ordinal = end_ordinal + 1

        expected = {
            s.name.value
            for s in STAGES[first_ordinal:last_ordinal]
        }

        actual = set(completed_stage_runs(target))

        if actual != expected:
            raise ValueError(
                f"Unexpected local stages: {actual}"
            )

        summary["status"] = "COMPLETED"
        save()

        return target

    except Exception as exc:
        manifest_path = target / "run_manifest.json"

        if manifest_path.is_file():
            manifest = json.loads(
                manifest_path.read_text()
            )

            for stage, status in manifest["stages"].items():
                if status == "RUNNING":
                    fail_stage(target, stage, exc)

        summary["status"] = "FAILED"
        summary["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

        save()
        raise
