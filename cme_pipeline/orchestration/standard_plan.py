"""Preview a canonical E12 execution without creating a run."""
from __future__ import annotations

from cme_pipeline.core.algorithm_names import REFERENCE, stage_name

import argparse
import json
from cme_pipeline.core.standard_config import StandardConfig
from cme_pipeline.core.standard_stages import VIS_MODES, stages_until


def build_plan(config: StandardConfig, until: str, vis: str | None = None) -> dict:
    return {
        "config": str(config.path),
        "date": str(config.data["experiment"]["date"]),
        "until": stage_name(until),
        "creates_run": False,
        "automatic_cross_run_reuse": False,
        "stages": [
            {
                "name": s.name.value,
                "folder": s.folder,
                "method": config.method(s.name.value),
                **({"implementation": "reference"}
                   if s.name.value == "recovery" and config.implementation_method("recovery") == REFERENCE
                   else {}),
                "visualization": config.vis_mode(s.name.value, vis),
                "required_inputs": list(s.requires),
                "required_outputs": list(s.produces),
            } for s in stages_until(stage_name(until))
        ],
    }


def build_execution_plan(
    config, *, until=None, vis=None,
    run_name=None, input_run=None,
    input_stage=None,
):
    """Preview resolved YAML execution without writing artifacts."""
    from cme_pipeline.core.standard_config import resolve_execution
    from cme_pipeline.core.standard_stages import STAGE_BY_NAME

    execution = resolve_execution(
        config,
        until=until,
        run_name=run_name,
        input_run=input_run,
        input_stage=input_stage,
    )

    plan = build_plan(
        config, execution.until, vis
    )

    parent = execution.input_run
    source = execution.input_stage

    if parent is not None and source is None:
        from cme_pipeline.core.stage_lineage import (
            resolve_input_run,
            completed_stage_runs,
        )

        parent = resolve_input_run(
            parent,
            execution.until,
            continuous="start_date" in config.data["experiment"],
        )

        completed = completed_stage_runs(parent)

        if not completed:
            raise ValueError("No completed parent Stage")

        source = list(completed)[-1]

        if STAGE_BY_NAME[source].ordinal >= STAGE_BY_NAME[execution.until].ordinal:
            raise ValueError("Target Stage must follow input Stage")

    inherited = (
        STAGE_BY_NAME[source].ordinal
        if source is not None else 0
    )

    plan.update(
        run_name=execution.run_name,
        run_dir=str(execution.run_dir),
        layout="unified",
        input_run=str(parent) if parent is not None else None,
        input_stage=source,
        output_exists=execution.run_dir.exists(),
    )

    for row in plan["stages"]:
        ordinal = STAGE_BY_NAME[row["name"]].ordinal
        row["action"] = (
            "REUSE" if ordinal <= inherited else "EXECUTE"
        )

    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--until", default=None)
    parser.add_argument("--visualize", choices=sorted(VIS_MODES), default=None)
    args = parser.parse_args()
    config = StandardConfig.load(args.config)
    print(json.dumps(build_execution_plan(config, until=args.until, vis=args.visualize), indent=2))


if __name__ == "__main__":
    main()
