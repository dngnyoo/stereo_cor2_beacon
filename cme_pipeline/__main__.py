"""Command line interface for the E12 nine-stage pipeline.

Usage:
  python -m cme_pipeline plan --config configs/default.yaml --until catalog
  python -m cme_pipeline run --config configs/default.yaml
  python -m cme_pipeline visualize runs/cor2_demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cme_pipeline.core.algorithm_names import stage_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m cme_pipeline",
        description="STEREO-A COR2 CME detection, tracking and segmentation pipeline. "
                    "Canonical E12 commands: plan, run, visualize.",
        epilog="See QUICK_START.md and docs/E12_CONFIGURATION.md.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Canonical run with a backward-compatible run-standard alias.
    standard_run_parser = subparsers.add_parser(
        "run", aliases=["run-standard"], help="Canonical E12: execute standard stages through catalog or external validation.",
        description="Run the nine-stage pipeline using a standard YAML, or branch from an explicit completed parent. Existing run directories are never overwritten."
    )
    standard_run_parser.add_argument("--config", required=True,
                                     help="Standard YAML (configs/default.yaml or configs/recovery.yaml).")
    standard_run_parser.add_argument("--until", default=None, type=stage_name, choices=(
        "preprocessing", "detection", "tracking", "association", "filtering", "recovery", "segmentation", "catalog", "validation",
    ))
    standard_run_parser.add_argument("--input-run", default=None,
                                     help="Completed parent Run directory; select its stage with --input-stage.")
    standard_run_parser.add_argument("--run-name", default=None,
                                     help="Unique name for one new folder under runs/")
    standard_run_parser.add_argument(
        "--input-stage", default=None,
        type=stage_name, choices=("detection", "tracking", "association",
                 "filtering", "recovery", "segmentation", "catalog"),
        help="Override execution.input_stage in the YAML."
    )
    standard_run_parser.add_argument("--visualize", choices=("off", "diagnostic", "all"),
                                     default=None, help="Automatic post-run figures; overrides stage and global YAML modes. "
                                                        "Default: use YAML (off in canonical configs).")

    # Read-only preflight for the new nine-stage runner.
    plan_parser = subparsers.add_parser(
        "plan", help="Validate standard YAML and print stage plan; performs no execution."
    )
    plan_parser.add_argument("--config", required=True, help="Standard YAML to inspect.")
    plan_parser.add_argument("--until", default=None, type=stage_name, choices=(
        "preprocessing", "detection", "tracking", "association", "filtering",
        "recovery", "segmentation", "catalog", "validation",
    ))
    plan_parser.add_argument("--visualize", choices=("off", "diagnostic", "all"),
                             default=None, help="Preview a CLI visualization override without executing.")

    # Unified read-only visualization of saved standard stage products.
    saved_viz = subparsers.add_parser(
        "visualize", help="Render completed standard stages from saved artifacts.",
        description="Render a full-run root or an explicit-parent run without rerunning science stages. Use a fresh output destination."
    )
    saved_viz.add_argument(
        "run_dir", nargs="?",
        help="Saved Run directory."
    )
    saved_viz.add_argument("--run-root", default=None,
                           help="Full-run directory or explicit-parent stage run directory.")
    saved_viz.add_argument("--stages", nargs="+", type=stage_name, choices=(
        "preprocessing", "detection", "tracking", "association", "filtering",
        "recovery", "segmentation", "catalog", "validation"),
                            help="Selected stages; default: all available completed stages, including ancestors.")
    saved_viz.add_argument("--mode", choices=("diagnostic", "all"), default="diagnostic",
                           help="Representative frames and summaries, or all evaluation frames and expanded summaries.")
    saved_viz.add_argument("--output-dir", default=None,
                           help="Fresh stage output destination; default: <run-root>/visualizations.")

    linkage = subparsers.add_parser("export-mask-linkage",
        help="Export observation linkage from completed segmentation without recomputation.")
    linkage.add_argument("--run-root", required=True)
    linkage.add_argument("--output-dir", required=True,
                         help="New directory for linkage files; never overwrite existing outputs.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command in ("run", "run-standard"):
        from cme_pipeline.core.standard_config import StandardConfig
        from cme_pipeline.core.standard_config import resolve_execution
        from cme_pipeline.core.algorithm_names import stage_statuses
        from cme_pipeline.orchestration.standard_unified_orchestrator import (
            run_full_unified, run_from_parent_unified,
        )

        cfg = StandardConfig.load(args.config)

        execution = resolve_execution(
            cfg,
            run_name=args.run_name,
            until=args.until,
            input_run=args.input_run,
            input_stage=args.input_stage,
        )

        root = execution.run_dir
        args.until = execution.until
        args.input_run = (
            str(execution.input_run)
            if execution.input_run is not None else None
        )

        if execution.input_run is None:
            finished = run_full_unified(
                cfg, until=execution.until,
                run_dir=root, visualize="off",
            )
        else:
            source = execution.input_stage

            # Older CLI calls without --input-stage retain
            # the original compatible parent selection policy.
            if source is None:
                import json
                from cme_pipeline.core.stage_lineage import resolve_input_run
                from cme_pipeline.core.standard_stages import STAGE_BY_NAME

                parent = resolve_input_run(
                    execution.input_run,
                    execution.until,
                    continuous="start_date" in cfg.data["experiment"],
                )

                manifest = json.loads(
                    (parent / "run_manifest.json").read_text()
                )

                completed = [
                    stage for stage in STAGE_BY_NAME
                    if stage_statuses(manifest).get(stage) == "COMPLETED"
                ]

                if not completed:
                    raise ValueError("No completed parent Stage")

                source = completed[-1]

                if "start_date" in cfg.data["experiment"]:
                    required = {
                        "tracking": "detection",
                        "association": "detection",
                        "filtering": "detection",
                        "recovery": "filtering",
                        "segmentation": "recovery",
                        "catalog": "segmentation",
                        "validation": "catalog",
                    }.get(execution.until)

                    if source != required:
                        raise ValueError(
                            f"Specify input_stage explicitly; expected {required}"
                        )

            finished = run_from_parent_unified(
                cfg,
                input_run=execution.input_run,
                input_stage=source,
                until=execution.until,
                run_dir=root,
                visualize="off",
            )
        import json
        from cme_pipeline.core.standard_stages import STAGE_BY_NAME
        from cme_pipeline.core.run_layout import _write_json

        summary_path = Path(finished) / "full_run_summary.json"

        if summary_path.is_file():
            summary = json.loads(summary_path.read_text())

            summary["execution"] = {
                "config_file": str(cfg.path),
                "run_name": execution.run_name,
                "until": execution.until,
                "layout": "unified",
                "input_run": summary.get(
                    "input_run",
                    str(execution.input_run)
                    if execution.input_run is not None else None,
                ),
                "input_stage": summary.get(
                    "input_stage", execution.input_stage
                ),
                "visualization": {
                    name: cfg.vis_mode(name, args.visualize)
                    for name in STAGE_BY_NAME
                },
            }

            _write_json(summary_path, summary)

        from cme_pipeline.diagnostics.standard_full_visualization import render_completed_run
        report = render_completed_run(cfg, finished, args.visualize)
        print(f"Standard run outputs: {finished}")
        if any(item["status"] == "FAILED" for item in report.values()):
            print("Science run completed; visualization failures are recorded in visualizations/render_report.json", file=sys.stderr)
            raise SystemExit(2)
        return

    if args.command == "plan":
        from cme_pipeline.core.standard_config import StandardConfig
        from cme_pipeline.orchestration.standard_plan import build_execution_plan
        import json
        cfg = StandardConfig.load(args.config)
        print(json.dumps(build_execution_plan(cfg, until=args.until, vis=args.visualize), indent=2))
        return

    if args.command == "export-mask-linkage":
        from cme_pipeline.stages.segmentation.mask_linkage import export_saved_linkage
        paths = export_saved_linkage(args.run_root, args.output_dir)
        for path in paths.values():
            print(path)
        return

    if args.command == "visualize":
        from cme_pipeline.diagnostics.standard_full_visualization import visualize_saved_run
        if args.run_dir and args.run_root:
            raise ValueError(
                "Specify the Run directory only once"
            )

        root = args.run_dir or args.run_root

        if root is None:
            raise ValueError(
                "Usage: visualize RUN_DIR"
            )

        visualize_saved_run(root, stages=[stage_name(s) for s in args.stages] if args.stages else None, mode=args.mode,
                            output_dir=args.output_dir)
        return



if __name__ == "__main__":
    main()

