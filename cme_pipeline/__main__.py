"""Command line interface for the canonical E12 and historical research workflows.

Usage:
  python -m cme_pipeline plan --config configs/default.yaml --until catalog
  python -m cme_pipeline run --config configs/default.yaml
  python -m cme_pipeline visualize runs/cor2_demo

Historical run, run-data and research subcommands remain available.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.pipeline import Pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m cme_pipeline",
        description="STEREO-A COR2 CME detection, tracking and segmentation pipeline. "
                    "Canonical E12 commands: plan, run, visualize.",
        epilog="See QUICK_START.md and docs/E12_CONFIGURATION.md. "
               "Other commands retain historical research workflows.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Canonical run with a backward-compatible run-standard alias.
    standard_run_parser = subparsers.add_parser(
        "run", aliases=["run-standard"], help="Canonical E12: execute standard stages through catalog or external validation.",
        description="Run the nine-stage pipeline using a standard YAML, or branch from an explicit completed parent. Existing run directories are never overwritten."
    )
    standard_run_parser.add_argument("--config", required=True,
                                     help="Standard YAML (configs/default.yaml or configs/recovery_r1.yaml).")
    standard_run_parser.add_argument("--until", default=None, choices=(
        "preprocessing", "detection", "tracking", "association", "gates", "recovery", "segmentation", "catalog", "validation",
    ))
    standard_run_parser.add_argument("--input-run", default=None,
                                     help="Completed parent stage run directory, not the enclosing full-run root. "
                                          "For E12: detection -> tracking/association/gates; gates -> recovery; "
                                          "recovery -> segmentation; segmentation -> catalog; catalog -> validation.")
    standard_run_parser.add_argument("--run-name", default=None,
                                     help="Unique name for one new folder under runs/")
    standard_run_parser.add_argument(
        "--input-stage", default=None,
        choices=("detection", "tracking", "association",
                 "gates", "recovery", "segmentation", "catalog"),
        help="Override execution.input_stage in the YAML."
    )
    standard_run_parser.add_argument(
        "--layout", choices=("unified", "grouped"), default=None,
        help="Override execution.layout; default is unified."
    )
    standard_run_parser.add_argument("--visualize", choices=("off", "diagnostic", "all"),
                                     default=None, help="Automatic post-run figures; overrides stage and global YAML modes. "
                                                        "Default: use YAML (off in canonical configs).")

    # Read-only preflight for the new nine-stage runner (legacy run unchanged).
    plan_parser = subparsers.add_parser(
        "plan", help="Validate standard YAML and print stage plan; performs no execution."
    )
    plan_parser.add_argument("--config", required=True, help="Standard YAML to inspect.")
    plan_parser.add_argument("--until", default=None, choices=(
        "preprocessing", "detection", "tracking", "association", "gates",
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
    saved_viz.add_argument("--stages", nargs="+", choices=(
        "preprocessing", "detection", "tracking", "association", "gates",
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

    # Read-only replay of Family stage figures from an existing full Run.
    family_viz = subparsers.add_parser(
        "visualize-family-stages",
        help="Render Stage 05-07 Family diagnostics from saved full-run artifacts only."
    )
    family_viz.add_argument("--run-root", required=True)
    family_viz.add_argument("--stages", nargs="+",
                            choices=("gates", "recovery", "segmentation"),
                            default=("gates", "recovery", "segmentation"))
    family_viz.add_argument("--mode", choices=("diagnostic", "all"), default="diagnostic")
    family_viz.add_argument("--output-dir", default=None,
                            help="Fresh directory; default <run-root>/visualizations")

    # 'run' subcommand
    run_parser = subparsers.add_parser("run-legacy", help="Legacy research workflow: execute or resume from a stage.")
    run_parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Path to YAML configuration file (e.g. configs/baseline_rule_b.yaml).",
    )
    run_parser.add_argument(
        "--from-stage",
        type=str,
        default=None,
        help="Re-execute pipeline starting from specified stage (e.g. association, size_gate).",
    )
    run_parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-execution of all stages, ignoring cache.",
    )

    # 'prepare-data' subcommand: input acquisition and provenance inventory.
    # Does NOT imply raw FITS have already been calibrated or detected.
    prepare_parser = subparsers.add_parser(
        "prepare-data",
        help="Inventory local FITS or download one COR2 product for a selected date.",
    )
    prepare_parser.add_argument("--date", required=True, help="YYYYMMDD")
    prepare_parser.add_argument("--source", choices=("local", "download"), required=True)
    prepare_parser.add_argument(
        "--product", default="d7",
        choices=("d7", "science_raw", "science_seq", "beacon_raw", "beacon_seq"),
    )
    prepare_parser.add_argument("--input-dir", default=None)
    prepare_parser.add_argument("--preprocess", action="store_true",
                                help="Run No-MSB + North-up + 30-minute RD after input selection.")
    prepare_parser.add_argument("--detect", choices=("c0", "c3", "d4"), default=None,
                                help="Run C0 baseline or C3 default detector (requires --preprocess).")
    prepare_parser.add_argument("--denoiser", choices=("gaussian", "median"), default="gaussian")
    prepare_parser.add_argument("--warmup-days", type=int, default=None,
                                help="Preceding UTC dates; defaults to 2 when --detect is used.")
    prepare_parser.add_argument("--mask-path", default=None,
                                help="Override COR2 static occulter mask FITS.")
    prepare_parser.add_argument("--frozen-reference-pairs", action="store_true",
                                help="Select exactly the historical 60 paired FITS (20101212 only).")
    prepare_parser.add_argument("--phase-sec", default=None, type=float,
                                help="30-minute phase in seconds (d7 only; inferred from DATE-OBS by default).")
    prepare_parser.add_argument("--output-dir", default=None)
    prepare_parser.add_argument("--visualize-rd", action="store_true",
                                help="Save 3 sampled RD diagnostic PNGs after preprocessing.")
    prepare_parser.add_argument("--rd-all-frames", action="store_true",
                                help="With --visualize-rd, save all evaluation-date RD frames.")

    rd_parser = subparsers.add_parser(
        "visualize-rd", help="Render diagnostic RD PNGs from existing preprocessing (no recomputation)."
    )
    rd_parser.add_argument("--preprocessed-dir", required=True)
    rd_parser.add_argument("--date", default=None, help="UTC evaluation date YYYYMMDD")
    rd_parser.add_argument("--all-frames", action="store_true")
    rd_parser.add_argument("--max-frames", type=int, default=3)
    rd_parser.add_argument("--output-dir", default=None)
    rd_parser.add_argument("--overwrite", action="store_true",
                           help="Explicitly replace existing RD diagnostic PNGs.")

    # Run an alternative detector on the same RD arrays without recalibrating.
    detect_parser = subparsers.add_parser(
        "detect-data", help="Replay C0, C3 or D4 on existing North-up No-MSB RD arrays."
    )
    detect_parser.add_argument("--preprocessed-dir", required=True)
    detect_parser.add_argument("--method", choices=("c0", "c3", "d4"), default="c3")
    detect_parser.add_argument("--denoiser", choices=("gaussian", "median"), default="gaussian")
    detect_parser.add_argument("--date", default=None, help="Analysis YYYYMMDD; infer from RD metadata if omitted")
    detect_parser.add_argument("--floor-mode", choices=("frame_median", "outer_background", "outer_background_mad", "outer_p95"),
                               default="frame_median", help="C3 P04 floor strategy")
    detect_parser.add_argument("--score-mode", choices=("abs", "positive"), default="abs",
                               help="Patch P95 activity: abs(Z) baseline or max(Z,0) D4 experiment")
    detect_parser.add_argument("--absolute-p04-floor", type=float, default=None,
                               help="D4-only minimum P04 P95(abs(Z)) score; e.g. 0.5")
    detect_parser.add_argument("--t24-mad-multiplier", type=float, default=3.0,
                               help="T24 median + k * 1.4826 * MAD (default 3)")
    detect_parser.add_argument("--outer-floor-k", type=float, default=0.0,
                               help="MAD multiplier for outer_background_mad")
    detect_parser.add_argument("--outer-floor-inner-px", type=float, default=88.0)
    detect_parser.add_argument("--outer-floor-outer-px", type=float, default=116.0)
    detect_parser.add_argument("--output-dir", default=None,
                               help="Unique output path for side-by-side experiments")
    detect_parser.add_argument("--visualize", action=argparse.BooleanOptionalAction,
                               default=True,
                               help="Write all requested-day standard diagnostic PNGs (default: enabled)")
    detect_parser.add_argument("--visualize-all-frames", action="store_true",
                               help="With --visualize, write all evaluation-date frames")

    viz_detection = subparsers.add_parser(
        "visualize-detection",
        help="Render read-only RD, P04 score, and active-mask detection diagnostic PNGs."
    )
    viz_detection.add_argument("--detection-dir", required=True)
    viz_detection.add_argument("--date", default=None)
    viz_detection.add_argument("--all-frames", action="store_true")
    viz_detection.add_argument("--max-frames", type=int, default=6)
    viz_detection.add_argument("--output-dir", default=None)
    viz_detection.add_argument("--overwrite", action="store_true")

    viz_track = subparsers.add_parser(
        "visualize-tracking",
        help="Render standard A5b full-day tracking plots from a saved run."
    )
    viz_track.add_argument("--tracking-run", required=True)
    viz_track.add_argument("--date", default=None)
    viz_track.add_argument("--output-dir", default=None)

    gates_parser = subparsers.add_parser(
        "run-gates", aliases=["run-gates-data"],
        help="Run Identity, Birth and Size/Persistence Gates only, no Recovery."
    )
    gates_parser.add_argument("--tracking-run", required=True)
    gates_parser.add_argument("--run-name", required=True)
    gates_parser.add_argument("--birth-max-radius-px", type=float, default=30.0)
    gates_parser.add_argument("--min-detected-patches", type=int, default=5)
    gates_parser.add_argument("--min-observed-pairs", type=int, default=1,
                              help="Minimum unique OBSERVED frames for family admission")
    gates_parser.add_argument("--size-qualified-persistence", action="store_true",
                              help="Require >= min-detected-patches in >= min-observed-pairs distinct OBSERVED frames")
    gates_parser.add_argument("--consecutive-size-qualified", action="store_true",
                              help="Require size-qualified OBSERVED frames to form an uninterrupted consecutive run")

    recovery_parser = subparsers.add_parser(
        "run-recovery", help="Execute Recovery from saved Gate decisions; never rerun Gates."
    )
    recovery_parser.add_argument("--gates-run", required=True)
    recovery_parser.add_argument("--run-name", required=True)
    recovery_parser.add_argument("--recovery-inner-radius-px", required=True, type=float)
    recovery_parser.add_argument("--recovery-method", choices=("signed_dynamic_pa_a5b_ownership", "signed_dynamic_pa"),
                                 default="signed_dynamic_pa_a5b_ownership")

    compare_gates_parser = subparsers.add_parser(
        "compare-gates", help="Full-day baseline/outer P95 recovery and gates comparison."
    )
    compare_gates_parser.add_argument("--baseline-run", required=True)
    compare_gates_parser.add_argument("--experiment-run", required=True)
    compare_gates_parser.add_argument("--date", required=True)
    compare_gates_parser.add_argument("--output-dir", default=None)

    tc_parser = subparsers.add_parser(
        "compare-tracking",
        help="Render full-day side-by-side A5b track ownership over identical RD frames."
    )
    tc_parser.add_argument("--baseline-run", required=True)
    tc_parser.add_argument("--experiment-run", required=True)
    tc_parser.add_argument("--date", required=True)
    tc_parser.add_argument("--output-dir", default=None)

    compare_parser = subparsers.add_parser(
        "compare-detection", help="Full-day baseline vs experiment P04 outlined comparison."
    )
    compare_parser.add_argument("--baseline-dir", required=True)
    compare_parser.add_argument("--experiment-dir", required=True)
    compare_parser.add_argument("--date", required=True)
    compare_parser.add_argument("--output-dir", default=None)

    track_parser = subparsers.add_parser(
        "track-data", help="Run availability-aware A3/A4/A5b/A5b-NR2 tracking on live C0/C3 detection."
    )
    track_parser.add_argument("--detection-dir", required=True)
    track_parser.add_argument("--config", default=None,
                              help="Optional YAML with tracking and pre-size settings")
    track_parser.add_argument("--method", choices=("a3", "a4", "a5b", "a5b_nr2"), default="a5b")
    track_parser.add_argument("--date", required=True, help="Analysis YYYYMMDD")
    track_parser.add_argument("--run-name", default=None)
    track_parser.add_argument("--visualize", action=argparse.BooleanOptionalAction,
                              default=True,
                              help="Write standard full-day A5b PNGs (default: enabled)")

    full_parser = subparsers.add_parser(
        "run-data", help="Run independent C0/E1 from local/downloaded FITS, RD, or Detection."
    )
    full_parser.add_argument("--config", required=True)
    full_parser.add_argument("--date", required=True, help="YYYYMMDD")
    full_parser.add_argument("--run-name", required=True)
    full_input = full_parser.add_mutually_exclusive_group(required=True)
    full_input.add_argument("--source", choices=("local", "download"))
    full_input.add_argument("--preprocessed-dir")
    full_input.add_argument("--detection-dir")
    full_parser.add_argument("--input-dir", help="Required with --source local")
    full_parser.add_argument("--acquisition-dir")
    full_parser.add_argument("--warmup-days", type=int, default=2)
    full_parser.add_argument("--resume", action="store_true",
                             help="Resume an interrupted v2 run after verifying inputs and finished stages.")
    full_parser.add_argument("--phase-sec", type=float)
    full_parser.add_argument("--mask-path")
    full_parser.add_argument("--method", choices=("c0", "c3", "d4"), default=None,
                             help="Optional override check; detector is selected in YAML")
    full_parser.add_argument("--denoiser", choices=("gaussian", "median"), default=None,
                             help="Optional override check; denoiser is selected in YAML")
    full_parser.add_argument(
        "--frozen-regression", action="store_true",
        help="Opt in to 20101212 60-pair fixture and frozen E1 numerical checks."
    )

    # 'status' subcommand
    status_parser = subparsers.add_parser("status", help="Show pipeline stage cache status.")
    status_parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Path to YAML configuration file.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command in ("run", "run-standard"):
        from cme_pipeline.core.standard_config import StandardConfig
        from cme_pipeline.core.standard_config import resolve_execution
        from cme_pipeline.standard_runner import execute_to_gates
        from cme_pipeline.standard_unified_orchestrator import (
            run_full_unified, run_from_parent_unified,
        )

        cfg = StandardConfig.load(args.config)

        execution = resolve_execution(
            cfg,
            run_name=args.run_name,
            until=args.until,
            input_run=args.input_run,
            input_stage=args.input_stage,
            layout=args.layout,
        )

        root = execution.run_dir
        args.until = execution.until
        args.input_run = (
            str(execution.input_run)
            if execution.input_run is not None else None
        )

        if execution.layout == "unified":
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
                        if manifest["stages"].get(stage) == "COMPLETED"
                    ]

                    if not completed:
                        raise ValueError("No completed parent Stage")

                    source = completed[-1]

                    if "start_date" in cfg.data["experiment"]:
                        required = {
                            "tracking": "detection",
                            "association": "detection",
                            "gates": "detection",
                            "recovery": "gates",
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
        else:
            if args.input_run:
                import json
                from cme_pipeline.core.stage_lineage import resolve_input_run

                args.input_run = str(resolve_input_run(
                    args.input_run,
                    args.until,
                    continuous="start_date" in cfg.data["experiment"],
                ))

                parent_manifest = json.loads((Path(args.input_run) / "run_manifest.json").read_text())
                parent_stages = parent_manifest["stages"]
                if "start_date" in cfg.data["experiment"]:
                    required_parent = {"tracking": "detection", "association": "detection",
                                       "gates": "detection", "recovery": "gates",
                                       "segmentation": "recovery", "catalog": "segmentation", "validation": "catalog"}[args.until]
                    ordered = ("preprocessing", "detection", "tracking", "association",
                               "gates", "recovery", "segmentation", "catalog", "validation")
                    completed = [stage for stage in ordered if parent_stages.get(stage) == "COMPLETED"]
                    if not completed or completed[-1] != required_parent:
                        raise ValueError(f"CPE requires a completed {required_parent} parent")
                if parent_stages.get("catalog") == "COMPLETED":
                    from cme_pipeline.standard_seeds_validation_parent import execute_from_catalog
                    finished = execute_from_catalog(
                        cfg, input_run=args.input_run, until=args.until,
                        run_dir=root, visualize="off")
                elif parent_stages.get("segmentation") == "COMPLETED":
                    from cme_pipeline.standard_catalog_parent import execute_from_segmentation
                    finished = execute_from_segmentation(
                        cfg, input_run=args.input_run, until=args.until,
                        run_dir=root, visualize="off")
                elif parent_stages.get("recovery") == "COMPLETED":
                    from cme_pipeline.standard_segmentation_parent import execute_from_recovery
                    finished = execute_from_recovery(
                        cfg, input_run=args.input_run, until=args.until,
                        run_dir=root, visualize="off")
                elif parent_stages.get("gates") == "COMPLETED":
                    from cme_pipeline.standard_recovery_parent import execute_from_gates
                    finished = execute_from_gates(
                        cfg, input_run=args.input_run, until=args.until,
                        run_dir=root, visualize="off")
                elif parent_stages.get("association") == "COMPLETED":
                    from cme_pipeline.standard_upstream_parent import execute_from_association
                    finished = execute_from_association(
                        cfg, input_run=args.input_run, until=args.until,
                        run_dir=root, visualize="off")
                elif parent_stages.get("tracking") == "COMPLETED":
                    from cme_pipeline.standard_upstream_parent import execute_from_tracking
                    finished = execute_from_tracking(
                        cfg, input_run=args.input_run, until=args.until,
                        run_dir=root, visualize="off")
                elif parent_stages.get("detection") == "COMPLETED":
                    from cme_pipeline.standard_upstream_parent import execute_from_detection
                    finished = execute_from_detection(
                        cfg, input_run=args.input_run, until=args.until,
                        run_dir=root, visualize="off")
                else:
                    raise ValueError("Input Run has no supported completed Tracking or Detection stage")
            else:
                if args.until in ("preprocessing", "detection", "tracking",
                                  "association", "gates"):
                    finished = execute_to_gates(cfg, until=args.until, run_dir=root,
                                               visualize="off")
                else:
                    from cme_pipeline.standard_full_orchestrator import run_full_standard
                    finished = run_full_standard(
                        cfg, until=args.until, run_dir=root, visualize="off"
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
                "layout": execution.layout,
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

        from cme_pipeline.standard_full_visualization import render_completed_run
        report = render_completed_run(cfg, finished, args.visualize)
        print(f"Standard run outputs: {finished}")
        if any(item["status"] == "FAILED" for item in report.values()):
            print("Science run completed; visualization failures are recorded in visualizations/render_report.json", file=sys.stderr)
            raise SystemExit(2)
        return

    if args.command == "plan":
        from cme_pipeline.core.standard_config import StandardConfig
        from cme_pipeline.standard_plan import build_execution_plan
        import json
        cfg = StandardConfig.load(args.config)
        print(json.dumps(build_execution_plan(cfg, until=args.until, vis=args.visualize), indent=2))
        return

    if args.command == "export-mask-linkage":
        from cme_pipeline.mask_linkage import export_saved_linkage
        paths = export_saved_linkage(args.run_root, args.output_dir)
        for path in paths.values():
            print(path)
        return

    if args.command == "visualize":
        from cme_pipeline.standard_full_visualization import visualize_saved_run
        if args.run_dir and args.run_root:
            raise ValueError(
                "Specify the Run directory only once"
            )

        root = args.run_dir or args.run_root

        if root is None:
            raise ValueError(
                "Usage: visualize RUN_DIR"
            )

        visualize_saved_run(root, stages=args.stages, mode=args.mode,
                            output_dir=args.output_dir)
        return

    if args.command == "visualize-family-stages":
        import json
        from cme_pipeline.core.standard_config import StandardConfig
        from cme_pipeline.core.run_layout import verify_stage
        from cme_pipeline.family_stage_diagnostics import render_stage
        from cme_pipeline.core.stage_lineage import resolve_stage_run
        root = Path(args.run_root).expanduser().resolve()
        first = resolve_stage_run(root, "preprocessing")
        snapshot = first / "config_snapshot.json"
        if not snapshot.is_file():
            raise FileNotFoundError(snapshot)
        config = StandardConfig(path=snapshot, data=json.loads(snapshot.read_text()))
        dest = (Path(args.output_dir).expanduser().resolve() if args.output_dir else
                root / "visualizations")
        # A standard Run may already have visualizations for other stages.
        # Only selected Stage destinations must be new; never overwrite them.
        if dest.exists() and not dest.is_dir():
            raise NotADirectoryError(dest)
        for name in args.stages:
            ordinal = {"gates": "05", "recovery": "06", "segmentation": "07"}[name]
            if (dest / f"{ordinal}_{name}").exists():
                raise FileExistsError(
                    f"Selected Stage visualization already exists: {dest / f'{ordinal}_{name}'}; "
                    "use --output-dir with a new destination to preserve previous PNGs"
                )
        for name in args.stages:
            stage = {"gates": "05", "recovery": "06", "segmentation": "07"}[name]
            source = resolve_stage_run(root, name)
            verify_stage(source, name)
        dest.mkdir(parents=True, exist_ok=True)
        for name in args.stages:
            stage = {"gates": "05", "recovery": "06", "segmentation": "07"}[name]
            source = resolve_stage_run(root, name)
            paths = render_stage(config, name, source, dest / f"{stage}_{name}", args.mode)
            print(f"{name}: {len(paths)} figures -> {dest / f'{stage}_{name}'}")
        return

    if args.command == "run-data":
        cfg = PipelineConfig.from_yaml(args.config)
        if cfg.tracking.method.lower() == "e1":
            # Preserve the independently recomputed C0/E1 regression path.
            from cme_pipeline.live_full_pipeline import run_live_full
            if args.method not in (None, "c0") or cfg.detection.method != "c0":
                raise ValueError("The E1 replay adapter supports C0 only")
            if args.denoiser not in (None, "gaussian") or cfg.detection.denoiser != "gaussian":
                raise ValueError("The E1 replay adapter supports Gaussian only")
            run_live_full(
                config_path=args.config, date=args.date, run_name=args.run_name,
                detection_dir=args.detection_dir, preprocessed_dir=args.preprocessed_dir,
                source=args.source, input_dir=args.input_dir,
                acquisition_dir=args.acquisition_dir, warmup_days=args.warmup_days,
                phase_sec=args.phase_sec, mask_path=args.mask_path,
                method="c0", denoiser="gaussian",
                frozen_regression=args.frozen_regression, resume=args.resume,
            )
        else:
            if args.frozen_regression:
                raise ValueError("--frozen-regression is reserved for the historical C0/E1 replay")
            from cme_pipeline.configured_run_data import run_configured_data
            run_configured_data(
                config_path=args.config, date=args.date, run_name=args.run_name,
                detection_dir=args.detection_dir, preprocessed_dir=args.preprocessed_dir,
                source=args.source, input_dir=args.input_dir,
                acquisition_dir=args.acquisition_dir, warmup_days=args.warmup_days,
                phase_sec=args.phase_sec, mask_path=args.mask_path,
                method=args.method, denoiser=args.denoiser, resume=args.resume,
            )
        return

    if args.command == "visualize-rd":
        from cme_pipeline.rd_diagnostics import save_rd_diagnostics
        paths = save_rd_diagnostics(
            args.preprocessed_dir, date=args.date, all_frames=args.all_frames,
            max_frames=args.max_frames, output_dir=args.output_dir,
            overwrite=args.overwrite,
        )
        print(f"RD diagnostic images: {len(paths)} saved to {paths[0].parent}")
        return

    if args.command == "prepare-data":
        from cme_pipeline.data_preparation import prepare_source
        from cme_pipeline.data_preparation import validate_date

        date = validate_date(args.date)
        target = args.output_dir or f"runs/data_prep_{date}_{args.product}"
        if args.visualize_rd and not args.preprocess:
            raise ValueError("--visualize-rd requires --preprocess")
        if args.rd_all_frames and not args.visualize_rd:
            raise ValueError("--rd-all-frames requires --visualize-rd")
        if args.detect and not args.preprocess:
            raise ValueError("--detect requires --preprocess")
        if args.preprocess and args.product != "d7":
            raise ValueError("--preprocess currently supports --product d7 only")
        warmup_days = args.warmup_days if args.warmup_days is not None else (2 if args.detect else 0)
        manifest = prepare_source(
            date=date,
            source=args.source,
            product=args.product,
            input_dir=args.input_dir,
            output_dir=target,
            phase_sec=args.phase_sec,
            warmup_days=warmup_days,
            frozen_reference_pairs=args.frozen_reference_pairs,
            raw_root=Path("data/raw/cor2") if args.source == "download" and args.product == "d7" else None,
        )
        print(f"FITS input manifest: {manifest}")
        if args.preprocess:
            from cme_pipeline.north_up_preprocessing import run_no_msb_north_up
            result = run_no_msb_north_up(manifest, mask_path=args.mask_path)
            print(f"North-up No-MSB RD arrays: {result}")
            if args.visualize_rd:
                from cme_pipeline.rd_diagnostics import save_rd_diagnostics
                images = save_rd_diagnostics(result, date=date,
                                             all_frames=args.rd_all_frames)
                print(f"RD diagnostic images: {len(images)} saved to {images[0].parent}")
            if args.detect:
                from cme_pipeline.live_detection import run_detection
                detected = run_detection(result, method=args.detect, denoiser=args.denoiser,
                                         requested_date=date)
                print(f"Detector outputs: {detected}")
                print("Status: DETECTION_READY_TRACKING_NOT_RUN")
            else:
                print("Status: RD_READY_DETECTION_NOT_RUN")
        else:
            print("Status: INVENTORIED_NOT_PREPROCESSED (use --preprocess for RD)")
        return

    if args.command == "detect-data":
        from cme_pipeline.live_detection import run_detection
        from cme_pipeline.data_preparation import validate_date
        detected = run_detection(args.preprocessed_dir, method=args.method,
                                 denoiser=args.denoiser,
                                 requested_date=validate_date(args.date) if args.date else None,
                                 floor_mode=args.floor_mode,
                                 t24_mad_multiplier=args.t24_mad_multiplier,
                                 outer_floor_k=args.outer_floor_k,
                                 outer_floor_inner_px=args.outer_floor_inner_px,
                                 outer_floor_outer_px=args.outer_floor_outer_px,
                                 absolute_p04_floor=args.absolute_p04_floor,
                                 score_mode=args.score_mode,
                                 output_dir=args.output_dir)
        print(f"Detector outputs: {detected}")
        if args.visualize:
            from cme_pipeline.detection_diagnostics import save_detection_diagnostics
            paths = save_detection_diagnostics(
                detected, date=args.date, all_frames=True
            )
            print(f"Detection diagnostic images: {len(paths)} saved to {paths[0].parent}")
        return

    if args.command == "visualize-tracking":
        from cme_pipeline.tracking_diagnostics import save_tracking_diagnostics
        out = save_tracking_diagnostics(
            args.tracking_run, date=args.date, output_dir=args.output_dir
        )
        print(f"Standard tracking PNGs: {out}")
        return

    if args.command == "visualize-detection":
        from cme_pipeline.detection_diagnostics import save_detection_diagnostics
        paths = save_detection_diagnostics(
            args.detection_dir, date=args.date,
            all_frames=args.all_frames, max_frames=args.max_frames,
            output_dir=args.output_dir, overwrite=args.overwrite,
        )
        print(f"Detection diagnostic images: {len(paths)} saved to {paths[0].parent}")
        return

    if args.command in ("run-gates", "run-gates-data"):
        from cme_pipeline.gate_experiment import run_saved_a5b_gates
        out = run_saved_a5b_gates(
            args.tracking_run, run_name=args.run_name,
            birth_max_radius_px=args.birth_max_radius_px,
            min_detected_patches=args.min_detected_patches,
            min_observed_pairs=args.min_observed_pairs,
            size_qualified_persistence=args.size_qualified_persistence,
            consecutive_size_qualified=args.consecutive_size_qualified,
        )
        print(f"Gate decisions (no Recovery): {out}")
        return

    if args.command == "run-recovery":
        from cme_pipeline.run_recovery_data import run_saved_recovery
        out = run_saved_recovery(
            args.gates_run, run_name=args.run_name,
            recovery_inner_radius_px=args.recovery_inner_radius_px,
            recovery_method=args.recovery_method,
        )
        print(f"Recovery outputs: {out}")
        return

    if args.command == "compare-gates":
        from cme_pipeline.gate_comparison import compare_gates
        out = compare_gates(
            args.baseline_run, args.experiment_run,
            date=args.date, output_dir=args.output_dir,
        )
        print(f"Gate comparison: {out}")
        return

    if args.command == "compare-tracking":
        from cme_pipeline.tracking_comparison import compare_tracking
        result = compare_tracking(
            args.baseline_run, args.experiment_run,
            date=args.date, output_dir=args.output_dir
        )
        print(f"Tracking comparison saved to {result}")
        return

    if args.command == "compare-detection":
        from cme_pipeline.detection_comparison import compare_detection
        result = compare_detection(
            args.baseline_dir, args.experiment_dir,
            date=args.date, output_dir=args.output_dir
        )
        print(f"Detection comparison saved to {result}")
        return

    if args.command == "track-data":
        from cme_pipeline.data_preparation import validate_date
        from cme_pipeline.live_tracking_input import load_live_tracking_input
        from cme_pipeline.core.context import PipelineContext
        from cme_pipeline.stages.tracking.registry import get_tracking_stage
        import pandas as pd

        date = validate_date(args.date)
        detected = load_live_tracking_input(args.detection_dir)
        if detected.dataset_metadata["detector"] not in ("c0", "c3", "d4"):
            raise ValueError("Live tracking requires a C0/C3 detection directory")
        if not detected.manifest_df["warmup_or_eval"].eq("EVALUATION").any():
            raise ValueError("No frames on requested analysis date")
        if detected.dataset_metadata["dataset_id"].split("_")[0] != date:
            raise ValueError("Requested date and detector run date disagree")
        cfg = PipelineConfig.from_yaml(args.config) if args.config else PipelineConfig()
        cfg.date_str = int(date)
        if args.config and cfg.tracking.method != args.method:
            raise ValueError("YAML tracking.method must match --method")
        cfg.tracking.method = args.method
        if args.config and cfg.detection.method != detected.dataset_metadata["detector"]:
            raise ValueError("YAML detection.method must match saved detection")
        if args.config and cfg.detection.denoiser != detected.dataset_metadata["denoiser"]:
            raise ValueError("YAML detection.denoiser must match saved detection")
        cfg.run_name = args.run_name or f"live_{date}_{detected.dataset_metadata['detector']}_{args.method}"
        if cfg.pre_size_gate.enabled:
            if cfg.pre_size_gate.connectivity != 8:
                raise ValueError("Pre-size gate currently supports only 8-connectivity")
            from cme_pipeline.stages.gates.pre_tracking_component_size import filter_small_components
            detected = filter_small_components(
                detected, min_component_patches=cfg.pre_size_gate.min_component_patches
            )
        ctx = PipelineContext(cfg)
        tracker = get_tracking_stage(args.method)
        output = tracker.run(detected, cfg, ctx)
        unavailable_pairs = set(
            detected.manifest_df.loc[
                ~detected.manifest_df["usable_detection"].astype(bool),
                "pair_index"
            ].astype(int)
        )
        if not output.track_states_df.empty:
            reported = set(output.track_states_df["pair_index"].dropna().astype(int))
            if unavailable_pairs & reported:
                raise RuntimeError("Unavailable detector observations appeared as tracking states")
        output.manifest_df.to_csv(ctx.tables_dir / "live_observation_manifest.csv", index=False)
        output.track_states_df.to_csv(ctx.tables_dir / "live_tracking_states.csv", index=False)
        if output.track_ownership_masks is None:
            raise RuntimeError("A5b tracking must provide patch ownership masks for diagnostics")
        import numpy as np
        np.save(ctx.arrays_dir / "track_ownership_masks.npy", output.track_ownership_masks)
        np.save(ctx.arrays_dir / "tracking_input_activation_p04.npy", detected.patch_activation_grid4)
        np.save(ctx.arrays_dir / "tracking_input_component_labels.npy", detected.raw_component_labels)
        import json
        (ctx.run_dir / "tracking_metadata.json").write_text(json.dumps({
            "requested_date": date,
            "method": args.method,
            "detector": detected.dataset_metadata["detector"],
            "detection_dir": str(Path(args.detection_dir).resolve()),
            "total_tracks": output.total_tracks,
            "n_unavailable": len(unavailable_pairs),
            "pre_size_gate": detected.dataset_metadata.get("pre_tracking_component_gate", {"enabled": False}),
            "effective_tracking_parameters": output.tracking_parameters,
            "config_path": str(Path(args.config).resolve()) if args.config else None,
            "status": "TRACKING_READY_DOWNSTREAM_NOT_RUN",
        }, indent=2))
        if args.method == "a5b_nr2":
            output.normalized_candidate_scores_df.to_csv(
                ctx.tables_dir / "normalized_candidate_scores.csv", index=False
            )
        print(f"Tracking outputs: {ctx.run_dir}")
        print("Status: TRACKING_READY_DOWNSTREAM_NOT_RUN")
        if args.visualize and args.method == "a5b":
            from cme_pipeline.tracking_diagnostics import save_tracking_diagnostics
            viz = save_tracking_diagnostics(ctx.run_dir, date=date)
            print(f"Standard tracking PNGs: {viz}")
        return

    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"Error: Config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    config = PipelineConfig.from_yaml(config_path)

    if args.command == "run-legacy":
        if args.force:
            config.force_rerun = True
        pipeline = Pipeline(config)
        result = pipeline.run(from_stage=args.from_stage)
        if result["status"] != "SUCCESS":
            sys.exit(1)

    elif args.command == "status":
        pipeline = Pipeline(config)
        pipeline.status()


if __name__ == "__main__":
    main()

