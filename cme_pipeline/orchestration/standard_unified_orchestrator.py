"""Sequential orchestration of the canonical nine-stage V2 Run."""
from __future__ import annotations

from cme_pipeline.core.algorithm_names import stage_name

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
from cme_pipeline.orchestration.standard_runner import (
    execute_upstream,
    _revision,
)
from cme_pipeline.orchestration.standard_recovery_parent import (
    execute_from_filtering,
)
from cme_pipeline.orchestration.standard_segmentation_parent import (
    execute_from_recovery,
)
from cme_pipeline.orchestration.standard_catalog_parent import (
    execute_from_segmentation,
)
from cme_pipeline.orchestration.standard_seeds_validation_parent import (
    execute_from_catalog,
)


def _apply_verified_geometry(config, first_run: Path):
    """Use actual evaluation-date FITS RSUN and angular pixel scale."""
    settings = config.data.setdefault("catalog", {})
    if settings.get("rsun_px") is not None:
        return
    from astropy.io import fits
    manifest_path = first_run / "01_preprocessing/data/acquisition/input_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(
            "Automatic catalog.rsun_px requires Stage 01 Raw FITS processing; "
            "set catalog.rsun_px explicitly for an imported RD Run"
        )
    manifest = json.loads(manifest_path.read_text())
    date = str(config.data["experiment"]["date"])
    frames = manifest["cadence_selection"]["selected_frames"]
    dated = [item for item in frames if str(item["date_obs"]).startswith(
        f"{date[:4]}-{date[4:6]}-{date[6:]}")]
    if not dated:
        raise ValueError("No evaluation-date raw FITS available for RSUN calibration")
    header = fits.getheader(dated[0]["file"])
    if "RSUN" not in header:
        raise ValueError("Raw FITS lacks source-native RSUN; set verified catalog.rsun_px")
    unit = str(header.get("CUNIT1", "")).strip().lower()
    if unit not in ("arcsec", "deg"):
        raise ValueError(f"Unsupported source pixel angular unit: {unit!r}")
    scale = abs(float(header["CDELT1"])) * (3600 if unit == "deg" else 1)
    radius = float(header["RSUN"]) / scale
    import math
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid source-native solar radius / pixel scale")
    settings["rsun_px"] = radius
    settings.setdefault("solar_radius_km", 695700.0)


def _ensure_seeds(config):
    """Prepare official reference if absent; no frozen references or fake data."""
    sec = config.data.setdefault("validation", {})
    if sec.get("method", "seeds") != "seeds":
        raise ValueError("Full run currently supports SEEDS validation only")
    sec["method"] = "seeds"
    date = str(config.data["experiment"]["date"])
    target = Path(sec.get("seeds_frames_csv") or
                  f"data/catalogs/seeds/{date}/seeds_frames.csv").expanduser().resolve()
    sec["seeds_frames_csv"] = str(target)
    if target.is_file():
        return
    from cme_pipeline.stages.validation.fetch_seeds_monthly import acquire
    from cme_pipeline.stages.validation.fetch_seeds_details import fetch_details
    from cme_pipeline.stages.validation.parse_seeds_monthly import parse_monthly
    from cme_pipeline.stages.validation.parse_seeds_details import parse_directory
    from datetime import datetime
    dt = datetime.strptime(date, "%Y%m%d")
    raw_root = Path("data/catalogs/seeds/raw")
    detail_root = Path("data/catalogs/seeds/details")
    month = raw_root / f"{dt:%Y}" / f"{dt:%m}" / "monthly.txt"
    # A previously interrupted monthly fetch may have downloaded valid
    # source bytes before the parser failed. Never overwrite those bytes.
    if not month.is_file():
        month_dir = month.parent
        if month_dir.exists() and any(month_dir.iterdir()):
            raise FileNotFoundError(
                f"SEEDS monthly source incomplete at {month_dir}; inspect before refetch"
            )
        acquire(date, output_root=raw_root)
    events_expected = parse_monthly(month.read_text(encoding="utf-8-sig"), date=date)
    details = detail_root / date
    # fetch_details verifies and reuses each cached event file, and fetches
    # only missing official source event details.
    fetch_details(date, raw_root=raw_root, output_root=detail_root)
    events, frames = parse_directory(details, date)
    if frames.empty or events.empty or len(events) != len(events_expected):
        raise ValueError(f"Incomplete official SEEDS observations for {date}")
    if set(events["event_id"]) != set(events_expected["event_id"]):
        raise ValueError("Parsed SEEDS details do not match source monthly event IDs")
    target.parent.mkdir(parents=True, exist_ok=True)
    events_path = target.with_name("seeds_events.csv")
    if events_path.exists():
        raise FileExistsError(
            f"SEEDS events output already exists without frame reference: {events_path}"
        )
    frames.to_csv(target, index=False)
    events.to_csv(events_path, index=False)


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
    from cme_pipeline.orchestration.standard_upstream_parent import execute_from_detection
    from cme_pipeline.orchestration.standard_upstream_parent import execute_from_tracking
    from cme_pipeline.orchestration.standard_upstream_parent import execute_from_association

    until = stage_name(until)
    if until not in STAGE_BY_NAME:
        raise ValueError(f"Unknown Stage: {until}")

    input_stage = stage_name(input_stage)
    branching = input_stage is not None
    last = STAGE_BY_NAME[until].ordinal
    first = 0
    if branching:
        if input_stage not in (
            "detection", "tracking", "association", "filtering",
            "recovery", "segmentation", "catalog",
        ):
            raise ValueError(f"Unsupported input Stage: {input_stage}")
        first = STAGE_BY_NAME[input_stage].ordinal
        if first >= last:
            raise ValueError("Target Stage must follow input Stage")

    from cme_pipeline.core.standard_config import StandardConfig

    config = StandardConfig(config.path, config.data)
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
        if until == "validation" and config.implementation_method("validation") != "external_catalogs":
            raise ValueError("CPE requires external_catalogs validation")

    if not branching and last >= 8 and not continuous:
        if (config.data.get("input") or {}).get("preprocessed_dir") and (
            config.data.get("catalog") or {}
        ).get("rsun_px") is None:
            raise ValueError("Imported RD requires explicit verified catalog.rsun_px")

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
        "filtering": execute_from_association,
        "recovery": execute_from_filtering,
        "segmentation": execute_from_recovery,
        "catalog": execute_from_segmentation,
        "validation": execute_from_catalog,
    }

    try:
        next_ordinal = first + 1
        if not branching:
            end = min(last, 5)
            began = monotonic()
            execute_upstream(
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
