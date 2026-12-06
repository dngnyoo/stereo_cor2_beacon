"""Read-only Stage 01–09 diagnostic visualizations from saved artifacts.

No scientific stage code runs during rendering. Each supported stage has its
own concrete plot(s); no empty placeholder images are generated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cme_pipeline.core.run_layout import verify_stage
from cme_pipeline.core.standard_stages import STAGE_BY_NAME


def _artifact(run: Path, metadata: dict, key: str) -> Path:
    return run / metadata["outputs"][key]["path"]


def _plot_continuous_validation(run, meta, destination, mode):
    """Plot saved period scores, without re-aligning or re-matching references."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(key):
        try:
            return pd.read_csv(_artifact(run, meta, key))
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    destination.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, name):
        path = destination / name
        try:
            if path.exists():
                raise FileExistsError(path)
            fig.tight_layout()
            fig.savefig(path, dpi=145)
            paths.append(path)
        finally:
            plt.close(fig)

    period = read("period_frame_summary")
    if not period.empty:
        for metric, group in period.groupby("metric", sort=True):
            group = group.dropna(subset=["frame_weighted_mean"])
            if group.empty:
                continue
            labels = [f"{a} / {b}" + (f" ({d:g} deg)" if d else "")
                      for a, b, d in zip(group.catalog_a, group.catalog_b, group.bin_deg)]
            y = np.arange(len(group))
            fig, ax = plt.subplots(figsize=(11, max(3, .55*len(group)+1.5)))
            ax.barh(y-.18, group.frame_weighted_mean, height=.34, label="Frame-weighted")
            ax.barh(y+.18, group.day_weighted_mean, height=.34, label="Day-weighted")
            ax.set_yticks(y, labels)
            ax.invert_yaxis()
            ax.set_title(f"Period validation — {metric}")
            ax.set_xlabel(metric)
            ax.legend()
            for j, (_, row) in enumerate(group.iterrows()):
                ax.text(1.02, j, f"n={int(row.scored_rows)}/{int(row.eligible_rows)}",
                        transform=ax.get_yaxis_transform(), va="center", fontsize=8)
            if "iou" in metric.lower():
                ax.set_xlim(0, 1)
            save(fig, f"period_{metric}.png")

    events = read("event_time_pa_summary")
    if not events.empty and "agreement_dice" in events:
        for policy, group in events.groupby("pa_policy", sort=True):
            group = group.dropna(subset=["agreement_dice"])
            if group.empty:
                continue
            labels = group.catalog_a.astype(str) + " / " + group.catalog_b.astype(str)
            fig, ax = plt.subplots(figsize=(11, max(3, .5*len(group)+1.5)))
            ax.barh(labels, group.agreement_dice)
            ax.set(xlim=(0,1), xlabel="Event agreement Dice",
                   title=f"Event matching — {policy} (common coverage)")
            ax.invert_yaxis()
            save(fig, f"event_{policy}.png")

    coverage = read("reference_availability")
    if not coverage.empty:
        counts = pd.crosstab(coverage.catalog, coverage.status)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        counts.plot.bar(stacked=True, ax=ax, rot=0)
        ax.set(ylabel="Reference dates", title="Reference acquisition coverage (includes context dates)")
        save(fig, "reference_coverage.png")

    if mode == "all":
        daily = read("daily_frame_summary")
        if not daily.empty:
            for metric, group in daily.groupby("metric", sort=True):
                group = group.dropna(subset=["frame_weighted_mean"])
                if group.empty:
                    continue
                fig, ax = plt.subplots(figsize=(12, 5))
                for (a,b,d), part in group.groupby(["catalog_a","catalog_b","bin_deg"]):
                    part = part.sort_values("date")
                    dates = pd.to_datetime(part.date.astype(str), format="%Y%m%d")
                    ax.plot(dates, part.frame_weighted_mean, ".-", label=f"{a}/{b} ({d:g} deg)")
                ax.set(title=f"Daily validation — {metric}", ylabel=metric, xlabel="UTC date")
                if "iou" in metric.lower():
                    ax.set_ylim(0,1)
                ax.legend(fontsize=7)
                fig.autofmt_xdate()
                save(fig, f"daily_{metric}.png")
    return paths


def _plot(stage: str, run: Path, destination: Path, mode="diagnostic") -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = verify_stage(run, stage)
    if stage == "validation" and meta["implementation"] == "external_catalogs:continuous_global":
        return _plot_continuous_validation(run, meta, destination, mode)
    output = destination / f"{stage}_summary.png"
    fig, ax = plt.subplots(figsize=(11, 6))
    if stage == "association":
        df = pd.read_csv(_artifact(run, meta, "family_membership"))
        if df.empty or not {"pair_index", "track_id"}.issubset(df):
            raise ValueError("Association membership cannot be visualized")
        ax.scatter(df["pair_index"], df["track_id"], s=8, alpha=.65)
        ax.set(xlabel="RD pair index", ylabel="Track ID",
               title="Association — observed Track / Family membership")
    elif stage == "gates":
        df = pd.read_csv(_artifact(run, meta, "gate_decisions"))
        if df.empty or not {"family_id", "status", "max_detected_patches"}.issubset(df):
            raise ValueError("Gate decision table cannot be visualized")
        df = df.sort_values("max_detected_patches", ascending=False)
        ax.bar(df["family_id"].astype(str), df["max_detected_patches"].astype(float),
               color=["tab:blue" if s == "ADMITTED" else "tab:gray" for s in df["status"]])
        ax.tick_params(axis="x", rotation=75)
        ax.set(ylabel="Maximum detected patches", title="Gates — admitted (blue) vs rejected (gray)")
    elif stage == "recovery":
        saved = np.load(_artifact(run, meta, "recovered_patch_masks"), mmap_mode="r")
        counts = saved.sum(axis=(1, 2))
        ax.plot(np.arange(len(counts)), counts)
        ax.set(xlabel="RD frame index", ylabel="Recovered patches (union)",
               title="Recovery — framewise recovered patch occupancy")
    elif stage == "segmentation":
        saved = np.load(_artifact(run, meta, "pixel_masks"), mmap_mode="r")
        counts = saved.sum(axis=(1, 2))
        ax.plot(np.arange(len(counts)), counts)
        ax.set(xlabel="RD frame index", ylabel="Segmented pixels (union)",
               title="Segmentation — framewise pixel occupancy")
    elif stage == "catalog":
        df = pd.read_csv(_artifact(run, meta, "height_time"))
        if df.empty or not {"family_id", "timestamp", "front_rsun"}.issubset(df):
            raise ValueError("Catalog height-time measurements cannot be visualized")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        for family, part in df.groupby("family_id"):
            ax.plot(part["timestamp"], part["front_rsun"], ".-", ms=3, label=family)
        ax.legend(fontsize=7, ncol=3)
        fig.autofmt_xdate()
        ax.set(xlabel="Time (UTC)", ylabel="Leading front (Rsun)",
               title="CME Catalog — height–time tracks (no fitted-line claim)")
    elif stage == "validation":
        df = pd.read_csv(_artifact(run, meta, "catalog_matches"))
        if meta["implementation"] == "external_catalogs:independent_angular_iou":
            report = json.loads(_artifact(run, meta, "evaluation_metrics").read_text())
            labels, values = [], []
            for name, item in report["catalogs"].items():
                value = item.get("mean_matched_angular_iou")
                if value is not None:
                    labels.append(name)
                    values.append(value)
            if values:
                ax.bar(labels, values)
            else:
                ax.text(.5, .5, "No matched catalog events", ha="center", va="center", transform=ax.transAxes)
            ax.set(title="External catalog comparison (distinct metrics; not pooled)", ylabel="Matched mean angular IoU", ylim=(0, 1))
            ax.text(.01, .01, "; ".join(f"{k}: {v['status']}" for k,v in report["catalogs"].items()), transform=ax.transAxes, fontsize=8)
            fig.tight_layout()
            destination.mkdir(parents=True, exist_ok=True)
            if output.exists():
                raise FileExistsError(output)
            fig.savefig(output, dpi=145)
            plt.close(fig)
            return [output]
        selected = df[df["assigned_match"].astype(bool)]
        if selected.empty:
            ax.text(.5, .5, "No SEEDS matches under configured criteria",
                    transform=ax.transAxes, ha="center", va="center")
            ax.set_axis_off()
        else:
            ax.bar(selected["detected_event_id"].astype(str),
                   selected["mean_angular_iou"].astype(float))
            ax.tick_params(axis="x", rotation=40)
        ax.set(ylabel="Mean temporal angular IoU", title="SEEDS Validation — assigned event matches")
        ax.set_ylim(bottom=0)
    else:
        raise ValueError(f"No summary renderer for stage {stage}")
    fig.tight_layout()
    destination.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    fig.savefig(output, dpi=145)
    plt.close(fig)
    return [output]



def _render_mask_overlays(config, stage, run, destination, mode):
    """Render evaluation-date masks on original saved RD without recomputing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first = run.parent / "01_02_preprocessing_detection"
    pre = first / "01_preprocessing/data/acquisition/preprocessed"
    if not pre.is_dir():
        pre = first / "01_preprocessing/data"
    manifest = pd.read_csv(pre / "01_rd_manifest.csv")
    rd = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    valid = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
    meta = verify_stage(run, stage)
    key = "recovered_patch_masks" if stage == "recovery" else "pixel_masks"
    masks = np.load(_artifact(run, meta, key), mmap_mode="r")
    if len(manifest) != len(rd) or valid.shape != rd.shape or len(masks) != len(rd):
        raise ValueError("Original RD and saved mask frames are not aligned")
    dates = pd.to_datetime(manifest["end_time"], utc=True).dt.strftime("%Y%m%d")
    idx = np.flatnonzero(dates.eq(str(config.data["experiment"]["date"])).to_numpy())
    if not len(idx):
        raise ValueError("No evaluation-date frames for mask overlays")
    if mode != "all":
        idx = idx[np.unique(np.linspace(0, len(idx)-1, min(6, len(idx)), dtype=int))]
    output = []
    for i in idx:
        i = int(i)
        mask = np.asarray(masks[i], bool)
        if stage == "recovery":
            if mask.shape != (64, 64):
                raise ValueError("Recovery mask must have shape (64,64)")
            mask = np.repeat(np.repeat(mask, 4, axis=0), 4, axis=1)
        if mask.shape != (256, 256):
            raise ValueError("Pixel mask must have shape (256,256)")
        image = np.ma.masked_where(~np.asarray(valid[i], bool), rd[i])
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
        for ax in axes:
            ax.imshow(image, origin="lower", cmap="gray", vmin=-600, vmax=600)
            ax.set(xlim=(-.5, 255.5), ylim=(-.5, 255.5),
                   xlabel="X (pixel)", ylabel="Y (pixel)", aspect="equal")
        overlay = np.ma.masked_where(~mask, mask.astype(float))
        axes[1].imshow(overlay, origin="lower", cmap="autumn",
                       alpha=.45, interpolation="nearest", vmin=0, vmax=1)
        axes[0].set_title("Original north-up RD")
        axes[1].set_title(f"{stage.capitalize()} mask overlay")
        fig.suptitle(str(manifest.iloc[i]["end_time"]) + " UTC")
        filename = destination / f"pair_{int(manifest.iloc[i]['pair_index']):03d}_{stage}.png"
        if filename.exists():
            raise FileExistsError(filename)
        fig.savefig(filename, dpi=130)
        plt.close(fig)
        output.append(filename)
    return output


def render_full_stage(config, stage: str, run: Path, top_run: Path,
                      visualize: str | None = None, *, output_dir: Path | None = None) -> list[Path]:
    mode = config.vis_mode(stage, visualize)
    if mode == "off":
        return []
    run = Path(run).resolve()
    top_run = Path(top_run).resolve()
    output_root = Path(output_dir).resolve() if output_dir is not None else top_run / "visualizations"
    destination = output_root / STAGE_BY_NAME[stage].folder
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Visualization already exists: {destination}")
    exp = config.data["experiment"]
    date = str(exp["date"])
    start_date = exp.get("start_date")
    if stage == "preprocessing":
        from cme_pipeline.rd_diagnostics import save_rd_diagnostics
        paths = save_rd_diagnostics(
            _artifact(run, verify_stage(run, "preprocessing"), "rd").parent,
            date=date, start_date=start_date, all_frames=(mode == "all"),
            output_dir=destination
        )
    elif stage == "detection":
        from cme_pipeline.detection_diagnostics import save_detection_diagnostics
        metadata = verify_stage(run, "detection")
        detector = _artifact(run, metadata, "patch_activation").parent
        paths = save_detection_diagnostics(
            detector, date=date, start_date=start_date, all_frames=(mode == "all"),
            output_dir=destination
        )
        # P16's per-frame values and QC decisions are computed within
        # Detection, not supplied by configuration as observations.
        if "p16_qc_decisions" in metadata["outputs"]:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            metrics_item = metadata["outputs"].get("p16_spatial_metrics")
            if metrics_item is not None:
                metrics_path = run / metrics_item["path"]
            else:
                source = (config.data.get("input") or {}).get("spatial_metrics_csv")
                if not source:
                    raise ValueError("Enabled P16 QC lacks metrics provenance")
                metrics_path = Path(source).expanduser().resolve()
            metrics = pd.read_csv(metrics_path)
            choices = pd.read_csv(_artifact(run, metadata, "p16_qc_decisions"))
            merged = metrics.merge(choices[["pair_index", "qc_status"]],
                                   on="pair_index", validate="one_to_one")
            if merged.empty:
                raise ValueError("Missing P16 QC decision rows")
            cutoff = float((config.data.get("detection") or {}).get("qc", {})[
                "normalized_weighted_tile_variance_min"])
            fig, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
            ax.plot(merged["pair_index"], merged["p16_normalized_weighted_tile_variance"],
                    ".-", label="Observed normalized P16 variance")
            ax.axhline(cutoff, linestyle="--", label=f"Configured QC cutoff = {cutoff:g}")
            flagged = merged["qc_status"].astype(str).eq("SPATIAL_QC")
            ax.scatter(merged.loc[flagged, "pair_index"],
                       merged.loc[flagged, "p16_normalized_weighted_tile_variance"],
                       marker="x", label="New P16 QC rejection")
            ax.set(xlabel="RD pair index", ylabel="Normalized weighted tile variance",
                   title="Stage 02 P16 metric and QC (computed from saved D4 output)")
            ax.legend()
            qc_plot = destination / "p16_spatial_qc_timeline.png"
            fig.savefig(qc_plot, dpi=145)
            plt.close(fig)
            paths.append(qc_plot)
    elif stage in ("gates", "recovery", "segmentation"):
        from cme_pipeline.family_stage_diagnostics import render_stage
        paths = render_stage(config, stage, run, destination, mode)
        paths.extend(_plot(stage, run, destination))
    elif stage == "tracking":
        from cme_pipeline.tracking_diagnostics import save_tracking_diagnostics
        data_root = _artifact(run, verify_stage(run, "tracking"), "tracking_provenance").parent
        save_tracking_diagnostics(
            data_root, date=date, start_date=start_date, all_frames=(mode == "all"), output_dir=destination
        )
        paths = list(destination.glob("*.png"))
    else:
        paths = _plot(stage, run, destination, mode)
    if not paths:
        raise RuntimeError(f"Requested visualization for {stage} returned no PNG")
    record = {
        "stage": stage, "mode": mode,
        "read_only_saved_stage": True, "count": len(paths),
        "source_run": str(run),
        "evaluation_start_date": start_date or date, "evaluation_end_date": date,
        "files": [str(p.relative_to(output_root)) for p in paths],
    }
    (destination / "visualization_manifest.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    return paths


def visualize_saved_run(root, *, stages=None, mode="diagnostic", output_dir=None):
    """Render a full-run summary or explicit-parent stage chain without science writes."""
    from cme_pipeline.core.stage_lineage import resolve_stage_run
    from cme_pipeline.core.standard_config import StandardConfig
    root = Path(root).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve() if output_dir else root / "visualizations"
    if (root / "full_run_summary.json").is_file():
        summary = json.loads((root / "full_run_summary.json").read_text())
        available = {row["stage"]: Path(row["run"]).resolve() for row in summary["steps"]
                     if row["status"] == "COMPLETED"}
    else:
        available = {}
        current = root
        seen = set()
        while True:
            if current in seen:
                raise ValueError("Cyclic run ancestry")
            seen.add(current)
            manifest = json.loads((current / "run_manifest.json").read_text())
            for stage, status in manifest["stages"].items():
                if status == "COMPLETED":
                    available.setdefault(stage, current)
            parent = (manifest.get("input_provenance") or {}).get("input_run")
            if not parent:
                break
            current = Path(parent).resolve()
    names = list(dict.fromkeys(stages)) if stages else [s for s in STAGE_BY_NAME if s in available]
    if not names:
        raise ValueError("No completed stages to visualize")
    for stage in names:
        if stage not in available:
            raise ValueError(f"Stage not completed: {stage}")
        verify_stage(available[stage], stage)
        folder = destination / STAGE_BY_NAME[stage].folder
        if folder.exists():
            raise FileExistsError(folder)
    result = {}
    for stage in names:
        source = available[stage]
        snapshot = source / "config_snapshot.json"
        config = StandardConfig(path=snapshot, data=json.loads(snapshot.read_text()))
        result[stage] = render_full_stage(config, stage, source, root, mode,
                                          output_dir=destination)
        print(f"{stage}: {len(result[stage])} figures", flush=True)
    return result


def render_completed_run(config, root, visualize=None):
    """Render only stages produced by this execution; record failures separately.

    Science completion and artifact manifests are never modified here.
    """
    import traceback
    root = Path(root).resolve()
    if (root / "full_run_summary.json").is_file():
        summary = json.loads((root / "full_run_summary.json").read_text())
        available = {row["stage"]: Path(row["run"]).resolve()
                     for row in summary["steps"] if row["status"] == "COMPLETED"}
    else:
        manifest = json.loads((root / "run_manifest.json").read_text())
        available = {stage: root for stage, status in manifest["stages"].items()
                     if status == "COMPLETED"}
    report = {}
    for stage in STAGE_BY_NAME:
        if stage not in available:
            continue
        mode = config.vis_mode(stage, visualize)
        if mode == "off":
            continue
        try:
            paths = render_full_stage(config, stage, available[stage], root, mode)
            report[stage] = dict(status="COMPLETED", mode=mode, count=len(paths))
        except Exception as exc:
            report[stage] = dict(status="FAILED", mode=mode,
                                 error=f"{type(exc).__name__}: {exc}",
                                 traceback=traceback.format_exc())
            print(f"Visualization failed for {stage}: {exc}", flush=True)
    if report:
        destination = root / "visualizations"
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "render_report.json").write_text(json.dumps(report, indent=2)+"\n")
    return report
