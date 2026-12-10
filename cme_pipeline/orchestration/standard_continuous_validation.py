"""Stage 09 continuous global frame validation (no upstream recomputation).

Reference acquisition remains date-scoped; alignment and scoring span the
entire evaluation interval. Legacy matched-event and profile reports are
not silently substituted for period versions.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from cme_pipeline.core.run_layout import prepare_stage_run, check_stage_destination
from cme_pipeline.core.run_layout import initialize_run, complete_stage, _hash_file, stage_config
from cme_pipeline.orchestration.standard_runner import _revision, _context, _stage_outputs
from cme_pipeline.orchestration.standard_seeds_validation_parent import resolve_catalog_parent
from cme_pipeline.orchestration.standard_external_validation_parent import parameters
from cme_pipeline.stages.validation.reference_paths import references, KEYS
from cme_pipeline.stages.validation.external_reference_acquisition import prepare
from cme_pipeline.stages.validation.standard_global_validation import eligible_anchors, settings_for, score_aligned
from cme_pipeline.stages.validation.inter_catalog_global_frames import groups, anchor_reports, cactus_anchor_rows
from cme_pipeline.stages.validation.inter_catalog_spatial_agreement import seeds_frames, convert_height_origin
from cme_pipeline.stages.validation.standard_period_validation import aggregate_frames, period_events
from cme_pipeline.stages.validation.inter_catalog_agreement import normalize, load_gottingen
from cme_pipeline.stages.validation.inter_catalog_ours import own_events
from cme_pipeline.stages.validation.standard_time_pa_validation import time_pa_settings


def day_range(start, end):
    return [d.strftime("%Y%m%d") for d in pd.date_range(
        pd.to_datetime(start, format="%Y%m%d"), pd.to_datetime(end, format="%Y%m%d"))]


def period_anchors(observations, start, end):
    # Reuse the validated legacy anchor selection; preserve original pair IDs.
    return pd.concat([eligible_anchors(observations, d) for d in day_range(start, end)],
                     ignore_index=True).sort_values("stamp").reset_index(drop=True)


def align_period(raw, anchors, tables, coverage, settings):
    """Align every reference timestamp at most once over the full timeline."""
    cfg = settings_for(settings)
    stamps = list(anchors.stamp)
    own = groups(raw.assign(stamp=pd.to_datetime(raw.timestamp, utc=True, format="mixed"),
                            cpa=raw.cpa_deg, width=raw.angular_width_deg, height=raw.front_rsun))
    aligned = {"Ours": [dict(rows=own.get(t, []), policy="ELIGIBLE_RD", stamp=t,
                              delta_sec=0.) for t in stamps]}
    for name, table in tables.items():
        if name == "CACTus":
            x = cactus_anchor_rows(table, stamps, cfg["frame_tolerance_sec"])
            rows = [dict(rows=x[t], policy="LIFTOFF_WINDOW_PROXY", stamp=None, delta_sec=None)
                    for t in stamps]
        else:
            indices = [i for i, t in enumerate(stamps)
                       if t.strftime("%Y%m%d") in coverage[name]]
            rows = [dict(rows=[], policy="UNKNOWN", stamp=None, delta_sec=None)
                    for _ in stamps]
            if indices:
                matched = anchor_reports([stamps[i] for i in indices], table,
                                         cfg["frame_tolerance_sec"],
                                         assume_absence=cfg["absence_policy"] == "report-union")
                for i, row in zip(indices, matched):
                    rows[i] = row
        for t, row in zip(stamps, rows):
            if t.strftime("%Y%m%d") not in coverage[name]:
                row.update(rows=[], policy="UNKNOWN", stamp=None, delta_sec=None)
        aligned[name] = rows
    return score_aligned(anchors, aligned, cfg)


def collect_references(days, catalogs, settings):
    coverage = {name: set() for name in catalogs}
    source_rows, sources, tables = [], {}, {}
    mvcc_partial_days = set()
    by_day = {day: {} for day in days}
    for day in days:
        for name in catalogs:
            effective, acquisition = prepare(name, day, settings)
            paths, reason = references(effective, name, day)
            if acquisition["status"] in ("SOURCE_UNAVAILABLE", "ACQUISITION_FAILED"):
                paths, reason = None, acquisition.get("reason")
            source_rows.append(dict(date=day, catalog=name,
                status="AVAILABLE" if paths else "UNAVAILABLE",
                acquisition=acquisition["status"], reason=reason))
            if not paths:
                continue
            coverage[name].add(day)
            sources.setdefault(day, {})[name] = {
                key: dict(path=str(path), sha256=_hash_file(path)) for key, path in paths.items()}
            partial = False
            if name == "MVCC":
                provenance = paths["mvcc_frames_csv"].with_name("provenance.json")
                if provenance.is_file():
                    report = json.loads(provenance.read_text())
                    if report.get("repair_policy") == "verified_2011_source_anomalies_v1":
                        if report.get("date") != day:
                            raise ValueError("MVCC repair provenance date mismatch")
                        affected = report["morphology_partial_days"]
                        mvcc_partial_days.update(affected)
                        partial = bool(affected)
                        for artifact in (provenance, provenance.with_name("mvcc_source_anomalies.csv")):
                            sources[day][name][artifact.name] = dict(path=str(artifact), sha256=_hash_file(artifact))
                        if partial:
                            source_rows[-1].update(status="PARTIAL_MORPHOLOGY", reason="Audited source identity mismatch; native events retained")
            if name == "SEEDS":
                x = seeds_frames(paths["seeds_frames_csv"])
                if not x.id.astype(str).str.startswith(f"SEEDS_COR2A_{day}T").all():
                    raise ValueError("SEEDS reference identity mismatch")
            elif name == "MVCC":
                x = pd.read_csv(paths["mvcc_frames_csv"])
                ev = pd.read_csv(paths["mvcc_events_csv"])
                iso = f"{day[:4]}-{day[4:6]}-{day[6:]}"
                if not ev.date.astype(str).eq(iso).all() or not ev.spacecraft.eq("A").all():
                    raise ValueError("MVCC reference identity mismatch")
                if not set(x.catalog_event_id).issubset(set(ev.loc[ev.measurement_status.eq("CORSET"), "catalog_event_id"])):
                    raise ValueError("MVCC frame outside declared CORSET events")
                x = x.assign(stamp=pd.to_datetime(x.timestamp_utc, utc=True, format="mixed"),
                             cpa=x.cpa_deg, width=x.angular_width_deg, height=x.front_rsun)
            else:
                x = pd.read_csv(paths["cactus_events_csv"])
                if not x.catalog_event_id.astype(str).str.startswith(f"CACTUS_COR2A_{day[:6]}_").all():
                    raise ValueError("CACTus reference identity mismatch")
                if not pd.to_datetime(x.onset_utc, utc=True, format="mixed").dt.strftime("%Y%m%d").eq(day).all():
                    raise ValueError("CPE requires onset-day normalized CACTus inputs")
            if name != "CACTus":
                x = convert_height_origin(x, settings_for(settings)[name.lower()+"_height_origin"])
            tables.setdefault(name, []).append(x)
            if not partial:
                by_day[day][name] = normalize(name, paths)
    # Exclude known incomplete morphology dates from global report-union scoring.
    # Native event sources remain available to supplemental matching.
    if "MVCC" in coverage:
        coverage["MVCC"].difference_update(mvcc_partial_days)
        for day in mvcc_partial_days:
            if day in by_day:
                by_day[day].pop("MVCC", None)
        for row in source_rows:
            if row["catalog"] == "MVCC" and row["date"] in mvcc_partial_days and row["status"] == "AVAILABLE":
                row.update(status="PARTIAL_MORPHOLOGY", reason="Affected by audited source identity mismatch")
    merged = {name: pd.concat(parts, ignore_index=True).drop_duplicates()
              for name, parts in tables.items()}
    # Ambiguous nonidentical duplicates must not inflate global unions/events.
    for name, x in merged.items():
        keys = {"SEEDS": ["id", "stamp"], "MVCC": ["catalog_event_id", "stamp"],
                "CACTus": ["catalog_event_id"]}[name]
        if x.duplicated(keys).any():
            raise ValueError(f"Conflicting duplicate reference identity: {name}")
    return merged, coverage, by_day, pd.DataFrame(source_rows), sources


def execute_continuous(config, *, input_run, until, run_dir,
                         visualize=None, unified=False):
    if until != "validation":
        raise ValueError("Catalog input supports --until validation only")
    mode = config.vis_mode("validation", visualize)
    settings, catalogs, _ = parameters(config)
    if settings.get("global_frames") is None:
        raise ValueError("CPE validation requires global_frames")
    profile_enabled = settings.get("global_profiles") is not None
    if any(key in settings for name in catalogs for key in KEYS[name]):
        raise ValueError("CPE requires date-specific normalized references via acquisition auto/cache_root")
    if settings.get("acquisition", {}).get("mode") != "auto":
        raise ValueError("CPE requires acquisition.mode auto")
    dest = check_stage_destination(
        run_dir, "validation", unified=unified
    )
    resolved = resolve_catalog_parent(config, input_run, include_observations=True,
                                      include_segmentation=profile_enabled)
    parent, meta, seg_root, frames_file, events, frames, observations = resolved[:7]
    seg = resolved[7] if profile_enabled else None
    exp = config.data["experiment"]
    start, end = exp["start_date"], exp["end_date"]
    parent_cfg = stage_config(parent, "catalog")
    if any(parent_cfg["experiment"].get(k) != exp[k] for k in ("start_date", "end_date")):
        raise ValueError("Catalog evaluation period mismatch")
    if not {"evaluation_events", "evaluation_frames", "observation_geometry"}.issubset(meta["outputs"]):
        raise ValueError("CPE Catalog outputs missing")
    raw = pd.read_csv(frames_file)
    anchors = period_anchors(observations, start, end)
    days = day_range(start, end)
    # Include all upstream context onset days and one adjacent future reference
    # day for alignment near the endpoint; no future upstream observations used.
    first = pd.to_datetime(observations.end_time, utc=True, format="mixed").min().strftime("%Y%m%d")
    next_day = (pd.to_datetime(end, format="%Y%m%d") + pd.Timedelta(days=1)).strftime("%Y%m%d")
    ref_days = day_range(first, next_day)
    tables, coverage, by_day, availability, sources = collect_references(ref_days, catalogs, settings)
    global_rows, report = align_period(raw, anchors, tables, coverage, settings)
    if anchors.empty:
        report["observation_status"] = "NO_ELIGIBLE_OBSERVATIONS"
    report["limitations"] = ("Continuous eligible RD anchors; report-union remains an absence proxy. "
        "Only successfully acquired, non-partial morphology anchor dates are scored for MVCC; loaded reference onset scope is finite. "
        "CACTus liftoff proxy, not visibility. No pixel ground truth.")
    # Pool actual frame scores, never average daily means to obtain frame-weighted mean.
    daily_tables = {}
    if not global_rows.empty:
        global_rows["date"] = pd.to_datetime(global_rows.anchor_stamp, utc=True, format="mixed").dt.strftime("%Y%m%d")
        daily_tables = {day: {"global_frame_scores": g.copy()} for day, g in global_rows.groupby("date")}
    profile_result = None
    geo = pd.read_csv(parent / meta["outputs"]["observation_geometry"]["path"])
    if profile_enabled:
        from cme_pipeline.stages.validation.standard_profile_validation import evaluate_profiles
        if geo.pair_index.duplicated().any() or set(geo.pair_index) != set(observations.pair_index):
            raise ValueError("Catalog geometry pair identity mismatch")
        geo = geo.set_index("pair_index").loc[observations.pair_index]
        if not np.array_equal(pd.to_datetime(geo.end_time, utc=True, format="mixed").to_numpy(),
                              pd.to_datetime(observations.end_time, utc=True, format="mixed").to_numpy()):
            raise ValueError("Catalog geometry timestamps mismatch")
        mvcc_files = [Path(sources[d]["MVCC"]["mvcc_frames_csv"]["path"])
                      for d in ref_days if "MVCC" in sources.get(d, {})]
        profile_result = evaluate_profiles(seg, global_rows,
            {"mvcc_frames_csv": mvcc_files} if mvcc_files else None,
            settings, geo.rsun_px.to_numpy())
        profile_rows, profile_report = profile_result
        if profile_report["sources"]:
            sources["MVCC_profile_edges"] = profile_report["sources"]
        if not profile_rows.empty:
            profile_rows["date"] = pd.to_datetime(profile_rows.anchor_stamp, utc=True, format="mixed").dt.strftime("%Y%m%d")
            for day, g in profile_rows.groupby("date"):
                daily_tables.setdefault(day, {})["global_profile_scores"] = g.copy()
    long, period, daily, monthly = aggregate_frames(daily_tables)
    summaries, pairs = [], []
    tp = time_pa_settings(settings)
    got_audit = []
    got = []
    got_available = False
    if tp is not None:
        own = own_events(raw.assign(stamp=pd.to_datetime(raw.timestamp, utc=True, format="mixed")))
        for day in days:
            if day in set(anchors.stamp.dt.strftime("%Y%m%d")):
                by_day[day]["Ours"] = [e for e in own if e["start"].strftime("%Y%m%d") == day]
        if tp["gottingen_csv"]:
            p = Path(tp["gottingen_csv"]).expanduser().resolve()
            if p.is_file():
                got = load_gottingen(p, include_multi=True, audit=got_audit)
                got_available = True
                sources["Gottingen"] = {"gottingen_csv": dict(path=str(p), sha256=_hash_file(p))}
                for day in days:
                    if "20070109" <= day <= "20111231":
                        by_day[day]["Gottingen"] = [e for e in got if e["start"].strftime("%Y%m%d") == day]
        summaries, pairs = period_events(by_day, days, tp["tolerance_min"], tp["max_pa_deg"], .3)
    supplemental_tables = {}
    if tp is not None:
        from cme_pipeline.stages.validation.catalog_subset_validation import supplemental
        ss, sp, sa = supplemental(by_day, sources, days, tp["tolerance_min"], tp["max_pa_deg"])
        supplemental_tables = dict(subset_event_summary=ss, subset_event_pairs=sp, mvcc_native_input_audit=sa)
    prepare_stage_run(dest, "validation", config.data, _revision(), dict(mode="explicit_input_run",
        input_run=str(parent), input_stage="catalog", segmentation_ancestor=str(seg_root),
        catalog_outputs=meta["outputs"], external_references=sources, upstream_recomputed=False), unified=unified)
    ctx = _context(dest, "validation")
    outputs = {}
    for key, table in dict(global_frame_scores=global_rows, frame_scores_long=long,
                           period_frame_summary=period, daily_frame_summary=daily,
                           monthly_frame_summary=monthly, reference_availability=availability,
                           event_time_pa_summary=pd.DataFrame(summaries, columns=None if summaries else ["catalog_a", "catalog_b", "pa_policy", "status"]),
                           catalog_matches=pd.DataFrame(pairs, columns=None if pairs else ["catalog_a", "catalog_b", "pa_policy", "event_a", "event_b", "matched"]),
                           gottingen_input_audit=pd.DataFrame(got_audit), **supplemental_tables).items():
        path = ctx.tables_dir / (key+".csv")
        table.to_csv(path, index=False)
        outputs[key] = path
    if profile_result is not None:
        path = ctx.tables_dir / "global_profile_scores.csv"
        profile_result[0].to_csv(path, index=False)
        outputs["global_profile_scores"] = path
    path = ctx.run_dir / "summary.json"
    path.write_text(json.dumps(dict(evaluation_start_date=start, evaluation_end_date=end,
        input_catalog_run=str(parent), upstream_recomputed=False, global_frames=report,
        reference_onset_dates=ref_days, event_matching="period onset scope, full own history, common coverage; angular event IoU cutoff 0.3" if tp else "disabled",
        **({"global_profiles": profile_result[1]} if profile_result is not None else {}),
        limitations="No legacy matched-frame event reports; no post-context upstream; cross-month physical duplicate identity not resolved."),
        indent=2, allow_nan=False)+"\n")
    outputs["evaluation_metrics"] = path
    if mode != "off":
        from cme_pipeline.diagnostics.standard_global_report import render_global
        time_result = None if tp is None else (pd.DataFrame(summaries), None, None,
            {"settings": tp}, {"Gottingen": got} if got_available else {})
        outputs.update(render_global(config, seg_root, observations, raw, {},
            (global_rows, report), profile_result, time_result,
            dest / "09_validation/visualizations/global", mode,
            period_geometry=geo.reset_index() if "pair_index" not in geo.columns else geo,
            period_tables=tables))
    complete_stage(dest, "validation", {"parent_run": str(parent),
        "height_time": meta["outputs"]["height_time"]["path"]}, _stage_outputs(dest, outputs),
        "external_catalogs:continuous_global", settings)
    return dest
