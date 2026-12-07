"""Sequential, isolated daily baseline audit; no changes to scientific operators."""
from __future__ import annotations
import argparse
import copy
import csv
from datetime import date, timedelta
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

BASE = "c3de6e322c551d5162e26dce44b0ea0c432f48a2"
STAGES = ("preprocessing", "detection", "tracking", "association", "gates",
          "recovery", "segmentation", "catalog", "validation")


def days(first, last):
    a, b = date.fromisoformat(first), date.fromisoformat(last)
    if a > b:
        raise ValueError("start must precede end")
    return [a + timedelta(days=i) for i in range((b-a).days+1)]


def local_window(raw, day, destination):
    """Read only the requested three-day window, retaining source paths via symlinks."""
    destination.mkdir(parents=True, exist_ok=False)
    counts = {}
    for offset in (2, 1, 0):
        key = (day-timedelta(days=offset)).strftime("%Y%m%d")
        files = sorted((raw/key).glob("*_d7c2A.fts"))
        counts[key] = len(files)
        for source in files:
            (destination/source.name).symlink_to(source.resolve())
    return counts


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str)+"\n")
    tmp.replace(path)


def worker(config_path, run, timing):
    """Measure elapsed wall/CPU time between persisted stage completions."""
    from contextlib import ExitStack
    from cme_pipeline.core.standard_config import StandardConfig
    from cme_pipeline import standard_runner
    from cme_pipeline import standard_recovery_parent, standard_segmentation_parent
    from cme_pipeline import standard_catalog_parent, standard_seeds_validation_parent
    from cme_pipeline import standard_external_validation_parent, standard_continuous_validation
    from cme_pipeline.standard_unified_orchestrator import run_full_unified

    cfg = StandardConfig.load(config_path)
    rows = []
    start = time.perf_counter()
    cpu = time.process_time()
    previous = (start, cpu)

    def record(stage, status):
        nonlocal previous
        now = (time.perf_counter(), time.process_time())
        rows.append(dict(stage=stage, status=status,
                         wall_sec=now[0]-previous[0], cpu_sec=now[1]-previous[1]))
        previous = now
        write_json(timing, rows)
        print(f"TIMING {stage} {status} {rows[-1]['wall_sec']:.3f}s", flush=True)

    complete = standard_runner.complete_stage

    def boundary(root, stage, *args, **kwargs):
        result = complete(root, stage, *args, **kwargs)
        record(stage, "COMPLETED")
        if stage != STAGES[-1]:
            print("START " + STAGES[STAGES.index(stage)+1], flush=True)
        return result

    modules = (
        standard_runner, standard_recovery_parent, standard_segmentation_parent,
        standard_catalog_parent, standard_seeds_validation_parent,
        standard_external_validation_parent, standard_continuous_validation,
    )
    status = "COMPLETED"
    try:
        with ExitStack() as stack:
            for module in modules:
                stack.enter_context(patch.object(module, "complete_stage", boundary))
            print("START preprocessing", flush=True)
            run_full_unified(cfg, until="validation", run_dir=run, visualize="off")
        if [row["stage"] for row in rows] != list(STAGES):
            raise ValueError("Incomplete or unexpected stage timing records")
    except Exception:
        status = "FAILED"
        if len(rows) < len(STAGES):
            record(STAGES[len(rows)], "FAILED")
        traceback.print_exc()
    finally:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        write_json(timing.with_name("daily_resource.json"), dict(
            status=status, wall_sec=time.perf_counter()-start,
            cpu_sec=time.process_time()-cpu, max_rss_kib=usage.ru_maxrss,
            user_sec=usage.ru_utime, system_sec=usage.ru_stime))
    return 0 if status=="COMPLETED" else 1


def diagnostics(run, day):
    import pandas as pd
    from cme_pipeline.core.stage_lineage import StageArtifacts

    result = {}
    readers = {}

    def read(stage, key):
        if stage not in readers:
            readers[stage] = StageArtifacts(run, stage)

        return readers[stage].path(key)
    manifest = pd.read_csv(read("preprocessing","manifest"))
    mask = pd.to_datetime(manifest.end_time,utc=True).dt.strftime("%Y%m%d").eq(day)
    result["rd_pairs_total"] = len(manifest)
    result["rd_pairs_day"] = int(mask.sum())
    qc = pd.read_csv(read("detection","frame_qc"))
    result["qc_status_counts_all"] = json.dumps(qc.status.value_counts().to_dict())
    track = json.loads(read("tracking","tracking_provenance").read_text())
    result["tracks_total"] = track["total_tracks"]
    gates = pd.read_csv(read("gates","gate_decisions"))
    result["gate_rows"] = len(gates)
    result["gate_status_counts"] = json.dumps(gates.status.value_counts().to_dict())
    result["admitted_families"] = len(json.loads(read("gates","admitted_family_ids").read_text())["family_ids"])
    result["catalog_events"] = len(pd.read_csv(read("catalog","events")))
    validation = json.loads(read("validation","evaluation_metrics").read_text())
    implementation = readers["validation"].metadata["implementation"]

    result["validation_implementation"] = implementation

    if implementation == "external_catalogs:continuous_global":
        global_frames = validation["global_frames"]

        result["global_frame_anchors"] = global_frames["anchors"]

        for item in global_frames["results"]:
            if item["catalog_a"] != "Ours":
                continue

            name = item["catalog_b"]

            result[f"{name}_global_anchors"] = item["anchors"]
            result[f"{name}_global_status_counts"] = json.dumps(
                item["status_counts"], sort_keys=True
            )

            for key in (
                "mean_angular_iou",
                "n_angular_iou",
                "mean_region_iou",
                "n_region_iou",
            ):
                if key in item:
                    result[f"{name}_global_{key}"] = item[key]

        profiles = validation.get("global_profiles")

        if profiles is not None:
            result["MVCC_profile_status"] = profiles["status"]

            for item in profiles["results"]:
                step = item["bin_deg"]
                prefix = f"MVCC_profile_{step}deg"

                for key, value in item.items():
                    if key.startswith(("mean_", "n_")):
                        result[f"{prefix}_{key}"] = value

    elif isinstance(validation.get("catalogs"), dict):
        # Historical daily external-catalog validation.
        for name, item in validation["catalogs"].items():
            for key in (
                "status",
                "matched_events",
                "mean_matched_angular_iou",
            ):
                result[f"{name}_{key}"] = item.get(key)

    else:
        raise ValueError(
            f"Unsupported validation summary: {implementation}"
        )

    return result


def csv_rows(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    if fields:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def batch(args):
    import yaml
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if subprocess.run(["git","merge-base","--is-ancestor",BASE,revision]).returncode:
        raise ValueError("Expected baseline ancestry")
    raw = args.raw.resolve()
    if not raw.is_dir():
        raise FileNotFoundError(raw)
    template = yaml.safe_load(args.template.read_text())
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"batch_manifest.json",dict(base=BASE,revision=revision,
        raw=str(raw),template=str(args.template.resolve()),start=args.start,end=args.end,
        execution="unified daily; two-day requested warmup; visualization off; completion-to-completion stage timing",
        reference_cache=str(args.reference_cache.resolve())))
    daily, stages = [], []
    for day in days(args.start,args.end):
        key = day.strftime("%Y%m%d")
        target = out/key
        target.mkdir()
        row = dict(date=key)
        before = time.perf_counter()
        try:
            counts = local_window(raw,day,target/"input")
            row["input_counts"] = json.dumps(counts)
            row["warmup_days_with_files"] = sum(v>0 for k,v in counts.items() if k!=key)
            if not counts[key]:
                raise ValueError("No target-day d7 FITS")
            cfg = copy.deepcopy(template)
            cfg["experiment"] = dict(name="monthly_"+key,date=key,source="local")
            cfg["input"] = dict(raw_dir=str(target/"input"),warmup_days=2)
            cfg["visualization"] = dict(default="off")
            cfg["validation"] = dict(method="external_catalogs",catalogs=["SEEDS","CACTus","MVCC"],
                acquisition=dict(mode="auto",reuse_existing=True,cache_root=str(args.reference_cache.resolve())))
            config_path = target/"config.yaml"
            config_path.write_text(yaml.safe_dump(cfg,sort_keys=False))
            print("START DAY "+key,flush=True)
            with (target/"run.log").open("w") as log:
                proc = subprocess.Popen([sys.executable,"-u","-m","scripts.monthly_baseline_audit",
                    "--worker",str(config_path),str(target/"run"),str(target/"stage_timing.json")],
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    if line.startswith(("START ","TIMING ")):
                        print(key,line.rstrip(),flush=True)
                row["exit_code"] = proc.wait()
            resource_path = target/"daily_resource.json"
            if resource_path.is_file():
                row.update(json.loads(resource_path.read_text()))
            if (target/"stage_timing.json").is_file():
                stages.extend(dict(date=key,**r) for r in json.loads((target/"stage_timing.json").read_text()))
            row["status"] = "COMPLETED" if row["exit_code"]==0 else "FAILED"
            if row["status"]=="COMPLETED":
                try:
                    row.update(diagnostics(target/"run",key))
                except Exception as exc:
                    row["diagnostics_error"] = str(exc)
        except Exception as exc:
            row.update(status="FAILED",error=str(exc))
        row["driver_wall_sec"] = time.perf_counter()-before
        daily.append(row)
        csv_rows(out/"daily_summary.csv",daily)
        csv_rows(out/"stage_runtime.csv",stages)
        print(key,row["status"],flush=True)
    return int(any(r["status"]!="COMPLETED" or r.get("diagnostics_error") for r in daily))


def main():
    if len(sys.argv)>1 and sys.argv[1]=="--worker":
        return worker(*(Path(x) for x in sys.argv[2:]))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--template",type=Path,required=True)
    p.add_argument("--reference-cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--start",default="2024-05-01")
    p.add_argument("--end",default="2024-05-31")
    return batch(p.parse_args())


if __name__=="__main__":
    raise SystemExit(main())
