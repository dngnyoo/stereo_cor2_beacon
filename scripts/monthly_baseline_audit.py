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
    # Instrument actual completion of the combined Stage 01/02 runner and
    # actual calls to later stage runners; no patch to numerical methods.
    from cme_pipeline.core.standard_config import StandardConfig
    from cme_pipeline import standard_runner as sr
    from cme_pipeline import standard_full_orchestrator as orch
    from cme_pipeline import standard_input_run, standard_tracking_parent
    from cme_pipeline import standard_association_parent, standard_recovery_parent
    from cme_pipeline import standard_segmentation_parent, standard_catalog_parent
    from cme_pipeline import standard_seeds_validation_parent
    from contextlib import ExitStack
    cfg = StandardConfig.load(config_path)
    rows = []
    start = time.perf_counter()
    cpu = time.process_time()
    def mark():
        return time.perf_counter(), time.process_time()
    def record(stage, before, status):
        end = mark()
        rows.append(dict(stage=stage, status=status, wall_sec=end[0]-before[0],
                         cpu_sec=end[1]-before[1]))
        write_json(timing, rows)
        print(f"TIMING {stage} {status} {rows[-1]['wall_sec']:.3f}s", flush=True)
    current = [mark(), "preprocessing"]
    complete = sr.complete_stage
    def boundary(root, stage, *args, **kwargs):
        result = complete(root, stage, *args, **kwargs)
        if stage in ("preprocessing", "detection"):
            record(stage, current[0], "COMPLETED")
            current[:] = [mark(), "detection" if stage=="preprocessing" else None]
            if current[1]:
                print("START detection", flush=True)
        return result
    def timed(fn, stage):
        def call(*args, **kwargs):
            print("START "+stage, flush=True)
            before = mark()
            try:
                result = fn(*args, **kwargs)
            except Exception:
                record(stage, before, "FAILED")
                raise
            record(stage, before, "COMPLETED")
            return result
        return call
    targets = [
        (standard_input_run,"execute_from_detection","tracking"),
        (standard_tracking_parent,"execute_from_tracking","association"),
        (standard_association_parent,"execute_from_association","gates"),
        (standard_recovery_parent,"execute_from_gates","recovery"),
        (standard_segmentation_parent,"execute_from_recovery","segmentation"),
        (standard_catalog_parent,"execute_from_segmentation","catalog"),
        (standard_seeds_validation_parent,"execute_from_catalog","validation"),
    ]
    status = "COMPLETED"
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(sr,"complete_stage",boundary))
            for module, attr, stage in targets:
                stack.enter_context(patch.object(module,attr,timed(getattr(module,attr),stage)))
            print("START preprocessing", flush=True)
            orch.run_full_standard(cfg, until="validation", run_dir=run, visualize="off")
    except Exception:
        status = "FAILED"
        if current[1]:
            record(current[1],current[0],"FAILED")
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
        execution="sequential daily; two-day requested warmup; p16 PNG retained",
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
