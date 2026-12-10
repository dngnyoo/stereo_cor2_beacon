"""Run annual E12 Identity and R1 catalogs without external validation.

Completed runs are verified and reused. Failed or partial directories are
never deleted, overwritten or silently reused. Choose a new --tag after
investigating a failed year. Run from the repository root.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime
from copy import deepcopy

import yaml
from cme_pipeline.core.algorithm_names import stage_name
from cme_pipeline.core.run_layout import verify_stage


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def immutable_text(path, content):
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Existing immutable file differs: {path}")
    else:
        path.write_text(content)


def verify_run(root, *, r1=False):
    name = "ablation_summary.json" if r1 else "full_run_summary.json"
    report = json.loads((root / name).read_text())
    if report["status"] != "COMPLETED":
        raise ValueError(f"Incomplete run: {root}")
    stages = ("recovery", "segmentation", "catalog") if r1 else (
        "preprocessing", "detection", "tracking", "association",
        "filtering", "recovery", "segmentation", "catalog")
    roots = {stage_name(x["stage"]): Path(x["run"]).resolve() for x in report["steps"]}
    for stage in stages:
        if not roots[stage].is_relative_to(root.resolve()):
            raise ValueError(f"Unexpected stage location: {roots[stage]}")
        verify_stage(roots[stage], stage)
    return report, roots


def launch(cmd, log):
    with log.open("x") as f:
        print("Executing:", " ".join(map(str, cmd)), flush=True)
        result = subprocess.run(["/usr/bin/time", "-v", *map(str, cmd)],
                                stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Exit {result.returncode}; inspect {log}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base-config", type=Path, required=True)
    p.add_argument("--start-year", type=int, default=2007)
    p.add_argument("--end-year", type=int, default=2026)
    p.add_argument("--tag", default="001")
    a = p.parse_args()
    if not 2007 <= a.start_year <= a.end_year <= 2026:
        p.error("Years must be within 2007-2026")
    if not a.tag.isalnum():
        p.error("Use an alphanumeric tag")
    repo = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != repo:
        raise ValueError("Run from repository root")
    root = a.root.resolve()
    for d in ("configs", "logs", "reports"):
        (root/d).mkdir(parents=True, exist_ok=True)
    archive = root/"manifests/combined_input_manifest.csv"
    phase = root/"manifests/cadence_phase_details.csv"
    expected = root/"manifests/e12_final_rd_pairs.csv"
    base = yaml.safe_load(a.base_config.read_text())
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip():
        raise ValueError("Tracked repository files are modified")
    provenance = dict(revision=revision, archive_sha256=sha(archive),
                      phase_sha256=sha(phase), expected_pairs_sha256=sha(expected),
                      base_config_sha256=sha(a.base_config))
    with (root/"reports/e12_annual.lock").open("a+") as lock:
        # Shared guard excludes the legacy exclusive-lock driver.
        fcntl.flock(lock, fcntl.LOCK_SH|fcntl.LOCK_NB)
        with (root/"reports/e12_provenance.lock").open("a+") as provenance_lock:
            fcntl.flock(provenance_lock, fcntl.LOCK_EX)
            immutable_text(root/"reports"/f"annual_provenance_{a.tag}.json",
                           json.dumps(provenance,indent=2)+"\n")
        with expected.open() as f:
            expected_by_year = {}
            for r in csv.DictReader(f):
                expected_by_year.setdefault(r["end_time"][:4], []).append(
                    (datetime.fromisoformat(r["start_time"]),datetime.fromisoformat(r["end_time"]),
                     r["start_file"],r["end_file"]))
        for year in range(a.start_year,a.end_year+1):
            with (root/"reports"/f"e12_year_{year}.lock").open("a+") as year_lock:
                fcntl.flock(year_lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
                name=f"e12_{year}"
                start=f"{year}0101"
                end=f"{year}1231" if year!=2026 else "20261128"
                cfg=deepcopy(base)
                cfg["experiment"]={"name":f"{name}_identity_{a.tag}","source":"local","start_date":start,"end_date":end}
                cfg["execution"]={"until":"catalog"}
                cfg["input"]={"e12_archive_csv":str(archive),"e12_phase_csv":str(phase),
                              "calibration_method":"secchi_idl_e12","warmup_days":2}
                cfg["recovery"]={"method":"identity"}
                cfg["visualization"]={"default":"off"}
                config=root/"configs"/f"{name}_{a.tag}.yaml"
                immutable_text(config,yaml.safe_dump(cfg,sort_keys=False))
                identity=repo/"runs"/f"{name}_identity_{a.tag}"
                r1=repo/"runs"/f"{name}_r1_{a.tag}"
                print(f"========== {year} ==========",flush=True)
                if not identity.exists():
                    launch([sys.executable,"-u","-m","cme_pipeline","run",
                            "--config",config],root/"logs"/f"{identity.name}.log")
                report,roots=verify_run(identity)
                if report.get("source_revision")!=revision:
                    raise ValueError("Identity run revision differs")
                if (report["evaluation_start_date"],report["evaluation_end_date"])!=(start,end):
                    raise ValueError("Identity run period differs")
                # Exact evaluation pair equality; warmup pairs are not counted.
                acq=roots["preprocessing"]/"01_preprocessing/data/acquisition/input_manifest.json"
                m=json.loads(acq.read_text())
                if m["archive_sha256"]!=provenance["archive_sha256"] or m["phase_sha256"]!=provenance["phase_sha256"]:
                    raise ValueError("Run input provenance differs")
                actual=[(datetime.fromisoformat(r["start_time"]),datetime.fromisoformat(r["end_time"]),
                         r["start_file"],r["end_file"]) for r in m["cadence_selection"]["pairs"]
                        if r["end_time"][:4]==str(year)]
                if actual!=expected_by_year[str(year)]:
                    raise ValueError(f"Annual evaluation RD pair mismatch: {year}: {len(actual)} vs {len(expected_by_year[str(year)])}")
                if not r1.exists():
                    launch([sys.executable,"-u","-m","scripts.run_r1_ablation","--until","catalog",
                            "--baseline",identity,"--out",r1,
                            "--inner-radius-px","16.326","--optimized"],
                           root/"logs"/f"{r1.name}.log")
                rr,_=verify_run(r1,r1=True)
                if Path(rr["baseline"]).resolve()!=identity.resolve():
                    raise ValueError("R1 baseline lineage differs")
                record=dict(year=year,status="COMPLETED",evaluation_pairs=len(actual),
                            identity=str(identity),r1=str(r1),revision=revision,
                            identity_seconds=report.get("elapsed_seconds"),
                            r1_stage_seconds=sum(x["seconds"] for x in rr["steps"]),
                            recovery=rr.get("recovery"),segmentation=rr.get("segmentation"))
                immutable_text(root/"reports"/f"{name}_{a.tag}_completed.json",
                               json.dumps(record,indent=2)+"\n")
                print(json.dumps(record),flush=True)
    print("REQUESTED YEARS COMPLETED",flush=True)


if __name__=="__main__":
    main()
