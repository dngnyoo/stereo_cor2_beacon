"""Reuse audited archive selection and daily cadence phases without reoptimizing."""
import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

def stamp(value):
    t = datetime.fromisoformat(value.replace("Z","+00:00"))
    return t.astimezone(timezone.utc).replace(tzinfo=None) if t.tzinfo else t

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def build_selection(rows, phases):
    selected = []
    excluded = []
    for r in rows:
        t = stamp(r["date_obs"])
        phase = phases.get(t.date().isoformat())
        if phase is None:
            continue
        seconds = (t-datetime.combine(t.date(),datetime.min.time())).total_seconds()
        distance = abs(seconds%1800-phase)
        if min(distance,1800-distance)>2.000001:
            continue
        selected.append((t,r))
    selected.sort(key=lambda x:x[0])
    if len({t for t,_ in selected}) != len(selected):
        raise ValueError("Duplicate selected observation time")
    pairs, gaps = [], []
    required = set()
    original_pairs = 0
    removed_pairs = 0
    for t,r in selected:
        if r["resolution"] == "1024x1024":
            excluded.append(dict(r, exclusion_reason="radiometric_inconsistency_1024"))
        elif r["resolution"] not in ("256x256","256x272","512x512","2048x2048"):
            raise ValueError("Unexpected resolution: "+r["resolution"])
    # Iterate original adjacent frames, not the filtered sequence.
    for (a,r),(b,s) in zip(selected,selected[1:]):
        dt = (b-a).total_seconds()
        if abs(dt-1800)>2:
            gaps.append({"start_time":a.isoformat(),"end_time":b.isoformat(),"delta_t_sec":dt,"reason":"cadence_gap"})
            continue
        original_pairs += 1
        if "1024x1024" in (r["resolution"],s["resolution"]):
            removed_pairs += 1
            gaps.append({"start_time":a.isoformat(),"end_time":b.isoformat(),"delta_t_sec":dt,"reason":"radiometric_inconsistency_1024"})
            continue
        first, second = r["selected_path"],s["selected_path"]
        required.update((first,second))
        pairs.append({"pair_index":len(pairs)+1,"start_file":first,"end_file":second,
                      "start_time":a.isoformat(),"end_time":b.isoformat(),
                      "delta_t_sec":dt,"delta_t_min":dt/60})
    frames = [{"file":r["selected_path"],"date_obs":r["date_obs"],
               "source":r["selected_source"],"resolution":r["resolution"],
               "observation_id":r["observation_id"]} for _,r in selected if r["selected_path"] in required]
    return {"mode":"e12_fixed_daily_phase","cadence_sec":1800.,
            "selected_frames":frames,"pairs":pairs,"gaps":gaps,
            "n_input":len(rows),"n_selected_before_exclusion":len(selected),
            "n_selected":len(frames),"n_pairs":len(pairs),"n_gaps":len(gaps),
            "n_original_pairs":original_pairs,"n_removed_pairs":removed_pairs,
            "excluded_observations":excluded}

def prepare_audited_manifest(*, archive_csv, phase_csv, date, start_date, warmup_days, output_dir):
    archive_csv,phase_csv=Path(archive_csv),Path(phase_csv)
    first=datetime.strptime(start_date or date,"%Y%m%d").date()
    last=datetime.strptime(date,"%Y%m%d").date()
    if first>last or not 0<=warmup_days<=7:
        raise ValueError("Invalid period/warmup")
    begin=first-timedelta(days=warmup_days)
    with phase_csv.open() as f:
        phases={r["period"]:float(r["phase_sec"]) for r in csv.DictReader(f)
                if r["policy"]=="all" and r["scope"]=="daily" and r["phase_sec"]
                and begin.isoformat()<=r["period"]<=last.isoformat()}
    with archive_csv.open() as f:
        rows=[r for r in csv.DictReader(f) if begin.isoformat()<=r["date_obs"][:10]<=last.isoformat()]
    selection=build_selection(rows,phases)
    if not selection["pairs"]:
        raise ValueError("No valid audited RD pairs")
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    path=out/"input_manifest.json"
    data={"schema_version":1,"date":date,"product":"d7","source":"audited_local",
          "evaluation_start_date":start_date or date,"evaluation_end_date":date,
          "acquisition_start_date":begin.strftime("%Y%m%d"),"warmup_days_requested":warmup_days,
          "frozen_reference_pairs":False,"n_files":len(rows),
          "files":selection["selected_frames"],"cadence_selection":selection,
          "archive_manifest":str(archive_csv.resolve()),"archive_sha256":digest(archive_csv),
          "phase_manifest":str(phase_csv.resolve()),"phase_sha256":digest(phase_csv),
          "status":"INVENTORIED_NOT_PREPROCESSED"}
    with path.open("x") as f:
        json.dump(data,f,indent=2)
    return path
