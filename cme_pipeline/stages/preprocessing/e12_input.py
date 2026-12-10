"""Reusable E12 input inventory and daily phase generation.

Scientific selection extracted from research scripts at 4e3d81a.
No fixed study-year counts or server paths. Raw files are read only.
"""
import csv
import os
import re
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import Counter, defaultdict
import numpy as np
from astropy.io import fits
from cme_pipeline.stages.preprocessing.e12_manifest import prepare_audited_manifest
from cme_pipeline.stages.preprocessing.data_preparation import validate_date, download_cor2

PATTERN = re.compile(
    r"^(\d{8})_(\d{6})_d7c2a\.(?:fts|fits)(?:\.gz)?$",
    re.IGNORECASE,
)

HEADER_KEYS = [
    "DATE-OBS", "DATE-END", "EXPTIME",
    "NAXIS", "NAXIS1", "NAXIS2", "BITPIX",
    "TELESCOP", "INSTRUME", "DETECTOR",
    "OBSRVTRY", "POLAR", "FILTER",
    "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2",
    "CDELT1", "CDELT2", "CTYPE1", "CTYPE2",
    "CUNIT1", "CUNIT2", "CROTA2", "RSUN",
]

FIELDS = [
    "source", "day", "filename", "path",
    "observation_key", "filename_time",
    "header_time", "timestamp_delta_sec",
    "file_bytes", "status", "error",
] + HEADER_KEYS


def discover(root, days):
    for source in ("science", "beacon"):
        for day in days:
            directory = root / source / day
            if not directory.is_dir():
                continue
            for entry in sorted(directory.iterdir()):
                if PATTERN.fullmatch(entry.name) and entry.is_file():
                    yield source, day, str(entry.absolute())


def inspect(task):
    source, day, path = task
    filename = Path(path).name
    match = PATTERN.fullmatch(filename)

    row = {
        "source": source,
        "day": day,
        "filename": filename,
        "path": path,
        "observation_key": (
            f"{match[1]}_{match[2]}_d7c2a"
        ),
        "status": "OK",
        "error": "",
    }

    try:
        filename_time = datetime.strptime(
            match[1] + match[2], "%Y%m%d%H%M%S"
        )
        row["filename_time"] = filename_time.isoformat()
        row["file_bytes"] = os.path.getsize(path)

        header = fits.getheader(path, ext=0)

        for key in HEADER_KEYS:
            row[key] = header.get(key, "")

        value = header.get("DATE-OBS")

        if not value:
            raise ValueError("Missing DATE-OBS")

        observed = datetime.fromisoformat(
            str(value).strip().replace("Z", "+00:00")
        )

        if observed.tzinfo is not None:
            observed = observed.astimezone(
                timezone.utc
            ).replace(tzinfo=None)

        row["header_time"] = observed.isoformat()

        delta = abs(
            (observed - filename_time).total_seconds()
        )
        row["timestamp_delta_sec"] = delta

        if delta > 1.0:
            row["status"] = "TIMESTAMP_MISMATCH"
        elif (
            header.get("NAXIS") != 2
            or header.get("NAXIS1", 0) <= 0
            or header.get("NAXIS2", 0) <= 0
        ):
            row["status"] = "INVALID_IMAGE_DIMENSIONS"

    except Exception as exc:
        row["status"] = "HEADER_ERROR"
        row["error"] = repr(exc)

    return row


def select_observations(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["observation_key"]].append({k: row.get(k, "") for k in FIELDS})
    selected = []
    rejected = []
    annual = defaultdict(Counter)
    counts = Counter()
    timestamps = set()

    for key, rows in sorted(groups.items()):

        year = key[:4]

        science = [r for r in rows if r["source"] == "science"]
        beacon = [r for r in rows if r["source"] == "beacon"]

        if len(science) > 1 or len(beacon) > 1:
            raise ValueError(f"Multiple source candidates: {key}")

        annual[year]["unique_candidates"] += 1

        valid = [r for r in rows if r["status"] == "OK"]

        if not valid:
            annual[year]["rejected"] += 1
            counts["rejected"] += 1

            for row in rows:
                rejected.append({
                    "observation_key": key,
                    "source": row["source"],
                    "path": row["path"],
                    "header_time": row["header_time"],
                    "timestamp_delta_sec": row["timestamp_delta_sec"],
                    "reason": row["status"],
                })
            continue

        row = min(valid, key=lambda r: r["source"] != "science")
        timestamp = datetime.fromisoformat(row["header_time"])

        if timestamp in timestamps:
            raise ValueError(f"Duplicate DATE-OBS: {timestamp}")

        timestamps.add(timestamp)

        source = row["source"]

        shape = f'{row["NAXIS1"]}x{row["NAXIS2"]}'
        standard = shape == "256x256"

        if source == "science":
            reason = "SCIENCE_PREFERRED" if beacon else "SCIENCE_ONLY"
        else:
            reason = "BEACON_FALLBACK" if science else "BEACON_ONLY"

        record = {
            "observation_id": key,
            "date_obs": row["header_time"],
            "selected_source": source,
            "selected_path": row["path"],
            "science_path": science[0]["path"] if science else "",
            "beacon_path": beacon[0]["path"] if beacon else "",
            "selection_reason": reason,
            "resolution": shape,
            "standard_resolution": standard,
            "filename_time": row["filename_time"],
            "timestamp_delta_sec": row["timestamp_delta_sec"],
        }

        for field in [
            "EXPTIME", "DATE-END", "NAXIS1", "NAXIS2", "BITPIX",
            "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2",
            "CDELT1", "CDELT2", "CTYPE1", "CTYPE2",
            "CUNIT1", "CUNIT2", "CROTA2", "RSUN",
            "TELESCOP", "INSTRUME", "DETECTOR", "OBSRVTRY",
            "POLAR", "FILTER",
        ]:
            record[field] = row[field]

        selected.append(record)

        counts[source] += 1
        counts["selected"] += 1
        counts["standard_resolution" if standard
               else "nonstandard_resolution"] += 1

        annual[year][source] += 1
        annual[year]["selected"] += 1
        annual[year]["standard_resolution" if standard
                     else "nonstandard_resolution"] += 1

    selected.sort(key=lambda r: r["date_obs"])


    return selected, rejected

CADENCE = 1_800_000_000
TOL = 2_000_000
EPOCH = datetime(1970, 1, 1)


def timestamp_us(value):
    dt = datetime.fromisoformat(value) - EPOCH
    return (
        (dt.days * 86400 + dt.seconds) * 1_000_000
        + dt.microseconds
    )


def choose_phase(times):
    phases = times % CADENCE
    best = None
    best_phase = None
    best_idx = None

    for phase in np.unique(phases):
        distance = np.abs(phases - phase)
        distance = np.minimum(
            distance, CADENCE - distance
        )

        idx = np.flatnonzero(distance <= TOL)

        pairs = np.count_nonzero(
            np.abs(np.diff(times[idx]) - CADENCE) <= TOL
        )

        score = (int(pairs), len(idx), -int(phase))

        if best is None or score > best:
            best = score
            best_phase = phase
            best_idx = idx

    return best_phase, best_idx, best[0]


def daily_phases(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["date_obs"][:10]].append(timestamp_us(row["date_obs"]))
    result = []
    for day, values in sorted(groups.items()):
        times = np.array(sorted(values), dtype=np.int64)
        phase, indices, pairs = choose_phase(times)
        result.append(dict(policy="all", scope="daily", period=day,
                           phase_sec=int(phase)/1e6, n_input=len(times),
                           n_selected=len(indices), n_internal_pairs=pairs,
                           phase_supported=pairs > 0))
    return result


def write_rows(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_local_e12(*, raw_root, date, start_date, warmup_days, output_dir,
                      download=False):
    first = datetime.strptime(validate_date(start_date or date), "%Y%m%d").date()
    last = datetime.strptime(validate_date(date), "%Y%m%d").date()
    if first > last or not 0 <= warmup_days <= 7:
        raise ValueError("Invalid period/warmup")
    begin = first - timedelta(days=warmup_days)
    days = [(begin + timedelta(days=i)).strftime("%Y%m%d")
            for i in range((last-begin).days+1)]
    root = Path(raw_root).expanduser().resolve()
    if download:
        root.mkdir(parents=True, exist_ok=True)
    elif not root.is_dir():
        raise FileNotFoundError(root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if download:
        inventory = []
        tasks = []
        for day in days:
            for source, product in (("science", "science_raw"), ("beacon", "beacon_raw")):
                files = download_cor2(day, product, root / source / day, allow_empty=True)
                inventory.append(dict(day=day, source=source, n_files=len(files),
                                      status="available" if files else "empty"))
                tasks.extend((source, day, str(p.absolute())) for p in files
                             if PATTERN.fullmatch(p.name))
        write_rows(out / "download_inventory.csv", inventory,
                   ["day", "source", "n_files", "status"])
    else:
        tasks = discover(root, days)
    rows = [inspect(task) for task in tasks]
    write_rows(out / "archive_audit.csv", rows, FIELDS)
    selected, rejected = select_observations(rows)
    if not selected:
        raise ValueError("No valid E12 observations")
    phases = daily_phases(selected)
    archive = out / "combined_input_manifest.csv"
    phase = out / "cadence_phase_details.csv"
    write_rows(archive, selected, list(selected[0]))
    write_rows(phase, phases, list(phases[0]))
    write_rows(out / "rejected_observations.csv", rejected,
               ["observation_key", "source", "path", "header_time",
                "timestamp_delta_sec", "reason"])
    return prepare_audited_manifest(archive_csv=archive, phase_csv=phase,
                                    date=date, start_date=start_date,
                                    warmup_days=warmup_days, output_dir=out)
