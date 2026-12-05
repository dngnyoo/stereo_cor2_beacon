"""Build E12 Science-first input candidate manifest."""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

ROOT = Path.home() / "cor2_evaluation/e12/manifests"

OUT = ROOT / "combined_input_manifest.csv"
REJECTED = ROOT / "rejected_observations.csv"
ANNUAL = ROOT / "annual_input_selection.csv"
SUMMARY = ROOT / "input_selection_summary.json"

outputs = [OUT, REJECTED, ANNUAL, SUMMARY]

for path in outputs:
    if path.exists():
        raise FileExistsError(path)

groups = defaultdict(list)
source_counts = Counter()

for year in range(2007, 2027):
    path = ROOT / f"archive_audit_{year}.csv"

    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["observation_key"]].append(row)
            source_counts[row["source"]] += 1

assert source_counts["science"] == 410862
assert source_counts["beacon"] == 317927
assert len(groups) == 434101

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

assert counts["selected"] == 434096
assert counts["science"] == 410858
assert counts["beacon"] == 23238
assert counts["rejected"] == 5
assert len(rejected) == 9


def write_csv(path, rows):
    temp = path.with_suffix(path.suffix + ".part")

    with temp.open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    temp.rename(path)


write_csv(OUT, selected)
write_csv(REJECTED, rejected)

annual_rows = []

for year, c in sorted(annual.items()):
    annual_rows.append({
        "year": year,
        **{
            key: c[key] for key in [
                "unique_candidates", "science", "beacon",
                "selected", "rejected", "standard_resolution",
                "nonstandard_resolution",
            ]
        }
    })

write_csv(ANNUAL, annual_rows)

summary = {
    "status": "HEADER_VALIDATED_CANDIDATES",
    "source_file_counts": dict(source_counts),
    "unique_candidates": len(groups),
    "selection_counts": dict(counts),
    "rejected_files": len(rejected),
    "duplicate_selected_timestamps": 0,
    "first_observation": selected[0]["date_obs"],
    "last_observation": selected[-1]["date_obs"],
    "timestamp_tolerance_sec": 1.0,
    "nonstandard_resolution_policy": "retain_for_testing",
    "cadence_selection_completed": False,
    "calibration_validation_completed": False,
}

temp = SUMMARY.with_suffix(".json.part")
with temp.open("x") as stream:
    json.dump(summary, stream, indent=2)
    stream.write("\n")
temp.rename(SUMMARY)

print(json.dumps(summary, indent=2))

print("\n========== ANNUAL SELECTION ==========")

for row in annual_rows:
    print(row)

print("\nOutput:", OUT)
