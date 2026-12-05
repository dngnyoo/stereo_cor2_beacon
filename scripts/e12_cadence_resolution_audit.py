"""Diagnostic cadence and resolution policy comparison."""

import csv
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

import numpy as np

ROOT = Path.home() / "cor2_evaluation/e12/manifests"
INPUT = ROOT / "combined_input_manifest.csv"

SUMMARY = ROOT / "cadence_resolution_summary.csv"
PHASES = ROOT / "cadence_phase_details.csv"
REQUIRED = ROOT / "cadence_required_resolution.csv"

for path in (SUMMARY, PHASES, REQUIRED):
    if path.exists():
        raise FileExistsError(path)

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


def write_csv(path, rows):
    temp = path.with_suffix(".csv.part")

    with temp.open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    temp.rename(path)


with INPUT.open(newline="") as stream:
    rows = list(csv.DictReader(stream))

rows.sort(key=lambda r: r["date_obs"])

times = np.array([
    timestamp_us(r["date_obs"]) for r in rows
], dtype=np.int64)

shapes = np.array([
    r["resolution"] for r in rows
])

sources = np.array([
    r["selected_source"] for r in rows
])

years = np.array([
    r["date_obs"][:4] for r in rows
])

assert len(rows) == 434096
assert np.all(np.diff(times) > 0)

policies = {
    "all": np.ones(len(rows), dtype=bool),
    "trim_eligible": np.isin(
        shapes, ["256x256", "256x272"]
    ),
    "standard_only": shapes == "256x256",
}

scopes = {
    "annual": 4,
    "monthly": 7,
    "daily": 10,
}

summary_rows = []
phase_rows = []
required_rows = []

for policy, allowed in policies.items():

    for scope, prefix in scopes.items():

        groups = defaultdict(list)

        for i in np.flatnonzero(allowed):
            groups[rows[i]["date_obs"][:prefix]].append(i)

        chosen = []

        for period, indices in sorted(groups.items()):

            idx = np.asarray(indices, dtype=np.int64)

            phase, local_idx, n_pairs = choose_phase(
                times[idx]
            )

            selected = idx[local_idx]

            # A phase with zero internal pairs is not
            # evidence of an established cadence.
            # Retain provisionally for boundary diagnostics.
            chosen.extend(selected.tolist())

            phase_rows.append({
                "policy": policy,
                "scope": scope,
                "period": period,
                "phase_sec": phase / 1e6,
                "n_input": len(idx),
                "n_selected": len(selected),
                "n_internal_pairs": n_pairs,
                "phase_supported": n_pairs > 0,
            })

        chosen = np.array(
            sorted(set(chosen)), dtype=np.int64
        )

        dt = np.diff(times[chosen])

        valid = np.abs(dt - CADENCE) <= TOL

        start = chosen[:-1][valid]
        end = chosen[1:][valid]

        required = np.unique(
            np.concatenate([start, end])
        )

        for year in sorted(set(years)):

            # Attribute RD pairs to their end time.
            year_pairs = years[end] == year
            a = start[year_pairs]
            b = end[year_pairs]

            # Include preceding endpoints even when
            # they belong to the previous year.
            needed = np.unique(
                np.concatenate([a, b])
            )

            selected_year = chosen[
                years[chosen] == year
            ]

            shape_counts = Counter(shapes[needed])

            record = {
                "policy": policy,
                "scope": scope,
                "year": year,
                "n_input": int(
                    (allowed & (years == year)).sum()
                ),
                "n_selected": len(selected_year),
                "n_rd_pairs": len(a),
                "n_required_frames": len(needed),
                "n_required_256x256":
                    shape_counts["256x256"],
                "n_required_256x272":
                    shape_counts["256x272"],
                "n_required_512x512":
                    shape_counts["512x512"],
                "n_required_1024x1024":
                    shape_counts["1024x1024"],
                "n_required_2048x2048":
                    shape_counts["2048x2048"],
                "n_pairs_touching_nonstandard": int(
                    (
                        (shapes[a] != "256x256") |
                        (shapes[b] != "256x256")
                    ).sum()
                ),
                "n_mixed_source_pairs": int(
                    (sources[a] != sources[b]).sum()
                ),
                "n_cross_year_pairs": int(
                    (years[a] != years[b]).sum()
                ),
            }

            summary_rows.append(record)

        for i in required:
            if shapes[i] == "256x256":
                continue

            required_rows.append({
                "policy": policy,
                "scope": scope,
                "date_obs": rows[i]["date_obs"],
                "resolution": shapes[i],
                "source": sources[i],
                "path": rows[i]["selected_path"],
            })

        print(
            policy, scope,
            "selected:", len(chosen),
            "pairs:", len(start),
            "required:", len(required),
            "nonstandard required:",
            int((shapes[required] != "256x256").sum()),
            flush=True,
        )

write_csv(SUMMARY, summary_rows)
write_csv(PHASES, phase_rows)

if required_rows:
    write_csv(REQUIRED, required_rows)

print("\nOutput:", SUMMARY)
print("Output:", PHASES)
if required_rows:
    print("Output:", REQUIRED)
