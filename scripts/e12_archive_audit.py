"""E12 read-only D7 FITS metadata inventory."""

import argparse
import csv
import os
import re
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits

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


def discover(root, year):
    for source in ("science", "beacon"):
        for day in sorted((root / source).iterdir()):
            if not day.is_dir():
                continue
            if not re.fullmatch(r"\d{8}", day.name):
                continue
            if year and not day.name.startswith(year):
                continue

            with os.scandir(day) as entries:
                for entry in entries:
                    match = PATTERN.fullmatch(entry.name)
                    if match and entry.is_file():
                        yield source, day.name, entry.path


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--year")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.out.exists():
        raise FileExistsError(args.out)

    temp = args.out.with_suffix(args.out.suffix + ".part")
    counts = Counter()

    with temp.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()

        with ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:
            tasks = discover(args.root, args.year)

            for i, row in enumerate(
                executor.map(inspect, tasks), 1
            ):
                writer.writerow(row)
                counts[(row["source"], row["status"])] += 1

                if i % 5000 == 0:
                    stream.flush()
                    print(
                        f"Processed {i:,} files",
                        flush=True,
                    )

    os.replace(temp, args.out)

    print("\n========== AUDIT SUMMARY ==========")
    for key, count in sorted(counts.items()):
        print(*key, f"{count:,}")

    print("Output:", args.out)


if __name__ == "__main__":
    main()
