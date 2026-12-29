#!/usr/bin/env python3
"""Fetch & parse official CDAW SOHO/LASCO C2 monthly downtime logs (2007-2023).

Source: https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL/downtime/c2dt_YYYYMM.txt
Each line lists an outage >= 3 hours in format:
    YYYY/MM/DD HH:MM - YYYY/MM/DD HH:MM
Resumable: skips already-downloaded files. Never fabricates missing months.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = "https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL/downtime"
RAW_DIR = Path("external_catalogs/lasco_cdaw/downtime")
OUT_DIR = Path("results/l8_meeting_validation_completion_001")
GAP_RE = re.compile(
    r"(\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}(?::\d{2})?)\s*-\s*(\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}(?::\d{2})?)"
)


def parse_downtime_text(text: str, year_month: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        m = GAP_RE.search(line)
        if not m:
            continue
        s_dt = pd.to_datetime(m.group(1), utc=True, errors="coerce")
        e_dt = pd.to_datetime(m.group(2), utc=True, errors="coerce")
        if pd.isna(s_dt) or pd.isna(e_dt):
            continue
        dur_h = (e_dt - s_dt).total_seconds() / 3600.0
        rows.append({
            "year_month": year_month,
            "start_utc": s_dt.isoformat(),
            "end_utc": e_dt.isoformat(),
            "duration_hours": round(float(dur_h), 3),
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    avail = []
    all_gaps = []
    for y in range(2007, 2024):
        for m in range(1, 13):
            ym = f"{y}_{m:02d}"
            fname = f"c2dt_{y}{m:02d}.txt"
            url = f"{BASE_URL}/{fname}"
            fp = args.raw_dir / fname
            status = "FETCH_FAILED"
            if not fp.is_file():
                for attempt in range(3):
                    try:
                        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; academic-research)"})
                        data = urllib.request.urlopen(req, timeout=12).read()
                        fp.write_bytes(data)
                        status = "DOWNLOADED"
                        break
                    except urllib.error.HTTPError as e:
                        if e.code == 404:
                            status = "HTTP_404_NO_FILE"
                            break
                        time.sleep(0.6 * (attempt + 1))
                    except Exception:
                        time.sleep(0.6 * (attempt + 1))
            else:
                status = "CACHED_LOCAL"

            if fp.is_file():
                txt = fp.read_text(encoding="latin-1", errors="replace")
                gaps = parse_downtime_text(txt, ym)
                all_gaps.extend(gaps)
                sha = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]
                tot_h = round(sum(g["duration_hours"] for g in gaps), 2)
                avail.append({
                    "year_month": ym, "status": status, "sha256": sha,
                    "n_gaps_ge3h": len(gaps), "total_downtime_hours": tot_h, "url": url,
                })
            else:
                avail.append({
                    "year_month": ym, "status": status, "sha256": "",
                    "n_gaps_ge3h": None, "total_downtime_hours": None, "url": url,
                })

    avail_df = pd.DataFrame(avail)
    avail_df.to_csv(args.out_dir / "lasco_observation_availability.csv", index=False)
    gaps_df = pd.DataFrame(all_gaps)
    gaps_df.to_csv(args.out_dir / "lasco_outage_audit.csv", index=False)
    summary = {
        "total_months": len(avail_df),
        "verified_months": int(avail_df["status"].isin(["DOWNLOADED", "CACHED_LOCAL"]).sum()),
        "failed_months": int(avail_df["status"].isin(["FETCH_FAILED"]).sum()),
        "http_404_months": int(avail_df["status"].isin(["HTTP_404_NO_FILE"]).sum()),
        "total_c2_gaps_ge3h": int(len(gaps_df)),
        "total_downtime_hours": round(float(gaps_df["duration_hours"].sum()), 2) if not gaps_df.empty else 0.0,
    }
    (args.out_dir / "c2_downtime_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
