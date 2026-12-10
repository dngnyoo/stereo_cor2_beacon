"""Explicit repair of three remotely verified 2011 MVCC source anomalies.

No generic relaxation of parser identity checks. Preserve native records and
independently verified measurements; document partial coverage. Run only on
a fresh normalized destination. Other dates use the ordinary strict parser.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
import pandas as pd

from cme_pipeline.stages.validation.fetch_mvcc import BASE, fetch
from cme_pipeline.stages.validation.parse_mvcc import (
    daily_events, detail_id, safe_name, parse_morphology, parse_edges,
    EVENT_COLS, FRAME_COLS, EDGE_COLS,
)

# Explicit source anomalies verified against the remote files.
CASES = {
    "20110326": {"1612.8708_0A": "TXT_ID_MISMATCH"},
    "20110412": {"1629.4958_0A": "EMPTY_PATH_HT_404"},
    "20110817": {"1756.6417_0A": "TXT_ID_MISMATCH"},
}

def repair(raw, day, out):
    expected = CASES[day]
    rows = daily_events(json.loads((raw / "monthly.json").read_text()), day)
    if out.exists():
        raise FileExistsError(out)
    audit, sources, frames, edges, rejected = [], [], [], [], []
    partial_days = set()
    seen_cases = set()
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for row in rows:
            if row["measurement_status"] != "CORSET":
                continue
            ident = detail_id(row)
            mode = expected.get(ident)
            if mode:
                seen_cases.add(ident)
            folder = f"A/{day[:4]}/{day[4:6]}/{day[2:]}/{ident}"
            actual = str(row["dataPath"]).rstrip("/")
            if actual != folder and not (mode == "EMPTY_PATH_HT_404" and actual == ""):
                raise ValueError(f"Unexpected directory for {ident}: {actual}")
            txt = safe_name(row["txtFile"])
            path = tmp / txt
            sources.append(fetch(BASE+"/indivFiles/"+txt, path, reuse=path.exists()))
            try:
                frames.extend(parse_morphology(path, row, rejected=rejected))
            except ValueError as exc:
                if mode != "TXT_ID_MISMATCH" or not str(exc).startswith("STA event ID mismatch:"):
                    raise
                partial_days.add(day)
                audit.append(dict(event_id=row["event_id"], component="morphology",
                    reason="STA_EVENT_ID_MISMATCH", filename=txt, detail=str(exc)))
            ht = ident+".corset.ht"
            path = tmp / ht
            try:
                sources.append(fetch(BASE+"/"+folder+"/"+ht, path))
            except HTTPError as exc:
                if mode != "EMPTY_PATH_HT_404" or exc.code != 404:
                    raise
                audit.append(dict(event_id=row["event_id"], component="leading_edge",
                    reason="HTTP_404_INFERRED_PATH", filename=ht, detail=BASE+"/"+folder+"/"+ht))
            else:
                points = parse_edges(path, row)
                edges.extend(points)
                if mode == "TXT_ID_MISMATCH" and any(
                    x["event_id"] == row["event_id"] and x["component"] == "morphology" for x in audit):
                    partial_days.update(x["timestamp_utc"][:10].replace("-", "") for x in points)
        if seen_cases != set(expected):
            raise ValueError("Expected anomaly event absent")
        report = dict(date=day, repair_policy="verified_2011_source_anomalies_v1",
            morphology_partial_days=sorted(partial_days), anomalies=audit,
            monthly_sha256=hashlib.sha256((raw/"monthly.json").read_bytes()).hexdigest(),
            sources=sources, catalog_events=len(rows), morphology_frames=len(frames),
            leading_edge_points=len(edges))
        out.mkdir(parents=True, exist_ok=False)
        pd.DataFrame(rows, columns=EVENT_COLS).to_csv(out/"mvcc_events.csv", index=False)
        pd.DataFrame(frames, columns=FRAME_COLS).to_csv(out/"mvcc_frames.csv", index=False)
        pd.DataFrame(edges, columns=EDGE_COLS).to_csv(out/"mvcc_leading_edges.csv", index=False)
        pd.DataFrame(rejected, columns=FRAME_COLS+["reason"]).to_csv(out/"mvcc_rejected_frames.csv", index=False)
        pd.DataFrame(audit, columns=["event_id","component","reason","filename","detail"]).to_csv(out/"mvcc_source_anomalies.csv", index=False)
        (out/"provenance.json").write_text(json.dumps(report, indent=2)+"\n")
        # Retain exact downloaded bytes, including mismatching source files.
        import shutil
        shutil.copytree(tmp, out/"verified_source_files")
    print(json.dumps(report, indent=2))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-root", type=Path, required=True)
    a = p.parse_args()
    for day in CASES:
        repair(a.cache_root/"mvcc"/"raw"/day[:6], day,
               a.cache_root/"mvcc"/"normalized"/day)

if __name__ == "__main__":
    main()
