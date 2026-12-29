#!/usr/bin/env python3
"""N7-A: Build 9-case stratified pilot selection & 48h-warmup upstream RD extraction manifest."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

E12_RUNS = Path("/home/aababc/stereo_cor2_archive/server_backup/stereo_cor2_e12/runs")
BM_V2 = Path("/home/aababc/stereo_cor2_lasco/results/l8_meeting_validation_completion_001/adaptive_normalization_benchmark_v2.csv")
OUT_DIR = Path("results/n7_meeting_benchmark_pilot_001")

# Deterministic 1 case per benchmark group (9 total)
PILOT_IDS = [
    ("LF_007_S1", "S1_SIMPLE_ISOLATED"),
    ("LF_051_S2", "S2_FAST_GE1000"),
    ("LF_009_S3", "S3_SLOW_LE300"),
    ("LF_029_S7", "S7_NARROW_LE30"),
    ("LF_033_S8", "S8_MULTIPLE_WITHIN_2H"),
    ("LF_039_S9", "S9_COMPLEX_CANDIDATE"),
    ("LF_065_S10R", "S10_QUIET_PERIOD"),
    ("FAINT_HIST_B01", "S4_FAINT_SCREENING_CANDIDATE"),
    ("HIST_20101212_B05", "HISTORICAL_B01_B05_REGRESSION"),
]

WARMUP_HOURS = 48.0  # 48h causal history (> nominal 24h T24 warmup)
POST_HOURS = 2.0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bm = pd.read_csv(BM_V2)
    pick_set = {cid for cid, _ in PILOT_IDS}
    sel = bm[bm["case_id"].isin(pick_set)].copy()
    order = {cid: i for i, (cid, _) in enumerate(PILOT_IDS)}
    sel["pilot_order"] = sel["case_id"].map(order)
    sel = sel.sort_values("pilot_order").reset_index(drop=True)
    sel.to_csv(OUT_DIR / "pilot_case_selection.csv", index=False)

    # Save benchmark provenance
    prov = {
        "source_benchmark": str(BM_V2),
        "source_lasco_commit": "def0e81",
        "archived_e12_revision": "a705fb81c9d9fc73cd912a41e2986162417bdfa1",
        "n_frozen_v2_cases": int(len(bm)),
        "n_pilot_cases": int(len(sel)),
        "warmup_hours": WARMUP_HOURS,
        "post_hours": POST_HOURS,
    }
    (OUT_DIR / "benchmark_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    # Map upstream windows (eval_start - 48h .. eval_end + 2h) to annual 01_rd_manifest.csv array_index
    req_years: dict[str, dict[str, list]] = {}
    man_rows = []
    warm_rows = []
    cache_man = {}
    for _, r in sel.iterrows():
        s_dt = pd.to_datetime(r["eval_start_utc"], utc=True, format="ISO8601")
        e_dt = pd.to_datetime(r["eval_end_utc"], utc=True, format="ISO8601")
        ws_dt = s_dt - pd.Timedelta(hours=WARMUP_HOURS)
        we_dt = e_dt + pd.Timedelta(hours=POST_HOURS)
        y = int(s_dt.year)
        if y not in cache_man:
            mp = E12_RUNS / f"e12_{y}_identity_002/stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv"
            m = pd.read_csv(mp, usecols=["pair_index", "end_time"])
            m["array_index"] = np.arange(len(m), dtype=np.int64)
            m["end_dt"] = pd.to_datetime(m["end_time"], utc=True, format="ISO8601")
            cache_man[y] = m
        m = cache_man[y]
        sub = m[(m["end_dt"] >= ws_dt) & (m["end_dt"] <= we_dt)].copy()
        n_warm = int((sub["end_dt"] < s_dt).sum())
        n_eval = int(((sub["end_dt"] >= s_dt) & (sub["end_dt"] <= e_dt)).sum())
        n_post = int((sub["end_dt"] > e_dt).sum())

        yk = str(y)
        req_years.setdefault(yk, {"array_indices": [], "pair_indices": [], "end_times": []})
        req_years[yk]["array_indices"].extend(sub["array_index"].astype(int).tolist())
        req_years[yk]["pair_indices"].extend(sub["pair_index"].astype(int).tolist())
        req_years[yk]["end_times"].extend(sub["end_time"].astype(str).tolist())

        man_rows.append({
            "case_id": r["case_id"], "category": r["category"], "year": y,
            "warmup_start_utc": ws_dt.isoformat(), "eval_start_utc": s_dt.isoformat(),
            "eval_end_utc": e_dt.isoformat(), "window_end_utc": we_dt.isoformat(),
            "n_total_frames": int(len(sub)), "n_warmup_frames": n_warm,
            "n_eval_frames": n_eval, "n_post_frames": n_post,
            "first_array_index": int(sub["array_index"].iloc[0]) if len(sub) else -1,
            "last_array_index": int(sub["array_index"].iloc[-1]) if len(sub) else -1,
        })
        warm_rows.append({
            "case_id": r["case_id"], "year": y, "warmup_hours_requested": WARMUP_HOURS,
            "n_warmup_frames": n_warm, "t24_satisfied_ge24_frames": n_warm >= 24,
            "n_eval_frames": n_eval,
        })

    # Deduplicate per year
    clean = {}
    tot_unique = 0
    for yk in sorted(req_years.keys()):
        d = {}
        for ai, pi, ts in zip(req_years[yk]["array_indices"], req_years[yk]["pair_indices"], req_years[yk]["end_times"]):
            if ai not in d:
                d[ai] = (pi, ts)
        keys = sorted(d.keys())
        clean[yk] = {
            "array_indices": keys,
            "pair_indices": [d[k][0] for k in keys],
            "end_times": [d[k][1] for k in keys],
        }
        tot_unique += len(keys)

    req_json = {"tag": "n7_pilot_9_cases_48h_warmup", "total_unique_frames": tot_unique, "years": clean}
    (OUT_DIR / "n7_upstream_request.json").write_text(json.dumps(req_json, indent=2), encoding="utf-8")
    pd.DataFrame(man_rows).to_csv(OUT_DIR / "upstream_input_manifest.csv", index=False)
    pd.DataFrame(warm_rows).to_csv(OUT_DIR / "warmup_context_audit.csv", index=False)
    print(json.dumps({"total_unique_frames": tot_unique, "years": sorted(clean.keys())}, indent=2))
    print(pd.DataFrame(man_rows)[["case_id", "year", "n_warmup_frames", "n_eval_frames", "n_total_frames"]].to_string(index=False))


if __name__ == "__main__":
    main()
