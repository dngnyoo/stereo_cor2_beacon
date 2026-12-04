"""End-to-end scientific parity, causal verification, export validation, and SHA-256 manifest for RET-D40-B."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from experiments.ret_tracking.d40b_figures import FULL_ANIM_TOPICS
from experiments.ret_tracking.d40b_pipeline import DAYS, OUT
from experiments.ret_tracking.d40b_static import ESTIMATORS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_exports(root: Path) -> None:
    rows = []
    for day, n in (("20101212", 33), ("20240503", 43), ("20240510", 43)):
        topics = list(FULL_ANIM_TOPICS) + (["static_source_radius"] if day == "20101212" else [])
        for t in topics:
            rows.append(_check_anim(root / day / "animations" / t, day, t, n, "target-day"))
    for t in list(FULL_ANIM_TOPICS):
        rows.append(_check_anim(root / "20101212/focused_033_049" / t, "20101212", t, 17, "Pair033-049"))
    for t in ("focused_upper_left", "focused_main_cme"):
        rows.append(_check_anim(root / "20101212" / t, "20101212", t, 17, "Pair033-049"))
    pd.DataFrame(rows).to_csv(root / "verified_exports.csv", index=False)


def _check_anim(folder: Path, day: str, topic: str, n: int, scope: str) -> dict:
    m = pd.read_csv(folder / "target_manifest.csv")
    assert len(m) == n and m.pair.is_monotonic_increasing and m.pair.is_unique and m.utc.is_monotonic_increasing
    assert pd.to_datetime(m.utc, unit="ns", utc=True).dt.strftime("%Y%m%d").eq(day).all()
    if scope == "Pair033-049":
        assert m.pair.tolist() == list(range(33, 50))
    if day == "20240510" and scope == "target-day":
        assert m.qc.isin(["GLOBAL_ACTIVATION", "SPATIAL_QC"]).sum() == 12
    assert (folder / "tracking_contact_01.png").is_file()
    with Image.open(folder / "tracking.gif") as gif, ZipFile(folder / "tracking.zip") as z:
        assert gif.n_frames == n and z.testzip() is None and list(m.file) == z.namelist()
        assert all(z.read(f) == (folder / "frames" / f).read_bytes() for f in m.file)
    return dict(date=day, topic=topic, scope=scope, frames=n, exact=True)


def verify_scientific_and_manifests(root: Path) -> None:
    # Aggregate baseline parity across all 339 observations
    par_frames = [pd.read_csv(root / day / "baseline_parity.csv") for day in DAYS]
    par_all = pd.concat(par_frames, ignore_index=True)
    assert len(par_all) == 339
    assert (par_all["max_ev_diff"] == 0.0).all()
    assert (par_all["vel_mismatch"] == 0).all()
    assert (par_all["n_valid_mismatch"] == 0).all()
    par_all.to_csv(root / "complete_baseline_parity.csv", index=False)

    # Aggregate causality across all 3 dates and all 8 estimators
    cau_all = pd.concat([pd.read_csv(root / day / "causality.csv") for day in DAYS], ignore_index=True)
    assert cau_all["exact"].all()
    cau_all.to_csv(root / "complete_causality.csv", index=False)

    # Aggregate runtime summaries
    ev_rt = [json.loads((root / day / "evidence_runtime.json").read_text()) for day in DAYS]
    tr_rt = pd.concat([pd.read_csv(root / day / "tracking_runtime.csv") for day in DAYS], ignore_index=True)
    syn_rt = json.loads((root / "synthetic/runtime.json").read_text()) if (root / "synthetic/runtime.json").is_file() else {}
    summary_rt = dict(
        evidence=ev_rt,
        tracking_by_date=tr_rt.groupby("date", as_index=False)[["fit_s", "track_s"]].sum().to_dict(orient="records"),
        tracking_peak_rss_mib=float(tr_rt["peak_rss_mib"].max()),
        synthetic=syn_rt,
    )
    (root / "runtime_summary.json").write_text(json.dumps(summary_rt, indent=2) + "\n")

    # Source & artifact SHA-256 manifests
    repo = Path(__file__).resolve().parents[2]
    src_files = [
        repo / "D40B_REPORT.md",
        repo / "experiments/ret_tracking/d40b_static.py",
        repo / "experiments/ret_tracking/d40b_pipeline.py",
        repo / "experiments/ret_tracking/d40b_audit.py",
        repo / "experiments/ret_tracking/d40b_synthetic.py",
        repo / "experiments/ret_tracking/d40b_figures.py",
        repo / "experiments/ret_tracking/d40b_verify.py",
        repo / "tests/test_d40b_static_ablation.py",
    ]
    src_lines = [f"{sha256_file(p)}  {p.relative_to(repo)}" for p in src_files if p.is_file()]
    (root / "source.sha256").write_text("\n".join(src_lines) + "\n")

    verify_exports(root)

    art_lines = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "artifacts.sha256":
            art_lines.append(f"{sha256_file(p)}  ./{p.relative_to(root)}")
    (root / "artifacts.sha256").write_text("\n".join(art_lines) + "\n")
    print(f"[verify] verified {len(par_all)} parity obs, {len(cau_all)} causality checks, {len(art_lines)} artifacts", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    verify_scientific_and_manifests(OUT / a.run_id)


if __name__ == "__main__":
    main()
