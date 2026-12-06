"""End-to-end parity, causality, all 17 required tables, animation export validation, and SHA-256 manifests for RET-D40-I."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from PIL import Image

from experiments.ret_tracking.d40i_figures import FULL_ANIM_TOPICS, SYN_ANIM_CONTROLS
from experiments.ret_tracking.d40i_pipeline import OUT

REQUIRED_DELIVERABLES = (
    "baseline_parity.csv",
    "role_separation_audit.csv",
    "matched_support_attribution.csv",
    "pair038_role_separation_audit.csv",
    "hypothesis_quadrant_audit.csv",
    "joint_amplification_audit.csv",
    "weak_negative_control_audit.csv",
    "velocity_selection_audit.csv",
    "stationary_control_audit.csv",
    "synthetic_summary.csv",
    "sequential_cme_sweep.csv",
    "conditional_event_separation.csv",
    "candidate_selection.csv",
    "real_data_metrics.csv",
    "gaussian_comparison.csv",
    "causality.csv",
    "runtime_summary.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_anim(folder: Path, day: str, topic: str, n: int, scope: str) -> dict:
    m = pd.read_csv(folder / "target_manifest.csv")
    assert len(m) == n, f"{folder} len {len(m)} != {n}"
    if "pair" in m.columns:
        assert m.pair.is_monotonic_increasing and m.pair.is_unique and m.utc.is_monotonic_increasing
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


def verify_exports(root: Path) -> None:
    rows = []
    for day, n in (("20101212", 33), ("20240503", 43), ("20240510", 43)):
        for t in FULL_ANIM_TOPICS:
            rows.append(_check_anim(root / day / "animations" / t, day, t, n, "target-day"))
    for t in FULL_ANIM_TOPICS:
        rows.append(_check_anim(root / "20101212" / "focused_033_049" / t, "20101212", t, 17, "Pair033-049"))
    for sname in SYN_ANIM_CONTROLS:
        rows.append(_check_anim(root / "synthetic" / "animations" / sname, "synthetic", sname, 12, "12-frame"))
    pd.DataFrame(rows).to_csv(root / "verified_exports.csv", index=False)


def verify_scientific_and_manifests(root: Path) -> None:
    for rel in REQUIRED_DELIVERABLES:
        assert (root / rel).is_file(), f"Missing deliverable: {root / rel}"

    par = pd.read_csv(root / "baseline_parity.csv")
    assert len(par) == 339, f"Expected 339 baseline parity rows, got {len(par)}"
    for col in ("max_abs_ev_diff_e0", "max_abs_ev_diff_f0", "max_abs_ev_diff_g0", "max_abs_ev_diff_h0"):
        assert (par[col] <= 1e-12).all()
    assert par["vel_idx_exact"].all()
    assert par["keep_exact"].all()
    assert par["track_ids_exact"].all()
    assert par["objects_len_exact"].all()
    assert (par["pa_sum_max_diff"].dropna() <= 1e-11).all()
    assert int(par["pa_sum_max_diff"].isna().sum()) == 12

    cau = pd.read_csv(root / "causality.csv")
    assert len(cau) > 0 and cau["exact"].all()

    cand = pd.read_csv(root / "candidate_selection.csv")
    sel_new = cand[cand["selected_for_stage3"] & (cand["mode"] != "I0")]
    assert 1 <= len(sel_new) <= 3, f"Expected 1..3 new Stage 3 candidates, got {len(sel_new)}"

    repo = Path(__file__).resolve().parents[2]
    src_files = [
        repo / "experiments/ret_tracking/d40i_roles.py",
        repo / "experiments/ret_tracking/d40i_stage1.py",
        repo / "experiments/ret_tracking/d40i_synthetic.py",
        repo / "experiments/ret_tracking/d40i_pipeline.py",
        repo / "experiments/ret_tracking/d40i_figures.py",
        repo / "experiments/ret_tracking/d40i_verify.py",
        repo / "tests/test_d40i_role_separated_motion_verification.py",
    ]
    src_lines = [f"{sha256_file(p)}  {p.relative_to(repo)}" for p in sorted(src_files) if p.is_file()]
    (root / "source.sha256").write_text("\n".join(src_lines) + "\n")

    art_paths = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "artifacts.sha256")
    art_lines = [f"{sha256_file(p)}  {p.relative_to(root)}" for p in art_paths]
    (root / "artifacts.sha256").write_text("\n".join(art_lines) + "\n")
    print(
        f"[verify] parity=339, causality={len(cau)}, exports={len(pd.read_csv(root / 'verified_exports.csv'))}, "
        f"source={len(src_lines)}, artifacts={len(art_lines)}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    root = OUT / a.run_id
    verify_exports(root)
    verify_scientific_and_manifests(root)


if __name__ == "__main__":
    main()
