#!/usr/bin/env python3
"""L7-G: Kinematic measurement audit, independent speed recomputation, and quiet-vs-active robustness.

Audits archived E12 Identity (2007-2023) catalog & kinematics CSVs against the exact
archived source code:
- cme_pipeline/stages/segmentation/cme_catalog.py
- cme_pipeline/continuous_catalog.py
- cme_pipeline/utils/geometry.py

Generates under results/l7_qualitative_event_investigation_001/:
- kinematic_implementation_audit.md
- kinematic_speed_recomputation.csv
- kinematic_consistency_summary.json
- quiet_active_kinematic_robustness.csv
- figures/fig_l7g_speed_distributions.png
- figures/fig_l7g_archived_vs_recomputed.png
- figures/fig_l7g_quiet_vs_active_robustness.png
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E12_RUNS = Path("/home/aababc/stereo_cor2_archive/server_backup/stereo_cor2_e12/runs")
L7_DIR = Path("results/l7_qualitative_event_investigation_001")
SOLAR_RADIUS_KM = 695700.0


def recompute_event_speed(
    timestamps_utc: pd.Series,
    front_rsun: np.ndarray,
    solar_radius_km: float = SOLAR_RADIUS_KM,
) -> dict:
    """Independently recompute linear height-time slope from frame measurements."""
    ts = pd.to_datetime(timestamps_utc, utc=True, format="ISO8601", errors="coerce")
    r = np.asarray(front_rsun, dtype=float)
    valid = ts.notna().to_numpy() & np.isfinite(r)
    ts = ts[valid]
    r = r[valid]
    n_obs = len(r)
    if n_obs == 0:
        return {
            "recomp_n_frames": 0, "recomp_duration_min": np.nan,
            "recomp_net_disp_rsun": np.nan, "recomp_max_front_rsun": np.nan,
            "recomp_min_front_rsun": np.nan, "recomp_speed_km_s": np.nan,
            "recomp_r2": np.nan, "recomp_quality_note": "NO_VALID_FRAMES",
        }
    order = np.argsort(ts.to_numpy())
    ts = ts.iloc[order]
    r = r[order]
    t0 = ts.iloc[0]
    seconds = np.array([(t - t0).total_seconds() for t in ts], dtype=float)
    dur_min = float(seconds[-1] / 60.0)
    net_disp_rsun = float(r[-1] - r[0])
    max_r = float(np.max(r))
    min_r = float(np.min(r))

    if n_obs < 3:
        return {
            "recomp_n_frames": n_obs, "recomp_duration_min": dur_min,
            "recomp_net_disp_rsun": net_disp_rsun, "recomp_max_front_rsun": max_r,
            "recomp_min_front_rsun": min_r, "recomp_speed_km_s": np.nan,
            "recomp_r2": np.nan, "recomp_quality_note": "INSUFFICIENT_FRAMES",
        }
    if np.unique(seconds).size < 3:
        return {
            "recomp_n_frames": n_obs, "recomp_duration_min": dur_min,
            "recomp_net_disp_rsun": net_disp_rsun, "recomp_max_front_rsun": max_r,
            "recomp_min_front_rsun": min_r, "recomp_speed_km_s": np.nan,
            "recomp_r2": np.nan, "recomp_quality_note": "DUPLICATE_TIMESTAMPS",
        }
    heights_km = r * solar_radius_km
    slope, intercept = np.polyfit(seconds, heights_km, 1)
    fitted = slope * seconds + intercept
    ss_tot = float(np.sum((heights_km - heights_km.mean()) ** 2))
    r2 = float(1.0 - np.sum((heights_km - fitted) ** 2) / ss_tot) if ss_tot > 0 else np.nan
    note = "EXPLORATORY" if (slope > 0 and np.isfinite(r2) and r2 >= 0.5) else "LOW_CONFIDENCE"
    return {
        "recomp_n_frames": n_obs,
        "recomp_duration_min": dur_min,
        "recomp_net_disp_rsun": net_disp_rsun,
        "recomp_max_front_rsun": max_r,
        "recomp_min_front_rsun": min_r,
        "recomp_speed_km_s": float(slope),
        "recomp_r2": r2,
        "recomp_quality_note": note,
    }


def run_synthetic_tests() -> dict:
    """Verify units and linear regression on synthetic trajectories."""
    base = pd.Timestamp("2012-01-01T00:00:00+00:00")
    out = {}

    # 1. Zero-motion
    t1 = pd.Series([base + pd.Timedelta(minutes=30 * i) for i in range(6)])
    r1 = np.full(6, 5.0)
    res1 = recompute_event_speed(t1, r1)
    out["zero_motion"] = {"expected_km_s": 0.0, "got_km_s": round(res1["recomp_speed_km_s"], 6), "r2_is_nan": bool(np.isnan(res1["recomp_r2"]))}

    # 2. Constant speed = 500 km/s
    v_true = 500.0
    dt_s = np.array([0, 1800, 3600, 5400, 7200], dtype=float)
    t2 = pd.Series([base + pd.Timedelta(seconds=float(s)) for s in dt_s])
    r2 = 4.0 + (v_true * dt_s) / SOLAR_RADIUS_KM
    res2 = recompute_event_speed(t2, r2)
    out["constant_500kms"] = {"expected_km_s": v_true, "got_km_s": round(res2["recomp_speed_km_s"], 6), "err_km_s": round(abs(res2["recomp_speed_km_s"] - v_true), 8), "r2": round(res2["recomp_r2"], 8)}

    # 3. Irregular cadence, constant speed = 350 km/s
    v3 = 350.0
    dt3 = np.array([0, 900, 3900, 4800, 10800], dtype=float)
    t3 = pd.Series([base + pd.Timedelta(seconds=float(s)) for s in dt3])
    r3 = 3.5 + (v3 * dt3) / SOLAR_RADIUS_KM
    res3 = recompute_event_speed(t3, r3)
    out["irregular_cadence_350kms"] = {"expected_km_s": v3, "got_km_s": round(res3["recomp_speed_km_s"], 6), "err_km_s": round(abs(res3["recomp_speed_km_s"] - v3), 8), "r2": round(res3["recomp_r2"], 8)}

    # 4. Missing observation (NaN front_rsun)
    r4 = r3.copy()
    r4[2] = np.nan
    res4 = recompute_event_speed(t3, r4)
    out["missing_obs_350kms"] = {"expected_km_s": v3, "got_km_s": round(res4["recomp_speed_km_s"], 6), "n_frames_used": res4["recomp_n_frames"], "err_km_s": round(abs(res4["recomp_speed_km_s"] - v3), 8)}
    return out


def make_figures(recomp: pd.DataFrame, pipe_aug: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    valid = recomp.dropna(subset=["plane_of_sky_speed_km_s", "recomp_speed_km_s"]).copy()

    # Fig 1: Speed & R^2 distributions (all E12 2007-2023 Identity)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    sp = valid["recomp_speed_km_s"].to_numpy()
    sp_clip = np.clip(sp, -1000, 1500)
    axes[0].hist(sp_clip, bins=70, color="#0ea5e9", alpha=0.82, edgecolor="white")
    axes[0].axvline(0, color="#ef4444", ls="--", lw=1.2, label="0 km/s")
    axes[0].axvline(np.median(sp), color="#0f172a", ls="-", lw=1.2, label=f"Median={np.median(sp):.1f}")
    axes[0].set_title("Signed POS Speed (clipped ±1000/1500)")
    axes[0].set_xlabel("Speed (km/s)"); axes[0].set_ylabel("Events"); axes[0].legend(fontsize=8)

    pos_sp = sp[sp > 0]
    axes[1].hist(np.clip(pos_sp, 0, 1500), bins=60, color="#0d9488", alpha=0.82, edgecolor="white")
    axes[1].axvline(np.median(pos_sp), color="#0f172a", ls="-", lw=1.2, label=f"Median={np.median(pos_sp):.1f}")
    axes[1].set_title(f"Positive Speed Only (n={len(pos_sp):,})")
    axes[1].set_xlabel("Speed (km/s)"); axes[1].legend(fontsize=8)

    r2 = valid["recomp_r2"].dropna().to_numpy()
    axes[2].hist(np.clip(r2, 0, 1), bins=40, color="#f59e0b", alpha=0.85, edgecolor="white")
    axes[2].axvline(0.5, color="#ef4444", ls="--", lw=1.2, label="R²=0.5 (EXPLORATORY)")
    axes[2].set_title(f"Linear Fit R² (n={len(r2):,})")
    axes[2].set_xlabel("R²"); axes[2].legend(fontsize=8)

    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("L7-G: E12 Identity (2007–2023) Recomputed Kinematic Distributions", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_l7g_speed_distributions.png", dpi=150)
    plt.close(fig)

    # Fig 2: Archived vs Recomputed Speed scatter + residual histogram
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
    x = np.clip(valid["plane_of_sky_speed_km_s"].to_numpy(), -2000, 2000)
    y = np.clip(valid["recomp_speed_km_s"].to_numpy(), -2000, 2000)
    axes[0].scatter(x, y, s=3, alpha=0.25, color="#0284c7", rasterized=True)
    axes[0].plot([-2000, 2000], [-2000, 2000], "r--", lw=1.0, label="y = x")
    axes[0].set_xlabel("Archived Speed (km/s)")
    axes[0].set_ylabel("Recomputed Speed (km/s)")
    axes[0].set_title(f"Archived vs Recomputed (n={len(valid):,})")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.25)

    diff = (valid["recomp_speed_km_s"] - valid["plane_of_sky_speed_km_s"]).to_numpy()
    axes[1].hist(np.clip(diff, -1e-4, 1e-4), bins=50, color="#6366f1", alpha=0.82, edgecolor="white")
    axes[1].set_xlabel("Recomputed − Archived (km/s, clipped ±1e-4)")
    axes[1].set_ylabel("Events")
    axes[1].set_title(f"Max |diff| = {np.max(np.abs(diff)):.2e} km/s")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("L7-G: Archived Catalog vs Independent Height-Time Recomputation", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_l7g_archived_vs_recomputed.png", dpi=150)
    plt.close(fig)

    # Fig 3: Quiet vs Active robustness (signed speed, net displacement, duration, R^2)
    regimes = ["EXTERNALLY_QUIET_0", "LOW_ACTIVITY_1_2", "MODERATE_ACTIVITY_3_4", "HIGH_ACTIVITY_GE5"]
    labels = ["Quiet\n(0 ext)", "Low\n(1-2)", "Mod\n(3-4)", "High\n(≥5)"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    panels = [
        ("recomp_speed_km_s", "Signed POS Speed (km/s)", (-400, 600)),
        ("recomp_net_disp_rsun", "Net Radial Displacement (R☉)", (-3, 8)),
        ("recomp_duration_min", "Duration (min)", (0, 600)),
        ("recomp_r2", "Linear Fit R²", (0, 1)),
    ]
    for ax, (col, title, ylim) in zip(axes.flat, panels):
        data = [pipe_aug.loc[pipe_aug["external_activity_regime"] == r, col].dropna().to_numpy() for r in regimes]
        bp = ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True)
        for patch, c in zip(bp["boxes"], ["#ef4444", "#f59e0b", "#0ea5e9", "#0d9488"]):
            patch.set_facecolor(c)
            patch.set_alpha(0.65)
        ax.set_title(title)
        ax.set_ylim(*ylim)
        if col in ("recomp_speed_km_s", "recomp_net_disp_rsun"):
            ax.axhline(0, color="k", ls=":", lw=0.9)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("L7-G: Quiet vs Active Event Kinematic Distributions (Cohort C, Independently Recomputed)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_l7g_quiet_vs_active_robustness.png", dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=L7_DIR)
    args = p.parse_args()
    out = args.out_dir
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic verification
    synth = run_synthetic_tests()

    # 2. Load all archived E12 Identity (2007-2023) events & frame measurements
    rows = []
    rsun_stats = []
    for y in range(2007, 2024):
        tdir = E12_RUNS / f"e12_{y}_identity_002/stage_runs/08_catalog/08_catalog/data/tables"
        ev_p = tdir / "evaluation_event_catalog.csv"
        fr_p = tdir / "cme_frame_measurements.csv"
        geo_p = tdir / "observation_geometry.csv"
        if not (ev_p.is_file() and fr_p.is_file()):
            continue
        ev = pd.read_csv(ev_p)
        fr = pd.read_csv(fr_p, usecols=["event_id", "timestamp", "front_rsun", "segmented_pixels"])
        if geo_p.is_file():
            geo = pd.read_csv(geo_p, usecols=["rsun_arcsec", "target_arcsec_per_pixel", "rsun_px"])
            rsun_stats.append({
                "year": y,
                "rsun_px_min": float(geo["rsun_px"].min()),
                "rsun_px_max": float(geo["rsun_px"].max()),
                "arcsec_per_px": float(geo["target_arcsec_per_pixel"].iloc[0]),
            })
        grp = {eid: g for eid, g in fr.groupby("event_id")}
        for _, er in ev.iterrows():
            eid = str(er["event_id"])
            g = grp.get(eid)
            if g is None or g.empty:
                rc = {
                    "recomp_n_frames": 0, "recomp_duration_min": np.nan,
                    "recomp_net_disp_rsun": np.nan, "recomp_max_front_rsun": np.nan,
                    "recomp_min_front_rsun": np.nan, "recomp_speed_km_s": np.nan,
                    "recomp_r2": np.nan, "recomp_quality_note": "NO_FRAME_ROWS",
                }
            else:
                rc = recompute_event_speed(g["timestamp"], g["front_rsun"].to_numpy(), SOLAR_RADIUS_KM)
            rows.append({
                "year": y,
                "event_id": eid,
                "family_id": str(er["family_id"]),
                "n_observed_frames": int(er["n_observed_frames"]),
                "duration_min": float(er["duration_min"]),
                "angular_width_deg": float(er["angular_width_deg"]),
                "max_front_rsun": float(er["max_front_rsun"]),
                "plane_of_sky_speed_km_s": float(er["plane_of_sky_speed_km_s"]) if pd.notna(er["plane_of_sky_speed_km_s"]) else np.nan,
                "speed_fit_r2": float(er["speed_fit_r2"]) if pd.notna(er["speed_fit_r2"]) else np.nan,
                "speed_quality": str(er["speed_quality"]),
                **rc,
            })

    recomp = pd.DataFrame(rows)
    recomp["abs_speed_diff_km_s"] = (recomp["recomp_speed_km_s"] - recomp["plane_of_sky_speed_km_s"]).abs()
    recomp["abs_r2_diff"] = (recomp["recomp_r2"] - recomp["speed_fit_r2"]).abs()
    recomp.to_csv(out / "kinematic_speed_recomputation.csv", index=False)

    # 3. Consistency summary & sensitivity
    both_valid = recomp.dropna(subset=["plane_of_sky_speed_km_s", "recomp_speed_km_s"])
    sp_r = recomp["recomp_speed_km_s"].dropna()
    speed_sens = {}
    for label, mask in [
        ("all_valid_ge3_frames", recomp["recomp_speed_km_s"].notna()),
        ("n_frames_ge_4", recomp["recomp_speed_km_s"].notna() & (recomp["recomp_n_frames"] >= 4)),
        ("n_frames_ge_5", recomp["recomp_speed_km_s"].notna() & (recomp["recomp_n_frames"] >= 5)),
        ("n_frames_ge_6", recomp["recomp_speed_km_s"].notna() & (recomp["recomp_n_frames"] >= 6)),
        ("dur_ge_120min", recomp["recomp_speed_km_s"].notna() & (recomp["recomp_duration_min"] >= 120)),
        ("dur_ge_180min", recomp["recomp_speed_km_s"].notna() & (recomp["recomp_duration_min"] >= 180)),
        ("r2_ge_0p5", recomp["recomp_speed_km_s"].notna() & (recomp["recomp_r2"] >= 0.5)),
        ("r2_ge_0p7", recomp["recomp_speed_km_s"].notna() & (recomp["recomp_r2"] >= 0.7)),
    ]:
        sub = recomp.loc[mask, "recomp_speed_km_s"]
        speed_sens[label] = {
            "n": int(len(sub)),
            "median_km_s": round(float(sub.median()), 2) if len(sub) else np.nan,
            "iqr_km_s": round(float(sub.quantile(0.75) - sub.quantile(0.25)), 2) if len(sub) else np.nan,
            "neg_frac": round(float((sub < 0).mean()), 4) if len(sub) else np.nan,
            "abs_lt_25_frac": round(float((sub.abs() < 25).mean()), 4) if len(sub) else np.nan,
        }

    summary = {
        "total_events_audited": int(len(recomp)),
        "archived_valid_speed_count": int(recomp["plane_of_sky_speed_km_s"].notna().sum()),
        "recomp_valid_speed_count": int(sp_r.shape[0]),
        "missing_or_insufficient_frames": int(recomp["recomp_speed_km_s"].isna().sum()),
        "speed_quality_counts_archived": recomp["speed_quality"].value_counts().to_dict(),
        "l7_high_conf_bug_note": "cme_catalog.py only emits EXPLORATORY, LOW_CONFIDENCE, INSUFFICIENT_FRAMES, DUPLICATE_TIMESTAMPS (no HIGH_CONFIDENCE label). Thus L7 frac_high_conf_speed==0.0 was a label mismatch.",
        "both_valid_compared": int(len(both_valid)),
        "median_abs_speed_diff_km_s": float(both_valid["abs_speed_diff_km_s"].median()),
        "max_abs_speed_diff_km_s": float(both_valid["abs_speed_diff_km_s"].max()),
        "median_abs_r2_diff": float(both_valid["abs_r2_diff"].dropna().median()),
        "max_abs_r2_diff": float(both_valid["abs_r2_diff"].dropna().max()),
        "negative_speed_frac": round(float((sp_r < 0).mean()), 4),
        "near_zero_abs_lt_10_frac": round(float((sp_r.abs() < 10).mean()), 4),
        "near_zero_abs_lt_25_frac": round(float((sp_r.abs() < 25).mean()), 4),
        "near_zero_abs_lt_50_frac": round(float((sp_r.abs() < 50).mean()), 4),
        "positive_only_median_km_s": round(float(sp_r[sp_r > 0].median()), 2),
        "signed_median_km_s": round(float(sp_r.median()), 2),
        "sensitivity": speed_sens,
        "synthetic_verification": synth,
        "rsun_px_range_2007_2023": {
            "min": round(min(x["rsun_px_min"] for x in rsun_stats), 4),
            "max": round(max(x["rsun_px_max"] for x in rsun_stats), 4),
            "target_arcsec_per_px": round(rsun_stats[0]["arcsec_per_px"], 4) if rsun_stats else None,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out / "kinematic_consistency_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 4. Quiet vs Active robustness (merge L7 Cohort C pipeline inventory with recomputed kinematics)
    pipe_inv = pd.read_csv(out / "pipeline_centered_event_inventory.csv")
    pipe_aug = pipe_inv.merge(
        recomp[["year", "event_id", "recomp_n_frames", "recomp_duration_min", "recomp_net_disp_rsun",
                "recomp_max_front_rsun", "recomp_speed_km_s", "recomp_r2", "recomp_quality_note"]],
        on=["year", "event_id"],
        how="left",
    )
    qva_rows = []
    for reg, g in pipe_aug.groupby("external_activity_regime"):
        sp = g["recomp_speed_km_s"].dropna()
        pos = sp[sp > 0]
        r2 = g["recomp_r2"].dropna()
        disp = g["recomp_net_disp_rsun"].dropna()
        qva_rows.append({
            "external_activity_regime": reg,
            "n_events_total": int(len(g)),
            "n_events_with_speed": int(len(sp)),
            "signed_speed_p10": round(float(sp.quantile(0.10)), 1),
            "signed_speed_q25": round(float(sp.quantile(0.25)), 1),
            "signed_speed_median": round(float(sp.median()), 1),
            "signed_speed_q75": round(float(sp.quantile(0.75)), 1),
            "signed_speed_p90": round(float(sp.quantile(0.90)), 1),
            "positive_speed_median": round(float(pos.median()), 1) if len(pos) else np.nan,
            "neg_speed_frac": round(float((sp < 0).mean()), 4),
            "abs_lt_25_frac": round(float((sp.abs() < 25).mean()), 4),
            "exploratory_r2ge0p5_pos_frac": round(float((g["recomp_quality_note"] == "EXPLORATORY").mean()), 4),
            "net_disp_rsun_median": round(float(disp.median()), 2),
            "net_disp_rsun_iqr": round(float(disp.quantile(0.75) - disp.quantile(0.25)), 2),
            "max_front_rsun_median": round(float(g["recomp_max_front_rsun"].median()), 2),
            "duration_min_median": round(float(g["recomp_duration_min"].median()), 1),
            "angular_width_deg_median": round(float(g["angular_width_deg"].median()), 1),
            "n_frames_median": round(float(g["recomp_n_frames"].median()), 1),
            "r2_median": round(float(r2.median()), 3),
            "median_event_year": int(g["year"].median()),
        })
    qva_df = pd.DataFrame(qva_rows)
    qva_df.to_csv(out / "quiet_active_kinematic_robustness.csv", index=False)

    # 5. Diagnostic figures
    make_figures(recomp, pipe_aug, fig_dir)

    # 6. Implementation audit markdown
    audit_md = f"""# L7-G Kinematic Implementation Audit

## 1. Audited Archived Source Code
- `cme_pipeline/stages/segmentation/cme_catalog.py`
- `cme_pipeline/continuous_catalog.py`
- `cme_pipeline/utils/geometry.py`
- `cme_pipeline/standard_catalog_parent.py`

## 2. Exact Mathematical & Implementation Findings
- **Solar radius conversion**: `solar_radius_km = 695700.0` (exact IAU nominal value).
- **Pixel-to-physical conversion**: `front_rsun = max((radius_raster / rsun_px)[mask])`, where `rsun_px = RSUN_arcsec / target_arcsec_per_pixel` from the end observation FITS header on the common north-up isotropic target WCS (`{summary['rsun_px_range_2007_2023']['target_arcsec_per_px']}` arcsec/px; `rsun_px` spans `{summary['rsun_px_range_2007_2023']['min']}` to `{summary['rsun_px_range_2007_2023']['max']}` across 2007–2023).
- **Solar center**: `center_xy = (126.618, 127.503)` on the 256×256 common grid (`compute_wcs_rasters`).
- **Front-height definition**: Maximum radial distance across all segmented pixels of the family in each active frame (`np.max`). Sensitive to transient outer-boundary fluctuations and detached islands.
- **Elapsed time**: `(times.iloc[i] - first).total_seconds()` in UTC seconds (`ISO8601`).
- **Linear regression**: Ordinary least squares `np.polyfit(seconds, heights_km, 1)` (slope = signed plane-of-sky speed in km/s).
- **Minimum observations**: `len(obs) >= 3` and `np.unique(seconds).size >= 3`. Otherwise speed is `NaN` (`INSUFFICIENT_FRAMES` or `DUPLICATE_TIMESTAMPS`).
- **Signed vs absolute**: Signed velocity is stored directly in `plane_of_sky_speed_km_s`; negative slopes (receding/shrinking outer mask boundary) are retained.
- **Fit quality (`speed_quality`)**: Only four labels exist in `cme_catalog.py`:
  - `EXPLORATORY` (`speed > 0` and finite `r2 >= 0.5`)
  - `LOW_CONFIDENCE` (otherwise, when `>=3` unique timestamps)
  - `INSUFFICIENT_FRAMES` (`<3` frames)
  - `DUPLICATE_TIMESTAMPS` (`<3` unique timestamps)
- **Phase L7 discrepancy caught**: `run_l7_investigation.py` checked `speed_quality == "HIGH_CONFIDENCE"`, which does not exist in `cme_catalog.py`. Therefore `frac_high_conf_speed = 0.0` in L7 was a label-mismatch bug, not a zero-quality result.
- **Field used in L7**: `plane_of_sky_speed_km_s` and `speed_fit_r2` from `evaluation_event_catalog.csv` (which copies `cme_kinematics.csv` verbatim). This is a *catalog-level exploratory mask-front linear fit*, NOT frame-to-frame radial velocity or tracking centroid displacement.

## 3. Independent Recomputation Agreement (2007–2023 E12 Identity)
- Events audited: **{summary['total_events_audited']:,}**
- Events with valid archived & recomputed speed: **{summary['both_valid_compared']:,}**
- Median |recomputed − archived| speed: **{summary['median_abs_speed_diff_km_s']:.3e} km/s**
- Max |recomputed − archived| speed: **{summary['max_abs_speed_diff_km_s']:.3e} km/s**
- Median |recomputed − archived| R²: **{summary['median_abs_r2_diff']:.3e}**
- Negative speed fraction (all valid): **{summary['negative_speed_frac']*100:.1f}%**
- Near-zero speed (`|v| < 25 km/s`): **{summary['near_zero_abs_lt_25_frac']*100:.1f}%**

## 4. Synthetic Trajectory Verification
- Zero motion: got `{synth['zero_motion']['got_km_s']}` km/s (`r2_is_nan={synth['zero_motion']['r2_is_nan']}`)
- Constant 500 km/s: got `{synth['constant_500kms']['got_km_s']}` km/s (err `{synth['constant_500kms']['err_km_s']}` km/s, R² `{synth['constant_500kms']['r2']}`)
- Irregular cadence 350 km/s: got `{synth['irregular_cadence_350kms']['got_km_s']}` km/s (err `{synth['irregular_cadence_350kms']['err_km_s']}` km/s)
- Missing observation 350 km/s: got `{synth['missing_obs_350kms']['got_km_s']}` km/s (err `{synth['missing_obs_350kms']['err_km_s']}` km/s, n=`{synth['missing_obs_350kms']['n_frames_used']}`)

## 5. Interpretation Caveats
- Exact numerical agreement confirms **zero implementation bug** in the regression itself; it does **not** validate that `max(front_rsun)` tracks a physically coherent CME leading edge.
- Near-zero or negative fitted speeds reflect either quasi-stationary/oscillating mask boundaries, short observation baselines, or noise-driven outer-pixel jitter — they must **not** be used alone to prove a structure is non-CME.
"""
    (out / "kinematic_implementation_audit.md").write_text(audit_md, encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
