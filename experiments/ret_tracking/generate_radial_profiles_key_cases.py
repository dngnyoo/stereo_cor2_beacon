r"""Generate dedicated multi-panel radial profile diagnostic overlays for key case studies.

Produces:
experiments/ret_tracking/results/signed_evidence_diagnostics/track_diagnostics/radial_profiles_key_cases.png
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

from cme_pipeline.utils.geometry import circular_diff_deg
from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry
from experiments.ret_tracking.signed_evidence_engine import (
    compute_signed_pixel_evidence,
    sample_signed_polar_evidence,
    accumulate_signed_radial_evidence,
)

def run():
    root_dir = Path("/home/aababc/stereo_cor2_ret")
    data_dir = root_dir / "runs/dual_archive_20101212/preprocessed"
    out_dir = root_dir / "experiments/ret_tracking/results/signed_evidence_diagnostics/track_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(data_dir / "01_rd_manifest.csv")
    rd_images = np.load(data_dir / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    valid_masks = np.load(data_dir / "north_up_pair_valid_masks.npy", mmap_mode="r")

    hdr_str = (data_dir / "target_wcs_header.txt").read_text(encoding="utf-8")
    wcs = WCS(fits.Header.fromstring(hdr_str, sep="\n"))
    sx, sy = wcs.world_to_pixel_values(0.0, 0.0)
    grid = PolarGridGeometry(sx=float(sx), sy=float(sy))

    # Read observation signed evidence
    obs_df = pd.read_csv(root_dir / "experiments/ret_tracking/results/signed_evidence_diagnostics/metrics/observation_signed_evidence.csv")

    # Find the track ID for the ~189° candidate in Pair 38
    p38_cand = obs_df[(obs_df["pair_number"] == 38) & (obs_df["cpa_deg"] > 180) & (obs_df["cpa_deg"] < 200)]
    p38_cand_id = int(p38_cand.iloc[0]["track_id"]) if len(p38_cand) > 0 else 44
    print(f"Candidate near 189 deg at Pair 38 has track_id: {p38_cand_id}")

    cases = [
        {"pair_number": 36, "track_id": 41, "title": "Pair 36: Track 41 (46° CME — Early Outward Motion)"},
        {"pair_number": 36, "track_id": 40, "title": "Pair 36: Track 40 (107° CME — Fast East Propagation)"},
        {"pair_number": 38, "track_id": 41, "title": "Pair 38: Track 41 (46° CME — Fully Developed Front)"},
        {"pair_number": 38, "track_id": p38_cand_id, "title": f"Pair 38: Track {p38_cand_id} (Transient 1-Obs Candidate — Noise/Streamer)"},
        {"pair_number": 44, "track_id": 41, "title": "Pair 44: Track 41 (46° CME — Mature Propagating Front)"},
        {"pair_number": 44, "track_id": 49, "title": "Pair 44: Track 49 (278° CME — West Limb Propagation)"},
        {"pair_number": 46, "track_id": 41, "title": "Pair 46: Track 41 (46° CME — Outward Edge / Deceleration)"},
        {"pair_number": 46, "track_id": 49, "title": "Pair 46: Track 49 (261° — Flank Distortion / Termination)"},
    ]

    fig, axes = plt.subplots(4, 2, figsize=(16, 18), dpi=150)
    axes = axes.flatten()

    cached_frames = {}

    for idx, case in enumerate(cases):
        ax = axes[idx]
        p_num = case["pair_number"]
        t_id = case["track_id"]
        
        # Load or compute signed polar maps
        if p_num not in cached_frames:
            frame_idx = p_num - 1  # 0-indexed pair index
            image = np.asarray(rd_images[frame_idx], dtype=np.float32)
            val = np.asarray(valid_masks[frame_idx], dtype=bool)

            num = gaussian_filter(np.where(val, image, 0.0), 1.0, mode="constant", cval=0.0)
            den = gaussian_filter(val.astype(float), 1.0, mode="constant", cval=0.0)
            good = val & (den > 0)
            smoothed = np.full(image.shape, np.nan, dtype=np.float32)
            smoothed[good] = (num[good] / den[good]).astype(np.float32)
            fin = smoothed[good & np.isfinite(smoothed)]
            z_map = np.zeros_like(image, dtype=np.float32)
            if fin.size and float(fin.std()) > 0:
                z_map[good] = (smoothed[good] - float(fin.mean())) / float(fin.std())

            ev_pos_raw, ev_neg_raw, ev_pos_spread, ev_neg_spread = compute_signed_pixel_evidence(z_map, val, sigma_s=2.0)
            polar_pos, polar_neg, polar_val = sample_signed_polar_evidence(ev_pos_spread, ev_neg_spread, val, grid)
            cached_frames[p_num] = (polar_pos, polar_neg, polar_val)
        else:
            polar_pos, polar_neg, polar_val = cached_frames[p_num]

        # Find observation row
        row = obs_df[(obs_df["pair_number"] == p_num) & (obs_df["track_id"] == t_id)]
        if len(row) == 0:
            ax.set_title(f"{case['title']} (Not found)", fontsize=11)
            continue
        row = row.iloc[0]

        cpa = float(row["cpa_deg"])
        pos_w = float(row["pos_width_deg"])
        r_front = float(row["r_front_px"])
        r_pk_pos = float(row["r_peak_pos_px"])
        r_pk_neg = float(row["r_peak_neg_px"]) if pd.notnull(row["r_peak_neg_px"]) else None
        r_cent_pos = float(row["r_centroid_pos_px"])
        r_cent_neg = float(row["r_centroid_neg_px"]) if pd.notnull(row["r_centroid_neg_px"]) else None
        ratio = float(row["neg_to_pos_ratio"])
        status = str(row["neg_evidence_status"])

        # Compute radial slices across lobe
        d_pa = circular_diff_deg(grid.pa_bins, cpa)
        lobe_mask = np.abs(d_pa) <= (pos_w / 2.0)
        lobe_idx = np.where(lobe_mask)[0]

        rad_pos = np.mean(polar_pos[:, lobe_idx], axis=1)
        rad_neg = np.mean(polar_neg[:, lobe_idx], axis=1)

        r_bins = grid.r_bins

        # Plot curves
        ax.plot(r_bins, rad_pos, color="#d95f02", lw=2.2, label=r"Positive Evidence $\bar{E}_{\rm pos}(r)$")
        ax.fill_between(r_bins, rad_pos, color="#d95f02", alpha=0.18)
        ax.plot(r_bins, rad_neg, color="#1f78b4", lw=2.2, linestyle="--", label=r"Negative Evidence $\bar{E}_{\rm neg}(r)$")
        ax.fill_between(r_bins, rad_neg, color="#1f78b4", alpha=0.15)

        # Mark front, peaks, centroids
        ax.axvline(r_front, color="crimson", lw=1.8, linestyle=":", label=f"Pos Front ({r_front:.1f} px)")
        ax.axvline(r_pk_pos, color="#d95f02", lw=1.2, linestyle="-.", label=f"Pos Peak ({r_pk_pos:.1f} px)")
        if r_pk_neg is not None:
            ax.axvline(r_pk_neg, color="#1f78b4", lw=1.2, linestyle="-.", label=f"Neg Peak ({r_pk_neg:.1f} px)")

        ax.scatter([r_cent_pos], [0.05 * np.max(rad_pos)], color="#d95f02", s=60, marker="o", zorder=5, label=f"Pos Centroid ({r_cent_pos:.1f} px)")
        if r_cent_neg is not None:
            ax.scatter([r_cent_neg], [0.05 * np.max(rad_pos)], color="#1f78b4", s=60, marker="s", zorder=5, label=f"Neg Centroid ({r_cent_neg:.1f} px)")

        # Inner and outer mask limits
        ax.axvspan(0, grid.r_min_px, color="gray", alpha=0.2)
        ax.axvspan(grid.r_max_px, 128, color="gray", alpha=0.2)

        # Delta metrics text box
        d_cent_str = f"{r_cent_pos - r_cent_neg:+.1f} px" if r_cent_neg is not None else "N/A"
        d_pk_str = f"{r_pk_pos - r_pk_neg:+.1f} px" if r_pk_neg is not None else "N/A"
        txt = (
            f"CPA: {cpa:.1f}° (Width: {pos_w:.1f}°)\n"
            f"Δr_centroid: {d_cent_str}\n"
            f"Δr_peak: {d_pk_str}\n"
            f"Ratio S_neg/S_pos: {ratio:.2f}\n"
            f"Status: {status}"
        )
        ax.text(0.96, 0.94, txt, transform=ax.transAxes, fontsize=9.5,
                verticalalignment="top", horizontalalignment="right",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.88, edgecolor="gray"))

        ax.set_title(case["title"], fontsize=11, fontweight="bold")
        ax.set_xlabel("Radius r (pixels)", fontsize=10)
        ax.set_ylabel("Radial Evidence Density", fontsize=10)
        ax.set_xlim(15, 128)
        ax.grid(True, linestyle=":", alpha=0.6)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    plt.tight_layout()
    out_path = out_dir / "radial_profiles_key_cases.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")

if __name__ == "__main__":
    run()
