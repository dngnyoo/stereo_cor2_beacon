r"""Generates Cartesian Correspondence Overlays for Key CME Cases.

Overlays the identified positive and negative radial ridges directly on the Cartesian
running-difference image, showing the spatial offset vectors between negative depletion
and positive leading edge.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from cme_pipeline.utils.geometry import circular_diff_deg
from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry


def main():
    root = Path("/home/aababc/stereo_cor2_ret")
    data_dir = root / "runs/dual_archive_20101212/preprocessed"
    out_dir = root / "experiments/ret_tracking/results/signed_evidence_s2_pa_correspondence/track_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(data_dir / "01_rd_manifest.csv")
    rd_images = np.load(data_dir / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    valid_masks = np.load(data_dir / "north_up_pair_valid_masks.npy", mmap_mode="r")

    hdr_str = (data_dir / "target_wcs_header.txt").read_text(encoding="utf-8")
    wcs = WCS(fits.Header.fromstring(hdr_str, sep="\n"))
    sx, sy = wcs.world_to_pixel_values(0.0, 0.0)
    sx, sy = float(sx), float(sy)
    grid = PolarGridGeometry(sx=sx, sy=sy)

    df_pa = pd.read_csv(root / "experiments/ret_tracking/results/signed_evidence_s2_pa_correspondence/metrics/per_pa_correspondence.csv")
    df_obs = pd.read_csv(root / "experiments/ret_tracking/results/signed_evidence_s2_pa_correspondence/metrics/per_observation_summary.csv")

    cases = [
        {"pair": 36, "track_id": 41, "title": "Pair 36: Track 41 (46° CME — Early Outward Motion)"},
        {"pair": 38, "track_id": 41, "title": "Pair 38: Track 41 (46° CME — Full Radial Bubble)"},
        {"pair": 44, "track_id": 41, "title": "Pair 44: Track 41 (46° CME — Propagating Leading Edge)"},
        {"pair": 44, "track_id": 49, "title": "Pair 44: Track 49 (278° CME — West Limb Dipole)"},
        {"pair": 46, "track_id": 49, "title": "Pair 46: Track 49 (261° — Flank Shift near Boundary)"},
        {"pair": 38, "track_id": 46, "title": "Pair 38: Track 46 (189° — Transient Noise / Streamer)"},
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=140)
    axes = axes.flatten()

    for idx, case in enumerate(cases):
        ax = axes[idx]
        p_num = case["pair"]
        t_id = case["track_id"]
        frame_idx = p_num - 1

        img = np.asarray(rd_images[frame_idx], dtype=np.float32)
        val = np.asarray(valid_masks[frame_idx], dtype=bool)

        vlim = float(np.nanpercentile(np.abs(img[val]), 98)) if np.any(val) else 1.0
        vlim = max(0.1, vlim)
        ax.imshow(img, cmap="gray", vmin=-vlim, vmax=vlim, origin="lower")

        # Coronagraph boundary rings
        c_in = plt.Circle((sx, sy), grid.r_min_px, color="cyan", fill=False, linestyle="--", lw=1.0)
        c_out = plt.Circle((sx, sy), grid.r_max_px, color="cyan", fill=False, linestyle=":", lw=1.0)
        ax.add_patch(c_in)
        ax.add_patch(c_out)

        # Observation info
        obs_sub = df_obs[(df_obs["pair_number"] == p_num) & (df_obs["track_id"] == t_id)]
        if len(obs_sub) == 0:
            continue
        row_obs = obs_sub.iloc[0]
        cpa = float(row_obs["cpa_deg"])
        r_front = float(row_obs["r_front_px"])

        # PA bins
        pa_sub = df_pa[(df_pa["pair_number"] == p_num) & (df_pa["track_id"] == t_id)]
        joint_sub = pa_sub[pa_sub["is_jointly_eligible"]]

        # Plot CPA ray and front
        cpa_rad = np.radians(cpa)
        x_ray = sx - grid.r_max_px * np.sin(cpa_rad)
        y_ray = sy + grid.r_max_px * np.cos(cpa_rad)
        ax.plot([sx, x_ray], [sy, y_ray], color="cyan", linestyle="--", lw=1.0, alpha=0.6)

        x_front = sx - r_front * np.sin(cpa_rad)
        y_front = sy + r_front * np.cos(cpa_rad)
        ax.plot(x_front, y_front, "^", color="lime", ms=8, markeredgecolor="black", label=f"Pos Front ({r_front:.0f} px)")

        # Convert polar ridge points to Cartesian
        x_pos_pts, y_pos_pts = [], []
        x_neg_pts, y_neg_pts = [], []

        for _, r_bin in joint_sub.iterrows():
            pa_deg = float(r_bin["pa_deg"])
            th_rad = np.radians(pa_deg)

            r_p = float(r_bin["r_peak_pos_px"])
            r_n = float(r_bin["r_peak_neg_px"])

            # COR2 north-up coordinate transformation:
            # x = sx - r * sin(PA), y = sy + r * cos(PA)
            xp = sx - r_p * np.sin(th_rad)
            yp = sy + r_p * np.cos(th_rad)
            xn = sx - r_n * np.sin(th_rad)
            yn = sy + r_n * np.cos(th_rad)

            x_pos_pts.append(xp)
            y_pos_pts.append(yp)
            x_neg_pts.append(xn)
            y_neg_pts.append(yn)

            # Draw spatial correspondence offset vector (tie-line) from neg peak to pos peak
            # Only draw if outward-separated and significant
            delta_r = r_p - r_n
            if abs(delta_r) >= 3.0:
                ax.annotate(
                    "",
                    xy=(xp, yp),
                    xytext=(xn, yn),
                    arrowprops=dict(arrowstyle="->", color="yellow" if delta_r > 0 else "magenta", lw=1.2, alpha=0.8),
                )

        if x_pos_pts:
            ax.plot(x_pos_pts, y_pos_pts, "o-", color="#d95f02", ms=4, lw=1.5, label="Positive Ridge $r_{peak,pos}$")
        if x_neg_pts:
            ax.plot(x_neg_pts, y_neg_pts, "s--", color="#1f78b4", ms=4, lw=1.5, label="Negative Ridge $r_{peak,neg}$")

        ax.set_title(case["title"], fontsize=10.5, fontweight="bold")
        ax.axis("off")
        if idx == 0:
            ax.legend(loc="upper left", fontsize=8, framealpha=0.85)

    plt.suptitle("Cartesian Signed Ridge Overlays & Spatial Correspondence Tie-Lines\n(Yellow Arrows: Pos Leads Outward; Magenta: Neg Leads)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    p_cart = out_dir / "cartesian_correspondence_key_cases.png"
    plt.savefig(p_cart, dpi=140)
    plt.close()
    print(f"Saved {p_cart}")


if __name__ == "__main__":
    main()
