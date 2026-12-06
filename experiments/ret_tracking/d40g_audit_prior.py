"""Stage 1 prerequisite audits for RET-D40-G: D24/D40 prior review, symmetric preprocessing, and RD chain integrity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking import render_raw_evidence_projections as raw
from experiments.ret_tracking.d22_online_evidence import PolarGridGeometry, polarities
from experiments.ret_tracking.d40b_pipeline import DAYS, RESULTS_DIR, load_inputs
from experiments.ret_tracking.ret_evidence_engine import apply_spatial_gaussian_spreading, sample_polar_evidence

OUT = RESULTS_DIR / "ret_d40g_polarity_correspondence"
D24_OUT = RESULTS_DIR / "ret_d24_polarity_fusion" / "v01"
D38_OUT = RESULTS_DIR / "ret_d38_maximum_relative_continuation" / "v01"
D40_OUT = RESULTS_DIR / "ret_d40_negative_bridge_tracking" / "v01"


def audit_prior_polarity_experiments(root: Path) -> None:
    """Section 3: Record exact scope of D22, D23, D24 polarity and D38/D40 negative-bridge studies."""
    d24_cfg = json.loads((D24_OUT / "config.json").read_text()) if (D24_OUT / "config.json").is_file() else {}
    d40_cfg = json.loads((D40_OUT / "config.json").read_text()) if (D40_OUT / "config.json").is_file() else {}
    d40_trk = pd.read_csv(D40_OUT / "tracking_summary.csv") if (D40_OUT / "tracking_summary.csv").is_file() else pd.DataFrame()
    d24_ineq = pd.read_csv(D24_OUT / "verified_inequalities.csv") if (D24_OUT / "verified_inequalities.csv").is_file() else pd.DataFrame()

    b5a_fb = int(d40_trk[(d40_trk["input"] == "G0") & (d40_trk["mode"] == "B5-A")]["fallback"].sum()) if len(d40_trk) else 0
    b5b_fb = int(d40_trk[(d40_trk["input"] == "G0") & (d40_trk["mode"] == "B5-B")]["fallback"].sum()) if len(d40_trk) else 0
    b6b_rk = int(d40_trk[(d40_trk["input"] == "G0") & (d40_trk["mode"] == "B6-B")]["bridge_rankings"].sum()) if len(d40_trk) else 0

    rows = [
        dict(
            capability="positive_only_ret",
            evaluated_prior=True,
            prior_experiments="D22 E0/E3; D23 S0-P..S3-P; D24 F0; D40-E E0; D40-F F0",
            uses_b2_first_half_static=True,
            uses_online_f3_o2_c2s2=True,
            uses_temporal_lag_shift=False,
            domain="polar_ST0_RET",
            note="Authoritative positive baseline across all 3 dates (D40-E E0 / D40-F F0 with B2 c=0.5 on first=True).",
        ),
        dict(
            capability="negative_only_ret",
            evaluated_prior=True,
            prior_experiments="D22 E1/E4; D23 S0-N..S3-N; D24 F1",
            uses_b2_first_half_static=False,
            uses_online_f3_o2_c2s2=False,
            uses_temporal_lag_shift=False,
            domain="polar_ST0_RET",
            note="D24 F1 reused D23 S0-N (always c=1.0) with retrospective D21 segment Gaussian fitting; no B2 online tracking.",
        ),
        dict(
            capability="absolute_value_ret",
            evaluated_prior=True,
            prior_experiments="D22 E2/E5; D23 S0-A..S3-A; D24 F2",
            uses_b2_first_half_static=False,
            uses_online_f3_o2_c2s2=False,
            uses_temporal_lag_shift=False,
            domain="polar_ST0_RET",
            note=f"Evaluated |z_global| (preprocessed signed z), NOT raw |RD|; D24 verified max(P,N)<=A_ret<=P+N? Ineq rows={len(d24_ineq)}.",
        ),
        dict(
            capability="independent_polarity_ret_fusion",
            evaluated_prior=True,
            prior_experiments="D24 F3 (P+N sum) & F4 (max(P,N))",
            uses_b2_first_half_static=False,
            uses_online_f3_o2_c2s2=False,
            uses_temporal_lag_shift=False,
            domain="polar_ST0_RET_2D_projected",
            note=f"Summed/maxed 2D projected RET at independent winning velocities (v_P != v_N permitted); F3 has no scalar velocity. cfg={list(d24_cfg.get('configurations', {}).keys())}",
        ),
        dict(
            capability="same_velocity_polarity_fusion",
            evaluated_prior=True,
            prior_experiments="D24 F5 (combine_channels same (r, v) co-located)",
            uses_b2_first_half_static=False,
            uses_online_f3_o2_c2s2=False,
            uses_temporal_lag_shift=False,
            domain="polar_ST0_RET_3D_volume",
            note="Maximized clip(d_P(t,r,v),0)+clip(d_N(t,r,v),0) at IDENTICAL (t,r,v) WITHOUT physical lag displacement shift; tests co-located, not trailing N.",
        ),
        dict(
            capability="prev_pos_cur_neg_correspondence",
            evaluated_prior=True,
            prior_experiments="D38/D39/D40 bridge C_t = min(P_{t-1}, N_t) in DN/s",
            uses_b2_first_half_static=False,
            uses_online_f3_o2_c2s2=True,
            uses_temporal_lag_shift=False,
            domain="tracking_stage_post_F3_DN_s",
            note="Used only inside post-F3 tracking continuation/ranking context (D38/D40), NEVER as an independent RET hypothesis volume (G6/G7) or in ST0 units.",
        ),
        dict(
            capability="motion_aligned_negative_bridge",
            evaluated_prior=True,
            prior_experiments=f"D40 B5-A/B/best & B6-A/B (scan_bridge); modes={d40_cfg.get('scientific_modes')}",
            uses_b2_first_half_static=True,
            uses_online_f3_o2_c2s2=True,
            uses_temporal_lag_shift=True,
            domain="tracking_stage_post_F3_slot_pair",
            note=f"Evaluated only for gap fallback/ranking between F3 Gaussian slot pairs (G0 fallbacks B5-A={b5a_fb}, B5-B={b5b_fb}, B6-B rank={b6b_rk}); NOT equivalent to pixelwise dual-polarity RET verification.",
        ),
    ]
    pd.DataFrame(rows).to_csv(root / "prior_polarity_experiment_audit.csv", index=False)


def symmetric_polarities_and_raw_abs(rd: np.ndarray, val: np.ndarray, z_global: np.ndarray, grid: PolarGridGeometry) -> dict:
    """Section 5: Verify exact D22 preprocessing order & contrast |z_global| vs normalized raw |rd|."""
    from scipy.ndimage import gaussian_filter
    # Reproduce z_global directly from rd, val to prove zero hidden normalization drift
    val_b = np.asarray(val, dtype=bool)
    img = np.asarray(rd, dtype=np.float32)
    num = gaussian_filter(np.where(val_b, img, 0.0), 1.0, mode="constant", cval=0.0)
    den = gaussian_filter(val_b.astype(float), 1.0, mode="constant", cval=0.0)
    smoothed = np.full(img.shape, np.nan, dtype=np.float32)
    good = val_b & (den > 0.0)
    smoothed[good] = (num[good] / den[good]).astype(np.float32)
    fin = smoothed[good & np.isfinite(smoothed)]
    mu = float(fin.mean()) if fin.size else 0.0
    sd = float(fin.std()) if fin.size else 1.0
    z_repro = np.zeros(img.shape, dtype=np.float32)
    if fin.size and sd > 0.0:
        z_repro[good] = (smoothed[good] - mu) / sd
    np.testing.assert_allclose(z_repro, z_global, rtol=0.0, atol=1e-6)

    # Canonical symmetric polarities from signed z_global
    pol_pna, p_mask = polarities(z_global, val_b, grid)
    # Exact sign-inversion symmetry check
    pol_inv, m_inv = polarities(-z_global, val_b, grid)
    np.testing.assert_array_equal(p_mask, m_inv)
    np.testing.assert_array_equal(pol_inv[0], pol_pna[1])
    np.testing.assert_array_equal(pol_inv[1], pol_pna[0])
    np.testing.assert_array_equal(pol_inv[2], pol_pna[2])

    # Raw |RD| smoothed with sigma=1 & spread sigma=2 normalized by exact same sd (NO signed smoothing cancellation!)
    raw_abs_scaled = np.where(val_b, np.abs(img) / max(sd, 1e-12), 0.0).astype(np.float32)
    num_ra = gaussian_filter(np.where(val_b, raw_abs_scaled, 0.0), 1.0, mode="constant", cval=0.0)
    sm_ra = np.zeros_like(raw_abs_scaled)
    sm_ra[good] = (num_ra[good] / den[good]).astype(np.float32)
    sp_ra = apply_spatial_gaussian_spreading(sm_ra, good, 2.0)
    pol_ra, m_ra = sample_polar_evidence(sp_ra, good, grid)

    return dict(
        mu=mu,
        sd=sd,
        polar=pol_pna,
        polar_valid=p_mask,
        raw_abs_polar=pol_ra,
        raw_abs_valid=m_ra,
        z_global=z_global,
        good=good,
    )


def audit_preprocessing_and_rd_chains(root: Path) -> None:
    """Sections 5 & 7: Verify D22 symmetric polarity parity + raw |RD| contrast + full 339-frame RD chain audit."""
    prep_rows = []
    chain_rows = []

    for day in DAYS:
        inp = load_inputs(day)
        det = load_live_tracking_input(raw.ROOT / raw.DETECTION[day])
        d38_s = pd.read_csv(D38_OUT / day / "bridge/shared_rd_observations.csv")
        grid = PolarGridGeometry(det.geometry.sx, det.geometry.sy)

        p_arc = inp["polar"]  # (3, n_t, n_r, n_pa)
        val_arc = inp["polar_valid"]  # (n_t, n_r, n_pa)
        pairs = inp["pair"]
        accepted = inp["accepted"]
        first = inp["first"]
        ts = inp["ts"]
        target = inp["subset"] == "EVALUATION"

        # 1. Symmetric preprocessing & raw |RD| comparison across all frames
        for i, fr in enumerate(det.frame_cache):
            sym = symmetric_polarities_and_raw_abs(fr["rd"], fr["val"], fr["z_global"], grid)
            np.testing.assert_array_equal(sym["polar"][0], p_arc[0, i])
            np.testing.assert_array_equal(sym["polar"][1], p_arc[1, i])
            np.testing.assert_array_equal(sym["polar"][2], p_arc[2, i])
            np.testing.assert_array_equal(sym["polar_valid"], val_arc[i])

            vm = val_arc[i] & sym["raw_abs_valid"]
            az_vals = sym["polar"][2][vm]
            ra_vals = sym["raw_abs_polar"][vm]
            add_err = float(np.max(np.abs(sym["polar"][0][vm] + sym["polar"][1][vm] - sym["polar"][2][vm]))) if vm.any() else 0.0
            corr_ra = float(np.corrcoef(az_vals, ra_vals)[0, 1]) if vm.any() and az_vals.std() > 0 and ra_vals.std() > 0 else np.nan

            prep_rows.append(
                dict(
                    date=day,
                    frame=i,
                    pair=int(pairs[i]),
                    accepted=bool(accepted[i]),
                    target=bool(target[i]),
                    smoothed_rd_mean=sym["mu"],
                    smoothed_rd_std=sym["sd"],
                    parity_vs_d22_exact=True,
                    sign_flip_symmetry_exact=True,
                    pos_plus_neg_minus_absz_max=add_err,
                    pos_polar_mass=float(sym["polar"][0][val_arc[i]].sum()),
                    neg_polar_mass=float(sym["polar"][1][val_arc[i]].sum()),
                    abs_z_polar_mass=float(sym["polar"][2][val_arc[i]].sum()),
                    raw_abs_norm_polar_mass=float(sym["raw_abs_polar"][sym["raw_abs_valid"]].sum()),
                    raw_abs_to_absz_ratio=float(sym["raw_abs_polar"][sym["raw_abs_valid"]].sum() / max(float(sym["polar"][2][val_arc[i]].sum()), 1e-12)),
                    absz_vs_raw_abs_corr=corr_ra,
                )
            )

            # 2. RD Chain Audit aligned row-for-row with D38 shared_rd_observations
            sr = d38_s.iloc[i]
            assert int(sr["pair"]) == int(pairs[i])
            common_m = (val_arc[i - 1] & val_arc[i]) if i > 0 else np.zeros_like(val_arc[i])
            chain_avail = bool(sr["status"] == "available" and common_m.any())
            chain_rows.append(
                dict(
                    date=day,
                    frame=i,
                    pair=int(pairs[i]),
                    prev_pair=int(sr["prev_pair"]) if pd.notna(sr["prev_pair"]) else -1,
                    target=bool(target[i]),
                    accepted=bool(accepted[i]),
                    first_segment_flag=bool(first[i]),
                    utc_ns=int(inp["timestamp_ns"][i]),
                    actual_utc_gap_sec=float(ts[i] - ts[i - 1]) if i > 0 else np.nan,
                    previous_rd_seconds=float(sr["previous_rd_seconds"]) if pd.notna(sr["previous_rd_seconds"]) else np.nan,
                    current_rd_seconds=float(sr["current_rd_seconds"]),
                    exact_shared=bool(sr["exact_shared"]),
                    same_nominal_utc=bool(sr["same_nominal_utc"]),
                    source_transition=bool(sr["transition"]),
                    temporal_reset=bool(sr["reset"]),
                    status=str(sr["status"]),
                    common_polar_pixels=int(common_m.sum()),
                    correspondence_available=chain_avail,
                )
            )

    pd.DataFrame(prep_rows).to_csv(root / "polarity_preprocessing_audit.csv", index=False)
    pd.DataFrame(chain_rows).to_csv(root / "rd_chain_audit.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    root = OUT / a.run_id
    root.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    audit_prior_polarity_experiments(root)
    audit_preprocessing_and_raw_abs = audit_preprocessing_and_rd_chains(root)
    print(f"[d40g audit_prior] completed in {perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
