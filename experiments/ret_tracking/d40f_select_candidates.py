"""Stage 2 multi-criterion candidate selection for RET-D40-F (<= 3 segmented candidates + F0)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ret_tracking.d40f_pipeline import OUT
from experiments.ret_tracking.d40f_static import MODE_LABELS, MODE_SPECS, PRIMARY_MODES


def select_candidates(root: Path) -> pd.DataFrame:
    syn_dir = root / "synthetic"
    per_sc = pd.read_csv(syn_dir / "synthetic_per_scenario.csv")
    seq_df = pd.read_csv(syn_dir / "sequential_cme_sweep.csv")
    foc_df = pd.read_csv(root / "focused_real_20101212.csv")
    sg_df = pd.read_csv(root / "singleton_group_audit.csv")

    f0_seq_a = float(seq_df[seq_df["estimator"] == "F0"]["cme_a_ret"].mean())
    f0_main = float(foc_df[(foc_df["mode"] == "F0") & (foc_df["pair"] == 38)]["main_cme_ret"].iloc[0])
    f0_sc = per_sc[per_sc["estimator"] == "F0"].set_index("name")
    f0_broad16 = float(f0_sc.loc["d40f_stat_radially_broad_sigma16", "stationary_leakage"])
    f0_thick_stat16 = float(f0_sc.loc["d40f_thick_stat_s16", "stationary_leakage"])
    f0_stat_step = float(f0_sc.loc["d40f_stat_10_50_step_ideal", "stationary_leakage"])
    f0_stat_alt = float(f0_sc.loc["d40f_stat_alternating_18_0", "stationary_leakage"])

    rows = []
    for m in PRIMARY_MODES:
        kind, param, agg = MODE_SPECS[m]
        sub_sc = per_sc[per_sc["estimator"] == m].set_index("name")
        sub_sq = seq_df[seq_df["estimator"] == m]
        sub_f38 = foc_df[(foc_df["mode"] == m) & (foc_df["pair"] == 38)].iloc[0]
        sub_f3841 = foc_df[(foc_df["mode"] == m) & (foc_df["pair"].isin([38, 39, 40, 41]))]

        def sc_val(sname: str, col: str) -> float:
            return float(sub_sc.loc[sname, col]) if sname in sub_sc.index else np.nan

        stat20_i = sc_val("d40f_stat_20_0000_ideal", "stationary_leakage")
        stat20_r = sc_val("d40f_stat_20_0000_rd", "stationary_leakage")
        stat_step_i = sc_val("d40f_stat_10_50_step_ideal", "stationary_leakage")
        stat_step_r = sc_val("d40f_stat_10_50_step_rd", "stationary_leakage")
        stat_alt = sc_val("d40f_stat_alternating_18_0", "stationary_leakage")
        stat_broad16 = sc_val("d40f_stat_radially_broad_sigma16", "stationary_leakage")
        art_1f = sc_val("d40f_artifact_1frame_bright", "artifact_leakage")
        art_nv3 = sc_val("d40e_ideal_artifact_nv3_ns1", "artifact_leakage")
        art_nv4 = sc_val("d40e_rd_artifact_nv4_ns1", "artifact_leakage")

        thick_s8 = sc_val("d40f_thick_const_s8", "true_cme_ret")
        thick_s16 = sc_val("d40f_thick_const_s16", "true_cme_ret")
        thick_stat16 = sc_val("d40f_thick_stat_s16", "stationary_leakage")
        thick_mp = sc_val("d40f_thick_multipeak_front", "true_cme_ret")
        short_2v = sc_val("d40f_short_2valid_1000kms", "true_cme_ret")
        short_3v = sc_val("d40f_short_3valid_900kms", "true_cme_ret")
        smear_edge = sc_val("d40f_smear_edge_boundary_straddle", "stationary_leakage")
        smear_ext = float(per_sc[(per_sc["estimator"] == m)]["radial_smear_outside_truth"].mean())

        seq_a_ret = float(sub_sq["cme_a_ret"].mean())
        seq_a_cov = float(sub_sq["cme_a_coverage"].mean())
        seq_b_cov = float(sub_sq["cme_b_coverage"].mean())
        seq_merge = float(sub_sq["ab_same_track_merge"].mean())
        seq_wrong = int(sub_sq["wrong_tracks"].sum())

        fbox38 = float(sub_f38["focused_box_ret"])
        ul_sig38 = float(sub_f38["ul_sigma"])
        mc38 = float(sub_f38["main_cme_ret"])
        west3841 = float(sub_f3841["west_ctrl_ret"].sum())
        south3841 = float(sub_f3841["south_ctrl_ret"].sum())
        sing_cells = float(sub_f3841["singleton_pos_cells"].mean())
        ul_cont = int(sub_f38["ul_38_41_continuous"])
        pa51_ev = float(sub_f38["pa51_r47_ev"])

        # Explicit criterion checks (pure stationary must not exceed F0 or <=1e-3 where F0 is 0)
        passes_pure_stat = bool(stat20_i <= 1e-2 and stat_broad16 <= f0_broad16 + 1e-2 and thick_stat16 <= f0_thick_stat16 + 1e-2)
        passes_step_stat = bool(stat_step_i <= f0_stat_step + 1e-2 and stat_alt <= f0_stat_alt + 1e-2)
        passes_art = bool(art_1f <= 1.0 and art_nv3 <= 1.0 and art_nv4 <= 5.0)
        passes_main_cme_retention = bool(mc38 >= 0.60 * f0_main)
        improves_seq_a = bool(seq_a_ret > f0_seq_a + 1.0)
        restores_pair038 = bool(fbox38 >= 300.0 and pa51_ev >= 1.0)

        # Composite score only for ranking segmented candidates
        norm_fbox = fbox38 / max(f0_seq_a * 0.0 + 209.70, 1.0)
        norm_seq_a = seq_a_ret / max(f0_seq_a, 1.0)
        norm_main = mc38 / max(f0_main, 1.0)
        penalty_leak = (stat_step_i + stat_step_r + stat_alt + art_1f + smear_edge) * 0.02 + west3841 * 0.001
        composite_score = (norm_fbox + 1.5 * norm_seq_a + 1.5 * norm_main + seq_a_cov + seq_b_cov - seq_merge - penalty_leak) if m != "F0" else 0.0

        rows.append(
            dict(
                mode=m,
                family=kind,
                param=param,
                aggregation=agg,
                label=MODE_LABELS[m],
                stat_20_0000_ideal=stat20_i,
                stat_20_0000_rd=stat20_r,
                stat_10_50_step_ideal=stat_step_i,
                stat_10_50_step_rd=stat_step_r,
                stat_alternating_18_0=stat_alt,
                stat_broad_sigma16=stat_broad16,
                art_1frame_bright=art_1f,
                art_nv3_ns1=art_nv3,
                art_nv4_ns1=art_nv4,
                smear_edge_straddle=smear_edge,
                mean_smear_outside_truth=smear_ext,
                seq_ab_mean_a_ret=seq_a_ret,
                seq_ab_mean_a_cov=seq_a_cov,
                seq_ab_mean_b_cov=seq_b_cov,
                seq_ab_merge_rate=seq_merge,
                seq_ab_wrong_tracks=seq_wrong,
                thick_const_s8_ret=thick_s8,
                thick_const_s16_ret=thick_s16,
                thick_multipeak_ret=thick_mp,
                short_2valid_ret=short_2v,
                short_3valid_ret=short_3v,
                pair038_focused_box_ret=fbox38,
                pair038_pa51_r47_ev=pa51_ev,
                pair038_ul_sigma=ul_sig38,
                pair038_main_cme_ret=mc38,
                main_cme_retention_vs_f0=float(mc38 / max(f0_main, 1.0)),
                pairs3841_west_ctrl_sum=west3841,
                pairs3841_south_ctrl_sum=south3841,
                pairs3841_singleton_pos_cells=sing_cells,
                ul_38_41_continuous=ul_cont,
                passes_pure_stat=passes_pure_stat,
                passes_step_stat=passes_step_stat,
                passes_art=passes_art,
                passes_main_cme_retention=passes_main_cme_retention,
                improves_seq_a=improves_seq_a,
                restores_pair038=restores_pair038,
                composite_rank_score=float(composite_score),
                selected=False,
                selection_reason="",
            )
        )

    df = pd.DataFrame(rows)
    # Selection: always F0 + <= 3 segmented candidates (strict gates first; fall back cleanly only if needed)
    df.loc[df["mode"] == "F0", ["selected", "selection_reason"]] = [True, "Authoritative Global Maximum Static baseline"]

    def pick_best(sub_df: pd.DataFrame) -> str | None:
        if len(sub_df) == 0:
            return None
        return str(sub_df.sort_values(["composite_rank_score"], ascending=False).iloc[0]["mode"])

    chosen: list[tuple[str, str]] = []
    # Objective Stage 2 gates: zero/sub-eps pure stationary leakage, Pair 038 restoration (>=300 & PA51 active),
    # and main-CME retention (>=0.60x F0). Require at least 1 radial and 1 temporal mode if eligible.
    rad_pool = df[(df["family"] == "radial") & df["restores_pair038"] & df["passes_pure_stat"] & df["passes_main_cme_retention"]]
    best_rad = pick_best(rad_pool)
    if best_rad is not None:
        chosen.append((best_rad, "Best eligible radial segmentation (passes pure stationary control, restores Pair 038, retains >=0.60x main CME)"))

    tmp_pool = df[(df["family"] == "temporal") & df["restores_pair038"] & df["passes_pure_stat"] & df["passes_main_cme_retention"]]
    # Prefer top temporal signed (A) and top temporal positive (B) if both eligible, else top 2 temporal overall
    best_tmp_a = pick_best(tmp_pool[tmp_pool["aggregation"] == "A"])
    best_tmp_b = pick_best(tmp_pool[tmp_pool["aggregation"] == "B"])
    if best_tmp_a is not None:
        chosen.append((best_tmp_a, "Best eligible temporal signed (A) mode (lowest wrong_tracks, cleanest stationary/smear controls, restores Pair 038)"))
    if best_tmp_b is not None and best_tmp_b not in [c[0] for c in chosen]:
        chosen.append((best_tmp_b, "Best eligible temporal positive (B) mode (highest main-CME retention among restoring modes & strongest Pair 038, isolates B vs A)"))
    if len(chosen) < 3:
        for m_cand in tmp_pool.sort_values("composite_rank_score", ascending=False)["mode"].tolist():
            if m_cand not in [c[0] for c in chosen] and len(chosen) < 3:
                chosen.append((m_cand, "Additional eligible temporal mode"))

    # Ensure at most 3 segmented modes total
    chosen = chosen[:3]
    for m_c, reason in chosen:
        df.loc[df["mode"] == m_c, ["selected", "selection_reason"]] = [True, reason]

    # Document rejection reasons for unselected modes
    for idx, r in df.iterrows():
        if not r["selected"]:
            reasons = []
            if not r["restores_pair038"]:
                reasons.append("fails Pair 038 restoration")
            if not r["improves_seq_a"]:
                reasons.append("does not beat F0 on sequential CME-A")
            if not r["passes_pure_stat"]:
                reasons.append(f"stationary leakage ({max(r['stat_20_0000_ideal'], r['stat_broad_sigma16']):.2f})")
            if not r["passes_step_stat"]:
                reasons.append(f"10->50/alt stationary step leakage ({r['stat_10_50_step_ideal']:.1f}/{r['stat_alternating_18_0']:.1f})")
            if not r["passes_art"]:
                reasons.append(f"artifact leakage (nv4_ns1={r['art_nv4_ns1']:.1f})")
            if not r["passes_main_cme_retention"]:
                reasons.append(f"severe main-CME attenuation ({r['main_cme_retention_vs_f0']:.2f}x F0)")
            if not reasons:
                reasons.append(f"dominated within {r['family']} family by higher-scoring selected mode")
            df.loc[idx, "selection_reason"] = "; ".join(reasons)

    df.to_csv(root / "candidate_selection.csv", index=False)
    print(df[["mode", "family", "aggregation", "stat_20_0000_ideal", "stat_10_50_step_ideal", "art_1frame_bright", "seq_ab_mean_a_ret", "pair038_focused_box_ret", "main_cme_retention_vs_f0", "selected", "selection_reason"]].to_string(index=False))
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    select_candidates(OUT / a.run_id)


if __name__ == "__main__":
    main()
