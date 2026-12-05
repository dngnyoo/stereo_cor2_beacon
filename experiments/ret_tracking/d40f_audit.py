"""Cross-date & baseline comparison audits for RET-D40-F (vs F0, D40-E E3/E5, D40-D D2, D40-B S2)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d33_inputs import d29, records
from experiments.ret_tracking.d40b_audit import build_rois
from experiments.ret_tracking.d40b_pipeline import DAYS, OUT as D40B_OUT, load_inputs
from experiments.ret_tracking.d40d_pipeline import OUT as D40D_OUT
from experiments.ret_tracking.d40e_pipeline import OUT as D40E_OUT
from experiments.ret_tracking.d40f_pipeline import OUT
from experiments.ret_tracking.d40f_static import RESIDUAL_EPS
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

REF_ARCHIVES = {
    "D40E_E3": (D40E_OUT / "v01", "E3"),
    "D40E_E5": (D40E_OUT / "v01", "E5"),
    "D40D_D2": (D40D_OUT / "v01", "D2"),
    "D40B_S2_Local": (D40B_OUT / "v01", "S2"),
}


def audit_velocity_grids(root: Path) -> None:
    rows = [
        dict(stage="RET_evidence_D22_to_D40F", source="experiments/ret_tracking/run_d22_online_ret.py:VELOCITY",
             n_channels=len(VELOCITY), v_min_kms=float(VELOCITY[0]), v_max_kms=float(VELOCITY[-1]),
             dv_kms=float(VELOCITY[1] - VELOCITY[0]), note="Exact 100-channel grid used across D40-F evidence."),
        dict(stage="Global_tracking_ridge_D31", source="experiments/ret_tracking/d40f_pipeline.py:discovery(..., VELOCITY)",
             n_channels=len(VELOCITY), v_min_kms=float(VELOCITY[0]), v_max_kms=float(VELOCITY[-1]),
             dv_kms=float(VELOCITY[1] - VELOCITY[0]), note="Discovery scans outward VELOCITY plus 0 and -VELOCITY."),
        dict(stage="Persistent_model_refinement_D33_D34", source="experiments/ret_tracking/d40f_pipeline.py:Competition(..., VELOCITY)",
             n_channels=len(VELOCITY), v_min_kms=float(VELOCITY[0]), v_max_kms=float(VELOCITY[-1]),
             dv_kms=float(VELOCITY[1] - VELOCITY[0]), note="Persistent fixed_grid refinement uses identical 100-channel grid."),
    ]
    pd.DataFrame(rows).to_csv(root / "velocity_grid_audit.csv", index=False)


def _iter_mode_dirs(root: Path, day: str, sel_modes: list[str]):
    for m in sel_modes:
        yield m, root / day / m
    for label, (arc_root, sub_m) in REF_ARCHIVES.items():
        d = arc_root / day / sub_m
        if (d / "evidence.npz").is_file():
            yield label, d


def _load_mode_arrays(mdir: Path, pa: np.ndarray, pairs: np.ndarray, n_t: int):
    with np.load(mdir / "evidence.npz") as f:
        ev_raw = np.array(f["evidence"])
        pub = np.array(f["publication_valid"])
        y_sum = np.array(f["pa_time_sum"]) if "pa_time_sum" in f.files else np.where(pub.any(axis=2), np.where(pub, np.nan_to_num(ev_raw), 0.0).sum(axis=2), 0.0)
        nv = np.array(f["n_valid"]) if "n_valid" in f.files else np.zeros(ev_raw.shape, dtype=np.int16)
        ng = np.array(f["n_groups"]) if "n_groups" in f.files else np.ones(ev_raw.shape, dtype=np.int16)
        ns = np.array(f["n_singleton"]) if "n_singleton" in f.files else np.zeros(ev_raw.shape, dtype=np.int16)
    fits = records(mdir / "fits.jsonl.gz")
    decs = records(mdir / "decisions.jsonl.gz")
    life = pd.read_csv(mdir / "track_lifecycle.csv") if (mdir / "track_lifecycle.csv").is_file() else pd.DataFrame()
    return ev_raw, pub, y_sum, nv, ng, ns, fits, decs, life


def audit_focus_20101212(root: Path, sel_modes: list[str]) -> None:
    day = "20101212"
    inp = load_inputs(day)
    pa, rad, pairs, target = inp["pa"], inp["radius_px"], inp["pair"], (inp["subset"] == "EVALUATION")
    rois = build_rois(pa, rad)
    roi_keys = ("focused_box", "upper_left", "main_cme", "west_streamer_control", "south_quiet_control", "northwest_control")

    roi_rows = []
    gauss_rows = []
    smear_real_rows = []

    for label, mdir in _iter_mode_dirs(root, day, sel_modes):
        ev_raw, pub, y_sum, nv, ng, ns, fits, decs, life = _load_mode_arrays(mdir, pa, pairs, len(pairs))
        ev = np.where(pub, np.nan_to_num(ev_raw, nan=0.0), 0.0)

        # Pair 038..041 and Pair 033..049 ROI comparison + matched Q
        for pr in list(range(33, 50)):
            i = int(np.flatnonzero(pairs == pr)[0])
            fit = fits[i]
            pk = np.asarray(fit["parameters"], float).reshape(-1, 3)[np.asarray(fit["keep"], bool)]
            w, _, _ = partition(pk, float(fit["background"]), y_sum[i], pa)
            q_field = w[:, :, None] * ev[i]
            ids = np.asarray(decs[i]["ids"], dtype=int)

            # Find upper_left slot & main_cme slot
            ul_s, ul_q_best = -1, -1.0
            mc_s, mc_q_best = -1, -1.0
            for s in range(len(pk)):
                q_ul = float(q_field[s][rois["upper_left"]].sum())
                q_mc = float(q_field[s][rois["main_cme"]].sum())
                if q_ul > ul_q_best:
                    ul_q_best, ul_s = q_ul, s
                if q_mc > mc_q_best:
                    mc_q_best, mc_s = q_mc, s

            pos_m = pub[i] & (ev[i] > RESIDUAL_EPS)
            row_r = dict(
                mode=label,
                pair=pr,
                frame=i,
                total_ret=float(ev[i].sum()),
                single_sample_ret=float(ev[i][pub[i] & (nv[i] == 1)].sum()),
                singleton_pos_cells=int((pos_m & (ns[i] > 0)).sum()),
                k_components=len(pk),
                ul_owned_q=float(q_field[ul_s].sum()) if ul_s >= 0 else 0.0,
                ul_roi_q=float(ul_q_best) if ul_s >= 0 else 0.0,
                ul_fbox_q=float(q_field[ul_s][rois["focused_box"]].sum()) if ul_s >= 0 else 0.0,
                ul_cpa=float(pk[ul_s, 0]) if ul_s >= 0 else np.nan,
                ul_sigma=float(pk[ul_s, 1]) if ul_s >= 0 else np.nan,
                ul_track_id=int(ids[ul_s]) if ul_s >= 0 else 0,
                mc_owned_q=float(q_field[mc_s].sum()) if mc_s >= 0 else 0.0,
                mc_cpa=float(pk[mc_s, 0]) if mc_s >= 0 else np.nan,
                mc_sigma=float(pk[mc_s, 1]) if mc_s >= 0 else np.nan,
                mc_track_id=int(ids[mc_s]) if mc_s >= 0 else 0,
            )
            for rk in roi_keys:
                row_r[f"{rk}_ret"] = float(ev[i][rois[rk]].sum())
            roi_rows.append(row_r)

            if pr in (38, 39, 40, 41):
                for s, (cpa, sig, amp) in enumerate(pk):
                    gauss_rows.append(
                        dict(
                            date=day,
                            mode=label,
                            pair=pr,
                            frame=i,
                            k_total=len(pk),
                            slot=s,
                            cpa=float(cpa),
                            sigma=float(sig),
                            fwhm=float(min(360.0, 2.0 * np.sqrt(2.0 * np.log(2.0)) * sig)),
                            amplitude=float(amp),
                            fit_r=float(fit["r"]),
                            owned_q=float(q_field[s].sum()),
                            focused_box_q=float(q_field[s][rois["focused_box"]].sum()),
                            upper_left_q=float(q_field[s][rois["upper_left"]].sum()),
                            main_cme_q=float(q_field[s][rois["main_cme"]].sum()),
                            track_id=int(ids[s]),
                        )
                    )

        # Real-data radial smear / extension metric outside main CME cores on target frames
        t_idx = np.flatnonzero(target & inp["accepted"])
        ev_t = ev[t_idx]
        pub_t = pub[t_idx]
        nv_t = nv[t_idx]
        ns_t = ns[t_idx]
        ctrl_mask = rois["west_streamer_control"] | rois["south_quiet_control"] | rois["northwest_control"]
        outer_band = np.broadcast_to(rad[None, :] >= 90.0, ctrl_mask.shape)
        smear_real_rows.append(
            dict(
                date=day,
                name="real_20101212_target",
                kind="real_20101212",
                estimator=label,
                total_ret=float(ev_t.sum()),
                outer_r90_ret=float(ev_t[:, outer_band].sum()),
                outer_r90_ctrl_ret=float(ev_t[:, outer_band & ctrl_mask].sum()),
                stationary_leakage=float(ev_t[:, ctrl_mask].sum()),
                single_sample_ret=float(ev_t[pub_t & (nv_t == 1)].sum()),
                singleton_pos_cells=int(((ev_t > RESIDUAL_EPS) & pub_t & (ns_t > 0)).sum()),
            )
        )

    pd.DataFrame(roi_rows).to_csv(root / "roi_evidence_comparison.csv", index=False)
    pd.DataFrame(gauss_rows).to_csv(root / "gaussian_comparison.csv", index=False)

    # Append real 20101212 smear rows cleanly or save separate + merged if radial_smear_audit.csv already exists from Stage 1
    smear_path = root / "radial_smear_audit.csv"
    if smear_path.is_file():
        df_s = pd.read_csv(smear_path)
        df_s = df_s[df_s["kind"] != "real_20101212"]
        pd.concat([df_s, pd.DataFrame(smear_real_rows)], ignore_index=True).to_csv(smear_path, index=False)
    else:
        pd.DataFrame(smear_real_rows).to_csv(smear_path, index=False)


def audit_global_all_dates(root: Path, sel_modes: list[str]) -> None:
    real_rows = []
    for day in DAYS:
        inp = load_inputs(day)
        pa, rad, pairs, accepted, target, first = inp["pa"], inp["radius_px"], inp["pair"], inp["accepted"], (inp["subset"] == "EVALUATION"), inp["first"]
        rois = build_rois(pa, rad)
        ctrl_mask = (rois["west_streamer_control"] | rois["south_quiet_control"] | rois["northwest_control"]) if day == "20101212" else np.zeros((360, len(rad)), dtype=bool)
        if day != "20101212":
            # Quiet/stationary sectors known outside active CME wedges
            ctrl_mask[(pa >= 250.0) & (pa <= 290.0), :] = True

        for label, mdir in _iter_mode_dirs(root, day, sel_modes):
            ev_raw, pub, y_sum, nv, ng, ns, fits, decs, life = _load_mode_arrays(mdir, pa, pairs, len(pairs))
            ev = np.where(pub, np.nan_to_num(ev_raw, nan=0.0), 0.0)
            frame_df = pd.read_csv(mdir / "frames.csv") if (mdir / "frames.csv").is_file() else pd.DataFrame()
            fit_df = pd.read_csv(mdir / "fitting_summary.csv") if (mdir / "fitting_summary.csv").is_file() else pd.DataFrame()

            for scope, smask in (("all_valid", accepted), ("target_day", accepted & target)):
                idx = np.flatnonzero(smask)
                ev_s, pub_s, nv_s, ns_s = ev[idx], pub[idx], nv[idx], ns[idx]
                pos_s = pub_s & (ev_s > RESIDUAL_EPS)
                sub_f = frame_df[frame_df["frame"].isin(idx)] if len(frame_df) else pd.DataFrame()
                sub_fit = fit_df[fit_df["frame"].isin(idx) & (fit_df["slot"] >= 0)] if len(fit_df) else pd.DataFrame()
                sub_l = life[life["frame"].isin(idx)] if len(life) else pd.DataFrame()
                conf_tracks = sub_l[sub_l["track"] > 0]["track"].nunique() if len(sub_l) else 0
                tot_pos = float(ev_s.sum())

                # Track metrics from frame-level transitions
                births = int(sub_f["birth"].sum()) if "birth" in sub_f else 0
                conts = int(sub_f["continuation"].sum()) if "continuation" in sub_f else 0
                exps = int(sub_f["expired"].sum()) if "expired" in sub_f else 0
                ambigs = int(sub_f["ambiguous"].sum()) if "ambiguous" in sub_f else 0
                row = dict(
                    date=day,
                    mode=label,
                    scope=scope,
                    frames=int(len(idx)),
                    total_ret=tot_pos,
                    mean_ret_per_frame=float(tot_pos / max(len(idx), 1)),
                    positive_cells=int(pos_s.sum()),
                    single_sample_ret=float(ev_s[pub_s & (nv_s == 1)].sum()),
                    single_sample_frac=float(ev_s[pub_s & (nv_s == 1)].sum() / max(tot_pos, 1e-12)),
                    two_sample_ret=float(ev_s[pub_s & (nv_s == 2)].sum()),
                    three_plus_ret=float(ev_s[pub_s & (nv_s >= 3)].sum()),
                    singleton_pos_cells=int((pos_s & (ns_s > 0)).sum()),
                    stationary_ctrl_ret=float(ev_s[:, ctrl_mask].sum()),
                    mean_gaussian_k=float(len(sub_fit) / max(len(idx), 1)) if len(fit_df) else np.nan,
                    mean_gaussian_sigma=float(sub_fit["sigma"].mean()) if len(sub_fit) else np.nan,
                    mean_owned_q=float(sub_fit["owned_q"].mean()) if len(sub_fit) else np.nan,
                    confirmed_tracks=int(conf_tracks),
                    births=births,
                    continuations=conts,
                    ambiguous=ambigs,
                    expired=exps,
                    cont_over_birth=float(conts / max(births, 1)),
                )
                if day == "20101212":
                    row["focused_box_ret"] = float(ev_s[:, rois["focused_box"]].sum())
                    row["upper_left_ret"] = float(ev_s[:, rois["upper_left"]].sum())
                    row["main_cme_ret"] = float(ev_s[:, rois["main_cme"]].sum())
                    row["west_ctrl_ret"] = float(ev_s[:, rois["west_streamer_control"]].sum())
                    row["south_ctrl_ret"] = float(ev_s[:, rois["south_quiet_control"]].sum())
                    row["nw_ctrl_ret"] = float(ev_s[:, rois["northwest_control"]].sum())
                real_rows.append(row)

    pd.DataFrame(real_rows).to_csv(root / "real_data_metrics.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    p.add_argument("--modes", nargs="+", default=None)
    a = p.parse_args()
    root = OUT / a.run_id
    if a.modes is not None:
        sel_modes = list(a.modes)
    else:
        cfg = json.loads((root / "experiment_config.json").read_text())
        sel_modes = list(cfg["selected_modes"])
    t0 = perf_counter()
    audit_velocity_grids(root)
    audit_focus_20101212(root, sel_modes)
    audit_global_all_dates(root, sel_modes)
    print(f"[audit] completed in {perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
