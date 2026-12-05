"""Stage 1 diagnostic & focused evaluation for RET-D40-F (all 15 primary modes + structural audits)."""
from __future__ import annotations

import argparse
import os
import pickle
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d32_initial import fit_row
from experiments.ret_tracking.d40b_audit import build_rois
from experiments.ret_tracking.d40b_pipeline import RESULTS_DIR, _replay_tracker, load_inputs
from experiments.ret_tracking.d40f_static import (
    PRIMARY_MODES,
    RESIDUAL_EPS,
    assign_radial_interval,
    compute_d40f_modes_at_t,
    decompose_trajectory_segments,
    make_radial_edges,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

OUT = RESULTS_DIR / "ret_d40f_segmented_maximum_static"
CACHE_DIR = Path("/home/aababc/stereo_cor2_ret/.d40f_tmp_cache/stage1_20101212")

# Worker-local shared input cache to avoid pickling polar cubes per task
_G_INP: dict | None = None


def _init_worker(inp_dict: dict) -> None:
    global _G_INP
    _G_INP = inp_dict


def _compute_frame_worker(t_idx: int) -> dict:
    assert _G_INP is not None
    cfile = CACHE_DIR / f"f{t_idx:03d}.pkl"
    if cfile.is_file():
        with cfile.open("rb") as f:
            return pickle.load(f)
    p = _G_INP["polar"][0]
    val = _G_INP["polar_valid"]
    rad = _G_INP["radius_px"]
    ts = _G_INP["ts"]
    rsun = float(_G_INP["rsun"])
    first = _G_INP["first"]
    win, _ = get_trailing_window_indices(ts, t_idx, 6.0)
    res = compute_d40f_modes_at_t(
        p, val, rad, ts, t_idx, win, VELOCITY, rsun, bool(first[t_idx]), modes=PRIMARY_MODES
    )
    compact = dict(
        t_idx=int(t_idx),
        pair=int(_G_INP["pair"][t_idx]),
        timing=res["timing"],
        modes={
            m: {
                "valid": res["modes"][m]["valid"],
                "evidence": res["modes"][m]["evidence"],
                "velocity": res["modes"][m]["velocity"],
                "vel_idx": res["modes"][m]["vel_idx"],
                "n_valid": res["modes"][m]["n_valid"],
                "n_groups": res["modes"][m]["n_groups"],
                "n_singleton": res["modes"][m]["n_singleton"],
            }
            for m in PRIMARY_MODES
        },
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cfile.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(compact, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, cfile)
    return compact


def run_pair038_decomposition_and_velocity(root: Path, inp: dict) -> None:
    """Produce segment_partition_audit.csv, segment_score_decomposition.csv, pair038_velocity_audit.csv, and Viz arrays."""
    p, val, rad, ts, pairs = inp["polar"][0], inp["polar_valid"], inp["radius_px"], inp["ts"], inp["pair"]
    rsun = float(inp["rsun"])
    pa = inp["pa"]
    i38 = int(np.flatnonzero(pairs == 38)[0])
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)
    is_first = bool(inp["first"][i38])

    r47 = int(np.argmin(np.abs(rad - 47.125)))
    r52 = int(np.argmin(np.abs(rad - 52.0)))
    r44 = int(np.argmin(np.abs(rad - 44.0)))

    # 1 & 2. Segment partition & score decomposition across representative cells + velocities
    focus_specs = [
        ("pair038_motivating_pa51_r47_v300", 51, r47, 300.0),
        ("pair038_motivating_pa51_r47_v200", 51, r47, 200.0),
        ("pair038_motivating_pa51_r47_v500", 51, r47, 500.0),
        ("pair038_motivating_pa51_r47_v800", 51, r47, 800.0),
        ("pair038_motivating_pa51_r47_v1200", 51, r47, 1200.0),
        ("pair038_outer_edge_pa48_r52_v300", 48, r52, 300.0),
        ("pair038_stationary_ctrl_pa265_r44_v300", 265, r44, 300.0),
    ]
    part_rows = []
    decomp_rows = []
    for label, pa_i, r_i, v_kms in focus_specs:
        for m in PRIMARY_MODES:
            dec = decompose_trajectory_segments(p, val, rad, ts, i38, win38, pa_i, r_i, v_kms, rsun, is_first, m)
            part_rows.append(
                dict(
                    cell_label=label,
                    pair=38,
                    pa=float(pa[pa_i]),
                    radius_px=float(rad[r_i]),
                    velocity_kms=float(v_kms),
                    mode=m,
                    valid=bool(dec["valid"]),
                    n_valid=int(dec["n_valid"]),
                    n_eff=float(dec["D"] ** 2),
                    denom=float(dec["D"]),
                    n_groups=int(len(dec["segments"])),
                    n_singleton=int(sum(1 for s in dec["segments"] if s["n_samples"] == 1)),
                    O_full=float(dec["O_full"]),
                    M_sum_norm=float(dec["M_sum_norm"]),
                    S_A=float(dec["S_A"]),
                    S_B=float(dec["S_B"]),
                )
            )
            if label == "pair038_motivating_pa51_r47_v300" or (label != "pair038_motivating_pa51_r47_v300" and m in ("F0", "F2-B", "F3-B", "F5-B", "F6-B")):
                for seg in dec["segments"]:
                    decomp_rows.append(
                        dict(
                            cell_label=label,
                            pair=38,
                            pa=float(pa[pa_i]),
                            radius_px=float(rad[r_i]),
                            velocity_kms=float(v_kms),
                            mode=m,
                            group_k=int(seg["group_k"]),
                            frame_indices=",".join(str(x) for x in seg["frame_indices"]),
                            pair_ids=",".join(str(int(pairs[x])) for x in seg["frame_indices"]),
                            radii_px=",".join(f"{x:.3f}" for x in seg["radii_px"]),
                            n_samples=int(seg["n_samples"]),
                            domain_lo_px=float(seg["domain_lo_px"]),
                            domain_hi_px=float(seg["domain_hi_px"]),
                            U_k=float(seg["U_k"]),
                            M_k=float(seg["M_k"]),
                            selected_rho_px=float(seg["selected_rho_px"]),
                            d_k=float(seg["d_k"]),
                            d_k_pos=float(seg["d_k_pos"]),
                            norm_d_k=float(seg["norm_d_k"]),
                            norm_d_k_pos=float(seg["norm_d_k_pos"]),
                            is_current=bool(seg["is_current"]),
                            O_full=float(dec["O_full"]),
                            S_A=float(dec["S_A"]),
                            S_B=float(dec["S_B"]),
                        )
                    )
    pd.DataFrame(part_rows).to_csv(root / "segment_partition_audit.csv", index=False)
    pd.DataFrame(decomp_rows).to_csv(root / "segment_score_decomposition.csv", index=False)

    # 3. 100-velocity audit on the 3 diagnostic cells across all 15 modes
    vel_cells = [
        ("pair038_motivating_pa51_r47", 51, r47),
        ("pair038_outer_edge_pa48_r52", 48, r52),
        ("pair038_stationary_ctrl_pa265_r44", 265, r44),
    ]
    vel_rows = []
    viz_arrays = {}
    res38 = compute_d40f_modes_at_t(p, val, rad, ts, i38, win38, VELOCITY, rsun, is_first, modes=PRIMARY_MODES)
    for clabel, pa_i, r_i in vel_cells:
        outward_vec = np.zeros(len(VELOCITY), dtype=np.float32)
        static_mat = np.zeros((len(PRIMARY_MODES), len(VELOCITY)), dtype=np.float32)
        signed_mat = np.zeros((len(PRIMARY_MODES), len(VELOCITY)), dtype=np.float32)
        for mi, m in enumerate(PRIMARY_MODES):
            best_v_m = float(res38["modes"][m]["velocity"][pa_i, r_i]) if res38["modes"][m]["valid"][pa_i, r_i] else np.nan
            for vi, vk in enumerate(VELOCITY):
                dec = decompose_trajectory_segments(p, val, rad, ts, i38, win38, pa_i, r_i, float(vk), rsun, is_first, m)
                agg_key = "S_B" if m.endswith("-B") else "S_A"
                if mi == 0:
                    outward_vec[vi] = dec["O_full"]
                static_mat[mi, vi] = dec["M_sum_norm"]
                signed_mat[mi, vi] = dec[agg_key]
                cur_signed = sum(s["norm_d_k"] for s in dec["segments"] if s["is_current"])
                hist_pos = sum(s["norm_d_k_pos"] for s in dec["segments"] if not s["is_current"])
                vel_rows.append(
                    dict(
                        cell_label=clabel,
                        pa=float(pa[pa_i]),
                        radius_px=float(rad[r_i]),
                        mode=m,
                        v_idx=int(vi),
                        v_kms=float(vk),
                        valid=bool(dec["valid"]),
                        n_valid=int(dec["n_valid"]),
                        n_groups=int(len(dec["segments"])),
                        n_singleton=int(sum(1 for s in dec["segments"] if s["n_samples"] == 1)),
                        outward=float(dec["O_full"]),
                        static=float(dec["M_sum_norm"]),
                        signed_score=float(dec[agg_key]),
                        S_A=float(dec["S_A"]),
                        S_B=float(dec["S_B"]),
                        cur_group_signed=float(cur_signed),
                        hist_pos_signed=float(hist_pos),
                        is_selected=bool(np.isfinite(best_v_m) and abs(float(vk) - best_v_m) < 1e-3),
                    )
                )
        viz_arrays[f"{clabel}_outward"] = outward_vec
        viz_arrays[f"{clabel}_static"] = static_mat
        viz_arrays[f"{clabel}_signed"] = signed_mat
    pd.DataFrame(vel_rows).to_csv(root / "pair038_velocity_audit.csv", index=False)

    # Save exact Pair 038 trajectory visualization arrays (panel 1 polar profile + sample coordinates)
    dec_f5_best = decompose_trajectory_segments(p, val, rad, ts, i38, win38, 51, r47, 300.0, rsun, is_first, "F5-B")
    dec_f3_best = decompose_trajectory_segments(p, val, rad, ts, i38, win38, 51, r47, 300.0, rsun, is_first, "F3-B")
    viz_arrays["rad"] = rad
    viz_arrays["velocity"] = VELOCITY
    viz_arrays["modes"] = np.array(PRIMARY_MODES)
    viz_arrays["win38_idx"] = np.asarray(win38, dtype=np.int32)
    viz_arrays["win38_pairs"] = pairs[win38].astype(np.int32)
    viz_arrays["pa51_profiles"] = p[win38, :, 51].astype(np.float32)
    viz_arrays["pa51_valid"] = val[win38, :, 51].astype(np.uint8)
    viz_arrays["pa51_r47_v300_frames"] = np.asarray([x for s in dec_f5_best["segments"] for x in s["frame_indices"]], dtype=np.int32)
    viz_arrays["pa51_r47_v300_radii"] = np.asarray([r for s in dec_f5_best["segments"] for r in s["radii_px"]], dtype=np.float32)
    viz_arrays["pa51_r47_f3_edges"] = make_radial_edges(rad, 5)
    fig_dir = root / "20101212" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fig_dir / "pair038_viz_arrays.npz", **viz_arrays)


def run_singleton_and_boundary_audits(root: Path, inp: dict) -> None:
    """Produce singleton_group_audit.csv and partition_boundary_sensitivity.csv on 20101212 Pairs 038..041."""
    p, val, rad, ts, pairs = inp["polar"][0], inp["polar_valid"], inp["radius_px"], inp["ts"], inp["pair"]
    rsun = float(inp["rsun"])
    rois = build_rois(inp["pa"], rad)
    fbox = rois["focused_box"]
    west = rois["west_streamer_control"]
    south = rois["south_quiet_control"]

    radial_modes = ("F1-A", "F1-B", "F2-A", "F2-B", "F3-A", "F3-B", "F4-A", "F4-B")
    domain_labels = {0: "native_interval", 1: "native_plus_samples", 2: "traj_span"}

    sing_rows = []
    bound_rows = []
    for pair in (38, 39, 40, 41):
        i = int(np.flatnonzero(pairs == pair)[0])
        win, _ = get_trailing_window_indices(ts, i, 6.0)
        is_first = bool(inp["first"][i])

        # Singleton domain sensitivity
        dom_res = {
            d_id: compute_d40f_modes_at_t(
                p, val, rad, ts, i, win, VELOCITY, rsun, is_first, modes=radial_modes, radial_domain_mode=d_id
            )
            for d_id in (0, 1, 2)
        }
        for m in radial_modes:
            ev0 = np.where(dom_res[0]["modes"][m]["valid"], dom_res[0]["modes"][m]["evidence"], 0.0)
            for d_id in (0, 1, 2):
                mm = dom_res[d_id]["modes"][m]
                pub = mm["valid"]
                ev = np.where(pub, mm["evidence"], 0.0)
                ng = mm["n_groups"]
                ns = mm["n_singleton"]
                pos_m = pub & (ev > RESIDUAL_EPS)
                has_sing = pub & (ns > 0)
                all_sing = pub & (ns == ng) & (ng > 0)
                sing_rows.append(
                    dict(
                        pair=pair,
                        mode=m,
                        domain_mode=domain_labels[d_id],
                        pos_cells=int(pos_m.sum()),
                        pos_with_singleton_cells=int((pos_m & has_sing).sum()),
                        pos_all_singleton_cells=int((pos_m & all_sing).sum()),
                        total_ret=float(ev.sum()),
                        focused_box_ret=float(ev[fbox].sum()),
                        stationary_ctrl_ret=float(ev[west].sum() + ev[south].sum()),
                        mean_abs_diff_vs_native=float(np.mean(np.abs(ev[pub] - ev0[pub]))) if pub.any() else 0.0,
                        max_abs_diff_vs_native=float(np.max(np.abs(ev[pub] - ev0[pub]))) if pub.any() else 0.0,
                    )
                )

        # Boundary / grouping / normalization variants
        variant_specs = [
            ("radial_offset_0.0", ("F1-B", "F2-B", "F3-B", "F4-B"), dict(radial_offset_frac=0.0)),
            ("radial_offset_0.5", ("F1-B", "F2-B", "F3-B", "F4-B"), dict(radial_offset_frac=0.5)),
            ("temporal_backward", ("F5-B", "F6-B", "F7-B"), dict(temporal_backward=True)),
            ("temporal_oldest_first", ("F5-B", "F6-B", "F7-B"), dict(temporal_backward=False)),
            ("temporal_disjoint_pairs", ("F5-B",), dict(overlapping_pairs=False)),
            ("temporal_overlapping_pairs", ("F5-B",), dict(overlapping_pairs=True)),
            ("norm_shared_full_D", ("F2-B", "F3-B", "F5-B", "F6-B"), dict(per_segment_norm=False)),
            ("norm_per_segment_Dk", ("F2-B", "F3-B", "F5-B", "F6-B"), dict(per_segment_norm=True)),
        ]
        for vlabel, vmodes, kw in variant_specs:
            vr = compute_d40f_modes_at_t(p, val, rad, ts, i, win, VELOCITY, rsun, is_first, modes=vmodes, **kw)
            for m in vmodes:
                mm = vr["modes"][m]
                pub = mm["valid"]
                ev = np.where(pub, mm["evidence"], 0.0)
                bound_rows.append(
                    dict(
                        pair=pair,
                        variant=vlabel,
                        mode=m,
                        total_ret=float(ev.sum()),
                        focused_box_ret=float(ev[fbox].sum()),
                        upper_left_ret=float(ev[rois["upper_left"]].sum()),
                        main_cme_ret=float(ev[rois["main_cme"]].sum()),
                        stationary_ctrl_ret=float(ev[west].sum() + ev[south].sum()),
                        pos_cells=int((pub & (ev > RESIDUAL_EPS)).sum()),
                        single_sample_ret=float(ev[pub & (mm["n_valid"] == 1)].sum()),
                    )
                )

    pd.DataFrame(sing_rows).to_csv(root / "singleton_group_audit.csv", index=False)
    pd.DataFrame(bound_rows).to_csv(root / "partition_boundary_sensitivity.csv", index=False)


def run_focused_real_20101212(root: Path, inp: dict, workers: int) -> None:
    """Compute Frames 0..49 with full causal warm-up for all 15 primary modes and evaluate Pairs 033..049."""
    p = inp["polar"][0]
    rad = inp["radius_px"]
    pa = inp["pa"]
    pairs = inp["pair"]
    utc = inp["timestamp_ns"]
    rsun = float(inp["rsun"])
    accepted = inp["accepted"]
    rois = build_rois(pa, rad)

    # Prefix end = Pair 049 (frame index ~48/49)
    i49 = int(np.flatnonzero(pairs == 49)[0])
    n_pref = i49 + 1
    eval_lo = 33
    eval_hi = 49

    t0 = perf_counter()
    frames_out = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(inp,)) as ex:
            for item in ex.map(_compute_frame_worker, range(n_pref)):
                frames_out.append(item)
    else:
        _init_worker(inp)
        for t in range(n_pref):
            frames_out.append(_compute_frame_worker(t))
    t_ev = perf_counter() - t0
    print(f"[stage1 focused_20101212] computed {n_pref} frames x 15 modes in {t_ev:.1f}s (workers={workers})", flush=True)

    f_rows = []
    for m in PRIMARY_MODES:
        frames_list = []
        avail = np.zeros(n_pref, dtype=bool)
        fit_cache = []
        for t in range(n_pref):
            mm = frames_out[t]["modes"][m]
            pub = mm["valid"]
            ev = np.where(pub, np.nan_to_num(mm["evidence"], nan=0.0), 0.0)
            y = np.where(pub.any(axis=1), ev.sum(axis=1), 0.0)
            fit = fit_row(y, pa, cut=100)
            pk = np.asarray(fit["parameters"], float).reshape(-1, 3)[np.asarray(fit["keep"], bool)]
            w, _, _ = partition(pk, float(fit["background"]), y, pa)
            q_field = w[:, :, None] * ev
            frames_list.append(Frame(t, int(utc[t]), pk, q_field, pub))
            avail[t] = bool(accepted[t] and pub.any())
            fit_cache.append((ev, pub, mm, pk, q_field))

        decisions, _ = _replay_tracker(frames_list, avail, pa, rad, rsun)
        ul_tids = []
        for t in range(n_pref):
            pr = int(pairs[t])
            if not (eval_lo <= pr <= eval_hi):
                continue
            ev, pub, mm, pk, q_field = fit_cache[t]
            dec = decisions[t]
            ids = np.asarray(dec["ids"], dtype=int)
            # Find slot matching PA=20..80 (upper_left) with max Q
            ul_mask = (pa[:, None] >= 20.0) & (pa[:, None] <= 80.0)
            best_slot = -1
            best_q = -1.0
            for s in range(len(pk)):
                qs_ul = float(q_field[s][rois["upper_left"]].sum())
                if qs_ul > best_q:
                    best_q = qs_ul
                    best_slot = s
            ul_cpa = float(pk[best_slot, 0]) if best_slot >= 0 else np.nan
            ul_sig = float(pk[best_slot, 1]) if best_slot >= 0 else np.nan
            ul_q = float(q_field[best_slot].sum()) if best_slot >= 0 else 0.0
            ul_tid = int(ids[best_slot]) if best_slot >= 0 else 0
            ul_state = ""
            for o in dec["objects"]:
                if int(o["component"]) == best_slot:
                    ul_state = str(o["state"])
                    break
            if 38 <= pr <= 41 and ul_tid > 0:
                ul_tids.append(ul_tid)

            r47 = int(np.argmin(np.abs(rad - 47.125)))
            f_rows.append(
                dict(
                    mode=m,
                    pair=pr,
                    frame=t,
                    total_ret=float(ev.sum()),
                    focused_box_ret=float(ev[rois["focused_box"]].sum()),
                    upper_left_ret=float(ev[rois["upper_left"]].sum()),
                    main_cme_ret=float(ev[rois["main_cme"]].sum()),
                    west_ctrl_ret=float(ev[rois["west_streamer_control"]].sum()),
                    south_ctrl_ret=float(ev[rois["south_quiet_control"]].sum()),
                    nw_ctrl_ret=float(ev[rois["northwest_control"]].sum()),
                    single_sample_ret=float(ev[pub & (mm["n_valid"] == 1)].sum()),
                    singleton_pos_cells=int((pub & (ev > RESIDUAL_EPS) & (mm["n_singleton"] > 0)).sum()),
                    k_components=len(pk),
                    ul_slot=best_slot,
                    ul_cpa=ul_cpa,
                    ul_sigma=ul_sig,
                    ul_owned_q=ul_q,
                    ul_track_id=ul_tid,
                    ul_track_state=ul_state,
                    ul_38_41_unique_tids=-1,  # backfilled below
                    pa51_r47_ev=float(ev[51, r47]),
                    pa51_r47_vel=float(mm["velocity"][51, r47]) if pub[51, r47] else np.nan,
                )
            )
        uniq_tid = len(set(ul_tids))
        for r in f_rows:
            if r["mode"] == m:
                r["ul_38_41_unique_tids"] = uniq_tid
                r["ul_38_41_continuous"] = int(len(ul_tids) == 4 and uniq_tid == 1)

    pd.DataFrame(f_rows).to_csv(root / "focused_real_20101212.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    t0 = perf_counter()
    root = OUT / a.run_id
    root.mkdir(parents=True, exist_ok=True)
    inp = load_inputs("20101212")

    run_pair038_decomposition_and_velocity(root, inp)
    print("[stage1] wrote Pair 038 decomposition, velocity audit, and viz arrays", flush=True)
    run_singleton_and_boundary_audits(root, inp)
    print("[stage1] wrote singleton & boundary sensitivity audits", flush=True)
    run_focused_real_20101212(root, inp, a.workers)
    print(f"[stage1] complete in {perf_counter() - t0:.1f}s, peak_rss_kb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}", flush=True)


if __name__ == "__main__":
    main()
