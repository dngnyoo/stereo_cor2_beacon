"""Replay frozen D1-F1/D2 and produce track-level ownership for I0–I3."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.ndimage import label

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d2_continuous_localization import extract_cme_candidates_at_t
from experiments.ret_tracking.d2_continuous_tracker import D2ContinuousTracker
from experiments.ret_tracking.d2i_absolute_evidence_ownership import allocate, fit_components
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling, assign, footprint_geometry, patch_scores
from experiments.ret_tracking.run_d2g_real_data_diagnostic import V_GRID_KMS, load_st0_volume
from experiments.ret_tracking.run_d2h_real_data_diagnostic import DETECTION

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/ret_tracking/results/ret_d2i_patch_ownership"
METHODS = ("I0", "I1", "I2", "I3")
DIAGNOSTICS = {"20101212": [34, 36, 42, 44, 48], "20240503": [17, 34, 90],
               "20240510": [125, 132, 134, 137]}


def observed_owners(tracker, candidates, frame_index):
    """D2 stores the exact candidate PA array on the matched or newly born track."""
    observed = {tid: tr.history[-1] for tid, tr in tracker.all_tracks.items()
                if tr.history[-1].t_idx == frame_index}
    identities = {id(tracker.all_tracks[tid].pa_dist): tid for tid, rec in observed.items()
                  if rec.is_observed}
    track_ids = np.array([identities[id(c.pa_dist)] for c in candidates], dtype=np.int32)
    assert len(set(track_ids)) == len(candidates) == len(identities)
    return track_ids, observed


def iou(left, right):
    union = np.count_nonzero(left | right)
    return np.count_nonzero(left & right) / union if union else np.nan


def compare(masks, previous, meta, active, track_ids, frame_comparisons, track_comparisons):
    for a, b in combinations(METHODS, 2):
        left, right = masks[a], masks[b]
        either = (left > 0) | (right > 0)
        both = (left > 0) & (right > 0)
        frame_comparisons.append(dict(**meta, left=a, right=b,
                                      active_agreement=np.mean((left == right)[active])
                                      if active.any() else np.nan,
                                      assigned_union_agreement=np.mean((left == right)[either])
                                      if either.any() else np.nan,
                                      gained=int(np.sum((left == 0) & (right > 0))),
                                      lost=int(np.sum((left > 0) & (right == 0))),
                                      reassigned=int(np.sum(both & (left != right)))))
        for tid in track_ids:
            track_comparisons.append(dict(**meta, left=a, right=b, track_id=tid,
                                          mask_iou=iou(left == tid, right == tid)))
    for method in METHODS:
        if previous is not None:
            for tid in set(np.unique(masks[method])) | set(np.unique(previous[method])):
                if tid > 0:
                    track_comparisons.append(dict(**meta, left=method, right=method, track_id=tid,
                                                  mask_iou=iou(previous[method] == tid, masks[method] == tid)))


def run(day, out):
    start = perf_counter()
    for folder in ("tables", "arrays", "animations", "diagnostics", "synthetic", "logs"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    d = load_live_tracking_input(ROOT / DETECTION[day])
    v = load_st0_volume(day)
    radius, ts, rsun = v["r_px"], v["ts_unix_utc"], v["rsun_px"]
    sampler = PatchSampling((256, 256), d.geometry.sx, d.geometry.sy, radius)
    tracker = D2ContinuousTracker(rsun_px=rsun)
    n = len(d.frame_cache)
    assert n == len(ts)
    masks = {m: np.zeros((n, 64, 64), dtype=np.int32) for m in METHODS}
    display = np.zeros((n, 5, 360, len(radius)), dtype=np.float32)
    valid_frames = np.zeros((n, 360, len(radius)), dtype=bool)
    focus_tracks = np.zeros(n, dtype=np.int32)
    frames, tracks, patch_rows, fits, comparisons, track_ious, roi_changes = ([] for _ in range(7))
    previous = None
    for i, frame in enumerate(d.frame_cache):
        begin = perf_counter()
        pair = int(frame["pair_idx"])
        stamp = v["ts_str"][i]
        assert pd.Timestamp(frame["timestamp"]) == pd.Timestamp(stamp)
        active = d.patch_activation_grid4[i]
        rows, cols = np.where(active)
        meta = dict(pair=pair, timestamp=stamp, subset=d.manifest_df.iloc[i]["warmup_or_eval"],
                    observation_status=frame["observation_status"], frame=i)
        win, _ = get_trailing_window_indices(ts, i, win_hours=6.0)
        vols = compute_d1f_volumes_at_t(v["vol_ev"], v["vol_val"], radius, ts, i, win,
                                        V_GRID_KMS, rsun, tau_hours=3.0)
        candidates, proj = extract_cme_candidates_at_t(
            vols["d_neff"], vols["n_valid"], vols["current_ev"], vols["current_val"],
            V_GRID_KMS, radius, i, stamp, n_eff_vol=vols["n_eff"])
        tracker.step(i, pair, stamp, float(ts[i]), candidates, vols["current_ev"], vols["current_val"], radius)
        tids, records = observed_owners(tracker, candidates, i)
        upstream_sec = perf_counter() - begin
        projection = proj["p_d_pos"]
        valid = np.isfinite(projection)
        obs = np.where(valid, projection, 0).astype(float)
        del proj, vols
        models, roi, params, fit_log = fit_components(obs, valid, radius, candidates)
        fit_sec = sum(row["fit_seconds"] for row in fit_log)
        for group in fit_log:
            for k in group["indices"]:
                fits.append(dict(**meta, candidate=candidates[k].cand_id, track_id=tids[k],
                                 seed_pa=candidates[k].peak_pa, seed_r_px=candidates[k].peak_r_px,
                                 params=json.dumps(params[k].tolist()), **group))
        fixed = np.asarray([c.resp_pa_r for c in candidates], dtype=float).reshape(models.shape)
        fixed = np.where(valid, fixed, 0)
        abs_maps, abs_res = allocate(obs, models, valid)
        norm_maps, norm_res = allocate(obs, models, valid, normalized=True)
        np.testing.assert_allclose(abs_maps.sum(axis=0) + abs_res, obs, rtol=1e-13, atol=1e-13)
        assert np.all(abs_maps <= models + 1e-13)
        valid_frames[i] = valid
        best = int(abs_maps.sum(axis=(1, 2)).argmax()) if candidates else None
        if best is not None:
            focus_tracks[i] = tids[best]
        display[i] = [obs, models.sum(axis=0), obs - abs_res, abs_res,
                      abs_maps[best] if best is not None else np.zeros_like(obs)]
        support = sampler.support(valid, frame["val"])
        current = {}
        for method, values, residual in [
            ("I0", fixed, np.maximum(obs - fixed.sum(axis=0), 0)),
            ("I1", norm_maps, norm_res), ("I2", abs_maps, abs_res), ("I3", abs_maps, abs_res),
        ]:
            method_start = perf_counter()
            cart = sampler.sample(np.concatenate([values, residual[None]]))
            scores, count = patch_scores(cart, support, rows, cols)
            owner, status, winner, runner = assign(scores[:-1], scores[-1], count, tids, method == "I3")
            mask = masks[method][i]
            mask[rows, cols] = owner
            current[method] = mask
            ids = json.dumps([c.cand_id for c in candidates])
            track_ids = json.dumps(tids.tolist())
            for j, (y, x) in enumerate(zip(rows, cols)):
                patch_rows.append(dict(**meta, method=method, patch_id=int(y*64+x), patch_row=y, patch_col=x,
                                       detection_component=d.raw_component_labels[i, y, x],
                                       x_px=float(d.geometry.patch_x[y, x]), y_px=float(d.geometry.patch_y[y, x]),
                                       pa_deg=float(d.geometry.patch_pa[y, x]), r_px=float(d.geometry.patch_rad[y, x]),
                                       candidate_ids=ids, track_ids=track_ids, valid_count=count[j],
                                       candidate_scores=json.dumps(scores[:-1, j].tolist()), residual_score=scores[-1, j],
                                       winning_score=winner[j], runner_up_score=runner[j], margin=winner[j]-runner[j],
                                       status=status[j], owner=owner[j]))
            for tid, record in records.items():
                own = mask == tid
                n_patches = int(own.sum())
                geometry = footprint_geometry(mask, support, sampler, tid)
                k = np.flatnonzero(tids == tid)
                mass = float(values[k[0]].sum()) if len(k) else 0.
                patch_mass = float(np.sum(scores[k[0], owner == tid] * count[owner == tid])) if len(k) else 0.
                components, size = label(own, structure=np.ones((3, 3)))
                largest = np.bincount(components[own]).max() / n_patches if n_patches else np.nan
                tracks.append(dict(**meta, method=method, track_id=tid, state=record.state,
                                   observed=record.is_observed, patch_count=n_patches,
                                   polar_assigned_mass=mass, owned_patch_pixel_mass=patch_mass,
                                   width_d2_deg=record.width_deg, v_score_kms=record.v_score_kms,
                                   cpa_d2_deg=record.cpa_deg, leading_d2_px=record.r_front_max_px,
                                   connected_components=size, largest_connected_fraction=largest,
                                   **geometry))
            mass, observed_mass = values.sum(), obs.sum()
            frames.append(dict(**meta, method=method, detected=len(rows), eligible=int(np.sum(count > 0)),
                               assigned=int(np.sum(owner > 0)), unassigned=int(np.sum(owner == 0)),
                               tied=int(np.sum(status == "tie")), residual_wins=int(np.sum(status == "residual")),
                               n_active=len(tracker.active_tracks), n_observed=len(candidates),
                               n_predicted=sum(not rec.is_observed for rec in records.values()),
                               observed_mass=observed_mass, explained_mass=mass, residual_mass=residual.sum(),
                               allocation_fraction=mass / observed_mass if observed_mass else np.nan,
                               upstream_sec=upstream_sec, shared_h2_fit_sec=fit_sec,
                               assignment_sec=perf_counter() - method_start))
            if pair in DIAGNOSTICS[day]:
                # Keep identical support, route all evidence outside the union to residual.
                restricted = values * roi
                rr = np.where(roi, residual, obs)
                scores_roi, count_roi = patch_scores(sampler.sample(np.concatenate([restricted, rr[None]])),
                                                     support, rows, cols)
                roi_owner, _, _, _ = assign(scores_roi[:-1], scores_roi[-1], count_roi, tids, method == "I3")
                roi_changes.extend(dict(**meta, method=method, patch_id=int(y*64+x), full_owner=a, roi_owner=b)
                                   for y, x, a, b in zip(rows, cols, owner, roi_owner))
        compare(current, previous, meta, active, tids, comparisons, track_ious)
        previous = current
        for row in frames[-4:]:
            row["frame_total_sec"] = perf_counter() - begin
        if i % 10 == 0 or i == n-1:
            print(day, i+1, "/", n, "candidates", len(candidates), "elapsed", round(perf_counter()-start, 1),
                  flush=True)
    for name, data in [("frames",frames),("tracks",tracks),("patches",patch_rows),("fits",fits),
                       ("agreement",comparisons),("track_iou",track_ious),("roi",roi_changes),
                       ("events",tracker.events_log),("d2_track_summary",tracker.summarize_tracks())]:
        table = pd.DataFrame(data)
        table.to_csv(out / "tables" / f"{day}_{name}.csv.gz", index=False)
    for method, mask in masks.items():
        np.save(out / "arrays" / f"{day}_{method}_track_ownership_masks.npy", mask)
    np.savez_compressed(out / "arrays" / f"{day}_diagnostic_evidence.npz", maps=display, valid=valid_frames,
                        focus_tracks=focus_tracks, radius=radius)
    (out / "logs" / f"{day}_analysis_runtime.json").write_text(json.dumps(
        dict(seconds=perf_counter()-start, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
        indent=2))
    print(day, "analysis complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dates", nargs="+", choices=list(DETECTION))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    for date in args.dates:
        run(date, args.out)
