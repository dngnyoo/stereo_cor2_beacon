"""Controlled reference grouping and causal D2 replay. No automatic grouping."""

import argparse
import json
from itertools import product
import resource
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.ndimage import label

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d2_continuous_localization import circular_pa_diff_deg, extract_cme_candidates_at_t
from experiments.ret_tracking.d2_continuous_tracker import D2ContinuousTracker
from experiments.ret_tracking.d2_front_kinematics import compute_track_kinematics
from experiments.ret_tracking.d2h_curved_gaussian import gaussian, loss, peak_regions
from experiments.ret_tracking.d2i_absolute_evidence_ownership import allocate
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling, footprint_geometry
from experiments.ret_tracking.d2j_whole_cme_h2 import (
    BASE, advect_patch_overlap, aggregate_components, evidence_candidate,
    fit_domains, fit_layout, patch_ownership, polar_patch_addresses, reference_layout,
    spectrum, velocity_mode,
)
from experiments.ret_tracking.run_d2i_patch_ownership import DETECTION, OUT as D2I, ROOT, iou, observed_owners
from experiments.ret_tracking.run_d2g_real_data_diagnostic import V_GRID_KMS, load_st0_volume

OUT = ROOT / "experiments/ret_tracking/results/ret_d2j_whole_cme_h2"
VARIANTS = ("J0", "J1", "J2")
METHODS = ("normalized", "residual")
CONTROL = {
    "20240503": {17: [2, 3], 103: [11], 137: [13]},
    "20240510": {125: [18], 132: [18], 134: [18], 137: [18]},
}


def reconstruction(obs, model, domain, patches):
    scores = [loss(obs, model, domain & patch)["norm"] for patch in patches]
    finite = [s for s in scores if np.isfinite(s)]
    return dict(**loss(obs, model, domain), peak_balanced_norm=np.mean(finite) if finite else np.nan)


def fit_frame(obs, radius, valid, seeds, archived, ref, trailing, meta, fit_rows, rec_rows):
    baseline = (archived, len(ref), list(range(len(seeds))))
    outputs = {v: baseline for v in VARIANTS}
    if not ref:
        return outputs, valid
    selected, domains = fit_domains(seeds, ref, valid, radius)
    other = [i for i in range(len(seeds)) if i not in ref]
    frozen = [i for i in other if i not in selected]
    patches = peak_regions(obs, radius, [seeds[i] for i in ref])
    for margin, domain in domains.items():
        for variant in VARIANTS:
            groups = reference_layout(ref, trailing, variant)
            layout = groups + [[i] for i in selected]
            fit, modeled = fit_layout(obs, domain, radius, seeds, layout)
            model = np.concatenate([modeled, archived[frozen]])
            pred = model.sum(axis=0)
            for evaluation_margin, evaluation_domain in domains.items():
                rec_rows.append(dict(**meta, variant=variant,
                                     fit_margin=str(margin), evaluation_margin=str(evaluation_margin),
                                     **reconstruction(obs, pred, evaluation_domain, patches)))
            for j, (members, params) in enumerate(zip(layout, fit.params)):
                fit_rows.append(dict(**meta, variant=variant, margin=str(margin), members=members,
                                     component=j, reference=j<len(groups), amplitude=params[0],
                                     center_pa=params[1], center_r_px=params[2], sigma_pa=params[3],
                                     sigma_r_px=params[4], b=params[5], c=params[6], converged=fit.converged,
                                     any_bound=fit.at_bound, evaluations=fit.evaluations, fit_seconds=fit.seconds))
            if margin == BASE:
                outputs[variant] = (model, len(groups), selected + frozen)
    for margin, domain in domains.items():
        rec_rows.append(dict(**meta, variant="J0_saved", fit_margin="D2-I",
                             evaluation_margin=str(margin),
                             **reconstruction(obs, archived.sum(axis=0), domain, patches)))
    return outputs, domains[BASE]


def track_event(variant, model, n_ref, other, ref, candidates, frame_data, tracker):
    obs, valid, q, radius, proj, vols, i, pair, stamp, ts = frame_data
    grouped = aggregate_components(model, n_ref)
    new = [candidates[k] for k in other] if ref else list(candidates)
    has_event = False
    if ref:
        explained, _ = allocate(obs, grouped, valid)
        event = evidence_candidate(candidates[ref[0]], explained[0], obs, q, radius, V_GRID_KMS[1:],
                                   proj, vols["current_ev"])
        if event is not None:
            new.insert(0, event)
            has_event = True
        else:
            grouped = grouped[1:]
    tracker.step(i, pair, stamp, ts, new, vols["current_ev"], vols["current_val"], radius)
    ids, records = observed_owners(tracker, new, i)
    inputs = (["reference"] if has_event else []) + [f"other:{c.cand_id}" for c in new[int(has_event):]]
    origins = dict(zip(ids, inputs))
    return grouped, ids, (int(ids[0]) if has_event else None), records, origins


def run(day):
    start = perf_counter()
    base = OUT / day
    base.mkdir(parents=True, exist_ok=False)
    (base / "q").mkdir()
    data = load_live_tracking_input(ROOT / DETECTION[day])
    v = load_st0_volume(day)
    ts, radius, rsun = v["ts_unix_utc"], v["r_px"], v["rsun_px"]
    sx, sy = data.geometry.sx, data.geometry.sy
    sampler = PatchSampling((256,256), sx, sy, radius)
    polar_y, polar_x = polar_patch_addresses(radius, sx, sy)
    fits_archive = pd.read_csv(D2I / "tables" / f"{day}_fits.csv.gz").groupby("frame")
    archived_owners = [np.load(D2I / "arrays" / f"{day}_{i}_track_ownership_masks.npy", mmap_mode="r")
                       for i in ("I1", "I3")]
    old_tracks = pd.read_csv(D2I / "tables" / f"{day}_tracks.csv.gz")
    old_tracks = old_tracks[old_tracks.method.eq("I3")]
    variants = {(v, o): [] for v, o in product(VARIANTS, METHODS)}
    ref_masks = {(v, o): [] for v, o in variants}
    frames, fits, recon, tracking, scores, kinematics, per_patch = ([] for _ in range(7))
    polar_maps, valid_maps, observed_rows = [], [], []
    primary = day == "20101212"
    indices = list(range(len(ts))) if primary else [i for i, f in enumerate(data.frame_cache)
                                                     if f["pair_idx"] in CONTROL[day]]
    trackers = {m: D2ContinuousTracker(rsun_px=rsun) for m in ("J1", "J2")}
    previous = {}
    for i in indices:
        frame = data.frame_cache[i]
        pair = int(frame["pair_idx"])
        stamp = v["ts_str"][i]
        assert pd.Timestamp(frame["timestamp"]) == pd.Timestamp(stamp)
        begin = perf_counter()
        win, _ = get_trailing_window_indices(ts, i, win_hours=6.)
        vols = compute_d1f_volumes_at_t(v["vol_ev"], v["vol_val"], radius, ts, i, win, V_GRID_KMS, rsun, tau_hours=3.)
        candidates, proj = extract_cme_candidates_at_t(vols["d_neff"], vols["n_valid"], vols["current_ev"],
                                                        vols["current_val"], V_GRID_KMS, radius, i, stamp,
                                                        n_eff_vol=vols["n_eff"])
        seeds = [(c.peak_pa, c.peak_r_px) for c in candidates]
        if candidates:
            saved = fits_archive.get_group(i).set_index("candidate").loc[[c.cand_id for c in candidates]]
            np.testing.assert_allclose(saved[["seed_pa","seed_r_px"]], seeds)
            tids = saved.track_id.to_numpy(dtype=int)
            pa = np.arange(360)[:,None]
            archived = np.stack([gaussian(pa,radius[None,:],json.loads(p)) for p in saved.params])
        else:
            assert i not in fits_archive.groups
            tids = np.empty(0,dtype=int)
            archived = np.zeros((0,360,len(radius)))
        intended = [7,8,9] if primary else CONTROL[day][pair]
        ref = np.flatnonzero(np.isin(tids,intended)).tolist()
        trailing = np.flatnonzero(tids == 9).tolist() if primary else []
        if not primary:
            trackers = {m: D2ContinuousTracker(rsun_px=rsun) for m in trackers}
        meta = dict(day=day, pair=pair, frame=i, timestamp=stamp, elapsed_unix=float(ts[i]),
                    qc=frame["observation_status"], subset=data.manifest_df.iloc[i].warmup_or_eval,
                    reference_ids=json.dumps(tids[ref].tolist()), n_ref=len(ref), n_candidates=len(tids))
        projection = proj["p_d_pos"]
        valid = np.isfinite(projection)
        obs = np.where(valid, projection, 0).astype(float)
        q_raw = proj["q_vol"][:,:,1:]
        q = np.where(valid[:,:,None], np.nan_to_num(q_raw), 0)
        if (primary and pair >= 33) or not primary:
            np.savez_compressed(base / "q" / f"pair_{pair:03d}.npz", q_out=q_raw,
                                valid=valid, velocity_kms=V_GRID_KMS[1:], radius_px=radius)
        outputs, roi = fit_frame(obs, radius, valid, seeds, archived, ref, trailing, meta, fits, recon)
        detected = data.patch_activation_grid4[i]
        support = sampler.support(valid, frame["val"])
        diagnostics = [obs, outputs["J0"][0].sum(axis=0), outputs["J1"][0].sum(axis=0), outputs["J2"][0].sum(axis=0)]
        current = {}
        for variant in VARIANTS:
            model, n_ref, other = outputs[variant]
            if variant == "J0":
                # Ownership baseline exactly reproduces the archived D2-I masks.
                model = archived
                ids, event_id = tids, None
                origins = {tid: "reference" if tid in tids[ref] else "other" for tid in tids}
                prior = old_tracks[old_tracks.frame.eq(i)]
                tracking.extend(dict(**meta, variant=variant, track_id=r.track_id, state=r.state,
                                     observed=r.observed, origin=origins.get(r.track_id, "predicted"),
                                     cpa_d2_deg=r.cpa_d2_deg, v_score_kms=r.v_score_kms,
                                     leading_d2_px=r.leading_d2_px) for r in prior.itertuples())
            else:
                frame_data = (obs, valid, q, radius, proj, vols, i, pair, stamp, float(ts[i]))
                model, ids, event_id, records, origins = track_event(
                    variant, model, n_ref, other, ref, candidates, frame_data, trackers[variant])
                tracking.extend(dict(**meta, variant=variant, track_id=tid, state=r.state,
                                     observed=r.is_observed, origin=origins.get(tid,"predicted"),
                                     cpa_d2_deg=r.cpa_deg, v_score_kms=r.v_score_kms,
                                     leading_d2_px=r.r_front_max_px) for tid,r in records.items())
            for j, method in enumerate(METHODS):
                normalized = method == "normalized"
                key = variant, method
                event_ids = tids[ref] if variant == "J0" else ([] if event_id is None else [event_id])
                if variant == "J0":
                    grid = archived_owners[j][i]
                    explained, residual = allocate(obs, archived, valid, normalized=normalized)
                    whole = explained[ref].sum(axis=0)
                    tied = np.nan
                else:
                    grid, explained, residual, tied = patch_ownership(
                        obs, model, valid, sampler, support, detected, ids, normalized)
                    whole = explained[0] if event_id is not None else np.zeros_like(obs)
                mask = np.isin(grid, event_ids)
                variants[key].append(grid)
                ref_masks[key].append(mask)
                old = archived_owners[j][i]
                outer = np.isin(old,[tid for tid in tids[ref] if tid != 9])
                inner = np.isin(old,[tid for tid in tids[ref] if tid == 9])
                unrelated = (old > 0) & ~(outer | inner)
                regions = {"whole": None, "outer": outer[polar_y,polar_x], "trailing": inner[polar_y,polar_x]}
                modes = {}
                for region, zone in regions.items():
                    values = spectrum(whole,obs,q,zone)
                    modes[region] = velocity_mode(values,V_GRID_KMS[1:])
                    if ref:
                        scores.extend(dict(**meta,variant=variant,method=method,region=region,
                                           velocity_kms=vv,mass=val) for vv,val in zip(V_GRID_KMS[1:],values))
                shift_speed = modes["outer"] if np.isfinite(modes["outer"]) else modes["whole"]
                raw_iou = shifted_iou = np.nan
                if primary and key in previous:
                    prev, prev_time, prev_speed = previous[key]
                    raw_iou = iou(prev,mask)
                    shifted_iou = advect_patch_overlap(prev,mask,sampler,sx,sy,prev_speed,float(ts[i])-prev_time,rsun)
                previous[key] = (mask,float(ts[i]),shift_speed)
                roi_count = np.nan
                if ref:
                    roi_grid,*_ = patch_ownership(obs, model*roi,valid,sampler,support,detected,ids,normalized)
                    roi_count = np.isin(roi_grid,event_ids).sum()
                geom = footprint_geometry(mask.astype(np.int32),support,sampler,1)
                _, components = label(mask,structure=np.ones((3,3)))
                current[key] = mask
                frames.append(dict(**meta,variant=variant,method=method,track_id=event_id,
                                   detected=int(detected.sum()),all_assigned=int(np.count_nonzero(grid)),
                                   count=int(mask.sum()),roi_count=roi_count,ties=tied,outer_reference=int(outer.sum()),
                                   outer_kept=int((outer&mask).sum()),trailing_reference=int(inner.sum()),
                                   trailing_kept=int((inner&mask).sum()),unrelated_absorption=int((unrelated&mask).sum()),
                                   extra_unassigned=int((mask&(old==0)).sum()),components=components,
                                   observed_mass=float(obs.sum()),explained_mass=float(explained.sum()),
                                   reference_mass=float(whole.sum()),residual_mass=float(residual.sum()),
                                   **{f"{k}_v_kms":val for k,val in modes.items()},
                                   adjacent_iou=raw_iou, motion_iou=shifted_iou, **geom))
                if variant == "J2" and method == "residual":
                    diagnostics.extend([whole,residual])
                if ref:
                    for y,x in zip(*np.where(detected)):
                        per_patch.append(dict(**meta,variant=variant,method=method,row=y,col=x,
                                              final_owner=int(grid[y,x]),in_reference=bool(mask[y,x]),
                                              old_owner=int(old[y,x])))
        for method in METHODS:
            one,two = current["J1",method], current["J2",method]
            observed_rows.append(dict(**meta,method=method,j1_j2_iou=iou(one,two),j1_only=int((one&~two).sum()),
                                      j2_only=int((two&~one).sum())))
        for r in frames[-6:]:
            r["seconds_frame_total"] = perf_counter()-begin
        polar_maps.append(np.asarray(diagnostics,dtype=np.float32))
        valid_maps.append(valid)
        print(day,pair,tids[ref].tolist(),f"{perf_counter()-begin:.2f}s",flush=True)

    f = pd.DataFrame(frames)
    f["front_step_v_kms"] = np.nan
    changes = []
    for (variant, method), rows in f.groupby(["variant","method"],sort=False):
        if primary:
            group_id = rows.track_id if variant != "J0" else np.where(rows.n_ref>0,0,np.nan)
            for tid, group in rows.groupby(group_id):
                kin = compute_track_kinematics(group.elapsed_unix.tolist(),group.leading_r_px.tolist(),
                                               group["count"].gt(0).tolist(),rsun)
                step = np.array(kin.pop("v_front_kms_series"))
                contiguous = group.frame.diff().eq(1) & group.leading_r_px.shift().notna()
                f.loc[group.index,"front_step_v_kms"] = np.where(contiguous,step,np.nan)
                kinematics.append(dict(variant=variant,method=method,track_id=tid,**kin))
        subset = rows.copy()
        for col in ("count","width_deg","leading_r_px","cpa_deg","whole_v_kms","residual_mass"):
            delta = subset[col].diff()
            if col == "cpa_deg":
                delta = circular_pa_diff_deg(subset[col],subset[col].shift())
            subset[f"delta_{col}"] = np.where(subset.frame.diff().eq(1),delta,np.nan)
        changes.append(subset)
    fit_table = pd.DataFrame(fits)
    fit_table = fit_table.sort_values(["variant","margin","component","frame"])
    for name, table in (("frames",f),("changes",pd.concat(changes)),("h2",fit_table),
                        ("reconstruction",pd.DataFrame(recon)),("tracks",pd.DataFrame(tracking)),
                        ("spectra",pd.DataFrame(scores)),("kinematics",pd.DataFrame(kinematics)),
                        ("mask_comparison",pd.DataFrame(observed_rows)),("patches",pd.DataFrame(per_patch))):
        table.to_csv(base / f"{name}.csv.gz",index=False)
    for key in variants:
        prefix = "_".join(key)
        np.save(base / f"{prefix}_patch_owners.npy",variants[key])
        np.save(base / f"{prefix}_reference.npy",ref_masks[key])
    np.savez_compressed(base / "display.npz",maps=polar_maps,valid=valid_maps,radius=radius,indices=indices)
    (base/"runtime.json").write_text(json.dumps(dict(seconds=perf_counter()-start,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dates", nargs="+", choices=list(DETECTION))
    args = parser.parse_args()
    for date in args.dates:
        run(date)
