"""Validate exported track masks and summarize D2-I ownership transitions."""

from itertools import combinations

import numpy as np
import pandas as pd

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.run_d2i_patch_ownership import DETECTION, METHODS, OUT, ROOT


def summarize(day):
    root = OUT / "tables"
    get = lambda name: pd.read_csv(root / f"{day}_{name}.csv.gz")
    frame, track, patch, agreement, ious, roi = (
        get(name) for name in ("frames", "tracks", "patches", "agreement", "track_iou", "roi"))
    detection = load_live_tracking_input(ROOT / DETECTION[day])
    saved = pd.read_csv(OUT.parent / "ret_d1f_d2_comparison/tables/d2_per_observation_tracks.csv")
    saved = saved[saved.dataset_id.eq(int(day)) & saved.method.eq("D1-F1_tau3h")]
    original = track[track.method.eq("I0")]
    fields = ["pair", "track_id", "state", "observed"]
    expected = saved.rename(columns={"pair_idx": "pair", "is_observed": "observed"})
    original_check = original.merge(expected, on=fields, validate="one_to_one")
    assert len(original_check) == len(original) == len(expected)
    np.testing.assert_allclose(original_check.v_score_kms_x, original_check.v_score_kms_y, atol=.05)
    masks = {}
    for method in METHODS:
        path = OUT / "arrays" / f"{day}_{method}_track_ownership_masks.npy"
        mask = np.load(path, mmap_mode="r")
        masks[method] = mask
        assert mask.shape == detection.patch_activation_grid4.shape
        assert not np.any(mask[~detection.patch_activation_grid4])
        fm = frame[frame.method.eq(method)]
        assert (fm.assigned + fm.unassigned == fm.detected).all()
        assert (fm.assigned <= fm.eligible).all()
        np.testing.assert_array_equal((mask > 0).sum(axis=(1, 2)), fm.assigned)
        for i, group in track[track.method.eq(method)].groupby("frame"):
            assert set(np.unique(mask[i])) - {0} <= set(group[group.observed].track_id)
        p = patch[patch.method.eq(method)]
        np.testing.assert_array_equal(mask[p.frame, p.patch_row, p.patch_col], p.owner)
        assert len(p) == int(detection.patch_activation_grid4.sum())
        assert not p.duplicated(["frame", "patch_id"]).any()
        residual_tolerance = 1e-6 if method == "I0" else 1e-12
        np.testing.assert_allclose(fm.explained_mass + fm.residual_mass, fm.observed_mass,
                                   rtol=residual_tolerance, atol=1e-9)

    owned_i3 = masks["I3"] > 0
    np.testing.assert_array_equal(masks["I3"][owned_i3], masks["I2"][owned_i3])

    summary = []
    for subset in ("WARMUP", "EVALUATION"):
        for method in METHODS:
            f = frame[frame.subset.eq(subset) & frame.method.eq(method)]
            t = track[track.subset.eq(subset) & track.method.eq(method)]
            owned = t[t.patch_count > 0]
            temporal = ious[(ious.left == method) & (ious.right == method) & ious.subset.eq(subset)]
            temporal = temporal[temporal.frame.isin(f.frame[f.frame - 1 >= f.frame.min()])]
            summary.append(dict(date=day, subset=subset, method=method, frames=len(f),
                                **f[["detected", "eligible", "assigned", "unassigned", "tied",
                                     "residual_wins", "observed_mass", "explained_mass", "residual_mass"]].sum().to_dict(),
                                observed_track_frames=int(t.observed.sum()), owned_track_frames=len(owned),
                                median_width_deg=owned.width_deg.median(),
                                median_leading_px=owned.leading_r_px.median(),
                                median_largest_component=owned.largest_connected_fraction.median(),
                                mean_largest_component=owned.largest_connected_fraction.mean(),
                                median_temporal_iou=temporal.mask_iou.median(),
                                mean_temporal_iou=temporal.mask_iou.mean(),
                                zero_temporal_iou=int(temporal.mask_iou.eq(0).sum()),
                                temporal_comparisons=len(temporal),
                                fit_sec=f.shared_h2_fit_sec.sum(),
                                upstream_sec=f.upstream_sec.sum(),
                                assignment_sec=f.assignment_sec.sum()))
    pd.DataFrame(summary).to_csv(root / f"{day}_summary.csv", index=False)

    delta = []
    for a, b in combinations(METHODS, 2):
        idx = ["pair", "frame", "subset", "track_id"]
        one = track[track.method.eq(a)].set_index(idx)
        two = track[track.method.eq(b)].set_index(idx)
        d = (two[["patch_count", "width_deg", "leading_r_px", "largest_connected_fraction"]]
             - one[["patch_count", "width_deg", "leading_r_px", "largest_connected_fraction"]])
        d = d.add_prefix("delta_").reset_index()
        d["left"], d["right"] = a, b
        delta.append(d)
    pd.concat(delta).to_csv(root / f"{day}_track_geometry_changes.csv.gz", index=False)

    for key, data in [("roi_summary", roi.assign(full_assigned=roi.full_owner.gt(0),
                                                 roi_assigned=roi.roi_owner.gt(0),
                                                 changed=roi.full_owner.ne(roi.roi_owner))
                       .groupby(["pair", "method"], as_index=False)[["full_assigned", "roi_assigned", "changed"]].sum()),
                      ("variant_summary", agreement[agreement.subset.eq("EVALUATION")]
                       .groupby(["left", "right"], as_index=False)
                       .agg({"active_agreement":"mean", "assigned_union_agreement":"mean",
                             "lost":"sum", "gained":"sum", "reassigned":"sum"}))]:
        data.to_csv(root / f"{day}_{key}.csv", index=False)
    print(day, f"{len(original)} D2 records identical in ID, state, and observed flag; masks verified")


if __name__ == "__main__":
    for date in DETECTION:
        summarize(date)
