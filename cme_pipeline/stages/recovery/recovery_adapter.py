"""Persist the single joint R1 allocation, never rerun recovery per family."""
import json
import numpy as np
import pandas as pd
from cme_pipeline.core.sparse_masks import SparseFrameMask, save_sparse_masks

def save_ownership_recovery(result, assoc, admitted, tracks, directory):
    original=np.asarray(assoc.tracking_output.track_ownership_masks)
    owner=result.shared_ownership_masks
    union=result.union_mask
    if owner.shape!=original.shape or union.shape!=owner.shape:
        raise ValueError("R1 shape mismatch")
    if not np.array_equal(union,owner>0):
        raise ValueError("R1 union mismatch")
    if np.any((original>0)&(owner>0)&(original!=owner)):
        raise ValueError("Foreign original ownership violated")
    if np.any(np.isin(original,tracks)&(original!=owner)):
        raise ValueError("Admitted seeds lost")
    if not set(np.unique(owner))<=({0}|set(tracks)):
        raise ValueError("Non-admitted recovery ownership")
    families={"rec_"+fid:SparseFrameMask(union.shape) for fid in admitted}
    track_family={}
    for fid in admitted:
        for tid in assoc.family_members[fid]:
            if tid in track_family: raise ValueError("Track belongs to multiple admitted families")
            track_family[tid]=fid
    combined=np.zeros_like(union)
    for i,frame_owner in enumerate(owner):
        active={track_family[int(t)] for t in np.unique(frame_owner) if t>0}
        for fid in sorted(active):
            frame=np.isin(frame_owner,assoc.family_members[fid])
            if np.any(combined[i]&frame): raise ValueError("Overlapping recovered families")
            combined[i]|=frame
            families["rec_"+fid][i]=frame
    if not np.array_equal(combined,union):
        raise ValueError("Family union mismatch")
    directory.mkdir(parents=True,exist_ok=True)
    np.save(directory/"recovered_patch_masks_pipeline_b_full_day.npy",union)
    np.save(directory/"recovery_ownership_masks.npy",owner)
    save_sparse_masks(directory/"family_recovered_patch_masks.npz",families)
    pd.DataFrame(result.track_frame_records, columns=[
        "f_idx", "pair_index", "track_id", "r_gate_min", "r_gate_max", "bg_pa_s",
        "bg_pa_e", "bg_c_pa", "bg_span", "tracked_cpa_used", "prev_obs_pa_width",
        "effective_pa_width", "width_fallback_used", "n_seed", "n_roi",
        "n_provisional", "n_allocated", "n_removed_conn", "n_final",
    ]).to_csv(directory/"r1_track_frames.csv",index=False)
    pd.DataFrame(result.contested_records, columns=[
        "f_idx", "pair_index", "row", "col", "patch_pa", "patch_rad", "orig_owner",
        "claimant_track_ids", "n_claimants", "winner_track_id", "winner_norm_dist",
    ]).to_csv(directory/"r1_contested_patches.csv",index=False)
    if hasattr(result,"profile_seconds"):
        (directory/"r1_profile.json").write_text(json.dumps(result.profile_seconds,indent=2)+"\n")
    return int(union.sum())
