"""Persist the single joint R1 allocation, never rerun recovery per family."""
import numpy as np
import pandas as pd
from cme_pipeline.core.sparse_masks import SparseFrameMask, save_sparse_masks

def save_joint_recovery(result, assoc, admitted, tracks, directory):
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
    families={}
    combined=np.zeros_like(union)
    for fid in admitted:
        members=assoc.family_members[fid]
        mask=SparseFrameMask(union.shape)
        for i in range(len(owner)):
            frame=np.isin(owner[i],members)
            if frame.any():
                if np.any(combined[i]&frame): raise ValueError("Overlapping recovered families")
                combined[i]|=frame
                mask[i]=frame
        families["rec_"+fid]=mask
    if not np.array_equal(combined,union):
        raise ValueError("Family union mismatch")
    directory.mkdir(parents=True,exist_ok=True)
    np.save(directory/"recovered_patch_masks_pipeline_b_full_day.npy",union)
    np.save(directory/"recovery_ownership_masks.npy",owner)
    save_sparse_masks(directory/"family_recovered_patch_masks.npz",families)
    pd.DataFrame(result.track_frame_records).to_csv(directory/"r1_track_frames.csv",index=False)
    pd.DataFrame(result.contested_records).to_csv(directory/"r1_contested_patches.csv",index=False)
    return int(union.sum())
