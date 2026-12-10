"""Cache-independent lossless mask and identity recovery regression tests."""
from types import SimpleNamespace

import numpy as np
import pytest

from cme_pipeline.core.sparse_masks import (
    SparseFrameMask, load_family_masks, masks_equal, save_sparse_masks,
)
from cme_pipeline.orchestration.standard_recovery_parent import identity_masks
from cme_pipeline.orchestration.standard_segmentation_parent import validate_saved_masks


def test_sparse_roundtrip_and_legacy(tmp_path):
    a = np.zeros((6, 64, 64), dtype=bool)
    a[1, 2, 3] = True
    a[4, 8:12, 3:6] = True
    empty = np.zeros_like(a)
    masks = {"rec_A": SparseFrameMask.from_dense(a),
             "rec_B": SparseFrameMask.from_dense(empty)}
    path = tmp_path / "sparse.npz"
    save_sparse_masks(path, masks)
    loaded = load_family_masks(path)
    assert list(loaded) == list(masks)
    assert loaded["rec_A"].sum() == a.sum()
    assert list(loaded["rec_A"].frames) == [1, 4]
    assert not loaded["rec_B"].frames
    assert masks_equal(loaded["rec_A"], a)
    assert masks_equal(loaded["rec_B"], empty)
    for i in range(len(a)):
        np.testing.assert_array_equal(loaded["rec_A"][i], a[i])
    assert validate_saved_masks(a, loaded, ["A", "B"]) == a.sum()
    legacy = tmp_path / "dense.npz"
    np.savez_compressed(legacy, rec_A=a, rec_B=empty)
    assert masks_equal(load_family_masks(legacy)["rec_A"], loaded["rec_A"])


def test_sparse_identity_matches_dense():
    owners = np.zeros((7, 64, 64), dtype=np.int32)
    owners[0, 3:6, 4:7] = 1
    owners[2, 3:6, 4:7] = 2
    owners[2, 10:13, 14:18] = 3
    owners[6, 3:6, 4:7] = 99
    assoc = SimpleNamespace(
        tracking_output=SimpleNamespace(track_ownership_masks=owners),
        family_members={"A": [1, 2], "B": [3], "C": [4], "D": [99]},
    )
    admitted = ["A", "B", "C"]
    union, dense = identity_masks(assoc, admitted)
    sparse_union, sparse = identity_masks(assoc, admitted, sparse=True)
    np.testing.assert_array_equal(union, sparse_union)
    assert list(dense) == list(sparse)
    assert all(masks_equal(dense[k], sparse[k]) for k in dense)
    assert validate_saved_masks(sparse_union, sparse, admitted) == union.sum()
    assert not sparse["rec_C"].frames
    assert not sparse_union[6].any()
    assoc.family_members["C"] = [2]
    for flag in (False, True):
        with pytest.raises(ValueError, match="Overlapping"):
            identity_masks(assoc, admitted, sparse=flag)


def test_sparse_archive_rejects_duplicate_frame_indices(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez_compressed(path, **{
        "__sparse_frame_mask_v1__": np.array(1),
        "rec_A__shape": np.array([3, 2, 2]),
        "rec_A__indices": np.array([1, 1]),
        "rec_A__frames": np.ones((2, 2, 2), dtype=bool),
    })
    with pytest.raises(ValueError, match="Invalid sparse mask payload"):
        load_family_masks(path)
