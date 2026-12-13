import numpy as np
import pandas as pd
import pytest

from cme_pipeline.core.sparse_masks import SparseFrameMask
from cme_pipeline.stages.segmentation.temporal_products import (
    temporal_maps, write_temporal_products,
)


@pytest.mark.parametrize("sparse", [False, True])
def test_temporal_maps_exclude_warmup_and_qc(sparse):
    stack = np.zeros((5, 4, 4), dtype=bool)
    stack[0, 0, 0] = True
    stack[1, 1, 1] = True
    stack[2, 2, 2] = True
    stack[3, 1, 1] = stack[3, 3, 3] = True
    if sparse:
        stack = SparseFrameMask.from_dense(stack)
    maps, indices = temporal_maps(stack, [False, True, False, True, True])
    assert indices == [1, 3]
    assert maps["union"].sum() == 2
    assert maps["first_arrival"][1, 1] == 1
    assert maps["last_arrival"][1, 1] == 3
    assert maps["occupancy"][1, 1] == 2
    assert maps["first_arrival"][0, 0] == -1
    assert maps["last_arrival"][2, 2] == -1
    assert maps["occupancy"].sum() == 3


def test_archive_and_empty_family(tmp_path):
    a = np.zeros((3, 4, 4), bool)
    a[1, 1, 2] = True
    b = np.zeros_like(a)
    b[2, 1, 2] = True
    manifest = pd.DataFrame({"mask_index": [0, 1, 2],
                             "warmup_or_eval": ["WARMUP", "EVALUATION", "EVALUATION"],
                             "usable_detection": [True, True, True],
                             "end_time": ["a", "b", "c"]})
    paths = write_temporal_products({"FAM_T1": a, "FAM_T2": b,
                                     "FAM_T3": np.zeros_like(a)}, manifest, tmp_path / "out")
    with np.load(paths["family_temporal_union_masks"], allow_pickle=False) as data:
        assert set(data.files) == {"mask_FAM_T1", "mask_FAM_T2"}
        assert data["mask_FAM_T1"][1, 2]
        assert data["mask_FAM_T2"][1, 2]
    with np.load(paths["family_temporal_first_arrival_maps"], allow_pickle=False) as data:
        assert data["mask_FAM_T1"][1, 2] == 1
        assert data["mask_FAM_T2"][1, 2] == 2
    assert len(pd.read_csv(paths["family_temporal_union_manifest"])) == 2
