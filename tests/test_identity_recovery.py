from types import SimpleNamespace
import numpy as np
from cme_pipeline.orchestration.standard_recovery_parent import identity_masks
from cme_pipeline.orchestration.standard_segmentation_parent import validate_saved_masks

def test_identity_exact_ownership():
    owners = np.zeros((3,64,64), dtype=np.int32)
    owners[0,1,1] = 1
    owners[1,2,2] = 2
    owners[2,3,3] = 3
    assoc = SimpleNamespace(tracking_output=SimpleNamespace(track_ownership_masks=owners),
                            family_members={"FAM_T01":[1,2],"FAM_T03":[3]})
    union, masks = identity_masks(assoc, ["FAM_T01"])
    assert np.array_equal(union, np.isin(owners,[1,2]))
    assert np.array_equal(masks["rec_FAM_T01"], union)
    assert validate_saved_masks(union,masks,["FAM_T01"]) == 2
    empty, families = identity_masks(assoc, [])
    assert not empty.any() and not families
