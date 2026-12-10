import numpy as np
import pytest
from cme_pipeline.stages.validation.standard_profile_validation import diagnostics,profile_settings

def test_profile_identical_and_missing():
    pa=np.array([[45.,135.,225.,315.]])
    rad=np.full_like(pa,3.)
    valid=np.ones_like(pa,dtype=bool)
    a=np.array([4.,4.,np.nan,np.nan])
    z=diagnostics(a,a,pa,rad,valid,2.,.5)
    assert z["profile_region_iou"]==1
    assert z["common_pa_region_iou"]==1
    assert z["radial_mae"]==0
    b=np.array([np.nan,4.,4.,np.nan])
    z=diagnostics(a,b,pa,rad,valid,2.,.5)
    assert z["profile_region_iou"]==pytest.approx(1/3)
    assert z["common_pa_region_iou"]==1
    assert z["common_support_deg"]==90
    z=diagnostics(a,np.full(4,np.nan),pa,rad,valid,2.,.5)
    assert z["profile_region_iou"]==0
    assert np.isnan(z["radial_mae"])

def test_profile_config():
    with pytest.raises(ValueError):profile_settings({"global_profiles":{}})
    s={"global_profiles":{},"global_frames":{},"mvcc_assume_ht_rsun_deg":True}
    assert profile_settings(s)["bin_degrees"]==[1,2,4,8]
    s["global_profiles"]={"bin_degrees":[3]}
    with pytest.raises(ValueError):profile_settings(s)
