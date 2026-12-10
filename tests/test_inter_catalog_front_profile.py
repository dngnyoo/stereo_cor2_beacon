import numpy as np
import pytest
from cme_pipeline.stages.validation.inter_catalog_front_profile import profile,metrics

def test_wrap_and_no_extrapolation():
    x=profile([350,0,10],[5,6,7],np.array([355.,5.,180.]),15)
    assert x[:2]==pytest.approx([5.5,6.5])
    assert np.isnan(x[2])

def test_duplicate_ray_outermost():
    assert profile([0,0,10],[3,7,9],np.array([5.]),15)[0]==pytest.approx(8)

def test_identical_profile():
    m,_,_=metrics(0,20,5,[350,0,10],[5,5,5],rmin=2.7,rmax=15,step=.25,max_gap=10,band=.5)
    for k in ["profile_region_iou","common_pa_region_iou","front_band_iou","frame_angular_iou"]:
        assert m[k]==pytest.approx(1)
    assert m["radial_mae"]==0

def test_gap_is_not_filled():
    assert np.isnan(profile([0,40],[5,5],np.array([20.]),10)[0])
