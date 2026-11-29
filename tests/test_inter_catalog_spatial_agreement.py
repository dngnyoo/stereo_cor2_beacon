import numpy as np
import pandas as pd
import pytest
from scripts.inter_catalog_spatial_agreement import spatial_score,align

def test_identity_wrap():
    assert spatial_score((359,30,8),(359,30,8),2.5,15)["region_iou"]==pytest.approx(1)

def test_radial_area():
    assert spatial_score((90,60,5),(90,60,10),2,15)["region_iou"]==pytest.approx(21/96)

def test_disjoint_and_clipped():
    assert spatial_score((0,20,10),(180,20,10),2,15)["region_iou"]==0
    assert spatial_score((0,20,20),(0,20,30),2,15)["region_iou"]==pytest.approx(1)

def test_no_reuse():
    a=pd.DataFrame({"stamp":pd.to_datetime(["2010-12-12T00:00:00Z","2010-12-12T00:00:30Z"])})
    b=pd.DataFrame({"stamp":pd.to_datetime(["2010-12-12T00:00:25Z"])})
    assert align(a,b,60)==[(1,0,5.)]

def test_empty_fov():
    assert np.isnan(spatial_score((0,20,1),(0,20,1),2,15)["region_iou"])

@pytest.mark.parametrize("unit",["ms","us","ns"])
def test_timestamp_units_and_tolerance(unit):
    a=pd.DataFrame({"stamp":pd.to_datetime(["2010-12-12T00:00:00Z"]).astype(f"datetime64[{unit}, UTC]")})
    b=pd.DataFrame({"stamp":pd.to_datetime(["2010-12-12T00:01:01Z"]).astype("datetime64[ns, UTC]")})
    assert align(a,b,60)==[]
    assert align(a,b,61)==[(0,0,61.)]
