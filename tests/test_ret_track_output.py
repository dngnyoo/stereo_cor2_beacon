import numpy as np
from experiments.ret_tracking.region_tracking_output import inverse_raster,patch_frame,basin_adapter,arc


def test_inverse_north_up_and_circular_arc():
    pa,r,valid=inverse_raster(np.arange(1,120.),128,128)
    assert pa[138,128]==0 and r[138,128]==9 and valid[138,128]
    assert pa[128,118]==90 and not valid[128,128]
    assert arc([358,359,0,1])==(358,1,3)


def test_patch_withholds_mixed_or_conflicting_assignments():
    geometry=np.zeros((256,256),int)
    detected=np.zeros((64,64),bool)
    detected[:1,:3]=True
    geometry[0,0:2]=2
    geometry[0,4:6]=[2,3]
    geometry[0,8]=2
    conflict=np.zeros_like(geometry,bool)
    conflict[1,8]=True
    labels,rows=patch_frame(geometry,conflict,detected,np.ones_like(conflict))
    np.testing.assert_array_equal(labels[0,:3],[2,0,0])
    assert [r["status"] for r in rows]==["assigned","ambiguity","ambiguity"]


def test_basin_adapter_preserves_cores_and_marks_withheld():
    c=np.array([[[0,3,0,4,0]]])
    h,conf,rows=basin_adapter(c,np.ones_like(c,bool))
    np.testing.assert_array_equal(h,c)
    np.testing.assert_array_equal(conf,[[[True,False,True,False,True]]])
    assert len(rows)==1


def test_polar_panel_keeps_pa_horizontal_and_radius_up():
    from experiments.ret_tracking.region_tracking_figures import polar_frame
    f=np.zeros((360,101))
    f[0,-1]=1
    img=np.asarray(polar_frame(f,np.ones_like(f,bool),1))
    assert img.shape==(256,360,3)
    assert (img[0,0]>img[-1,0]).any()
    np.testing.assert_array_equal(img[0,359],img[-1,359])
