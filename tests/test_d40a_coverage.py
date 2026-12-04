from types import SimpleNamespace

import contourpy
import numpy as np

from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.d40a_audit import roi_masks
from experiments.ret_tracking.d40_overlay import Overlay,age_factor


def context():
    d=SimpleNamespace(pa=np.arange(360.),rad=np.arange(22.,123.),sx=127.5,sy=127.5)
    d.sampler=PatchSampling((256,256),d.sx,d.sy,d.rad)
    return d


def test_wedge_is_north_east_and_has_native_radii():
    d=context()
    cart,p=roi_masks(d)
    assert p.sum()==61*101
    yy,xx=np.nonzero(cart)
    assert (xx<d.sx).all() and (yy>d.sy).all()
    assert p[20,0] and p[80,-1] and not p[81,0]


def test_polygon_reuses_same_native_geometry():
    d=context()
    x,y=pa_r_to_xy(50,60,d.sx,d.sy)
    c,p=roi_masks(d,[(x-1,y-1),(x+1,y-1),(x+1,y+1),(x-1,y+1)])
    assert p[50,38] and not p[0,38]
    assert 1<=c.sum()<=9


def test_disconnected_contours_remain_separate():
    z=np.zeros((20,20))
    z[3:5,3:5]=1.
    z[14:16,14:16]=1.
    parts=contourpy.contour_generator(z=z).lines(.5)
    assert len(parts)==2
    assert max(x[:,0].max()-x[:,0].min() for x in parts)<3


def test_current_contour_missing_without_association_and_future_invariance():
    a=[dict(expired=[],objects=[]),dict(expired=[],objects=[
        dict(track=6,component=0,state="confirm",fit={"members":[[0,0],[1,0]]})]),
        dict(expired=[],objects=[])]
    o=Overlay(a,[0,1,2])
    assert o.rows(0)=={}
    assert o.rows(1)==Overlay(a[:2],[0,1]).rows(1)
    assert all(j<2 for j,k in o.rows(2)[6])
    assert age_factor(7200)<age_factor(3600)<1
