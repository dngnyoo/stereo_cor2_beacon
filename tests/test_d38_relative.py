import numpy as np
import pytest

from experiments.ret_tracking.d30_ridge import corridor
from experiments.ret_tracking.d33_model import Witness
from experiments.ret_tracking.d38_relative import gate, native_corridors, relative
from experiments.ret_tracking.d38_bridge import bridge

R=np.arange(10.,31.)
A=3


def witness(x,mask=None):
    if mask is None:
        mask=np.ones(len(R),bool)
    f=np.broadcast_to(x,(A,len(R)))
    v=np.broadcast_to(mask,f.shape)
    return Witness(0,0,0,0.,15.,f,v,np.full(A,.025),f,1.)


def test_tied_maxima_and_native_spacing():
    x=np.zeros(len(R))
    x[[4,16]]=1.
    q=native_corridors(witness(x))[0]
    info=relative(1.,q,R,19.)
    assert len(info["maxima"])==10
    assert info["relative"]==1
    row=dict(samples=5,angular_eligible=True,raw=1.,qualified=False)
    assert not gate("M2",row,info,.9)
    assert gate("M2",row,info,2.)


@pytest.mark.parametrize("masked",[False,True])
def test_fractional_support_bounded_by_exact_native_maximum(masked):
    rng=np.random.default_rng(3)
    q=rng.random(len(R))
    mask=rng.random(len(R))>.3 if masked else np.ones(len(R),bool)
    native=native_corridors(witness(q,mask))[0]
    pos=np.linspace(R[0]-2,R[-1]+2,600)
    values,n=corridor(q,mask,pos,R,2)
    np.testing.assert_allclose(corridor(q,mask,R,R,2)[0]*5,native)
    assert values.max()*5 <= native.max()+1e-12
    assert np.all(values[n==0]==0)


@pytest.mark.parametrize("mode,expect",[
    ("M0",False),("M1",True),("M3",False),("M4",True),("M5",True),
])
def test_thresholds_and_geometry(mode,expect):
    row=dict(samples=5,angular_eligible=True,raw=5.,qualified=False)
    rel=dict(relative=.5,e_max=10.,nearest_max=3.)
    assert gate(mode,row,rel,1.)==expect
    assert not gate(mode,dict(row,angular_eligible=False),rel,1.)


def test_weak_concentrated_is_not_an_absolute_threshold():
    info=relative(2e-6,np.full(len(R),2e-6),R,20.)
    assert gate("M4",dict(samples=5,angular_eligible=True,raw=2e-6,qualified=False),info,1.)


def test_bridge_shared_image_artifact_and_weight_order():
    a=np.array([0.,0.])
    b=np.array([4.,0.])
    c=np.array([2.,0.])
    main,alt=bridge(b-a,c-b,.5)
    np.testing.assert_array_equal(main,[2.,0.])
    np.testing.assert_array_equal(alt,[1.,0.])
