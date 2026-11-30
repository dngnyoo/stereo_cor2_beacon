import numpy as np
from experiments.ret_tracking.direct_fuzzy import membership, transition, lattice_labels


def test_common_scale_invalid_and_preservation():
    x=np.array([0,.1,2,4,9],np.float32)
    for kind in ("linear","rational","exponential"):
        z=membership(x,np.array([1,1,1,1,0],bool),2,kind)
        assert z[0]==0 and z[2]==.5 and np.isnan(z[-1])
        assert (np.diff(z[:-1])>=0).all() and (z[:-1]<=1).all()
    np.testing.assert_allclose(x,[0,.1,2,4,9])


def test_translated_fuzzy_jaccard_wrap_and_undefined():
    a=np.zeros((8,9),np.float32)
    b=a.copy()
    a[7,2:4]=.5
    b[0,4:6]=.25
    v=np.ones_like(a,bool)
    best,inc,dp,dr,*_=transition(a,b,v,v,3)
    assert np.isclose(best[7,2],.5) and dr[7,2]==2 and dp[7,2]==1
    assert np.isclose(inc[0,4],.5)
    assert (transition(a,a*0,v,v,3)[1]<0).all()


def test_gap_and_no_future_motion_for_current_support():
    a=np.zeros((2,8,9),np.float32)
    a[:,0,3]=1
    ids=np.full(a.shape,-1,np.int32)
    ids[a>0]=[0,1]
    z=np.zeros(a.shape,np.int8)
    none=np.empty((0,6))
    same,_=lattice_labels(ids,a,a,z,z,a,np.array([0,0]),np.array([0,1]),.5,0,none)
    gap,_=lattice_labels(ids,a,a,z,z,a,np.array([0,1]),np.array([0,1]),.5,0,none)
    assert same[0]==same[1] and gap[0]!=gap[1]
