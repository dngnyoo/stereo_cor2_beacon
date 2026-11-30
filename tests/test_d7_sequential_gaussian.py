import numpy as np

from experiments.ret_tracking.d7_sequential_gaussian import PA, Sequential, advect, angular, components
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


def test_two_observation_birth_no_retroactive_observation():
    seq=Sequential(10.,.1)
    p=components(PA,[[100,359,12]])[0]
    first=seq.step(p,0,0.)
    assert first["ids"]==[] and len(first["proposals"])==1
    second=seq.step(p,1,1800.)
    assert second["ids"]==[1] and second["proposals"][0]["delay_sec"]==1800.
    third=seq.step(components(PA,[[120,1,12]])[0],2,3600.)
    assert third["ids"]==[1]


def test_angular_continuity_ignores_amplitude_and_folds_wrap():
    assert angular([2,359,10],[10,1,10])[0]==2
    np.testing.assert_allclose(angular([2,359,10],[10,359,10])[2],0,atol=1e-14)


def test_cellwise_radial_modes_can_have_different_displacements():
    p=np.zeros((2,8))
    q=np.zeros((2,8,2))
    p[:,1]=1
    q[0,1,0]=1
    q[1,1,1]=1
    km=1/kms_to_px_per_sec(1.,8.)
    shifted,old=advect(p,np.ones_like(p,bool),q,np.array([km,3*km]),np.arange(8.),8.,1.)
    np.testing.assert_allclose(shifted,[[0,0,1,0,0,0,0,0],[0,0,0,0,1,0,0,0]],atol=1e-12)
    np.testing.assert_array_equal(old,p)
