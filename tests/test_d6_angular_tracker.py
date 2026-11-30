import numpy as np

from experiments.ret_tracking.d6_angular_tracker import Tracker, angular_fit, owners
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling
from experiments.ret_tracking.run_d5_angular_profile_fitting import PA, components


def test_wraparound_and_missing_lifecycle():
    tracker=Tracker()
    fit,_,_=angular_fit(components(PA,[[4,359,12]])[0])
    ids,_=tracker.step(fit,0)
    later=np.array([[4.,1.,12.]])
    np.testing.assert_equal(ids,tracker.step(later,30)[0])
    for t in (60,90,120):
        new,records=tracker.step(np.empty((0,3)),t)
        assert len(new)==0
        assert records[0][1]==("TERMINATED" if t==120 else "PREDICTED")
    assert tracker.step(later,150)[0][0]!=ids[0]


def test_ownership_requires_positive_evidence_and_observed_candidate():
    sampler=PatchSampling((8,8),3.5,3.5,np.arange(8))
    valid=np.ones((360,8),bool)
    detected=np.ones((2,2),bool)
    rd=np.ones((8,8),bool)
    pars=np.array([[1.,0.,20.]])
    for signal,count in ((np.ones_like(valid,float),4),(np.zeros_like(valid,float),0)):
        g,_,unsupported=owners(signal,valid,rd,detected,sampler,pars,np.array([8]))
        assert np.count_nonzero(g["O1_full"])==count
        assert unsupported==4-count
    g,_,_=owners(np.ones_like(valid,float),valid,rd,detected,sampler,np.empty((0,3)),np.array([],int))
    assert all(not x.any() for x in g.values())
