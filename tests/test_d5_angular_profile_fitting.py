import numpy as np

from experiments.ret_tracking.run_d5_angular_profile_fitting import components, fits, peaks, profiles, PA


def test_masked_projection():
    vals=np.zeros((360,3))
    valid=np.zeros_like(vals,bool)
    vals[0]=[2,3,100]
    valid[0,:2]=True
    (p0,p1),support=profiles(vals,valid,np.arange(3.))
    assert p0[0]==3 and p1[0]==5 and support[0]==2
    assert np.isnan(p0[1:]).all() and np.isnan(p1[1:]).all()


def test_wrapped_profile_peak_and_fit():
    y=components(PA,[[5,359,10]])[0]
    assert peaks(y).tolist()==[359]
    _,p,*_=next(fits(y,peaks(y)))
    np.testing.assert_allclose(p,[[5,359,10]],rtol=1e-6)
