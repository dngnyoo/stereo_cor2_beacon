import numpy as np
import pytest
from scipy.optimize import check_grad

from experiments.ret_tracking.pa_time_model import evaluate, fields, fit, fractions
from experiments.ret_tracking.run_d18_pa_time_fitting import split


@pytest.mark.parametrize("model", ["M1","M2","M3"])
def test_analytic_gradient(model):
    h=np.array([0.,.5,1.5,2.])
    pa=np.arange(0,360,9)
    p=np.array([[355.,16.,.7, .9,.6,1.2]])[:, :5 if model=="M1" else 6]
    if model=="M3":
        p[0,2:]=[.5,1,.8,.15]
    obs=fields(p,h,pa,model)[0][0]*.9
    valid=np.ones_like(obs,bool)
    valid[1,:5]=False
    args=(h,pa,model,obs,valid,1)
    assert check_grad(lambda x:evaluate(x,*args)[0],lambda x:evaluate(x,*args)[1],p.ravel())<1e-5


def test_circular_fit_and_observation_gap():
    h=np.arange(15)*.5
    pa=np.arange(360)
    model=np.array([[358,11,2,3,1.1]])
    y=fields(model,h,pa,"M1")[0][0]
    fitted,result=fit(y,np.ones_like(y,bool),h,pa,"M1",1,0)
    assert result.success
    np.testing.assert_allclose(fitted,model,atol=1e-3)
    assert [s.tolist() for s in split(np.array([1,1,0,1,1,1],bool),
                                     np.array([0,.5,1,1.5,4.,4.5]))]==[[0,1],[3],[4,5]]


@pytest.mark.parametrize("method",["O1","O2"])
def test_lift_conserves_original_radial_evidence(method):
    p=np.array([[[1.,3.],[0.,0.],[2.,0.],[1.,1.]]])
    projection=p.sum(2)
    g=np.array([[[.4,1.,0.,4.]],[[.6,2.,0.,1.]]])
    w,r=fractions(g,projection,np.ones_like(projection,bool),method)
    np.testing.assert_allclose((w[...,None]*p).sum(0)+r[...,None]*p,p)
    np.testing.assert_array_equal(w[:,0,1:3],0)
    assert r[0,0]==pytest.approx(.75 if method=="O2" else 0)
