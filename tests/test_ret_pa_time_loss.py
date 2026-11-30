from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import check_grad

from experiments.ret_tracking.pa_time_loss import LOSSES, objective, penalty_path, problem, sweep
from experiments.ret_tracking.pa_time_model import fields, fractions
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling, assign, patch_scores
from experiments.ret_tracking.run_d19_loss_selection import patch_cache, score


@pytest.mark.parametrize("loss", LOSSES)
def test_objective_embedding_gradients_and_heldout_isolation(loss):
    pa=np.arange(0.,360,12)
    h=np.arange(7)*.5
    pars=np.array([[358.,16.,1.,1.5,.7,1.]])
    y=fields(pars,h,pa,"M2")[0][0]
    y[:,10:]=0
    mask=np.ones_like(y,bool)
    mask[4]=False
    p=np.vstack([pars,[0,22,0,0,.5,.5]])
    np.testing.assert_array_equal(fields(p,h,pa,"M2")[0].sum(0),fields(pars,h,pa,"M2")[0][0])
    np.testing.assert_allclose(objective(y[mask],np.zeros(mask.sum()),loss),
                               problem(p[1:].ravel(),y,mask,h,pa,"M2",loss,1,1)[0])
    q=pars.ravel()+.04
    args=(y,mask,h,pa,"M2",loss,1,1)
    assert check_grad(lambda x:problem(x,*args)[0],lambda x:problem(x,*args)[1],q)<3e-5
    altered=y.copy()
    altered[~mask]=1e4
    a,curve,_,_=sweep(y,mask,h,pa,"M2",loss,3,iterations=24)
    b,other,_,_=sweep(altered,mask,h,pa,"M2",loss,3,iterations=24)
    assert np.all(np.diff(curve)<=0)
    np.testing.assert_array_equal(curve,other)
    for x,z in zip(a,b):
        np.testing.assert_array_equal(x,z)


def test_penalty_path_and_zero_components():
    values=np.array([1.,.4,.3,.1,.1])
    path=penalty_path(values)
    for k,lo,hi in path:
        for x in (lo,(lo+hi)/2 if np.isfinite(hi) else lo+1):
            assert values[k]+x*k==pytest.approx((values+x*np.arange(len(values))).min())
    assert [k for k,lo,hi in path if hi>lo]==[0,1,3]
    y=np.zeros((3,10))
    maps,losses,_,add=sweep(y,np.ones_like(y,bool),np.arange(3),np.arange(10),"M1","L2",3)
    assert not losses.any() and not maps[-1][:,2].any() and all(x["fallback"] for x in add)


def test_roi_patch_cache_exact_d18_contract_and_o2_conservation():
    rng=np.random.default_rng(19)
    r=np.arange(3,125)
    p=rng.random((360,len(r)))
    valid=np.ones((1,*p.shape),bool)
    states=np.zeros((1,64,64),np.int32)
    states[0,22:29,24:28]=1
    data=SimpleNamespace(geometry=SimpleNamespace(sx=127.,sy=127.),states=states,valid=np.ones((1,256,256),bool))
    sampler=PatchSampling((256,256),127,127,r)
    f=rng.random((2,1,360))
    w,res=fractions(f,p.sum(1)[None],np.ones((1,360),bool),"O2")
    allocation=np.vstack([w[:,0],res[0]])[:,:,None]*p
    np.testing.assert_allclose(allocation.sum(0),p,atol=1e-14)
    y,x=np.nonzero(states[0])
    baseline,c=patch_scores(sampler.sample(allocation),sampler.support(valid[0],data.valid[0]),y,x)
    out=score(p,w[:,0],res[0],patch_cache(data,valid,r)[0],np.array([1,2]))
    np.testing.assert_array_equal(out[4],c)
    np.testing.assert_allclose(out[5],baseline,atol=1e-14)
    np.testing.assert_array_equal(out[2],assign(baseline[:-1],baseline[-1],c,np.array([1,2]),True)[0])
