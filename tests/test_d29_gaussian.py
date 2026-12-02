import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from experiments.ret_tracking.d26_angular import angular_objective,profiles
from experiments.ret_tracking.d29_gaussian import audit,candidates,choose,model_residual,partition
from experiments.ret_tracking.run_d29_gaussian import State,valid_variants,selected_models

PA=np.arange(360.,dtype=float)


def g(c,w,a):
    return profiles([[c,w,a]],PA)[0]


@pytest.mark.parametrize("scale",[0,1e-12,1e-4,1.,1000.])
def test_flat_background_only_any_scale(scale):
    y=np.full(len(PA),scale,dtype=float)
    y[2:35]=np.nan
    k,records,stop=choose(candidates(y,PA,True),.1)
    assert k["k"]==0 and k["active"]==0 and k["b"]==pytest.approx(scale)
    assert k["r"]==pytest.approx(0,abs=1e-14)
    w,bg,un=partition([],k["b"],y,PA)
    assert not len(w)
    np.testing.assert_array_equal(bg[np.isfinite(y)],1 if scale else 0)
    np.testing.assert_allclose(bg+un,1)


@pytest.mark.parametrize("offset",[.0,.001,.3])
def test_profiled_analytic_gradient(offset):
    p=np.array([92.,17.,2.,211.,8.,.4])
    pa=PA[12:319]
    y=(profiles(p.reshape(-1,3),PA).sum(0)+offset)[12:319]
    y=y-.0009
    energy=y@y
    fun=lambda x:angular_objective(x,y,pa,energy,True)
    estimated=approx_derivative(lambda x:fun(x)[0],p,method="3-point")
    np.testing.assert_allclose(estimated.ravel(),fun(p)[1],atol=2e-9)
    err,b=model_residual(p.reshape(-1,3),y,pa,True)
    assert b==max(0,np.mean(y-profiles(p.reshape(-1,3),pa).sum(0)))
    if b>0:
        assert abs(err.mean())<1e-15


def test_ownership_keeps_background_competitor_and_original_survivor():
    y=np.ones(len(PA))
    p=[[0,12,2],[181,14,.015]]
    w,b,u,m,bm,um=audit(p,.6,y,PA)
    e=np.repeat(y[:,None]/4.,4,axis=1)
    q=w[:,:,None]*e
    np.testing.assert_allclose(q.sum(0)+b[:,None]*e+u[:,None]*e,e)
    np.testing.assert_allclose(q.sum((1,2)),m)
    reject=m<1.
    assert reject.tolist()==[False,True]
    np.testing.assert_allclose(q[~reject].sum(0)+(b+u+w[reject].sum(0))[:,None]*e,e)
    assert bm>0 and um>=0


def test_feasibility_a2_lookahead_and_budget():
    r=[dict(k=0,active=0,mass=[],j=1.),
       dict(k=1,active=1,mass=[.2],j=.02),
       dict(k=2,active=2,mass=[20.,30.],j=.12),
       dict(k=3,active=2,mass=[20.,30.,0.],j=.03)]
    best,rows,why=choose(r,1.)
    assert best["k"]==2 and not rows[1]["feasible"] and not rows[3]["feasible"]
    assert why=="budget_limit"
    best,_,why=choose([*r[:2],dict(r[2],mass=[.1,30.]),r[2]],1.)
    assert best["k"]==0 and why=="two_non_improvements"
    best,_,_=choose([*r[:2],dict(r[2],mass=[.1,30.]),r[2]],1.,full=True)
    assert best["k"]==2


def test_clear_localized_with_background_and_zero_bg_case():
    for b in (0.,1.):
        y=b+g(359,12,8.)
        fit,*_=choose(candidates(y,PA,True),10)
        assert fit["k"]==1 and fit["mass"][0]>100
        assert fit["b"]==pytest.approx(b,abs=2e-4)
        assert abs((fit["p"][0][0]-359+180)%360-180)<.05


def test_same_pa_sum_annulus_and_diffuse_cannot_be_identified():
    a=np.full((len(PA),128),1/128)
    b=np.zeros_like(a)
    b[:,48]=1
    np.testing.assert_array_equal(a.sum(1),b.sum(1))
    for x in (a,b):
        fit,*_=choose(candidates(x.sum(1),PA,True),10)
        assert fit["k"]==0 and fit["b"]==1
