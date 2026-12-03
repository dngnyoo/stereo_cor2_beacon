import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from experiments.ret_tracking.d26_angular import angular_objective
from experiments.ret_tracking.d29_gaussian import candidates,choose
from experiments.ret_tracking.d35_fit import fit,objective,overlap_terms,profiles


@pytest.mark.parametrize("name",["O1","O2","O3"])
def test_gradient_and_exact_direct_reference(name):
    pa=np.arange(360.)
    y=profiles([[358.,19.,3.],[21.,8.,2.]],pa).sum(0)+.5
    p=np.array([[356.17,17.91,2.73],[20.33,9.17,1.48]])
    x=p.ravel()
    a,b=objective(x,y,pa,y@y,name,.01)
    dx=approx_derivative(lambda q:objective(q,y,pa,y@y,name,.01)[0],x,method="3-point")
    np.testing.assert_allclose(b,dx,atol=2e-7,rtol=1e-5)
    for z,s in ((x,0.),(x[:3],.01),(x[:0],.1)):
        val,grad=objective(z,y,pa,y@y,name,s)
        ref,g=angular_objective(z,y,pa,y@y,True)
        assert val==ref
        np.testing.assert_array_equal(grad,g)


def test_containment_scale_and_zero_active_component():
    g=np.array([[.1,.25,.3],[2.,2.,2.],[0,0,0.]])
    y=np.ones(3)
    p,d=overlap_terms(g,y,"O3")
    assert p==[1.,0.,0.]
    assert not d.any()
    for name in ("O1","O2","O3"):
        a,b=overlap_terms(g[:2]*1e-9,y,name)
        assert np.isfinite(a+b.ravel().tolist()).all()
        e,_=overlap_terms(g,np.zeros(3),name)
        assert e==[]


def test_lambda_zero_path_and_determinism():
    pa=np.arange(360.)
    y=profiles([[48.,15.,9.],[90.,17.,14.]],pa).sum(0)+.25
    native=choose(list(candidates(y,pa,True)),100.)[0]
    assert all(fit(y,pa,"O3",0.)[0][k]==native[k] for k in ("p","r","j","b","mass"))
    a=fit(y,pa,"O3",.01)[0]
    b=fit(y,pa,"O3",.01)[0]
    assert (a["p"],a["j"],a["b"])==(b["p"],b["j"],b["b"])


def test_identical_profiles_and_equal_mass_containment_are_finite():
    pa=np.arange(360.)
    p=np.array([[359.,1.,1e-8],[359.,1.,1e-8]])
    y=profiles(p,pa).sum(0)
    g=profiles(p,pa)
    for method in ("O1","O2","O3"):
        value,grad=objective(p.ravel(),y,pa,y@y,method,.1)
        assert np.isfinite(value) and np.isfinite(grad).all()
    terms,gradient=overlap_terms(g,y,"O3")
    assert terms==[1.]
    np.testing.assert_array_equal(gradient,np.zeros_like(g))
