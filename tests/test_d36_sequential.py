import numpy as np
import pytest

from experiments.ret_tracking.d26_angular import profiles
from experiments.ret_tracking.d29_gaussian import audit, candidates, choose
from experiments.ret_tracking.d36_fit import center_bounds, distance, seeds, sequential, support

PA = np.arange(360.)


@pytest.mark.parametrize("background", [0., 1e-20, .8, 4., 5.])
def test_native_support(background):
    p = [357.,12.,4.]
    g = profiles([p],PA)[0]
    mask = support(p,background,PA,"background")
    np.testing.assert_array_equal(mask,g>background)
    if 0 < background < p[2]:
        width = p[1]*np.sqrt(2*np.log(p[2]/background))
        np.testing.assert_array_equal(mask,abs(distance(PA,p[0]))<width)
    if background == 0:
        assert mask.all()
        assert support(p,background,PA,"background",cap=True).sum() == 49
    if background >= 4.:
        assert not mask.any()
        assert support(p,background,PA,"background",fallback=True).sum() == 25


def test_disconnected_wrap_seed_and_plateau():
    good = np.zeros(360,dtype=bool)
    good[[358,359,0,1,19,20]] = True
    r = np.ones(360)
    assert seeds(r,good) == [19,358]
    assert center_bounds(PA,good,359) == (358.,361.)


@pytest.mark.parametrize("policy", ["B0","B1/M0","B1/M1"])
def test_frozen_gaussians_and_full_domain_accounting(policy):
    y = 2+profiles([[355,7,14],[79,12,9]],PA).sum(axis=0)
    y[26:37] = np.nan
    result = sequential(y,PA,"background",0.,policy=policy,trace=True)
    p = np.asarray(result["p"])
    assert result["k"] == 2
    valid = np.isfinite(y)
    r = y[valid]-profiles(p,PA[valid]).sum(axis=0)-result["b"]
    assert result["r"] == pytest.approx(r@r/(y[valid]@y[valid]),abs=1e-13)
    for step in result["history"]:
        np.testing.assert_allclose(np.asarray(step["parameters"]).reshape(-1,3),p[:step["k"]])
        assert not np.any(np.asarray(step["available"])[~valid])
    if policy == "B0":
        assert result["b"] == result["history"][1]["background"]
    else:
        assert result["b"] == pytest.approx(max(0.,np.mean(y[valid]-profiles(p,PA[valid]).sum(axis=0))))
    w,b,u,*_ = audit(p,result["b"],y,PA)
    np.testing.assert_allclose(w.sum(axis=0)+b+u,1.)
    assert w[0,75] > 0


def test_empty_input_and_unqualified_addition():
    assert sequential(np.full(360,np.nan),PA,"background",0)["stop"]=="domain_exhausted"
    assert sequential(np.ones(360),PA,"background",0)["k"]==0
    y = profiles([[30,10,2]],PA)[0]
    assert sequential(y,PA,"none",0,cut=1000,trace=True)["attempts"][0]["rejection"]=="mass"


def test_joint_reference_count_and_alpha_zero():
    y=1+profiles([[10,10,15],[120,9,6]],PA).sum(axis=0)
    path=list(candidates(y,PA,True))
    chosen,_,_=choose(path,100)
    assert chosen["k"]==2
    seq=sequential(y,PA,"sigma",0,trace=True)
    assert all(a["gain"]>0 for a in seq["attempts"] if a.get("selected"))
