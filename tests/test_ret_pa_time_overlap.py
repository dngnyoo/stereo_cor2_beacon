import numpy as np
import pytest
from matplotlib import pyplot as plt, dates as mdates
from scipy.optimize import check_grad

from experiments.ret_tracking.pa_time_overlap import measures, overlap, objective, search
from experiments.ret_tracking.pa_time_model import fields
from experiments.ret_tracking.d20_overlap_figures import add_marker, panel
from experiments.ret_tracking import render_raw_evidence_projections as raw


@pytest.mark.parametrize("kind",["min","cos"])
def test_gradients_validity_lambda_zero_and_embedding(kind):
    pa=np.arange(0.,360,12)
    h=np.arange(9)*.5
    params=np.array([[359,18,.7,1.2,.8,1.1],[41,23,.4,2.3,1.,.7]])
    fs=fields(params,h,pa,"M2")[0]
    obs=fs.sum(0)*1.1
    mask=np.ones_like(obs,bool)
    mask[3,1:10]=False
    args=(obs,mask,h,pa,"M2",kind,.07,1.,0.)
    assert check_grad(lambda q:objective(q,*args)[0],lambda q:objective(q,*args)[1],params.ravel())<1e-5
    a=measures(fs[:,mask],obs[mask],kind,0)
    assert a[2]==a[0]
    zero=np.vstack((params,params[-1]))
    zero[-1,2]=0
    x=fields(zero,h,pa,"M2")[0]
    np.testing.assert_array_equal(x.sum(0),fs.sum(0))
    np.testing.assert_allclose(measures(x[:,mask],obs[mask],kind,.1),measures(fs[:,mask],obs[mask],kind,.1))
    kept, rows, _=search(obs,mask,h,pa,"M2",kind,.1,kmax=3,budget=25)
    assert all(a["j"]>=b["j"] for a,b in zip(rows,rows[1:]))
    assert fields(kept[-1],h,pa,"M2")[0][0,:,0].max()>0


def test_overlap_duplicate_separated_and_near_zero():
    a=np.array([1.,2.,0.])
    b=np.array([0.,0.,3.])
    for kind in ("min","cos"):
        assert overlap(np.stack([a,b]),3.,kind)[0]==0
        assert overlap(np.stack([a,a]),3.,kind)[0]==pytest.approx(1.)
        assert overlap(np.stack([a,0*a]),3.,kind)[0]==0
    assert overlap(np.stack([a,1e-90*a]),3.,"cos")[0]==pytest.approx(1.)
    assert overlap(np.stack([a,1e-90*a]),3.,"min")[0]==pytest.approx(1e-90)


def test_duplicate_smoothing_bound_and_zero_normalization():
    g=np.array([[0.,1.,3.],[.3,1.,2.]])
    eps=1e-5
    exact=overlap(g,4,"min")[0]
    smooth=overlap(g,4,"min",eps)[0]
    assert abs(exact-smooth)<3*eps/8
    assert measures(np.zeros((2,3)),np.zeros(3),"cos",.1)==(0.,0.,0.)


def test_marker_preserves_full_mesh_and_utc_domain():
    ns=np.array(["2010-12-12T05:54","2010-12-12T06:24","2010-12-12T06:54"],dtype="datetime64[ns]")
    times=mdates.date2num(ns)
    values=np.arange(9,dtype=float).reshape(3,3)
    fig,ax=plt.subplots()
    m=panel(ax,times,np.arange(3),values,raw.norm(values),"Previous residual")
    box=ax.get_xlim(),ax.get_ylim()
    payload=m.get_array().copy()
    add_marker(ax,ns[1].astype(np.int64),1)
    assert (ax.get_xlim(),ax.get_ylim())==box
    np.testing.assert_array_equal(m.get_array(),payload)
    assert m.get_array().count()==values.size
    assert ax.collections[-1].get_offsets()[0,0]==pytest.approx(times[1])
    plt.close(fig)
