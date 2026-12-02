from collections import defaultdict

import numpy as np

from experiments.ret_tracking.d27_volume import HOUR
from experiments.ret_tracking.d28_tracker import observe,Tracker,scores
from experiments.ret_tracking.d28_transport import qualify,quantiles,deposit,overlap,transport
from experiments.ret_tracking.run_d28_velocity import load,save_state,restore
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec

PA=np.arange(0.,360.,10.)
R=np.arange(22.,123.)
V=np.arange(20.,2001.,20.)
RS=9.


def test_qualification_uses_owned_mass_and_returns_without_renormalization():
    e=np.array([[1.,2.],[0.,1.]])
    w=np.array([[.1,0],[.5,.2]])
    r=1-w.sum(0)
    q,m,s,left=qualify(w,r,e,.7)
    np.testing.assert_array_equal(s,[False,True])
    np.testing.assert_allclose(q[s].sum(0)+left[:,None]*e,e,atol=1e-12)
    np.testing.assert_allclose(m,[.3,1.7])
    np.testing.assert_array_equal(q[1],w[1,:,None]*e)


def test_transport_zero_integer_fractional_collisions_and_boundaries():
    q=np.array([[0.,4.,1.,2.,3.],[0.,0.,0.,0.,4.]])
    valid=np.ones(q.shape,bool)
    same,s=deposit(q,np.zeros_like(q),valid)
    np.testing.assert_array_equal(same,q)
    assert s[0]==q.sum()
    integer,account=deposit(q,np.ones_like(q),valid)
    np.testing.assert_array_equal(integer[:,1:],q[:,:-1])
    assert account[1]==7
    delta=np.array([[0.,1.5,.5,.5,np.nan],[0.,0.,0.,0.,.5]])
    valid[0,3]=False
    out,m=deposit(q,delta,valid)
    np.testing.assert_allclose(out[0,2],2.5)
    np.testing.assert_allclose(m,[5.5,2.,3.5,3.])
    assert out[1,4]==2. and out[0,3]==0.


def test_uniform_valid_displacement_matches_backward_interpolation():
    q=np.zeros((2,101));q[0,10:13]=[1.,4.,3.]
    speed=500.
    dt=1.3/kms_to_px_per_sec(speed,RS)
    out,_=transport(q,speed,np.ones_like(q,bool),R,RS,dt)
    np.testing.assert_allclose(out[0],np.interp(R-1.3,R,q[0],left=0,right=0),atol=2e-14)
    assert out[1].sum()==0.


def test_weighted_quantiles_and_missing_velocity():
    q=np.array([[.2,2.,1.,.4]])
    v=np.array([[200.,300.,500.,np.nan]])
    qv,f=quantiles(q,v)
    assert qv[1]==300. and 0<f<1
    a=np.ones((2,101)); valid=np.ones_like(a,bool)
    pred,stats=transport(a,np.nan,valid,R,RS,1800.)
    assert pred.sum()==0. and stats[3]==202
    assert overlap(pred,a,a.sum())==0


def example(i,pos,speed,scale=1.):
    p=np.array([[110.,13.,9.*scale]])
    y=9.*scale*np.exp(-.5*((PA-110)/13)**2)
    radial=np.exp(-.5*((R-pos)/1.7)**2)
    e=y[:,None]*radial/radial.sum()
    return observe(i,i*HOUR//2,p,PA,e,np.ones(e.shape,bool),y,np.full(e.shape,speed),.1)[0]


def test_independent_prediction_rejects_accidental_exhaustive_match(tmp_path):
    a=example(0,50,160.)
    b=example(1,72,160.)
    row=scores(a,b,PA,R,V,RS,defaultdict(float))[0]
    assert row["V0"]>.75 and max(row["V1"],row["V2"],row["V3"])<.25
    assert row["V3"]==min(row["forward"],row["backward"])
    tr=Tracker(.1)
    tr.update(a,True,PA,R,V,RS)
    save_state(tmp_path/"state.npz",tr)
    r=restore(tmp_path/"state.npz")
    tr.update(b,True,PA,R,V,RS)
    b_new=example(1,72,160.)
    r.update(b_new,True,PA,R,V,RS)
    assert b.frame.ids["E0-V0"].tolist()==[1]
    assert b.frame.ids["E1-V2"].tolist()==[2]
    for k in b.frame.ids:
        np.testing.assert_array_equal(b.frame.ids[k],b_new.frame.ids[k])


def test_verified_f0_positive_velocity_map():
    d,params,r,rs,v,*_=load("20101212")
    np.testing.assert_array_equal(np.isfinite(v),(d.evidence>0)&d.valid)
    assert np.isin(v[np.isfinite(v)],V).all()
