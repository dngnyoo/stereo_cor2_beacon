import numpy as np

from experiments.ret_tracking.d22_online_evidence import PolarGridGeometry, OutwardState, polarities, project
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.ret_evidence_engine import (
    apply_spatial_gaussian_spreading, compute_pixel_evidence, sample_polar_evidence,
)
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


def test_polarity_before_interpolation_preserves_positive_and_absolute_identity():
    y,x=np.indices((256,256))
    signed=((x+y)%3-1).astype(np.float32)
    good=(x-128)**2+(y-127)**2<120**2
    grid=PolarGridGeometry(128.,127.)
    polar,valid=polarities(signed,good,grid)
    original,original_valid=sample_polar_evidence(
        apply_spatial_gaussian_spreading(compute_pixel_evidence(signed,good),good,2.),good,grid)
    np.testing.assert_array_equal(valid,original_valid)
    np.testing.assert_array_equal(polar[0],original)
    np.testing.assert_allclose(polar[0]+polar[1],polar[2],atol=1e-6)
    post_sign,_=sample_polar_evidence(apply_spatial_gaussian_spreading(signed,good,2.),good,grid)
    assert np.max(abs(polar[0]-post_sign.clip(0)))>.1


def velocities_for_step(step,dt,rsun=8.):
    return np.array([step/(kms_to_px_per_sec(1.,rsun)*dt)])


def test_integer_motion_exact_outward_moments_and_matched_static():
    dt=900.
    r=np.arange(10.,20.,dtype=np.float32)
    v=velocities_for_step(1.,dt)
    times=np.array([0.,dt,2*dt])
    p=np.zeros((3,len(r),4),np.float32)
    p[np.arange(3),np.arange(3)+2,0]=1.
    valid=np.ones_like(p,bool)
    state=OutwardState(r,v,8.,4,3.)
    for i,t in enumerate(times):
        state.step(t,p[i].T,valid[i].T)
    direct=compute_d1f_volumes_at_t(p,valid,r,times,2,np.arange(3),v,8.,tau_hours=3.)
    outward,ne,n,w=state.read()
    np.testing.assert_allclose(outward,direct["s_out_neff"],atol=2e-6)
    np.testing.assert_allclose(ne,direct["n_eff"],atol=2e-6)
    np.testing.assert_allclose(n,direct["n_valid"],atol=2e-6)
    assert direct["s_stat_neff"][0,4,0]<outward[0,4,0]
    a=project(direct,valid[-1].T,v)
    assert a["evidence"][0,4]>0 and a["evidence"][-1,4]==0


def test_fractional_shift_diffusion_and_no_wrap():
    r=np.arange(15.,30.,dtype=np.float32)
    v=velocities_for_step(.5,1000.)
    state=OutwardState(r,v,8.,1,3.)
    val=np.ones((1,len(r)),bool)
    x=np.zeros_like(val,dtype=float)
    x[0,3]=1.
    state.step(0,x,val)
    state.step(1000,np.zeros_like(x),val)
    state.step(2000,np.zeros_like(x),val)
    e=state.states[0,0,:,0]
    assert np.count_nonzero(e)==3 and np.argmax(e)==4 and e[4]<np.exp(-2000/10800)
    state.step(6000,np.zeros_like(x),np.zeros_like(val))
    assert state.states[0,0,0,0]==0


def test_missing_decay_gamma_squared_and_gap_reset():
    r=np.arange(10.,15.,dtype=np.float32)
    v=np.array([0.])
    m=OutwardState(r,v,8.,1,3.)
    s=np.ones((1,len(r)),bool)
    x=s.astype(float)
    m.step(0,x,s)
    m.step(1200,x,~s)
    e,w,w2,n=m.states
    gamma=np.exp(-1200/10800)
    np.testing.assert_allclose(e,gamma,rtol=1e-7)
    np.testing.assert_allclose(w,gamma,rtol=1e-7)
    np.testing.assert_allclose(w2,gamma**2,rtol=1e-7)
    np.testing.assert_array_equal(n,1.)
    m.step(6000,x,~s)
    assert not m.states.any()
    ts=np.array([0.,1000.,2200.,8000.])
    np.testing.assert_array_equal(get_trailing_window_indices(ts,1,None)[0], [0,1])
    np.testing.assert_array_equal(get_trailing_window_indices(ts,3,None)[0], [3])


def test_direct_is_causal_with_irregular_and_missing_support():
    r=np.arange(12.,21.,dtype=np.float32)
    t=np.array([0.,800.,2310.,3400.])
    p=np.random.default_rng(81).uniform(size=(4,len(r),3)).astype(np.float32)
    valid=np.ones_like(p,bool)
    valid[1]=False
    valid[2,1:4,0]=False
    win=get_trailing_window_indices(t,2,None)[0]
    assert win.tolist()==[0,1,2]
    v=np.array([20.,200.,600.])
    original=compute_d1f_volumes_at_t(p,valid,r,t,2,win,v,8.,tau_hours=3.)
    newer=p.copy()
    newer[-1]*=1000
    changed=compute_d1f_volumes_at_t(newer,valid,r,t,2,win,v,8.,tau_hours=3.)
    for key in ("d_neff","s_out_neff","s_stat_neff","n_valid","n_eff"):
        np.testing.assert_array_equal(original[key],changed[key])
    assert original["n_valid"].max()==2
    assert not project(original,valid[2].T,v)["valid"][0,1:4].any()
