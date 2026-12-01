import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d1f_temporal_decay_engine import (
    compute_d1f_polarity_pair, compute_d1f_volumes_at_t,
)
from experiments.ret_tracking.d22_online_evidence import project
from experiments.ret_tracking.d23_static_synthetic import RADIUS,RSUN,UTC,V,sample
from experiments.ret_tracking.run_d24_polarity_fusion import (
    D22,D23,BASE,read,independent,combine_channels,verify_bounds,
)
from experiments.ret_tracking.d24_fusion_synthetic import precision_recall


def channels(scores):
    v=np.asarray(scores,dtype=np.float32)[None,None,:]
    return dict(d_neff=v,n_valid=np.isfinite(v).astype(int),n_eff=np.isfinite(v).astype(np.float32),
                rho_opt=np.full_like(v,28.),s_out_neff=v,s_stat_neff=np.zeros_like(v),
                sum_w=np.isfinite(v).astype(float))


def test_fusion_of_independent_winners_and_same_velocity():
    p,n=channels([5,-1,2]),channels([-2,4,2])
    vel=np.array([20,40,60])
    valid=np.array([[True]])
    P,N=(project(x,valid,vel) for x in (p,n))
    f3,f4=independent(P,N)
    f5,*_=combine_channels(p,n,valid,vel)
    assert f3["evidence"].item()==9
    assert "velocity" not in f3
    assert f4["evidence"].item()==5 and f4["winner"].item()==1
    assert f4["velocity"].item()==20 and f5["velocity"].item()==20
    assert f5["positive"].item()==5 and f5["negative"].item()==0
    assert verify_bounds(P,N,f3,f4,f5)==0
    # F5 can select a third channel with shared useful scores.
    p,n=channels([5,-1,3]),channels([-2,4,3])
    f5,*_=combine_channels(p,n,valid,vel)
    assert f5["evidence"].item()==6 and f5["velocity"].item()==60


def test_invalid_channels_are_not_zero_and_ambiguity_is_preserved():
    vel=np.array([20,40,60])
    current=np.array([[True]])
    p,n=channels([8,np.nan,1]),channels([np.nan,8,2])
    f5,vp,vn,joint=combine_channels(p,n,current,vel)
    assert f5["evidence"].item()==3 and f5["velocity"].item()==60
    np.testing.assert_array_equal(joint,vp&vn)
    P,N=(project(x,current,vel) for x in (p,n))
    _,f4=independent(P,N)
    assert f4["winner"].item()==3 and np.isnan(f4["velocity"]).item()
    assert f4["positive"].item()+f4["negative"].item()==8
    n=channels([np.nan,8,np.nan])
    none,*_=combine_channels(p,n,current,vel)
    assert not none["valid"].item() and np.isnan(none["evidence"]).item()


def test_paired_max_static_preserves_independent_optima_and_domains():
    z,mask,*_=sample("signed_rd",500,UTC,104.,1.8,0.,"signed_rd")
    mask[3:6,71:77]=False
    args=(mask,RADIUS,UTC,len(UTC)-1,np.arange(len(UTC)),V,RSUN)
    x=[np.maximum(z,0),np.maximum(-z,0)]
    p,n=compute_d1f_polarity_pair(*x,*args)
    for field,a in zip(x,(p,n)):
        old=compute_d1f_volumes_at_t(field,*args,tau_hours=3.)
        for key in old:
            np.testing.assert_array_equal(a[key],old[key])
    mm=np.isfinite(p["rho_opt"]) & np.isfinite(n["rho_opt"])
    assert np.any(mm & (p["rho_opt"]!=n["rho_opt"]))
    f5,vp,vn,_=combine_channels(p,n,mask[-1].T,V)
    np.testing.assert_array_equal(vp,vn)
    P,N=(project(x,mask[-1].T,V) for x in (p,n))
    f3,f4=independent(P,N)
    assert verify_bounds(P,N,f3,f4,f5)==0
    a=project(compute_d1f_volumes_at_t(abs(z),*args,tau_hours=3.),mask[-1].T,V)
    assert np.nanmax(abs(a["evidence"]-f5["evidence"]))>.01


def test_fast_path_preserves_eligibility_and_ret_is_causal():
    z,m,*_=sample("bright",500,UTC,104.,2.,0.,"bright")
    m[:]=True
    i=6
    tail=np.concatenate((z[:i+1],np.ones_like(z[i+1:])*1000))
    win,_=get_trailing_window_indices(UTC,i,6.)
    out=compute_d1f_polarity_pair(z,-z*0,m,RADIUS,UTC,i,win,V,RSUN)
    changed=compute_d1f_polarity_pair(tail,np.full_like(tail,0.),m,RADIUS,UTC,i,win,V,RSUN)
    for a,b in zip(out,changed):
        np.testing.assert_array_equal(a["d_neff"],b["d_neff"])
    _,vp,vn,_=combine_channels(*out,m[i].T,V)
    np.testing.assert_array_equal(vp,vn)
    assert np.isnan(out[1]["rho_opt"]).all()


def test_archived_baseline_reuse_and_untouched_d22_evidence():
    keys=("evidence","publication_valid")
    for i,mode in enumerate(BASE):
        same=read(D23,"20101212",mode,keys)
        with np.load(D22/"20101212"/f"E{i}"/"evidence.npz") as old:
            for key in keys:
                np.testing.assert_array_equal(same[key],old[key])


def test_precision_recall_uses_shared_ties():
    score=np.array([5.,5.,0.])
    truth=np.array([True,False,True])
    _,p,r,ap,high=precision_recall(score,truth)
    np.testing.assert_allclose(p,[.5,2/3])
    np.testing.assert_allclose(r,[.5,1.])
    assert np.isclose(ap,7/12) and high==0
