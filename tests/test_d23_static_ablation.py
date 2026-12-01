import numpy as np

from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d23_static_synthetic import sample, RADIUS, RSUN, UTC, V
from experiments.ret_tracking.run_d23_static_ablation import select


def volume(p, mask, *, t=UTC, ablate=True, outward_only=False):
    return compute_d1f_volumes_at_t(p,mask,RADIUS,t,len(UTC)-1,np.arange(len(UTC)),V,RSUN,3.,
                                  static_ablation=ablate,outward_only=outward_only)


def motion(kind="bright", ratio=0):
    return sample(kind,500,UTC,104.,2.,ratio,kind)[:2]


def test_d23_maximum_static_exact_with_holes_and_polarity():
    p,m=motion("mixed_pair",2)
    m[3:9,55:65]=False
    for values in (np.maximum(p,0),np.maximum(-p,0),abs(p)):
        original=volume(values,m,ablate=False)
        new=volume(values,m)
        for key in original:
            np.testing.assert_array_equal(original[key],new[key])
        valid=(new["n_valid"]>0)&m[-1].T[...,None]
        assert np.any((new["local_n_valid"]<new["n_valid"])&valid)
        matched=valid&(new["local_n_valid"]==new["n_valid"])
        np.testing.assert_allclose(new["local_outward"][matched],new["s_out_neff"][matched],atol=1e-7)


def test_d23_s1_bypasses_static_and_s3_changes_signed_curve():
    p,m=motion()
    new=volume(p,m)
    standalone=volume(p,m,ablate=False,outward_only=True)
    assert np.isnan(standalone["s_stat_neff"]).all()
    np.testing.assert_array_equal(new["s_out_neff"],standalone["d_neff"])
    np.testing.assert_allclose(new["half_diff"],new["s_out_neff"]-.5*new["s_stat_neff"],atol=2e-7)
    for mode,key in enumerate(("d_neff","s_out_neff","local_diff","half_diff")):
        x=select(new,m[-1].T,V,mode)
        valid=x["valid"]
        expected=np.where(np.isfinite(new[key]),new[key],-1e9)
        np.testing.assert_array_equal(x["velocity"][valid],V[expected.argmax(axis=-1)][valid])
        np.testing.assert_array_equal(x["evidence"][valid],np.maximum(expected.max(axis=-1)[valid],0))


def test_d23_local_common_support_recomputes_both_scores():
    p,m=motion()
    r=82
    m[4:9,r]=False
    v=volume(p,m)
    for j,speed in enumerate(V):
        from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
        radii=RADIUS[r]+kms_to_px_per_sec(speed,RSUN)*(UTC-UTC[-1])
        traj=np.array([np.interp(x,RADIUS,mask[:,0],left=0,right=0) for x,mask in zip(radii,m)])>=.5
        common=traj & m[:,r,0]
        weights=np.exp((UTC[common]-UTC[-1])/10800.)
        neff=weights.sum()**2/(weights**2).sum()
        out=np.array([np.interp(x,RADIUS,e[:,0]) for x,e in zip(radii[common],p[common])])
        np.testing.assert_allclose(v["local_n_eff"][0,r,j],neff,rtol=1e-6)
        np.testing.assert_allclose(v["local_outward"][0,r,j],weights@out/np.sqrt(neff),atol=1e-6)
        np.testing.assert_allclose(v["local_static"][0,r,j],weights@p[common,r,0]/np.sqrt(neff),atol=1e-6)
    assert np.all(v["local_n_valid"][0,r]<=v["n_valid"][0,r])
    m[:,r]=False
    v=volume(p,m)
    assert np.isnan(v["local_diff"][0,r]).all()
    assert not select(v,m[-1].T,V,2)["valid"][0,r]


def test_d23_stationary_rejection_moving_retention_and_range():
    p,m=sample("stationary",0,UTC,104.,2.,0,"stationary_positive")[:2]
    stationary=volume(p,m)
    assert select(stationary,m[-1].T,V,1)["evidence"][0,82]>.5
    assert select(stationary,m[-1].T,V,0)["evidence"][0,82]==0
    assert select(stationary,m[-1].T,V,2)["evidence"][0,82]==0
    p,m=motion("mixed",4)
    v=volume(p,m)
    x=select(v,m[-1].T,V,0)
    assert x["evidence"][0,82]>0
    j=np.where(V==500)[0][0]
    assert v["radius_max"][0,82,j]==104.
    assert v["candidate_count"][0,82,j]>1


def test_d23_polarity_statistic_inequality_and_future_exclusion():
    p,m=motion("mixed_pair",2)
    inputs=[np.maximum(p,0),np.maximum(-p,0),abs(p)]
    a,b,c=[volume(x,m) for x in inputs]
    np.testing.assert_allclose(a["s_out_neff"]+b["s_out_neff"],c["s_out_neff"],atol=1e-6)
    ok=np.isfinite(c["s_stat_neff"])
    assert np.all(c["s_stat_neff"][ok]<=(a["s_stat_neff"]+b["s_stat_neff"])[ok]+1e-6)
    after=np.concatenate((inputs[0],np.full_like(inputs[0][:1],500)))
    v=compute_d1f_volumes_at_t(after,np.concatenate((m,m[:1])),RADIUS,np.r_[UTC,UTC[-1]+1800],
                               len(UTC)-1,np.arange(len(UTC)),V,RSUN,3.,static_ablation=True)
    np.testing.assert_array_equal(v["d_neff"],a["d_neff"])
