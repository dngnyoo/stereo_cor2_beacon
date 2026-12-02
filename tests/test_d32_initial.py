from dataclasses import dataclass

import numpy as np

from experiments.ret_tracking.d30_synthetic import PA,RADIUS,SPEEDS,RSUN,generate
from experiments.ret_tracking.d31_global import GlobalTracker
from experiments.ret_tracking.d32_initial import segments,splice
from experiments.ret_tracking.d32_review import overlay
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.run_d23_static_ablation import select


def test_boundaries_use_actual_history_and_not_midnight_or_middle_qc():
    n=10**9
    times=(np.array([0,1800,3600,8100,12601,14400])*n).astype(np.int64)
    eligible=[True,False,True,True,True,True]
    flag,sid,history,scoring_first=segments(times,eligible)
    np.testing.assert_array_equal(flag,[True,False,False,False,True,False])
    np.testing.assert_array_equal(sid,[0,0,0,0,1,1])
    np.testing.assert_array_equal(history,[1,2,3,4,1,2])
    np.testing.assert_array_equal(scoring_first,flag)
    np.testing.assert_array_equal(segments(times[:4],eligible[:4])[0],flag[:4])


def test_segment_boundary_and_first_eligible_are_independent_flags():
    flag,seg,history,scoring=segments(np.array([0,1800,9900,11700])*10**9,[True,True,False,True])
    np.testing.assert_array_equal(flag,[True,False,False,True])
    np.testing.assert_array_equal(scoring,[True,False,True,False])
    np.testing.assert_array_equal(history,[1,2,1,2])


def test_one_observation_cancellation_and_half_static():
    r=np.arange(22.,29.)
    a=np.ones((1,len(r),4),np.float32)
    a[0,3,0]=6
    v=np.ones_like(a,bool)
    velocity=np.array([20.,100.,200.])
    value=compute_d1f_volumes_at_t(a,v,r,np.array([0.]),0,np.array([0]),velocity,12.,3.,static_ablation=True)
    before,no,half=[select(value,v[0].T,velocity,k) for k in (0,1,3)]
    np.testing.assert_allclose(before["evidence"],0,atol=2e-6)
    np.testing.assert_allclose(no["evidence"],a[0].T)
    np.testing.assert_allclose(half["evidence"],.5*no["evidence"],atol=2e-6)


@dataclass
class Data:
    evidence: np.ndarray
    projection: np.ndarray


def test_splice_only_complete_observation_and_preserve_zero_and_mask():
    mask=np.array([[[True,False],[True,True]],[[True,False],[True,True]]])
    def arch(a):
        z=np.where(mask,a,np.nan).astype(np.float32)
        from experiments.ret_tracking.d32_initial import d29
        return dict(evidence=z,valid=mask,publication_valid=mask,pair=np.arange(2),utc_ns=np.arange(2),
                    radius_px=np.arange(2),radius_rsun=np.arange(2),channels_kms=np.arange(2),
                    pa_time_sum=d29.raw.project(z,mask,2)[0])
    base,alt=arch(1.),arch(2.)
    data=Data(np.where(mask,base["evidence"],0.),base["pa_time_sum"])
    new=splice(data,base,alt,np.array([True,False]))
    np.testing.assert_array_equal(new.evidence[0],[[2,0],[2,2]])
    np.testing.assert_array_equal(new.evidence[1],data.evidence[1])


def test_appearance_can_support_later_tracking_but_never_self_confirm():
    for case in ("outward","single","inward"):
        t=GlobalTracker(PA,RADIUS,SPEEDS,RSUN)
        ids=[]
        for f,_,available in list(generate(case))[:3]:
            ids.append(t.update(f,available)[0].tolist())
        assert ids[0]==[0]
        if case=="outward":
            assert ids[-1]==[1] and t.delayed[0,0]==1
        else:
            assert all(not any(a) for a in ids)


def test_pending_outlines_and_alpha_do_not_mutate_science():
    image=np.full((256,256,3),125,np.uint8)
    science=np.zeros((64,64),np.int32)
    p=science.copy()
    p[3,3]=9
    science[4,4]=4
    snapshot=science.copy()
    low=overlay(image,science,p,alpha=.1)
    high=overlay(image,science,p,alpha=.4)
    assert not np.array_equal(low,high)
    np.testing.assert_array_equal(science,snapshot)
    np.testing.assert_array_equal(overlay(image,science,p,display=False),overlay(image,science,p*0))


def test_fixed_d31_stationary_failure_is_documented():
    # D32 preserves the archived tracker, including slow outward aliases.
    state=GlobalTracker(PA,RADIUS,SPEEDS,RSUN)
    output=[state.update(f,available) for f,_,available in list(generate("stationary"))[:3]]
    assert [o[0].tolist() for o in output]==[[0],[0],[1]]
    assert output[-1][1][0]["fit"]["velocity"]==20
