import numpy as np

from experiments.ret_tracking.d6_angular_tracker import angular_fit
from experiments.ret_tracking.d6m_model_selection import adjacent, audit, evaluate, select
from experiments.ret_tracking.run_d5_angular_profile_fitting import PA, components


def test_wrapped_peaks_and_adjacency():
    profile=components(PA,[[1,350,5],[1,20,5],[.7,130,9]]).sum(axis=0)
    params,peaks,_=angular_fit(profile)
    np.testing.assert_array_equal(peaks,audit(profile)[2][-1])
    assert set(adjacent(params))=={(0,1),(0,2),(1,2)}


def test_zero_component_embeds_merged_with_fixed_competitor():
    p=components(PA,[[1,130,10],[1,95,22]]).sum(axis=0)
    merged=components(PA,[[1,130,10],[1,95,22]])
    separate=np.vstack([merged,components(PA,[[0,330,5]])])
    for name in ("M1","M2","M3","M4"):
        assert evaluate(p,merged,name)==evaluate(p,separate,name)


def test_nested_control_does_not_accept_local_improvement_as_merge():
    p=components(PA,[[.9,80,8],[.8,105,8]]).sum(axis=0)
    initial,seeds,_=angular_fit(p)
    assert len(initial)==2
    for m in ("M1","M2","M3","M4"):
        _,_,logs,_,_=select(p,m,initial,seeds)
        assert len(logs)==1
        assert logs[0]["normalized_delta"]<=1e-8 and not logs[0]["accepted"]
