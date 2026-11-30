import numpy as np

from experiments.ret_tracking.d9_outward_ridges import dynamic, exclude, path_statistics, radial_peaks, segments, sequential


def test_gap_and_qc_split_never_bridge():
    t=np.arange(7)*1800.
    avail=np.ones(7,bool)
    qc=np.array([0,0,0,0,1,0,0],bool)
    gap=np.array([0,0,1,0,0,0,0],bool)
    assert list(segments(t,avail,qc,gap))==[[0,1],[2,3],[5,6]]


def test_dp_follows_accelerating_ridge_and_records_second():
    t=np.arange(5)*1800.
    r=np.arange(60.)
    y=np.zeros((5,1,60))
    first=[3,4,7,12,20]
    second=[21,23,25,27,29]
    y[np.arange(5),0,first]=5
    y[np.arange(5),0,second]=3
    active=np.ones_like(y,bool)
    q,score=dynamic(y,active,np.arange(5),t,r,8.,2000.)
    np.testing.assert_array_equal(q[0], first)
    alt,_=dynamic(y,exclude(active,q,1),np.arange(5),t,r,8.,2000.)
    np.testing.assert_array_equal(alt[0], second)
    assert score[-1,0,first[-1]]==25


def test_r1_repeated_bin_allowed_and_inward_is_rejected():
    t=np.arange(4)*1800.
    r=np.arange(20.)
    candidates={i:[(v,5.)] for i,v in enumerate([4,4,5,3])}
    result=sequential(candidates,list(range(4)),r,t,8.,2000.)
    assert result[0][0]==[(0,4),(1,4),(2,5)]
    assert result[1][0]==[(3,3)]
    row=path_statistics(np.array([0,1,2]),np.array([4,4,5]),r,t,np.full(3,5.))
    assert row["stationary_steps"]==1 and not row["outward_over_one_bin"]
    np.testing.assert_array_equal(radial_peaks(np.array([0.,5.,8.]),np.array([True,True,False])),[1])
