import pickle

import numpy as np
import pytest

from experiments.ret_tracking.d39_accumulate import Summary,circular,events,owned,radial


def test_signed_magnitudes_and_q_separate():
    x=owned(np.array([[9.,0.]]),np.array([[-5.,5.]]),.2)
    np.testing.assert_array_equal(x[:,0,:],[[9,0],[0,1],[1,0],[1,1],[-1,1]])


def test_missing_distinct_valid_support_and_rate_weighting():
    p=owned(np.array([[4.,np.nan]]),np.array([[2.,np.nan]]),1)
    q=owned(np.array([[0.,6.]]),np.array([[-1.,2.]]),1)
    t=Summary.create(p.shape)
    t.add(p,100,2)
    t=pickle.loads(pickle.dumps(t))
    t.add(q,300,3)
    a=t.arrays()
    np.testing.assert_array_equal(a["count"][0,0],[2,1])
    np.testing.assert_array_equal(a["mean"][0,0],[2,6])
    np.testing.assert_array_equal(a["delta_dn_sum"][-1,0],[1,6])
    np.testing.assert_array_equal(a["signed_strongest_utc"][0],[100,300])
    np.testing.assert_array_equal(a["min"][-1,0],[-1,2])


def test_birth_reconstruction_does_not_insert_skipped_frame():
    trace=[dict(objects=[]),dict(objects=[]),dict(objects=[dict(
        track=1,component=0,state="confirm",fit={"members":[[0,0],[2,0]]})])]
    assert events(trace[:2])==[]
    rows=events(trace)
    assert [(r["frame"],r["published"]) for r in rows]==[(0,2),(2,2)]


def test_circular_shortest_arc_wraps():
    pa=np.arange(360)
    w=np.zeros(360)
    w[[359,0]]=1
    a=circular(w,pa)
    assert a["cpa"]==pytest.approx(359.5)
    assert a["w90"]==2


def test_radial_quantiles_and_empty_mask():
    grid=np.array([10.,20.,30.])
    assert radial(np.array([1.,2.,1.]),grid)["centroid"]==20
    assert radial(np.zeros(3),grid)["peak"] is None
