import pickle

import numpy as np
import pytest

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d30_ridge import RidgeTracker, corridor, kms_to_px_per_sec
from experiments.ret_tracking.run_d30_ridge import Confirmation


PA = np.arange(0.,360.,4.)
RAD = np.arange(128.)
SPEEDS = np.array([20.,100.,200.,400.,800.,2000.])
SUN = 16.


def fixture(i, speed=400., *, utc=None, present=True, cpa=358., trailing=False, epoch=0):
    utc = int(i*1800e9) if utc is None else utc
    params = np.array([[cpa,14.,1.]]) if present else np.empty((0,3))
    center = 45 + kms_to_px_per_sec(speed,SUN)*(utc-epoch)/1e9
    angular = np.exp(-.5*((((PA-cpa+180)%360)-180)/14.)**2)
    shape = np.exp(-.5*((RAD-center)/1.15)**2)
    if trailing:
        shape += .6*np.exp(-.5*((RAD-center+12)/1.15)**2)
    fields = (angular[:,None]*shape)[None][:len(params)]
    return Frame(i,utc,params,fields,np.ones_like(fields[0] if present else np.empty((len(PA),len(RAD))),bool))


def tracker(**kwargs):
    return RidgeTracker(PA,RAD,SPEEDS,SUN,**kwargs)


@pytest.mark.parametrize("speed", [0., -400.])
def test_reject_stationary_and_inward(speed):
    tr = tracker()
    assert [tr.update(fixture(i,speed),True)[0][0] for i in range(5)] == [0]*5


def test_confirm_whole_object_causal_and_resume():
    tr = tracker()
    prior = [tr.update(fixture(i,trailing=True,cpa=(358+i)%360),True)[0] for i in range(2)]
    resumed = pickle.loads(pickle.dumps(tr))
    now = fixture(2,trailing=True,cpa=0.)
    orig = now.q.copy()
    ids, rows, _, _ = tr.update(now,True)
    recovered = resumed.update(now,True)
    assert ids.tolist() == recovered[0].tolist() == [1]
    assert rows == recovered[1]
    assert rows[0]["fit"]["velocity"] == 400
    assert rows[0]["confirmation_utc"] - rows[0]["observed_utc"] == 3600e9
    assert [a.tolist() for a in prior] == [[0],[0]]
    assert tr.delayed == {(0,0):1,(1,0):1,(2,0):1}
    np.testing.assert_array_equal(now.q,orig)


def test_bridge_missing_then_reset_and_restart():
    tr = tracker()
    for i in range(3):
        tr.update(fixture(i),True)
    assert tr.update(fixture(3,present=False),True)[0].size == 0
    assert tr.update(fixture(4),True)[0].tolist() == [1]
    assert tr.update(fixture(5,present=False),False)[2] == [1]
    assert [tr.update(fixture(i,epoch=int(6*1800e9)),True)[0][0] for i in range(6,9)] == [0,0,2]


def test_no_singleton_maturation_and_expire():
    tr = tracker()
    assert tr.update(fixture(0),True)[0][0] == 0
    ids, _, expired, _ = tr.update(fixture(4,present=False),True)
    assert not len(ids) and expired == [1] and not tr.delayed


def test_same_timestamp_is_one_witness_in_confirmation():
    tr = Confirmation(2)
    assert tr.update(0,0,np.array([1,1])).tolist() == [0,0]
    assert tr.update(1,1,np.array([1])).tolist() == [1]
    assert len(tr.delayed) == 3


def test_corridor_keeps_invalid_in_nominal_denominator():
    signal = np.ones(4)
    valid = np.array([False,True,True,True])
    score, n = corridor(signal,valid,np.array([[0.,1.]]),np.arange(4.),1)
    np.testing.assert_allclose(score,[[1/3,2/3]])
    np.testing.assert_array_equal(n,[[1,2]])
