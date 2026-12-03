from dataclasses import replace

import numpy as np
import pytest

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d33_model import Model,frames_witness,support
from experiments.ret_tracking.d34_compete import resolve
from experiments.ret_tracking.d37_raw import raw_discovery,raw_profile,usable,raw_refinement
from experiments.ret_tracking.run_d37 import Replay
from experiments.ret_tracking.run_d34 import Replay as Original

PA=np.arange(0.,360.,10.)
RADIUS=np.arange(22.,62.)
SPEEDS=np.array([60.,100.,200.,400.])
RSUN=10.


def fixture(i,amp=1.):
    a=np.exp(-.5*((PA-110.)/12.)**2)
    r=np.exp(-.5*((RADIUS-(30.+5*i))/1.2)**2)
    q=(a[:,None]*r[None,:]*amp)[None]
    return Frame(i,i*1800*10**9,np.array([[110.,12.,amp]]),q,np.ones(q.shape[1:],bool))


@pytest.mark.parametrize("row,expected",[
    (dict(raw=0.,angular_eligible=True,samples=5),False),
    (dict(raw=1e-8,angular_eligible=True,samples=5),True),
    (dict(raw=20.,angular_eligible=False,samples=5),False),
    (dict(raw=20.,angular_eligible=True,samples=0),False),
])
def test_usable(row,expected):
    assert usable(row)==expected


def test_t0_identity_exact():
    left=Replay(PA,RADIUS,SPEEDS,RSUN,("T0",))
    right=Original(PA,RADIUS,SPEEDS,RSUN,("C2",),1.)
    for i in range(5):
        f=fixture(i)
        assert next(left.step(f,True))[1]==next(right.step(f,True))[1]
    assert left.engines["T0"].delayed==right.engines["C2"].delayed


def test_raw_profile_reuses_unscaled_absolute_corridor():
    f=fixture(0,8.)
    w,=frames_witness(f,PA)
    p,mask,floor=raw_profile([w])
    model=Model(110.,30.,200.,f.utc)
    row,=support(model,[w],PA,RADIUS,RSUN)
    j=np.flatnonzero(RADIUS==30)[0]
    assert row["raw"]==pytest.approx(p[0,11,j-2:j+3].sum())
    assert mask[0,11,j] and np.isfinite(floor[0,11])


def test_raw_birth_scales_with_amplitude_and_deduplicates():
    hist=[fixture(i) for i in range(4)]
    baseline,_,_=raw_discovery(hist,PA,RADIUS,SPEEDS,RSUN)
    raised,_,_=raw_discovery([replace(f,q=f.q*3) for f in hist],PA,RADIUS,SPEEDS,RSUN)
    assert baseline
    assert baseline[0]["n"]>=3
    assert baseline[0]["members"]==raised[0]["members"]
    assert raised[0]["score"]==pytest.approx(3*baseline[0]["score"])
    assert len({tuple(h["members"]) for h in baseline})==len(baseline)


def test_raw_refinement_same_witness_support():
    w=[frames_witness(fixture(i,1+10*(i==3)),PA)[0] for i in range(4)]
    fit,_,_=raw_refinement(w,np.array([10,11,12]),PA,RADIUS,SPEEDS,RSUN)
    assert fit.pa in (100.,110.,120.)
    assert all(usable(row) for row in support(fit,w,PA,RADIUS,RSUN))


def test_continued_competition_is_exclusive_and_conservative():
    def row(t,j,raw):
        return dict(track=t,component=j,absolute=raw,s2=.01,aligned=.1,eligible=True)
    win,blocked=resolve([row(1,0,2),row(1,1,3)],"C2")
    assert len(win)==1 and win[0]["component"]==1 and not blocked
    win,blocked=resolve([row(1,0,2),row(2,0,3)],"C2")
    assert not win and blocked=={0}
