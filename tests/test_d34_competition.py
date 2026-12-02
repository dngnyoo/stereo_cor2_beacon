import pickle

import numpy as np
import pytest

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d30_synthetic import PA,RADIUS,RSUN,SPEEDS,generate
from experiments.ret_tracking.d34_compete import Competition,overlap,resolve,transport


def row(t,o,s,a,j,eligible=True):
    return dict(track=t,component=o,s2=s,absolute=a,aligned=j,eligible=eligible)


@pytest.mark.parametrize("method,expected", [("C1",0),("C2",1),("C3",1)])
def test_three_rankings_and_enumeration_order(method,expected):
    c=[row(4,0,.031,120.,.18),row(4,1,.029,450.,.8),row(4,2,.04,670.,.85,False)]
    for seq in (c,c[::-1]):
        chosen,blocked=resolve(seq,method)
        assert [r["component"] for r in chosen]==[expected]
        assert blocked==set()
        assert chosen[0]["margin"]>0


def test_exact_tie_and_conflict_abstain():
    t=[row(4,2,.05,1,.3),row(4,1,.05+5e-13,1,.3)]
    assert resolve(t,"C1")==([],{1,2})
    for mode in ("C0-F","C1","C2","C3"):
        q=[row(4,1,.05,20,.5),row(3,1,.09,25,.6),row(3,0,.08,40,.85)]
        assert resolve(q,mode)==([],{0,1})


def test_transport_fractional_and_full_mass_union():
    q=np.array([[0.,1.,2.,1.]])
    valid=np.ones_like(q,bool)
    moved=transport(q,valid,valid,.5)
    np.testing.assert_allclose(moved,[[0.,.5,1.5,1.5]])
    assert 0<=overlap(q,moved,moved)<1
    assert not transport(q,valid,valid,5.).any()
    mask=valid.copy()
    mask[0,1]=False
    np.testing.assert_allclose(transport(q,mask,valid,.5),[[0.,0.,0.,1.5]])


def test_only_winner_refined_and_no_duplicate_birth():
    frames=list(generate("outward"))
    tracker=Competition(PA,RADIUS,SPEEDS,RSUN,"P4",k=1.,method="C2")
    for f,_,a in frames[:3]:
        tracker.update(f,a)
    assert len(tracker.tracks)==1
    t=tracker.tracks[1]
    prior=t.history[-1].key
    f,_,a=frames[3]
    current=Frame(f.idx,f.utc,np.vstack([f.params,f.params]),np.concatenate([f.q,.4*f.q]),f.valid)
    checkpoint=pickle.dumps(tracker)
    ids,objects,hyp,trials,states,*_=tracker.update(current,a,detail=True)
    assert ids.tolist()==[1,0]
    assert states[0]["anchor"]==prior and t.history[-1].key==(3,0)
    assert sum(r["refinements"] for r in trials)==1
    assert objects[1]["state"]=="pending" and (3,1) not in tracker.members
    assert any(r["decision"]=="reserved_confirmed_membership" for r in hyp)
    np.testing.assert_array_equal(ids,pickle.loads(checkpoint).update(current,a,detail=True)[0])
    assert len(set(ids[ids>0]))==(ids>0).sum()


def test_unsupported_observation_keeps_anchor_and_model():
    tracker=Competition(PA,RADIUS,SPEEDS,RSUN,"P4",k=1.,method="C1")
    data=list(generate("valid_missing"))
    for f,_,ok in data[:3]:
        tracker.update(f,ok)
    old=tracker.tracks[1].current,tracker.tracks[1].history[-1]
    assert tracker.update(data[3][0],True)[0].size==0
    assert tracker.tracks[1].current==old[0] and tracker.tracks[1].history[-1] is old[1]
    assert tracker.update(data[4][0],True)[0].tolist()==[1]
