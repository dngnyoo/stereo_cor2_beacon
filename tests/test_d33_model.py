import pickle

import numpy as np

from experiments.ret_tracking.d30_synthetic import PA,RADIUS,SPEEDS,RSUN,generate
from experiments.ret_tracking.d33_model import Model,Persistent,domain,frames_witness,matched_null,support
from experiments.ret_tracking.d32_review import overlay


def test_domain_wrap_width_and_full_circle():
    pa=np.arange(360.)
    a=domain(pa,358.,7.,1.)
    assert set(a)=={*range(351,360),*range(6)}
    assert len(domain(pa,358.,8.,.5))==9
    assert len(domain(pa,358.,8.,2.))==33
    assert len(domain(pa,2.,90.,2.))==360


def test_same_model_reference_reparameterization():
    p=Model(110.,25.,420.,0)
    t=int(1800e9)
    q=Model(p.pa,p.at(t,RSUN),p.velocity,t)
    np.testing.assert_allclose(p.at(np.arange(3)*t,RSUN),q.at(np.arange(3)*t,RSUN))


def test_fixed_creation_and_recovery_without_bad_anchor():
    tr=Persistent(PA,RADIUS,SPEEDS,RSUN,"P1")
    frames=list(generate("valid_missing"))
    result=[]
    for f,_,a in frames[:3]:
        result.append(tr.update(f,a)[0].tolist())
    assert result==[[0],[0],[1]]
    t=tr.tracks[1]
    before=t.history[-1].key,t.current
    f,_,a=frames[3]
    assert tr.update(f,a)[0].tolist()==[]
    assert (t.history[-1].key,t.current)==before
    restored=pickle.loads(pickle.dumps(tr))
    f,_,a=frames[4]
    assert tr.update(f,a)[0].tolist()==restored.update(f,a)[0].tolist()==[1]
    assert t.current==t.initial
    assert t.history[-1].frame==4
    assert (3,0) not in tr.delayed


def test_cumulative_keeps_all_members_and_constrained_pa():
    tr=Persistent(PA,RADIUS,SPEEDS,RSUN,"P4",1.)
    for f,_,a in generate("outward"):
        ids,rows,dec,checks,state,*_=tr.update(f,a,detail=True)
        if f.idx>=3:
            assert ids.tolist()==[1]
            t=tr.tracks[1]
            q=checks[0]
            assert len(t.history)==f.idx+1
            assert set(w["frame"] for w in q["old_support"])==set(range(f.idx+1))
            assert t.current==t.initial or t.current.pa in PA[state[0]["domain"]]


def test_matched_null_reproduces_alias_diagnostic():
    tr=Persistent(PA,RADIUS,SPEEDS,RSUN,"P1")
    f0=list(generate("stationary"))[:3]
    for f,_,a in f0:
        tr.update(f,a)
    t=tr.tracks[1]
    assert t.initial.velocity==20
    null=matched_null(t.initial,t.history,PA,RADIUS,RSUN,SPEEDS)
    assert null["stationary"][0]==3
    assert null["stationary_delta"]<0
    alt=Persistent(PA,RADIUS,SPEEDS,RSUN,"P1",null_gate=True)
    assert all(not alt.update(f,a)[0].any() for f,_,a in f0)


def test_prediction_does_not_reassign_missing_frame_or_picture():
    image=np.zeros((256,256,3),np.uint8)
    p=np.zeros((64,64),np.int32)
    p[3,4]=1
    science=np.zeros_like(p)
    assert overlay(image,science,p).any()
    assert not science.any()
    np.testing.assert_array_equal(overlay(image,science,p,display=False),image)


def test_initial_stationary_object_and_inward_never_publish_alone():
    for case in ("stationary","single","inward"):
        f,_,a=next(generate(case))
        tr=Persistent(PA,RADIUS,SPEEDS,RSUN,"P4",.5)
        assert not tr.update(f,a)[0].any()
