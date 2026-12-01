import numpy as np
import pytest

from experiments.ret_tracking.d25_causal_gaussian import State, step, HOUR, allocation
from experiments.ret_tracking.d25_causal_synthetic import scenarios
from experiments.ret_tracking.run_d25_causal_gaussian import sequence, revision, load, fmt


PA=np.arange(0.,360,5.)


def bell(center, amplitude=10):
    return amplitude*np.exp(-.5*(((PA-center+180)%360-180)/9)**2)


def put(s,i,y,accepted=True,budget=8):
    return step(s,"G2",i,i*HOUR//2,y,accepted,PA,budget)


def test_zero_birth_exact_time_bounds_and_rejected_trials():
    s=State()
    z=put(s,0,np.zeros_like(PA))
    assert z["k"]==0 and z["ids"]==[] and z["evaluated"]==3
    a=put(s,1,bell(50))
    assert a["k"]==1 and a["ids"]==[1] and a["new_ids"]==[1]
    b=put(s,2,bell(50))
    assert b["k"]==1 and b["ids"]==a["ids"] and b["new_ids"]==[]
    assert b["trials"][0]["previous"]==a["parameters"]
    assert s.next_id==2 and b["hours"]==[0.,.5,1.]
    assert b["bound_t_max"]==1.
    assert b["stop"]=="two_non_improvements"


def test_addition_budget_and_no_id_reuse():
    s=State()
    a=put(s,0,bell(55))
    assert a["bound_t_min"]==a["bound_t_max"]==0. and a["bound_w_min"]==.125
    b=put(s,1,bell(55)+bell(225))
    assert b["k"]>=2 and b["ids"][0]==1 and b["new_ids"]==[2]
    assert put(s,2,bell(55)+bell(225),budget=1)["stop"]=="budget_limit"
    assert put(s,3,bell(55),accepted=False) is None
    c=put(s,4,bell(55))
    assert c["segment"]==1 and c["reset"] and c["hours"]==[0.] and c["ids"]==[3]


def test_inactive_slot_is_retained_and_can_be_given_first_id():
    s=State()
    put(s,0,bell(50))
    s.params=np.vstack((s.params,[[220.,8.,0.,0.,.5]]))
    s.ids=np.r_[s.ids,0]
    a=put(s,1,bell(50)+bell(220))
    assert a["ids"][:2]==[1,2]
    assert len(a["parameters"])>=2


def test_irregular_and_measured_zero_versus_unavailable():
    s=State()
    step(s,"G2",0,0,np.zeros_like(PA),True,PA)
    assert step(s,"G2",1,HOUR//2,np.ones_like(PA),False,PA) is None
    a=step(s,"G2",2,HOUR,bell(120),True,PA)
    b=step(s,"G2",3,round(1.58*HOUR),bell(125),True,PA)
    assert a["reset"] and not b["reset"]
    assert b["hours"]==[0.,.58] and b["origin"]==HOUR


@pytest.mark.parametrize("mode",["G1","G2"])
def test_replay_future_mutation_resume_and_separate_revision(mode,tmp_path):
    _,data,_,_=next(scenarios())
    a,own,_,full=sequence(data,mode,dest=tmp_path,checkpoints=(5,))
    pr,oo,_,prefix=sequence(data.slice(6),mode)
    assert prefix==full[:6]
    np.testing.assert_array_equal(oo,own[:6])
    altered=data.slice(9)
    altered.projection=altered.projection.copy()
    altered.projection[6:]+=30
    _,_,_,changed=sequence(altered,mode)
    assert changed[:6]==full[:6] and changed[6:]!=full[6:9]
    from experiments.ret_tracking.run_d25_causal_gaussian import resume
    s,prev=resume(tmp_path/"checkpoint_005.json")
    _,_,_,tail=sequence(data,mode,start=6,state=s,restored_owner=prev)
    assert tail==full[6:]
    immutable=own.copy()
    rev=revision(data,a)
    assert not np.shares_memory(own,rev)
    np.testing.assert_array_equal(immutable,own)


def test_o2_and_archived_F0():
    w,r=allocation(np.array([[50.,4.,3.,0.,.5]]),np.array([0.]),PA,bell(50)[None])
    np.testing.assert_allclose(w.sum(0)+r,1.,atol=1e-12)
    assert (w>=0).all() and (r>=0).all()
    src=load("20101212")
    assert (np.isfinite(src.projection).any(1)==src.valid.any((1,2))).all()


def test_a2_lookahead_allocates_only_final_active_slots(monkeypatch):
    from experiments.ret_tracking import d25_causal_gaussian as engine
    def fake(*args,**kwargs):
        p=np.array([[50.,9.,5.,0.,.5],[220.,9.,0.,0.,.5]])
        values=[1.,.997,.85,.85,.85]
        for k,v in enumerate(values):
            pars=p[:k] if k<=2 else np.vstack((p,np.repeat(p[1:],k-2,axis=0)))
            yield pars,dict(k=k,j=v,r=v,active=int((pars[:,2]>0).sum()),converged=True,
                            method="fixture",seconds=0.,solver_calls=0,optimizer=[])
    monkeypatch.setattr(engine,"fit_steps",fake)
    s=State()
    a=put(s,0,bell(50))
    assert a["k"]==2 and a["ids"]==[1,0]
    assert a["new_ids"]==[1] and s.next_id==2
    assert a["stop"]=="two_non_improvements"
