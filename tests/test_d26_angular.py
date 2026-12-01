from dataclasses import replace
import json

import numpy as np

from experiments.ret_tracking.d26_angular import profiles,allocation,step,start_state,State
from experiments.ret_tracking.d26_synthetic import controls
from experiments.ret_tracking.run_d26_angular import play,prior

PA=np.arange(360.,dtype=float)
HOUR=3_600_000_000_000


def y(center,amp=5.,width=12.):
    return profiles([[center,width,amp]],PA)[0]


def put(s,mode,i,q):
    return step(s,mode,i,i*HOUR//2,q,True,PA)


def test_circular_three_parameter_gaussian():
    np.testing.assert_array_equal(y(359),y(-1))
    assert y(359)[0]==y(359)[358]
    assert y(359)[359]==5.


def test_warm_ids_amplitude_first_and_reactivation():
    s=start_state()
    a=put(s,"G3",0,y(0))
    assert np.asarray(a["parameters"]).shape==(1,3)
    b=put(s,"G3",1,y(0,100))
    assert b["ids"]==a["ids"]==[1]
    assert b["stage"]["chosen"]=="amplitude_only"
    np.testing.assert_allclose(b["parameters"][0][2],100,atol=1e-4)
    c=put(s,"G3",2,y(43))
    assert c["stage"]["chosen"]=="angular" and c["stage"]["full_gain"]>.01
    d=put(s,"G3",3,np.zeros_like(PA))
    assert d["active"]==0 and d["k"]==1 and d["ids"]==[1] and not d["births"]
    e=put(s,"G3",4,y(43))
    assert e["changes"][0]["reactivated"]
    assert e["ids"]==[1]
    assert len(s.observations)==1


def test_additions_and_budget_and_unavailable_reset():
    s=start_state()
    a=put(s,"G2",0,y(60))
    b=put(s,"G2",1,y(60)+y(250))
    # Warm refit can keep or move the first slot; an added slot must get a fresh ID.
    assert a["ids"]==[1] and b["k"]==2 and b["ids"]==[1,2]
    assert b["stop"]=="two_non_improvements" and b["evaluated"]>=4
    assert step(s,"G2",2,HOUR,y(60),True,PA,budget=2)["stop"]=="budget_limit"
    assert step(s,"G2",3,3*HOUR//2,y(60),False,PA) is None
    r=put(s,"G2",4,y(60))
    assert r["reset"] and r["ids"]==[3]


def test_current_profile_only_for_cold():
    s,z=start_state(),start_state()
    put(s,"G1",0,y(42,100))
    put(z,"G1",0,y(260,.003))
    a=put(s,"G1",1,y(80))
    b=put(z,"G1",1,y(80))
    assert a["parameters"]==b["parameters"] and a["j"]==b["j"]


def test_snapshot_replay_mutation_resume_and_immutable_owners():
    _,data,_,_=next(x for x in controls() if x[0]=="PA_wrap")
    r,o,_,_,_,history,cp=play(data,"G3")
    cut=next(iter(cp))
    assert play(data.slice(cut+1),"G3",collect=False)[5]==history[:cut+1]
    e=data.evidence.copy(); e[cut+1:]*=9
    changed=replace(data,evidence=e,projection=e[:,:,0])
    assert play(changed,"G3",collect=False)[5][:cut+1]==history[:cut+1]
    recovered=State.resume(json.loads(cp[cut]),nparams=3)
    assert play(data,"G3",start=cut+1,state=recovered,collect=False)[5]==history[cut+1:]
    p=o.copy()
    play(changed,"G3",collect=False)
    np.testing.assert_array_equal(o,p)
    assert all(x["k"]==1 and x["ids"]==[1] for x in r)


def test_o2_and_verified_archive():
    observed=y(0)[None]
    weights,residual=allocation([[0,12,2.5]],None,PA,observed)
    np.testing.assert_allclose(weights.sum(0)+residual,1.,atol=1e-12)
    d=prior.load("20101212")
    np.testing.assert_array_equal(prior.d24.base.raw.project(d.evidence,d.valid,2)[0],d.projection)
