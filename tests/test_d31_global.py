import pickle

import numpy as np

from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d30_synthetic import PA,RADIUS,RSUN,SPEEDS,generate
from experiments.ret_tracking.d31_global import GlobalTracker,discovery,scan
from experiments.ret_tracking.d31_review import fill
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling


def test_native_search_matches_exhaustive_python():
    raw=list(generate("wrap"))[:3]
    small=[]
    for f,_,_ in raw:
        small.append(Frame(f.idx,f.utc,f.params,f.q[:,::10,:85],f.valid[::10,:85]))
    cfg=dict(width=1,score="S2",save=True)
    args=small,PA[::10],RADIUS[:85],np.array([20.,400.,800.]),RSUN
    x,a,b=discovery(*args,**cfg)
    y,c,d=discovery(*args,**cfg,implementation=scan.py_func)
    assert x==y
    np.testing.assert_array_equal(a,c)
    np.testing.assert_array_equal(b,d)
    assert x[0]["velocity"]==400
    assert x[0]["alternatives"]>0
    assert x[0]["n"]==3


def test_exclusive_identity_and_immutable_publication():
    t=GlobalTracker(PA,RADIUS,SPEEDS,RSUN,score="S2",width=2)
    raw=list(generate("independent_PA"))
    observed=[]
    for f,_,valid in raw[:2]:
        ids,*_=t.update(f,valid)
        observed.append(ids)
    copy=pickle.loads(pickle.dumps(t))
    f,_,valid=raw[2]
    ids,rows,_,_,_,_=t.update(f,valid)
    assert len(set(ids))==2 and (ids>0).all()
    assert [o["state"] for o in rows]==["confirm","confirm"]
    np.testing.assert_array_equal(ids,copy.update(f,valid)[0])
    assert t.delayed==copy.delayed and len(t.delayed)==6
    assert not np.any(observed)


def test_singleton_stays_pending_and_qc_resets():
    f,_,_=next(generate("single"))
    tr=GlobalTracker(PA,RADIUS,SPEEDS,RSUN)
    a,rows,*_=tr.update(f,True)
    assert a.tolist()==[0] and rows[0]["state"]=="pending"
    missing=Frame(1,f.utc+1800*10**9,np.empty((0,3)),f.q[:0],f.valid)
    assert tr.update(missing,False)[0].size==0
    assert tr.history==[] and tr.delayed=={}


def test_patch_display_uses_confirmed_priority_and_does_not_mutate():
    image=np.full((256,256,3),122,np.uint8)
    con=np.zeros((64,64),np.int32)
    pending=con.copy()
    con[1,1]=3
    pending[1,1]=2
    baseline=fill(image,con,pending,False)
    plot=fill(image,con,pending)
    assert con[1,1]==3 and pending[1,1]==2 and image.min()==122
    np.testing.assert_array_equal(baseline,plot)
    pending[1,1]=0
    np.testing.assert_array_equal(fill(image,con,pending),baseline)


def test_projection_masks_invalid_corner_and_uses_north_up():
    sample=PatchSampling((9,9),4,4,np.arange(1.,6.))
    assert sample.pa[6,4]==0 and sample.pa[4,2]==90
    values=np.ones((360,5))
    valid=values.astype(bool)
    valid[0,1]=False
    assert not sample.support(valid,np.ones((9,9),bool))[6,4]
    np.testing.assert_allclose(sample.sample(values)[6,4],1)
