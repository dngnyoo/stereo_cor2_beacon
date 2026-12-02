import numpy as np

from experiments.ret_tracking.d27_volume import (
    Tracker,Frame,connections,guided,shape_matrix,HOUR,METHODS,_best_spatial,
)
from experiments.ret_tracking.run_d27_volume import checkpoint,restore,inputs

PA=np.arange(0.,360.,10.)
R=np.arange(30.,95.)
V=np.arange(20.,2001.,20.)


def node(i,rad=45,pa=358,empty=False,utc=None):
    xx=(((PA-pa+180)%360)-180)
    q=np.exp(-.5*(xx/11)**2)[:,None]*np.exp(-.5*((R-rad)/1.7)**2)[None]
    valid=np.ones(q.shape,bool)
    p=np.array([[pa,11.,1.]]) if not empty else np.empty((0,3))
    return Frame(i,int(i*HOUR/2 if utc is None else utc),p,q[None] if not empty else np.empty((0,*q.shape)),valid)


def test_shape_amplitude_independent_wrap_and_volume_conservation():
    a=np.array([[359.,8.,1.]])
    b=np.array([[-1.,8.,100.]])
    np.testing.assert_array_equal(shape_matrix(a,b,PA),1.)
    f=node(0)
    valid=f.valid.copy()
    valid[0,:]=False
    e=f.q[0]
    y=np.where(valid.any(1),np.where(valid,e,0).sum(1),np.nan)
    q,r,*_=guided(f.params,PA,y,e,valid)
    np.testing.assert_allclose(q.sum(0)+r,np.where(valid,e,0.),atol=1e-12)
    assert not q[:,~valid].any()


def test_alignment_uses_elapsed_actual_time_and_validity():
    a=node(0,45)
    b=node(1,51,utc=int(.7*HOUR),pa=1.)
    r=connections(a,b,PA,R,V,9.)[0]
    assert r["direct"]<.1 and r["aligned"]>.6 and r["velocity_kms"]>0
    assert abs(r["displacement_px"]-6)<.3
    vals=_best_spatial(a.q,b.q,np.zeros(a.valid.shape,bool),b.valid,np.r_[0.,6.],.15)
    assert vals[0,0,1]==0.


def test_volume_bridges_valid_gap_only_and_resume(tmp_path):
    tr=Tracker()
    arguments=(PA,R,V,9.)
    for i,r in enumerate((45,49,53,57)):
        f=node(i,r,empty=i==2)
        tr.update(f,True,*arguments)
        if i==1:
            checkpoint(tmp_path/"state.npz",tr)
        if i==3:
            assert f.ids["T3"].tolist()==[1]
            assert f.ids["T2"].tolist()==[2]
    resumed=restore(tmp_path/"state.npz")
    resumed.update(node(2,53,empty=True),True,*arguments)
    current=node(3,57)
    resumed.update(current,True,*arguments)
    for m in METHODS:
        np.testing.assert_array_equal(current.ids[m],f.ids[m])
    resumed.update(node(4,61,empty=True),False,*arguments)
    next_node=node(5,65)
    resumed.update(next_node,True,*arguments)
    assert next_node.ids["T3"].tolist()==[2]


def test_same_pa_radial_restart_and_ambiguous_split():
    tr=Tracker()
    a=node(0,65)
    b=node(1,44)
    args=(PA,R,V,9.)
    tr.update(a,True,*args)
    tr.update(b,True,*args)
    assert b.ids["T1"].tolist()==[1] and b.ids["T2"].tolist()==[2]
    q=node(2,48)
    q.params=np.repeat(q.params,2,axis=0)
    q.q=np.repeat(q.q/2.,2,axis=0)
    _,rows,_,_=tr.update(q,True,*args)
    assert all(x["reason"]=="ambiguous_split" for x in rows if x["mode"] in ("T1","T2"))
    assert (q.ids["T2"]==0).all()


def test_independent_verified_snapshot_inputs():
    d,params,radius,scale=inputs("20101212")
    assert len(params)==len(d.times) and len(radius)==d.evidence.shape[-1]
    assert scale>0 and all(p.shape[1]==3 for p in params)
