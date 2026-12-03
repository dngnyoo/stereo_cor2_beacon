from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.ret_tracking.d40_bridge import BridgeContext,scan_bridge,ranked_bridge
from experiments.ret_tracking.d40_overlay import Overlay,age_factor,composite,track_color


def test_scan_matches_signed_radial_direction():
    bridge=np.zeros((1,10))
    positive=np.zeros_like(bridge)
    bridge[0,3]=4
    positive[0,5]=4
    m=scan_bridge(bridge,positive,np.array([-2.,0.,1.5,2.,8.]))
    np.testing.assert_allclose(m[:,0],[0,0,2,4,0])
    assert m[-1,1]==0


def test_interpolation_rejects_invalid_neighbors_and_fov_loss():
    a=np.array([[np.nan,4.,0.,0.]])
    b=np.array([[0.,0.,5.,0.]])
    m=scan_bridge(a,b,np.array([.5,1.,3.]))
    assert m[0,0]==2 and m[1,0]==4 and m[2,0]==0


def test_bridge_context_requires_immediate_shared_observation():
    meta=pd.DataFrame(dict(status=["first_observation","available","different_original"],
                          current_rd_seconds=[1800]*3))
    signed=np.ones((3,1,10))
    ctx=BridgeContext(signed,[np.ones((1,1))]*3,meta,np.arange(10),np.array([20,40]),8.)
    assert ctx.evaluate(1,(-1,0),0,20)["status"]=="previous_track_observation_not_immediate"
    assert ctx.evaluate(2,(1,0),0,20)["status"]=="different_original"
    assert ctx.evaluate(1,(0,0),0,20)["status"]=="zero_bridge_or_candidate"


def continuation_row(t,s,eligible,raw):
    return dict(track=t,component=s,eligible=eligible,absolute=raw,s2=.03 if eligible else .01,
        aligned=0.,old={"velocity":200.},angular_fraction=.5,mass=20.,reason="frozen_model_ineligible",
        old_support=[{"angular_eligible":True}])


def test_fallback_never_steals_ordinary_winner():
    ctx=SimpleNamespace(evaluate=lambda *args:dict(predicted_pass=True,best_outward=5.,predicted=4.))
    tracks={i:SimpleNamespace(history=[SimpleNamespace(key=(1,0))]) for i in (1,2)}
    a=continuation_row(1,0,True,10.)
    b=continuation_row(2,0,False,20.)
    c=continuation_row(2,1,False,3.)
    rows,blocked=ranked_bridge([a,b,c],ctx,tracks,2,"B5-A")
    assert [(r["track"],r["component"]) for r in rows]==[(1,0),(2,1)]
    assert not blocked


def test_temporal_priority_and_utc_age():
    assert age_factor(0)==1.
    assert age_factor(1800)>age_factor(3600)>age_factor(7200)
    assert age_factor(0,frame_age=3)==.40
    fixed=track_color(5)
    np.testing.assert_array_equal(fixed,track_color(5))
    bg=np.zeros((2,2,3),np.uint8)
    def maps(i,k):
        f=np.zeros((1,2,2))
        f[0,0,i]=1.
        return f
    out=composite(bg,1,[0,1800*10**9],{5:[(0,0),(1,0)]},maps,0,1.)
    assert out[1,1].max()>out[1,0].max()>0
    assert out[0].max()==0


def sample_trace():
    return [dict(objects=[],expired=[]),dict(objects=[],expired=[]),
        dict(objects=[dict(track=1,component=0,state="confirm",fit={"members":[[0,0],[1,0],[2,0]]})],expired=[]),
        dict(objects=[],expired=[]),dict(objects=[],expired=[1])]


def test_backfill_publication_unsupported_expiry():
    trace=sample_trace()
    o=Overlay(trace,np.arange(5))
    assert o.rows(1)=={}
    assert o.rows(2)=={1:[(0,0),(1,0),(2,0)]}
    assert o.rows(2,mode="O0")=={1:[(2,0)]}
    assert o.rows(3)==o.rows(2)
    assert not o.rows(4)
    assert o.rows(4,active=False)==o.rows(2)
    assert Overlay(trace[:2],np.arange(2)).rows(1)==o.rows(1)
