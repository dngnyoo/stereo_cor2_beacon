import numpy as np
import pandas as pd
import pytest
from cme_pipeline.stages.validation.inter_catalog_global_frames import global_score,evaluate

def test_split_invariance():
    a=[(30,20,8),(50,20,8)]
    b=[(40,40,8)]
    assert global_score(a,b,2.7,15)["region_iou"]==pytest.approx(1)
    assert global_score(a,b,2.7,15)["angular_iou"]==pytest.approx(1)

def test_duplicate_and_wrap():
    a=[(0,20,8),(0,20,8)]
    assert global_score(a,a[:1],2.7,15)["region_iou"]==pytest.approx(1)

def test_empty_and_invalid_height():
    assert global_score([],[(30,20,8)],2.7,15)["region_iou"]==0
    assert np.isnan(global_score([],[],2.7,15)["angular_iou"])
    z=global_score([(30,20,np.nan)],[(30,20,8)],2.7,15)
    assert z["angular_iou"]==1 and np.isnan(z["region_iou"])

def test_reference_positive_empty_ours():
    t=pd.Timestamp("2010-12-12T05:00Z")
    a=pd.DataFrame(columns=["stamp","cpa","width","height"])
    b=pd.DataFrame(dict(stamp=[t],cpa=[30],width=[20],height=[8]))
    x=evaluate(a,b,{t},60,2.7,15,{"20101212"})
    assert x[0]["region_iou"]==0
    assert evaluate(a,b,set(),60,2.7,15,{"20101212"})[0]["status"]=="NO_ALIGNED_OBSERVATION"

def test_report_union_symmetric_and_verified():
    t=pd.Timestamp("2010-12-12T05:00Z")
    u=t+pd.Timedelta(minutes=30)
    a=pd.DataFrame(dict(stamp=[t],cpa=[30],width=[20],height=[8]))
    b=pd.DataFrame(dict(stamp=[u],cpa=[30],width=[20],height=[8]))
    rows=evaluate(a,b,None,60,2.7,15,{"20101212"},assume_catalog_absence=True)
    assert len(rows)==2 and all(x["region_iou"]==0 for x in rows)
    rows=evaluate(a,b,{t,u},60,2.7,15,{"20101212"},right_obs={t,u})
    assert len(rows)==2 and all(x["region_iou"]==0 for x in rows)
    rows=evaluate(a,b,{t},60,2.7,15,{"20101212"},assume_catalog_absence=True,right_obs={u})
    assert all(x["status"]!="SCORED" for x in rows)

def test_both_empty_excluded():
    t=pd.Timestamp("2010-12-12T05:00Z")
    a=pd.DataFrame(columns=["stamp","cpa","width","height"])
    rows=evaluate(a,a,{t},60,2.7,15,{"20101212"},right_obs={t})
    assert rows[0]["status"]=="BOTH_EMPTY" and "region_iou" not in rows[0]

def test_no_false_zero_for_competing_timestamps():
    t=pd.Timestamp("2010-12-12T05:00Z")
    a=pd.DataFrame(dict(stamp=[t,t+pd.Timedelta(seconds=30)],cpa=[30,30],width=[20,20],height=[8,8]))
    b=a.iloc[:1]
    rows=evaluate(a,b,None,60,2.7,15,{"20101212"},assume_catalog_absence=True)
    assert sum(x["status"]=="SCORED" for x in rows)==1

def test_common_anchor_grid():
    from cme_pipeline.stages.validation.inter_catalog_global_frames import common_anchor_scores
    t=pd.Timestamp("2010-12-12T05:00Z")
    u=t+pd.Timedelta(minutes=30)
    v=u+pd.Timedelta(minutes=30)
    def table(stamps):
        return pd.DataFrame(dict(stamp=stamps,cpa=[30]*len(stamps),width=[20]*len(stamps),height=[8]*len(stamps)))
    rows=common_anchor_scores({"Ours":table([t]),"SEEDS":table([t,u]),"MVCC":table([u])},[t,u,v],60,2.7,15)
    assert len(rows)==9
    assert sum(r["status"]=="BOTH_EMPTY" for r in rows)==3
    assert sum(r.get("region_iou")==1 for r in rows)==2
    assert sum(r.get("region_iou")==0 for r in rows)==4
    expected = {
        ("Ours","SEEDS"): [1,0,None],
        ("Ours","MVCC"): [0,0,None],
        ("SEEDS","MVCC"): [0,1,None],
    }
    for pair, values in expected.items():
        actual = [r.get("region_iou") for r in rows
                  if (r["catalog_a"],r["catalog_b"])==pair]
        assert actual == values
