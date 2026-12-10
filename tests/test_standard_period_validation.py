import pandas as pd
import pytest
from cme_pipeline.stages.validation.standard_period_validation import period_events,aggregate_frames

def ev(ident,stamp):
    return dict(id=ident,start=pd.Timestamp(stamp),end=pd.Timestamp(stamp),pa=30.,intervals=[(20.,40.)],frames=1)

def test_cross_midnight_and_coverage():
    days=["20101212","20101213"]
    x={"20101212":{"Ours":[ev("a","2010-12-12T23:55Z")],"SEEDS":[]},
       "20101213":{"Ours":[],"SEEDS":[ev("b","2010-12-13T00:05Z")]}}
    sm,pairs=period_events(x,days,120,30,.3)
    r=next(v for v in sm if v["catalog_a"]=="Ours" and v["catalog_b"]=="SEEDS" and v["pa_policy"]=="single_pa")
    assert r["matched"]==1 and r["common_days"]==2
    del x["20101213"]["Ours"]
    sm,_=period_events(x,days,120,30,.3)
    r=next(v for v in sm if v["catalog_a"]=="Ours" and v["catalog_b"]=="SEEDS" and v["pa_policy"]=="single_pa")
    assert r["matched"]==0 and r["common_days"]==1

def test_weighted_frames():
    def tab(values):
        return pd.DataFrame(dict(pair_index=range(len(values)),catalog_a="Ours",catalog_b="SEEDS",metric_family="observed_frame_proxy",status="SCORED",angular_iou=values))
    _,sm,_,_=aggregate_frames({"20101212":{"global_frame_scores":tab([1.,1.,1.])},"20101213":{"global_frame_scores":tab([0.])}})
    assert sm.iloc[0].frame_weighted_mean==.75
    assert sm.iloc[0].day_weighted_mean==.5

def test_empty_frames():
    assert aggregate_frames({})[0].empty
