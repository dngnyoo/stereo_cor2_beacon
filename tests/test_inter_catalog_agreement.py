import pandas as pd
from scripts.inter_catalog_agreement import compare
from scripts.validate_cactus import sector
def event(i,t,c,w):
    return dict(id=i,start=pd.Timestamp(t,tz="UTC"),intervals=sector(c,w))
def test_wrap_and_symmetric():
    a=[event("a","2011-01-01 23:50",350,40)]
    b=[event("b","2011-01-02 00:10",0,40)]
    _,s=compare(a,b,30,.1)
    _,r=compare(b,a,30,.1)
    assert s["matched"]==r["matched"]==1
    assert s["mean_matched_iou"]==r["mean_matched_iou"]==.6
    assert compare(a,b,10,.1)[1]["matched"]==0
def test_empty():
    assert compare([],[],30,.1)[1]["agreement_dice"] is None
