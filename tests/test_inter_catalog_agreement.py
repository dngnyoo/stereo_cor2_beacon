import pandas as pd
from cme_pipeline.stages.validation.inter_catalog_agreement import compare
from cme_pipeline.stages.validation.validate_cactus import sector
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

from cme_pipeline.stages.validation.inter_catalog_agreement import compare_pa,load_gottingen

def test_gottingen_pa_only(tmp_path):
    p=tmp_path/"total.csv"
    p.write_text("no,date,time_a,PA_a\n1,2011-01-01,12:00:00,350\n")
    a=load_gottingen(p)
    assert a[0]["intervals"] is None
    b=[dict(id="other",start=pd.Timestamp("2011-01-01 12:10",tz="UTC"),pa=5)]
    rows,s=compare_pa(a,b,30,20)
    assert s["matched"]==1 and rows[0]["pa_delta_deg"]==15
    assert compare_pa(a,b,30,10)[1]["matched"]==0

def test_gottingen_ambiguities(tmp_path):
    p=tmp_path/"best.csv"
    p.write_text("no,date,time_a,PA_a\n1,2011-01-01,12:00:00,45/135\n2,2011-01-01,*,*\n3,2011-01-01,02:00:00n,90\n4,2011-01-01,12:00:00,90\n")
    audit=[]
    strict=load_gottingen(p,audit=audit)
    assert len(strict)==1
    assert [r["status"] for r in audit]==["MULTI_PA","MISSING_A","AMBIGUOUS_A_TIME","SINGLE_PA"]
    multi=load_gottingen(p,include_multi=True)
    assert len(multi)==2
    b=[dict(id="b",start=pd.Timestamp("2011-01-01 12:00",tz="UTC"),pa=135)]
    rows,s=compare_pa(multi,b,30,15)
    assert s["matched"]==1 and s["mean_pa_delta_deg"]==0

def test_seeds_empty_day():
    from cme_pipeline.stages.validation.parse_seeds_monthly import parse_monthly
    raw="2010/12/01 12:00:00 3 90 40 500 -------\n"
    assert parse_monthly(raw,date="20101202").empty
    assert len(parse_monthly(raw,date="20101201"))==1

def test_mvcc_zero_width(tmp_path):
    from cme_pipeline.stages.validation.parse_mvcc import parse_morphology
    p=tmp_path/"detail.txt"
    p.write_text("A id: event\nTimes for STA: 2\nCenter of Mass Time Series in STA\n20101221_092400 1 2 3 4 5 6 270 15.1 0\n20101221_093900 1 2 3 4 5 6 70.5 15.09 51\n")
    rejected=[]
    valid=parse_morphology(p,{"event_id":"eventc"},rejected=rejected)
    assert len(valid)==1 and valid[0]["angular_width_deg"]==51
    assert len(rejected)==1 and rejected[0]["reason"]=="ZERO_ANGULAR_WIDTH"

def test_time_candidates_order():
    from cme_pipeline.stages.validation.inter_catalog_agreement import time_candidates
    a=[dict(start=pd.Timestamp("2011-01-01 12:00",tz="UTC"))]
    b=[dict(start=pd.Timestamp("2011-01-01 "+x,tz="UTC")) for x in ("12:30","09:00","11:30")]
    assert [(i,j) for i,j,x,y in time_candidates(a,b,30)]==[(0,0),(0,2)]

def test_zero_height_policies(tmp_path):
    from cme_pipeline.stages.validation.parse_mvcc import parse_morphology
    p=tmp_path/"detail.txt"
    p.write_text("A id: event\nTimes for STA: 2\nCenter of Mass Time Series in STA\n20101221_092400 1 2 3 4 5 6 90 0 40\n20101221_093900 1 2 3 4 5 6 70 15 51\n")
    row={"event_id":"eventc"}
    assert len(parse_morphology(p,row,tolerate_zero_height=True))==1
    assert len(parse_morphology(p,row,angular_only=True))==2
