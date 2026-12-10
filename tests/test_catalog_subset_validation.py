import pandas as pd
from cme_pipeline.stages.validation.catalog_subset_validation import native_mvcc, contains, supplemental

def test_native_subsets(tmp_path):
    p=tmp_path/"mvcc_events.csv"
    pd.DataFrame([
        dict(catalog_event_id="a_c",date="2010-12-12",time="05:00:00",CPA="90",width="60",measurement_status="CORSET"),
        dict(catalog_event_id="b_m",date="2010-12-12",time="06:00:00",CPA="0",width="0",measurement_status="MANUAL"),
        dict(catalog_event_id="c",date="2010-12-12",time="07:00:00",CPA="*",width="20",measurement_status="NOT_EVALUABLE"),
    ]).to_csv(p,index=False)
    g,a=native_mvcc(p)
    assert len(g["MVCC_Total"])==3
    assert len(g["MVCC_Non_CORSET"])==2
    assert len(g["MVCC_CORSET_native"])==1
    assert g["MVCC_Non_CORSET"][0]["intervals"] is None
    assert len(a)==3 and not a[2]["time_pa_evaluable"]
    assert a[1]["zero_cpa"]

def test_containment_wrap():
    assert contains([(350,360),(0,10)],0)
    assert contains([(350,360)],0)
    assert not contains([(350,360),(0,10)],180)

def test_supplemental_containment():
    d="20101212"
    t=pd.Timestamp("2010-12-12T05:00:00Z")
    own=dict(id="own",start=t,end=t,pa=90,intervals=[(60,120)],frames=1)
    got=dict(id="got",start=t,end=t,pa=100,pa_values=(100,),intervals=None,frames=1)
    s,p,a=supplemental({d:{"Ours":[own],"Gottingen":[got]}},{},[d],120,30)
    row=s[(s.catalog_a=="Ours")&(s.catalog_b=="Gottingen")&(s.policy=="strict_single_pa")].iloc[0]
    assert row.matched==1
    assert row.matched_pa_containment_rate==1
    assert row.reference_containment_fraction==1
    assert a.empty


def test_nearest_cpa_no_cutoff_and_wrap():
    from cme_pipeline.stages.validation.catalog_subset_validation import nearest_cpa
    t=pd.Timestamp("2010-12-12T05:00:00Z")
    a=[dict(id="a",start=t,pa=80,intervals=[(70,90)]),
       dict(id="b",start=t+pd.Timedelta(minutes=30),pa=350,intervals=[(340,360)])]
    b=[dict(id="r1",start=t,pa_values=(0,)),
       dict(id="r2",start=t,pa_values=(180,)),
       dict(id="r3",start=t+pd.Timedelta(days=1),pa_values=(90,))]
    rows,sm=nearest_cpa(a,b,120)
    assert rows[0]["event_a"]=="b" and rows[0]["cpa_error_deg"]==10
    assert rows[1]["cpa_error_deg"]==100
    assert not rows[2]["matched"]
    assert sm["cpa_mae_deg"]==55
    assert sm["temporal_candidate_coverage"]==2/3
    assert sm["within_30_deg_reference"]==1/3

def test_nearest_multi_and_reuse():
    from cme_pipeline.stages.validation.catalog_subset_validation import nearest_cpa
    t=pd.Timestamp("2010-12-12T05:00:00Z")
    a=[dict(id="a",start=t,pa=90,intervals=None)]
    b=[dict(id="r1",start=t,pa_values=(0,100)),
       dict(id="r2",start=t,pa_values=(90,))]
    rows,sm=nearest_cpa(a,b,120)
    assert rows[0]["reference_pa_deg"]==100
    assert rows[0]["signed_cpa_error_deg"]==-10
    assert sm["reused_candidates"]==1
    assert sm["containment_evaluable_matches"]==0


def test_time_only_and_missing_geometry(tmp_path):
    p=tmp_path/"mvcc_events.csv"
    pd.DataFrame([dict(catalog_event_id="m",date="2010-12-12",time="05:10:00",
                      CPA="*",width="*",measurement_status="NOT_EVALUABLE")]).to_csv(p,index=False)
    d="20101212"
    t=pd.Timestamp("2010-12-12T05:00:00Z")
    own=dict(id="own",start=t,end=t,pa=90,intervals=[(60,120)],frames=1)
    s,_,_=supplemental({d:{"Ours":[own]}},{d:{"MVCC":{"mvcc_events_csv":{"path":p}}}},[d],120,30)
    x=s[(s.catalog_a=="Ours")&(s.catalog_b=="MVCC_Non_CORSET")].set_index("policy")
    assert x.loc["time_only","matched"]==1
    assert x.loc["time_only","mean_onset_delta_min"]==10
    for mode in ("time_pa","angular"):
        assert x.loc[mode,"status"]=="NO_EVALUABLE_GEOMETRY"
        assert pd.isna(x.loc[mode,"agreement_dice"])

def test_time_assignment_cardinality():
    from cme_pipeline.stages.validation.catalog_subset_validation import compare_time
    t=pd.Timestamp("2010-12-12T05:00:00Z")
    a=[dict(id="a",start=t),dict(id="b",start=t+pd.Timedelta(minutes=100))]
    b=[dict(id="x",start=t+pd.Timedelta(minutes=95)),dict(id="y",start=t+pd.Timedelta(minutes=195))]
    _,sm=compare_time(a,b,120)
    assert sm["matched"]==2
