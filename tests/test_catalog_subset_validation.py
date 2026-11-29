import pandas as pd
from scripts.catalog_subset_validation import native_mvcc, contains, supplemental

def test_native_subsets(tmp_path):
    p=tmp_path/"mvcc_events.csv"
    pd.DataFrame([
        dict(catalog_event_id="a_c",date="2010-12-12",time="05:00:00",CPA="90",width="60",measurement_status="CORSET"),
        dict(catalog_event_id="b_m",date="2010-12-12",time="06:00:00",CPA="0",width="0",measurement_status="MANUAL"),
        dict(catalog_event_id="c",date="2010-12-12",time="07:00:00",CPA="*",width="20",measurement_status="NOT_EVALUABLE"),
    ]).to_csv(p,index=False)
    g,a=native_mvcc(p)
    assert len(g["MVCC_Total"])==2
    assert len(g["MVCC_Non_CORSET"])==1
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
