import pandas as pd
import pytest
from cme_pipeline.stages.validation.standard_time_pa_validation import evaluate_time_pa,gottingen_display,time_pa_settings

def test_multi_pa_and_coverage(tmp_path):
    p=tmp_path/"got.csv"
    pd.DataFrame(dict(no=["1"],date=["2010-12-12"],time_a=["08:08:15"],PA_a=["45/135"])).to_csv(p,index=False)
    raw=pd.DataFrame(dict(event_id=["E1"],timestamp=["2010-12-12T08:00:00Z"],cpa_deg=[136],angular_width_deg=[20]))
    settings={"event_time_pa":{"gottingen_csv":str(p)}}
    table,pairs,audit,summary,events=evaluate_time_pa(raw,{},"20101212",settings)
    g=table[(table.catalog_a=="Ours")&(table.catalog_b=="Gottingen")]
    assert g.iloc[0].status=="NO_EVALUABLE_REFERENCE"
    assert pd.isna(g.iloc[0].agreement_dice)
    assert g.iloc[1].matched==1
    assert pairs.iloc[0].pa_delta_deg==1
    assert audit.iloc[0].status=="MULTI_PA"
    t=pd.Timestamp("2010-12-12T08:00Z")
    assert len(gottingen_display(events["Gottingen"],[t],1800)[t])==1
    assert gottingen_display(events["Gottingen"],[t],60)=={}
    assert evaluate_time_pa(raw,{},"20240503",settings)[3]["gottingen_status"]=="OUTSIDE_COVERAGE"

def test_settings():
    with pytest.raises(ValueError):time_pa_settings({"event_time_pa":{"max_pa_deg":0}})
    assert time_pa_settings({}) is None
