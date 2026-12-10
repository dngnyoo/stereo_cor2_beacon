import pandas as pd
from cme_pipeline.stages.validation.inter_catalog_ours import own_events

def test_own_event_union_and_onset():
    x=pd.DataFrame(dict(event_id=["a","a"],stamp=pd.to_datetime(["2010-12-12T01:00Z","2010-12-12T02:00Z"],utc=True),cpa_deg=[20,90],angular_width_deg=[10,10]))
    e=own_events(x)[0]
    assert e["pa"]==20
    assert e["intervals"]==[(15.,25.),(85.,95.)]

def test_legacy_checked(tmp_path):
    import pytest
    from cme_pipeline.stages.validation.inter_catalog_ours import read_legacy
    (tmp_path/"tables").mkdir()
    (tmp_path/"acquisition/preprocessed").mkdir(parents=True)
    stamp="2010-12-12T05:24:24.006000+00:00"
    x=pd.DataFrame(dict(event_id=["a"],family_id=["f"],pair_index=[33],timestamp=[stamp],segmented_pixels=[10]))
    x.to_csv(tmp_path/"tables/cme_frame_measurements.csv",index=False)
    pd.DataFrame(dict(event_id=["a"],family_id=["f"],n_observed_frames=[1],total_mask_pixels=[10],first_observed_time=[stamp],last_observed_time=[stamp])).to_csv(tmp_path/"tables/cme_event_catalog.csv",index=False)
    p=tmp_path/"acquisition/preprocessed/01_rd_manifest.csv"
    pd.DataFrame(dict(pair_index=[33],end_time=[stamp])).to_csv(p,index=False)
    assert len(read_legacy(tmp_path,"20101212")[0])==1
    pd.DataFrame(dict(pair_index=[34],end_time=[stamp])).to_csv(p,index=False)
    with pytest.raises(ValueError,match="timestamps disagree"):read_legacy(tmp_path,"20101212")

def test_external_events_nullable_intervals(tmp_path):
    from cme_pipeline.stages.validation.inter_catalog_ours import external_events
    from cme_pipeline.stages.validation.inter_catalog_agreement import compare_pa
    stamp="2010-12-12T08:08:15+00:00"
    p=tmp_path/"gottingen_normalized_events.csv"
    pd.DataFrame(dict(id=["single","multi","sector"],start=[stamp]*3,end=[stamp]*3,
        intervals=["null","null","[[20,40]]"],frames=[1]*3,pa=[30,45,30],
        pa_values=["(30.0,)","(45.0, 135.0)",None])).to_csv(p,index=False)
    x=external_events(p,{"20101212"})
    assert x[0]["intervals"] is None
    assert x[1]["pa_values"]==(45.,135.)
    assert x[2]["intervals"]==[[20,40]]
    assert compare_pa([x[0]],[x[0]],120,30)[1]["matched"]==1
    assert external_events(p,{"20101213"})==[]
