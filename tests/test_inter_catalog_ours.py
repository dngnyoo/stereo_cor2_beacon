import pandas as pd
from scripts.inter_catalog_ours import own_events

def test_own_event_union_and_onset():
    x=pd.DataFrame(dict(event_id=["a","a"],stamp=pd.to_datetime(["2010-12-12T01:00Z","2010-12-12T02:00Z"],utc=True),cpa_deg=[20,90],angular_width_deg=[10,10]))
    e=own_events(x)[0]
    assert e["pa"]==20
    assert e["intervals"]==[(15.,25.),(85.,95.)]

def test_legacy_checked(tmp_path):
    import pytest
    from scripts.inter_catalog_ours import read_legacy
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
