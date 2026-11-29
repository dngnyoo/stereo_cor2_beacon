import pandas as pd
from scripts.inter_catalog_ours import own_events

def test_own_event_union_and_onset():
    x=pd.DataFrame(dict(event_id=["a","a"],stamp=pd.to_datetime(["2010-12-12T01:00Z","2010-12-12T02:00Z"],utc=True),cpa_deg=[20,90],angular_width_deg=[10,10]))
    e=own_events(x)[0]
    assert e["pa"]==20
    assert e["intervals"]==[(15.,25.),(85.,95.)]
