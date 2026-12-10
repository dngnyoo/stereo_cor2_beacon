import pandas as pd
import pytest
from cme_pipeline.stages.validation.standard_global_validation import eligible_anchors,evaluate_global

def test_eligible_and_global(tmp_path):
    stamps=["2010-12-12T05:00:00Z","2010-12-12T05:30:00Z","2010-12-12T06:00:00Z"]
    obs=pd.DataFrame(dict(pair_index=[1,2,3],end_time=stamps,usable_detection=[True,True,False]))
    own=pd.DataFrame(dict(timestamp=[stamps[0]],cpa_deg=[30],angular_width_deg=[20],front_rsun=[8]))
    path=tmp_path/"seeds.csv"
    pd.DataFrame(dict(parent_event_id=["x"],DATE=["2010/12/12"],TIME=["05:30:00"],PASTART=[20],PAEND=[40],HMLEAD=[8])).to_csv(path,index=False)
    rows,summary=evaluate_global(own,obs,{"SEEDS":{"seeds_frames_csv":path}},"20101212",{"global_frames":{}})
    assert summary["anchors"]==2
    assert rows.angular_iou.tolist()==[0,0]
    assert rows.region_iou.tolist()==[0,0]

def test_requires_qc_flag():
    with pytest.raises(ValueError):eligible_anchors(pd.DataFrame(),"20101212")
