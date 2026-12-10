import numpy as np
import pandas as pd
from cme_pipeline.stages.validation.inter_catalog_global_frames import cactus_anchor_rows,global_score
from cme_pipeline.stages.validation.inter_catalog_global_masks import binned_front,front_region

def test_cactus_liftoff_only():
    t=pd.Timestamp("2010-12-12T05:00Z")
    x=pd.DataFrame(dict(event_type=["CME","FLOW"],onset_utc=[t,t],liftoff_duration_hours=[1,2],cpa_deg=[30,60],angular_width_deg=[20,20]))
    a=cactus_anchor_rows(x,[t,t+pd.Timedelta(hours=1),t+pd.Timedelta(hours=2)])
    assert [len(v) for v in a.values()]==[1,1,0]
    z=global_score([(30,20,8)],a[t],2.7,15)
    assert z["angular_iou"]==1 and np.isnan(z["region_iou"])

def test_front_bins():
    pa=np.array([.1,.8,1.2,2.1]);rad=np.array([4.,7.,5.,6.])
    h=binned_front(pa,rad,np.array([True,True,False,True]))
    assert h[0]==7 and np.isnan(h[1]) and h[2]==6
    assert front_region(h,pa,rad,2.7).tolist()==[True,True,False,True]
