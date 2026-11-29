import pandas as pd
import numpy as np
from scripts.inter_catalog_report import long_frames

def test_metrics_stay_distinct():
    base=dict(anchor_stamp=["2010-12-12T05:00:00Z"],catalog_a=["Ours"],catalog_b=["SEEDS"],status=["SCORED"])
    c=pd.DataFrame(dict(base,angular_iou=[.5]))
    k=pd.DataFrame(dict(base,catalog_b=["CACTus"],angular_iou=[0.]))
    a=pd.DataFrame(dict(base,catalog_a=["Ours_SECTOR"],iou=[.25]))
    x=long_frames(c,k,a)
    assert set(x.metric)=={"angular","cactus_liftoff_angular","sector_area"}
    assert x.value.tolist()==[.5,0.,.25]
