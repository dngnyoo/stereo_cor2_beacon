import numpy as np
from cme_pipeline.stages.validation.inter_catalog_global_masks import pixel_iou,sector_mask

def test_pixel_valid_and_empty():
    a=np.array([True,True,False]);b=np.array([True,False,True])
    assert pixel_iou(a,b,np.array([True,False,True]))["iou"]==.5
    assert np.isnan(pixel_iou(a,b,np.zeros(3,bool))["iou"])

def test_union_wrap():
    pa=np.array([355.,0.,5.,90.]);rad=np.full(4,5.)
    a=sector_mask([(0,20,6),(0,20,6)],pa,rad,2.7)
    assert a.tolist()==[True,True,True,False]
