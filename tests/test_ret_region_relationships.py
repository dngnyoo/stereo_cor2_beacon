import numpy as np
from experiments.ret_tracking.region_relationships import overlap,circular_gap,frame_descriptors,hypotheses,endpoint_counts,group_conflicts

def test_circular_gap_and_nested_occupancy():
    a=np.zeros(360,bool); b=a.copy()
    a[[358,359]]=1; b[1]=1
    np.testing.assert_array_equal(circular_gap(a,b),[0])
    assert overlap(a,b)==(0,0)
    b[359]=1
    assert overlap(a,b)==(1/3,.5)
    assert overlap(a,a&b)==(.5,1)
    assert circular_gap(a,np.zeros_like(a)) is None

def test_radial_valley_is_not_angular_and_missing_is_nan():
    a=np.zeros((8,10),bool); b=a.copy()
    a[0,7]=b[0,2]=1
    p=np.ones(a.shape); p[a|b]=10
    d,rad=frame_descriptors(a,b,p,np.ones_like(a),np.arange(10))
    assert d['angular_overlap']==1 and np.isnan(d['angular_gap_ratio'])
    assert rad[0]['radial_order']==1 and rad[0]['gap_ratio']==.1
    assert np.isnan(overlap(np.zeros(2,bool),np.zeros(2,bool))[0])

def test_hierarchy_endpoints_and_chain():
    assert list(hypotheses(np.array([1,1,2,2,3,3]),np.array([1,1,1,1,2,2]),np.array([0,1,0,1,7,8])))==[(1,2,1,1)]
    links=np.array([[0,1,1,1]]*5)
    assert endpoint_counts(links,np.array([[0,359,0],[1,0,0]]))['unique_left']==1
    assert group_conflicts([(1,2),(2,3)],[(1,3)])==[([1,2,3],[(1,3)])]

def test_exact_bridge_can_leave_frame_and_gap_blocks_it():
    from experiments.ret_tracking.region_bridge_path import recover
    p=np.zeros((2,8,8),np.float32)
    p[0,0,2]=p[0,2,2]=1
    p[1,0:3,3]=1
    src=np.zeros(p.shape,bool); dst=src.copy()
    src[0,0,2]=dst[0,2,2]=True
    dp=np.zeros(p.shape,np.int8)
    dr=np.full(p.shape,-1,np.int16)
    dr[1,0,2]=dr[1,2,2]=1
    w=np.ones_like(p)
    row=recover(p,p,p>0,dp,dr,w,np.array([0,0]),src,dst,2)
    assert sum(k==1 for _,k,_ in row)==2
    assert not recover(p,p,p>0,dp,dr,w,np.array([0,1]),src,dst,2)

def test_merge_tree_bottlenecks_include_indirect_paths():
    from experiments.ret_tracking.region_relationships import merge_tree,bottleneck
    from experiments.ret_tracking.fuzzy_connectivity import maximum_forest
    e=np.array([[0,1],[1,2],[0,2]])
    w=np.array([.8,.6,.2])
    tree=merge_tree(4,maximum_forest(4,e,w),w)
    assert bottleneck(tree,0,2)==.6
    assert bottleneck(tree,0,3)==0
