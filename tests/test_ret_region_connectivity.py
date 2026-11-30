import numpy as np
from experiments.ret_tracking.region_connectivity import (bridges_and_articulation, causal,
    connected, extend_extent, graph, radial_pair_links, scatter)


def test_wrap_displacement_and_gap():
    p=np.zeros((4,360,8))
    p[0,359,0]=p[1,0,3]=p[2,0,4]=p[3,0,5]=1
    steps=np.full(4,4)
    segment=np.array([0,0,1,1])
    base=graph(p>0,p,segment,steps,"26",True)
    motion=graph(p>0,p,segment,steps,"out",True)
    assert connected(base,base.links)[0]==3
    assert connected(motion,motion.links)[0]==2
    assert len(motion.links)==2


def test_identity_links_leave_gap_empty_and_causal_labels_unchanged():
    p=np.zeros((3,1,12))
    b=np.array([1,2,3])
    c=np.array([8,9,10])
    f=np.arange(3)
    p[f,0,b]=p[f,0,c]=1
    seg=np.zeros(3)
    links=radial_pair_links([("a",0,f,b),("b",0,f,c)],p>0,seg)
    g=graph(p>0,p,seg,np.array([0,1,1]),"out",False,links)
    assert connected(g,g.links)[0]==1
    labels,joins=causal(g,g.links)
    field=scatter(g,labels)
    assert len(set(labels[:2]))==2 and len(set(labels[2:]))==1
    assert len(joins)==1
    np.testing.assert_array_equal(field>0,p>0)


def test_basin_conflict_and_graph_bridges():
    core=np.array([[[1,0,2,0,0,3]]])
    field,conflicts=extend_extent(core,np.array([[[1,1,1,0,1,1]]],bool))
    np.testing.assert_array_equal(field,[[[1,0,2,0,3,3]]])
    assert len(conflicts)==1
    assert bridges_and_articulation(4, [(0,1),(1,2),(2,0),(2,3)])==({(2,3)},{2})
