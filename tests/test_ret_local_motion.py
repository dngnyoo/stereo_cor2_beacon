import numpy as np
from experiments.ret_tracking.local_motion import shift_stats,ratio,preference,local_expected
from experiments.ret_tracking.region_connectivity import graph


def test_neighborhood_wrap_and_joint_validity():
    p=np.ones((360,7))
    support=np.zeros_like(p,bool)
    support[[359,0],3]=True
    valid=np.ones_like(support)
    valid[359,3]=False
    row=shift_stats(support,support,valid,np.ones_like(valid),p,p,np.array([[0,3]]),np.array([[0,3]]),3)[0]
    np.testing.assert_array_equal(row[:4],[8,1,1,1])
    assert np.isnan(ratio(np.array([0]),np.array([0]))[0])
    empty=shift_stats(support*False,support*False,valid,valid,p*0,p*0,np.array([[0,3]]),np.array([[0,3]]),3)
    assert np.isnan(ratio(empty[:,4],np.sqrt(empty[:,5]*empty[:,6]))[0])


def test_mutual_does_not_use_future_motion():
    p=np.zeros((3,360,12))
    p[0,0,1]=p[1,0,1]=p[1,0,5]=p[2,0,9]=1
    g=graph(p>0,p,np.zeros(3),[0,4,4],"out",True)
    temporal=g.links[g.links[:,3]==1]
    edges,guess,_=local_expected(g,temporal,[(1,0,np.array([1,2]),np.array([5,9]))],None)
    assert np.isnan(guess[temporal[:,2]==1]).all()
    assert 4 in guess[temporal[:,2]==2]
    link=np.array([[0,1],[0,2],[3,1]])
    score=np.array([.5,.7,.9])
    assert not (preference(link,score,4,1,0)&preference(link,score,4,1,1))[0]


def test_boundary_duplicate_votes_and_distinct_angles():
    from experiments.ret_tracking.local_motion import boundary_support
    a=np.zeros((2,360,12))
    a[:,0,3:6]=1
    g=graph(a>0,a,[0,0],[0,3],"out",True)
    spatial=g.links[g.links[:,3]==0]
    temporal=g.links[g.links[:,3]==1]
    duplicated=np.repeat(temporal[:1],10,axis=0)
    coverage,count,rows=boundary_support(g,spatial,duplicated,np.ones(10,bool))
    assert not coverage.any() and not count.any()
    assert rows[0]["unique_source"]==rows[0]["unique_destination"]==1
    assert rows[0]["raw_edges"]==10
