import numpy as np
from experiments.ret_tracking.fuzzy_connectivity import adjacency, competitive, maximum_forest, widest


def test_alternative_paths_and_forest_exactness():
    e=np.array([[0,1],[0,2],[2,1],[1,3],[0,4],[2,4]])
    w=np.array([.2,.7,.6,.4,np.nan,0],np.float32)
    f=maximum_forest(5,e,w)
    assert len(f)==3
    for s in range(5):
        a=widest(adjacency(5,e,w),[s])
        b=widest(adjacency(5,e[f[:,0]],w[f[:,0]]),[s])
        np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(widest(adjacency(5,e,w),[0]),[1,.6,.7,.4,0])


def test_competing_equal_membership_and_no_reach():
    e=np.array([[0,2],[1,2]])
    n=adjacency(4,e,np.array([.5,.5],np.float32))
    winner,top,second=competitive(n,[[0],[1]])
    assert top[2]==second[2]==.5
    assert winner[3]==0 and top[3]==0
