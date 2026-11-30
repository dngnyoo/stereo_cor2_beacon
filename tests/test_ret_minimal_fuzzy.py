import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from experiments.ret_tracking.d9_outward_ridges import max_step
from experiments.ret_tracking.minimal_fuzzy import eligible, solve, spatial_edges, temporal_edges
from experiments.ret_tracking.region_tracking_output import inverse_raster, patch_frame


def test_eligibility_and_circular_spatial_ratio():
    p = np.zeros((2, 8, 4), dtype=np.float32)
    p[0, [0, 7, 2, 3, 4], 1] = [2, 4, np.nan, np.inf, -1]
    p[0, 1, 1] = 1
    p[1] = 2
    valid = np.ones_like(p, bool)
    valid[0, 1, 1] = False
    _, active = eligible(p, valid, np.array([0, -1]))
    assert active.sum() == 2
    edges = list(spatial_edges(p[0], active[0]))
    assert [tuple(row) for batch in edges for row in zip(*batch)] == [(7, 1, 0, 1, .5)]


def test_temporal_raw_jaccard_validity_support_and_outward_bound():
    a = np.zeros((8, 7), np.float32)
    b = a.copy()
    a[7, 2:4] = 2
    b[0, 3:5] = 4
    b[0, 2] = 2
    valid = np.ones_like(a, bool)
    batches = list(temporal_edges(a, b, valid, valid, 1))
    scores = {(x,y,z,w): float(v) for _, batch in batches for x,y,z,w,v in zip(*batch)}
    assert np.isclose(scores[7,2,0,3], 4/10)
    assert (7,2,0,4) not in scores
    valid[7, 3] = False
    assert not any(len(batch[-1]) for _, batch in temporal_edges(a,b,valid,np.ones_like(valid),1))
    assert max_step(np.arange(100), 1200, 10, 2000) > max_step(np.arange(100), 600, 10, 2000)


def test_threshold_connectivity_and_causal_merge():
    p = np.zeros((3, 8, 7), np.float32)
    p[0, 0, [1,2,4,5]] = 2
    p[1:, 0, 1:6] = 2
    segments = np.array([0,0,1])
    valid, active = eligible(p, np.ones_like(p,bool), segments)
    final, causal, merges, counts = solve(p, valid, active, segments, [0,1,1], (.5,))
    assert len(np.unique(causal[0,0][active[0]])) == 2 and len(merges[0]) == 1
    assert counts[2]["temporal_candidates"] == 0
    index = np.full(active.shape, -1, dtype=int)
    index[active] = np.arange(active.sum())
    links = []
    for t in range(len(p)):
        for a,b,c,d,w in spatial_edges(p[t], active[t]):
            links.extend(zip(index[t,a[w>=.5],b[w>=.5]], index[t,c[w>=.5],d[w>=.5]]))
        if t == 1:
            for _, (a,b,c,d,w) in temporal_edges(p[0],p[1],valid[0],valid[1],1):
                links.extend(zip(index[0,a[w>=.5],b[w>=.5]], index[1,c[w>=.5],d[w>=.5]]))
    a,b = np.array(links).T
    _, truth = connected_components(coo_matrix((np.ones(len(a)),(a,b)),shape=(active.sum(),)*2), directed=False)
    labels = final[0][active]
    np.testing.assert_array_equal(labels[:,None]==labels, truth[:,None]==truth)
    prefix = solve(p[:1],valid[:1],active[:1],segments[:1],[0],(.5,))[1]
    np.testing.assert_array_equal(prefix, causal[:,:1])


def test_verified_adapter_withholds_mixed_detected_patch():
    pa, radial, grid = inverse_raster(np.arange(4, 50), 127, 127)
    assert (pa[137,127], radial[137,127], grid[137,127]) == (0, 6, True)
    geom = np.zeros((256,256), np.int32)
    geom[0, [0,1,4]] = [8,9,8]
    detected = np.zeros((64,64),bool)
    detected[0,:2] = True
    owner, rows = patch_frame(geom, np.zeros_like(geom,bool), detected, np.ones_like(geom,bool))
    assert list(owner[0,:2]) == [0,8]
    assert [r["status"] for r in rows] == ["ambiguity","assigned"]
