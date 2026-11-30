import numpy as np

from experiments.ret_tracking.run_d8_evidence_volume import projections, time_cells


def test_observed_zero_differs_from_invalid():
    p=np.array([[[0.,99.],[2.,3.],[100.,100.]]])
    mask=np.array([[[1,0],[1,1],[0,0]]],bool)
    mapped,count=projections(p,mask)
    np.testing.assert_array_equal(count,[[1,2,0]])
    for arr,values in zip(mapped,[[0,5,np.nan],[0,3,np.nan],[0,2.5,np.nan]]):
        np.testing.assert_array_equal(arr,[values])


def test_irregular_time_gap_remains_blank_and_samples_match():
    x=np.array([0.,.02,.04,.20,.22])
    y=np.arange(len(x))[:,None]
    bins,z=time_cells(x,y)
    assert len(bins)==len(z)+1 and np.all(np.diff(bins)>0)
    assert sum(np.isnan(z[:,0]))==1
    np.testing.assert_array_equal(z[np.isfinite(z[:,0])],y)
