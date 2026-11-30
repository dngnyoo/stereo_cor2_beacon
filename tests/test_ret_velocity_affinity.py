import numpy as np
from experiments.ret_tracking.velocity_affinity import required, sample, overlap, metrics, ranked


def test_required_seconds_and_radial_calibration():
    np.testing.assert_allclose(required(10,12,np.array([10,20]),10),[13913.6,6956.8],rtol=.003)
    assert required(10,10,30,8)==0


def test_zero_bin_velocity_band_missing_and_boundaries():
    vel=np.arange(20,2001,20)
    x=np.zeros((4,100))
    x[:,0]=1
    x[3]=0
    out=sample(x,np.array([0,20,2005,20]),np.array([25,5,2,5]),vel)
    assert np.isnan(out["nearest"][0]) and out["band"][0]==1
    assert out["nearest"][1]==1 and out["band"][1]==1
    assert np.isnan(out["band"][2]) and np.isnan(out["band"][3])


def test_profile_similarity_gives_nan_for_invalid_and_zero():
    a=np.array([[2.,0.],[0,0],[np.nan,0]])
    b=np.array([[1.,0.],[1,0],[1,0]])
    np.testing.assert_allclose(overlap(a,b),[.5,np.nan,np.nan])


def test_metrics_use_only_endpoint_q_and_velocity_ties():
    coords=np.array([[0,359,0],[1,0,0],[2,0,0]])
    links=np.array([[0,1,1,1],[0,2,2,1]])
    a=np.ones((360,1,100))
    edge=metrics(coords,links[:1],np.array([20,21]),np.array([0.,1800.,3600.]),{0:a,2:a},8)
    assert edge["src_q_frame"][0] and not edge["dst_q_frame"][0]
    assert np.isnan(edge["joint_band"][0])
    np.testing.assert_array_equal(ranked(links,np.array([.5,.5]),np.array([.1,.8])),[False,True])
