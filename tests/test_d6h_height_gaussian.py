import numpy as np

from experiments.ret_tracking.run_d6h_height_gaussian import height_peaks, fit_metrics, n, PA


def test_height_can_retain_high_shoulder_with_low_prominence():
    p=np.full(360,20.)
    p[359]=21.
    p[90]=26.
    raw=n.smooth_profile(p)
    kept=height_peaks(p,raw,10.,True)
    assert kept.tolist()==[90,359]
    assert len(n.raw_peaks(p,raw,10.,True)[0])==0
    assert len(height_peaks(p*1e-6,raw*1e-6,10.,True))==0


def test_sse_on_original_units_with_unsupported_bins():
    params=np.array([[4.,359.,10.]])
    p=n.components(PA,params)[0]
    p[120:180]=np.nan
    assert fit_metrics(p,params)==(0.,0.)
    assert fit_metrics(p,np.empty((0,3)))==(1.,1.)
