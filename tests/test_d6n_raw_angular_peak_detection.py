import numpy as np

from experiments.ret_tracking.d6m_model_selection import audit
from experiments.ret_tracking.run_d5_angular_profile_fitting import PA, components
from experiments.ret_tracking.run_d6n_raw_angular_peak_detection import eligible, fit_with_seeds, raw_peaks, smooth_profile


def test_raw_dynamic_prominence_equals_relative_with_mask_and_wrap():
    profile=components(PA,[[1.,359,9],[.65,120,12]]).sum(axis=0)
    profile[170:195]=np.nan
    for scale in (2e-6,1.,200.):
        p=profile*scale
        _,s,stages,maximum=audit(p)
        raw=smooth_profile(p)
        np.testing.assert_allclose(raw,s*maximum)
        np.testing.assert_array_equal(eligible(p,raw_peaks(p,raw,.10*maximum,True)[0]),stages[-1])


def test_fixed_threshold_rejects_dim_signal_and_preserves_fitter():
    profile=components(PA,[[3.,359,10]])[0]
    raw=smooth_profile(profile)
    kept=eligible(profile,raw_peaks(profile,raw,1.,True)[0])
    assert kept.tolist()==[359]
    model,success=fit_with_seeds(profile,kept)
    assert success
    np.testing.assert_allclose(model,[[3.,359,10]],rtol=1e-6)
    assert not len(raw_peaks(profile*2e-6,raw*2e-6,1.,True)[0])
