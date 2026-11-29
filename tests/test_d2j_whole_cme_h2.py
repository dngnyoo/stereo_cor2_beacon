import numpy as np

from experiments.ret_tracking.d2h_curved_gaussian import gaussian
from experiments.ret_tracking.d2i_absolute_evidence_ownership import allocate
from experiments.ret_tracking.d2i_patch_assignment import PatchSampling, footprint_geometry
from experiments.ret_tracking.d2j_whole_cme_h2 import (
    advect_patch_overlap, aggregate_components, evidence_candidate, patch_ownership, spectrum,
)


def test_group_components_before_residual_competition():
    models = np.array([[[3.]], [[3.]], [[1.]]])
    obs = np.array([[10.]])
    valid = np.ones_like(obs, dtype=bool)
    separate, res = allocate(obs, models, valid)
    grouped, grouped_res = allocate(obs, aggregate_components(models, 2), valid)
    assert separate[0,0,0] == res[0,0] == 3
    assert grouped[0,0,0] == 6 > grouped_res[0,0]
    np.testing.assert_allclose(grouped.sum(axis=0)+grouped_res, obs)


def test_single_h2_exclusive_original_patch_and_owned_leading_front():
    radius = np.arange(4., 40.)
    sampler = PatchSampling((256,256), 128., 128., radius)
    pa = np.arange(360)[:,None]
    model = gaussian(pa,radius[None], [6.,0.,18.,20.,4.,.15,-.006])
    valid = np.ones_like(model, dtype=bool)
    detect = np.zeros((64,64),bool)
    detect[36,31] = detect[37,31] = True
    support = sampler.support(valid,np.ones((256,256),bool))
    owners,_,res,_ = patch_ownership(model,model[None],valid,sampler,support,detect,np.array([7]),False)
    assert set(owners[detect]) == {7}
    assert not np.any(owners[~detect])
    np.testing.assert_allclose(res,0)
    geometry = footprint_geometry(owners,support,sampler,7)
    assert geometry["leading_r_px"] == np.hypot(4,23)
    assert advect_patch_overlap(owners == 7,owners == 7,sampler,128,128,0,1800,8.5) == 1


def test_distinct_velocity_modes_survive_event_aggregation():
    q = np.zeros((360,2,2))
    q[0] = [[2.,0.],[0.,5.]]
    obs = q.max(axis=2)
    evidence = obs*.8
    velocity = np.array([240.,520.])
    np.testing.assert_allclose(spectrum(evidence,obs,q), [1.6,4.])
    np.testing.assert_allclose(spectrum(evidence,obs,q,np.broadcast_to([True,False],obs.shape)),[1.6,0.])
    from experiments.ret_tracking.d2_continuous_localization import CMECandidate
    template = CMECandidate(**{name:0 for name in CMECandidate.__dataclass_fields__})
    zero = np.zeros_like(obs)
    projection = dict(p_d_v=np.broadcast_to([240.,520.],obs.shape),p_d_nc=zero,p_d_neff=zero)
    candidate = evidence_candidate(template,evidence,obs,q,np.array([43.,60.]),velocity,projection,zero)
    np.testing.assert_allclose(candidate.v_dist,[1.6,4.])
    assert candidate.rep_v_kms == 520
    np.testing.assert_allclose(candidate.rep_r_px,(2*43+5*60)/7)
