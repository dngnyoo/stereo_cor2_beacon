"""Unit, algebraic identity, boundary, matched-support, and causality tests for RET-D40-I."""
from __future__ import annotations

import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d40b_pipeline import RESULTS_DIR, load_inputs
from experiments.ret_tracking.d40g_polarity import compute_correspondence_sequence
from experiments.ret_tracking.d40i_roles import (
    ALL_VERIFIERS,
    compute_base_positive_and_verifiers_at_t,
    derive_role_separated_modes,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

D40H_OUT = RESULTS_DIR / "ret_d40h_joint_polarity_competition" / "v01"


def test_i0_parity_bounds_identity_and_pair038_separation() -> None:
    """Verify I0==H0 bit-exact on Pair 038, I4>=I0, E<=O_P, q_J in [0,1], E_I4==O_P*max(q_P,q_J), and I1 vs I3/I4 behavior."""
    inp = load_inputs("20101212")
    p_pos, p_neg, p_abs, p_val = inp["polar"][0], inp["polar"][1], inp["polar"][2], inp["polar_valid"]
    rad, ts, pairs = inp["radius_px"], inp["ts"], inp["pair"]
    i38 = int(np.flatnonzero(pairs == 38)[0])
    r47 = int(np.argmin(np.abs(rad - 47.125)))
    ch = np.ones(len(pairs), dtype=bool)
    ch[0] = False
    pr = np.arange(len(pairs), dtype=np.int32) - 1
    cf, cv, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, ch)
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)

    bun = compute_base_positive_and_verifiers_at_t(p_pos, p_neg, p_abs, p_val, cf, cv, rad, ts, ch, pr, i38, win38, VELOCITY, float(inp["rsun"]), False)
    with np.load(D40H_OUT / "20101212/H0/evidence.npz") as h0:
        out0 = derive_role_separated_modes(bun, p_val[i38], VELOCITY, ALL_VERIFIERS[0], keep_diagnostics=True)
        ok = out0["I0"]["valid"]
        np.testing.assert_array_equal(ok, h0["publication_valid"][i38])
        assert float(np.nanmax(np.abs(out0["I0"]["evidence"][ok] - h0["evidence"][i38][ok]))) == 0.0
        assert np.array_equal(out0["I0"]["vel_idx"][ok], h0["vel_idx"][i38][ok])

    op_max = np.nanmax(np.where(bun["g0"]["ok_volume"], bun["g0"]["outward_volume"], -np.inf), axis=2)
    for vn in ALL_VERIFIERS:
        out = derive_role_separated_modes(bun, p_val[i38], VELOCITY, vn, keep_diagnostics=True)
        dg = out["diag"]
        ok = out["I0"]["valid"]
        assert dg["max_identity_diff"] <= 1e-5
        assert np.all(out["I4"]["evidence"][ok] >= out["I0"]["evidence"][ok] - 1e-6)
        assert np.all(out["I4"]["evidence"][ok] <= op_max[ok] + 1e-5)
        qj = dg["q_j_at_i4"][ok]
        qj_fin = qj[np.isfinite(qj)]
        assert np.all((qj_fin >= -1e-6) & (qj_fin <= 1.0 + 1e-6))
        # At Pair 038 (PA=51, R=47.125): S_P(v)<=0 everywhere -> I0==0 and I1==0 while I3==I4 > 3.5!
        assert float(out["I0"]["evidence"][51, r47]) == 0.0
        assert float(out["I1"]["evidence"][51, r47]) == 0.0
        assert float(out["I3"]["evidence"][51, r47]) > 3.5
        assert float(out["I4"]["evidence"][51, r47]) == float(out["I3"]["evidence"][51, r47])
        # Verify matched support reduces B_P from full B_P at Pair 038 (51, 47)
        assert float(dg["o_p_matched_at_i4"][51, r47]) > 10.0


def test_zero_denominator_unavailable_segment_start_and_causality() -> None:
    """Verify O_J==0->q_J==0, unavailable!=zero, is_first no artificial half-Static joint verification, & strict no-future-leakage."""
    rad = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    ts = np.arange(6, dtype=np.float64) * 1800.0
    vp = float(kms_to_px_per_sec(500.0, 8.163))
    imgs = np.zeros((7, len(rad), 4), dtype=np.float32)
    t_img = np.r_[-1800.0, ts]
    for k, tk in enumerate(t_img):
        rc = 30.0 + vp * tk
        imgs[k, :, 1] = (12.0 * np.exp(-0.5 * ((rad - rc) / 2.2) ** 2)).astype(np.float32)
        # Stationary fixed bump at PA=2
        imgs[k, :, 2] = (2.0 * k * np.exp(-0.5 * ((rad - 55.0) / 2.5) ** 2)).astype(np.float32)
    rd = np.diff(imgs, axis=0)
    p_pos = np.maximum(rd, 0.0).astype(np.float32)
    p_neg = np.maximum(-rd, 0.0).astype(np.float32)
    # Zero P and N explicitly on PA=3 -> test O_J == 0 -> q_J == 0
    p_pos[:, :, 3] = 0.0
    p_neg[:, :, 3] = 0.0
    p_abs = p_pos + p_neg
    p_val = np.ones(rd.shape, dtype=bool)
    ch = np.array([False, True, True, True, True, True], dtype=bool)
    pr = np.arange(6, dtype=np.int32) - 1
    cf, cv, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, ch)

    # 1. Segment start (t=0, is_first=True, chain_ok=False): no joint support, I3==0, I4==I0!
    win0, _ = get_trailing_window_indices(ts, 0, 6.0)
    bun0 = compute_base_positive_and_verifiers_at_t(p_pos, p_neg, p_abs, p_val, cf, cv, rad, ts, ch, pr, 0, win0, VELOCITY, 8.163, True)
    out0 = derive_role_separated_modes(bun0, p_val[0], VELOCITY, "PN_min_S2", keep_diagnostics=True)
    assert not bool(out0["diag"]["joint_avail"].any())
    assert float(np.nanmax(out0["I3"]["evidence"])) == 0.0
    np.testing.assert_array_equal(out0["I4"]["evidence"], out0["I0"]["evidence"])

    # 2. Even if is_first=True with 1-sample window (single valid frame): full Static c=1.0 gives q_J=0 (no artificial half-Static motion confirmation!)
    p_val_1 = np.zeros_like(p_val)
    p_val_1[2] = True
    win2, _ = get_trailing_window_indices(ts, 2, 6.0)
    bun2_first = compute_base_positive_and_verifiers_at_t(p_pos, p_neg, p_abs, p_val_1, cf, cv, rad, ts, ch, pr, 2, win2, VELOCITY, 8.163, True)
    out2_first = derive_role_separated_modes(bun2_first, p_val_1[2], VELOCITY, "PN_min_S2", keep_diagnostics=True)
    assert float(np.nanmax(out2_first["I3"]["evidence"])) == 0.0
    np.testing.assert_array_equal(out2_first["I4"]["evidence"], out2_first["I0"]["evidence"])

    # 3. Normal frame t=3: O_J==0 (PA=3) has joint_avail==True & q_J==0.0 (NOT NaN), whereas broken chain -> joint_avail==False
    win3, _ = get_trailing_window_indices(ts, 3, 6.0)
    bun3 = compute_base_positive_and_verifiers_at_t(p_pos, p_neg, p_abs, p_val, cf, cv, rad, ts, ch, pr, 3, win3, VELOCITY, 8.163, False)
    out3 = derive_role_separated_modes(bun3, p_val[3], VELOCITY, "PN_min_S2", keep_diagnostics=True)
    assert bool(out3["diag"]["joint_avail"][3].any())
    assert float(np.nanmax(out3["diag"]["q_j_at_i4"][3])) == 0.0
    assert float(np.nanmax(out3["I3"]["evidence"][3])) == 0.0

    # 4. Future mutation invariance & deterministic velocity repeatability at t=3
    p_pm, p_nm = p_pos.copy(), p_neg.copy()
    p_pm[4:] = 888.0
    p_nm[4:] = 777.0
    ts_m = ts.copy()
    ts_m[4:] += 3600.0
    ch_m = ch.copy()
    ch_m[4:] = False
    cf_m, cv_m, _, _, _ = compute_correspondence_sequence(p_pm, p_nm, p_val, ch_m)
    win3_m, _ = get_trailing_window_indices(ts_m, 3, 6.0)
    bun3_m = compute_base_positive_and_verifiers_at_t(p_pm, p_nm, p_pm + p_nm, p_val, cf_m, cv_m, rad, ts_m, ch_m, pr, 3, win3_m, VELOCITY, 8.163, False)
    out3_m = derive_role_separated_modes(bun3_m, p_val[3], VELOCITY, "PN_min_S2", keep_diagnostics=True)
    bun3_rep = compute_base_positive_and_verifiers_at_t(p_pos, p_neg, p_abs, p_val, cf, cv, rad, ts, ch, pr, 3, win3, VELOCITY, 8.163, False)
    out3_rep = derive_role_separated_modes(bun3_rep, p_val[3], VELOCITY, "PN_min_S2", keep_diagnostics=True)

    for rm in ("I0", "I1", "I2", "I3", "I4"):
        ok3 = out3[rm]["valid"]
        np.testing.assert_array_equal(out3[rm]["evidence"][ok3], out3_m[rm]["evidence"][ok3])
        np.testing.assert_array_equal(out3[rm]["vel_idx"][ok3], out3_m[rm]["vel_idx"][ok3])
        np.testing.assert_array_equal(out3[rm]["evidence"][ok3], out3_rep[rm]["evidence"][ok3])
        np.testing.assert_array_equal(out3[rm]["vel_idx"][ok3], out3_rep[rm]["vel_idx"][ok3])
