"""Unit, mathematical-invariant, causality, and real-data parity tests for RET-D40-E."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d40b_pipeline import load_inputs
from experiments.ret_tracking.d40c_pipeline import OUT as D40C_OUT
from experiments.ret_tracking.d40c_static import compute_local_onset_at_t
from experiments.ret_tracking.d40d_pipeline import OUT as D40D_OUT
from experiments.ret_tracking.d40d_static import compute_d4_onset_field
from experiments.ret_tracking.d40e_pipeline import OUT as D40E_OUT
from experiments.ret_tracking.d40e_static import (
    PRIMARY_MODES,
    compute_d40e_volumes_at_t,
    compute_hypothesis_participation_table,
    compute_participation_factors,
    select_d40e_velocity_map,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY


def _synthetic_vol_one_pixel(
    outward: list[float],
    b0: list[float],
    n_valid: list[int],
    n_eff: list[float],
    n_pos: list[int],
    n_signal: list[float],
    sig_avail: list[bool],
    nsig_unw: list[float] | None = None,
) -> dict[str, np.ndarray]:
    k = len(outward)
    return dict(
        outward=np.array([[outward]], dtype=np.float64),
        B0=np.array([[b0]], dtype=np.float64),
        rho_B0=np.full((1, 1, k), 30.0, dtype=np.float32),
        n_valid=np.array([[n_valid]], dtype=np.int16),
        n_eff=np.array([[n_eff]], dtype=np.float64),
        n_pos=np.array([[n_pos]], dtype=np.int16),
        n_signal=np.array([[n_signal]], dtype=np.float64),
        n_signal_unweighted=np.array([[n_signal if nsig_unw is None else nsig_unw]], dtype=np.float32),
        signal_available=np.array([[sig_avail]], dtype=bool),
        largest_contrib_frac=np.full((1, 1, k), 0.5, dtype=np.float32),
        cur_contrib_frac=np.full((1, 1, k), 0.5, dtype=np.float32),
    )


def test_participation_formulas_and_clipping() -> None:
    """Verify exact N_signal, P_rel, P_abs, P_eff formulas and [0, 1] clipping edge cases."""
    nv = np.array([1, 2, 2, 4, 4, 4], dtype=np.int16)
    neff = np.array([1.0, 2.0, 1.5, 3.8, 3.8, 1.0], dtype=np.float64)
    nsig = np.array([1.0, 1.5, np.nan, 1.4, 2.5, 1.2], dtype=np.float64)
    avail = np.array([True, True, False, True, True, True], dtype=bool)
    pf = compute_participation_factors(nv, neff, nsig, avail)

    # N_valid == 1 or signal_available == False -> 0
    assert pf["p_rel"][0] == 0.0 and pf["p_abs"][0] == 0.0 and pf["p_eff"][0] == 0.0
    assert pf["p_rel"][2] == 0.0 and pf["p_abs"][2] == 0.0 and pf["p_eff"][2] == 0.0
    # N_valid == 2: P_rel == P_abs == N_signal - 1
    assert np.isclose(pf["p_rel"][1], 0.5) and np.isclose(pf["p_abs"][1], 0.5)
    # N_valid == 4, N_signal == 1.4 -> P_rel = 0.4/3, P_abs = 0.4
    assert np.isclose(pf["p_rel"][3], 0.4 / 3.0) and np.isclose(pf["p_abs"][3], 0.4)
    # N_valid == 4, N_signal == 2.5 -> P_rel = 0.5, P_abs = 1.0
    assert np.isclose(pf["p_rel"][4], 0.5) and np.isclose(pf["p_abs"][4], 1.0)
    # Near-degenerate N_eff == 1.0 -> P_eff == 0.0 without div-by-zero
    assert pf["p_eff"][5] == 0.0 and np.isfinite(pf["p_eff"][5])
    # Pointwise P_rel <= P_abs
    assert np.all(pf["p_rel"] <= pf["p_abs"] + 1e-12)


def test_premax_gating_switches_winner_across_e0_to_e5() -> None:
    """Verify relaxation is applied BEFORE argmax_v so velocity winner can shift across modes."""
    # v0=200: N_valid=4, N_signal=1.2 (single-spike dominated) -> high E1 score (O=9, B0=10), weak E2/E3/E4/E5
    # v1=400: N_valid=4, N_signal=2.8 (well participated) -> slightly lower O=8.5, B0=10
    # eta=0.8 => c_rel=0.6
    # E0 (c=1): v0=-1, v1=-1 -> RET=0
    # E1 (N_valid>=2): v0=9-6=3.0 > v1=8.5-6=2.5 -> picks v0=200!
    # E2 (P_rel): v0 P_rel=0.2/3=0.0667 -> c=0.9733 -> s=-0.733; v1 P_rel=1.8/3=0.6 -> c=0.76 -> s=0.90 -> picks v1=400!
    # E3 (P_abs): v0 P_abs=0.2 -> c=0.92 -> s=-0.2; v1 P_abs=1.0 -> c=0.6 -> s=2.5 -> picks v1=400!
    # E4 (N_signal>=1.5): v0 c=1 -> -1; v1 c=0.6 -> 2.5 -> picks v1=400!
    # E5 (N_signal>=2.0): v0 c=1 -> -1; v1 c=0.6 -> 2.5 -> picks v1=400!
    vol = _synthetic_vol_one_pixel(
        outward=[9.0, 8.5],
        b0=[10.0, 10.0],
        n_valid=[4, 4],
        n_eff=[3.8, 3.8],
        n_pos=[4, 4],
        n_signal=[1.2, 2.8],
        sig_avail=[True, True],
    )
    valid = np.array([[True]], dtype=bool)
    vels = np.array([200.0, 400.0], dtype=np.float64)
    eta = np.array([[0.8]], dtype=np.float64)
    c_rel = np.array([[0.6]], dtype=np.float64)

    res = {m: select_d40e_velocity_map(vol, m, valid, vels, eta, c_rel, is_first=False) for m in PRIMARY_MODES}
    assert float(res["E0"]["evidence"][0, 0]) == 0.0
    assert float(res["E1"]["velocity"][0, 0]) == 200.0 and np.isclose(float(res["E1"]["evidence"][0, 0]), 3.0)
    assert float(res["E2"]["velocity"][0, 0]) == 400.0 and np.isclose(float(res["E2"]["evidence"][0, 0]), 0.9, atol=1e-5)
    assert float(res["E3"]["velocity"][0, 0]) == 400.0 and np.isclose(float(res["E3"]["evidence"][0, 0]), 2.5, atol=1e-5)
    assert float(res["E4"]["velocity"][0, 0]) == 400.0 and np.isclose(float(res["E4"]["evidence"][0, 0]), 2.5, atol=1e-5)
    assert float(res["E5"]["velocity"][0, 0]) == 400.0 and np.isclose(float(res["E5"]["evidence"][0, 0]), 2.5, atol=1e-5)

    # Exact score ordering: E0 <= E2 <= E3 <= E1 and E0 <= E5 <= E4 <= E1
    e = {m: float(res[m]["evidence"][0, 0]) for m in PRIMARY_MODES}
    assert e["E0"] <= e["E2"] <= e["E3"] <= e["E1"]
    assert e["E0"] <= e["E5"] <= e["E4"] <= e["E1"]

    # Frozen E1 velocity would keep v0=200 where unconstrained E2..E5 switch to v1=400 (> frozen E1 score!)
    for m in ("E2", "E3", "E4", "E5"):
        frz = select_d40e_velocity_map(vol, m, valid, vels, eta, c_rel, is_first=False, frozen_vel_idx=res["E1"]["vel_idx"])
        assert float(frz["evidence"][0, 0]) <= float(res[m]["evidence"][0, 0])


def test_threshold_boundaries_and_segment_start_policy() -> None:
    """Verify exact N_signal=1.5 and 2.0 boundaries, signal_available=False fallback, and is_first=True c=0.5."""
    valid = np.array([[True]], dtype=bool)
    vels = np.array([300.0], dtype=np.float64)
    eta = np.array([[1.0]], dtype=np.float64)
    c_rel = np.array([[0.5]], dtype=np.float64)

    # Just below vs exactly at 1.5
    v_below = _synthetic_vol_one_pixel([6.0], [8.0], [3], [2.9], [2], [1.4999], [True])
    v_at15 = _synthetic_vol_one_pixel([6.0], [8.0], [3], [2.9], [2], [1.5], [True])
    v_at20 = _synthetic_vol_one_pixel([6.0], [8.0], [3], [2.9], [3], [2.0], [True])
    v_noavail = _synthetic_vol_one_pixel([6.0], [8.0], [3], [2.9], [0], [np.nan], [False])

    assert float(select_d40e_velocity_map(v_below, "E4", valid, vels, eta, c_rel, False)["coeff_used"][0, 0]) == 1.0
    assert float(select_d40e_velocity_map(v_at15, "E4", valid, vels, eta, c_rel, False)["coeff_used"][0, 0]) == 0.5
    assert float(select_d40e_velocity_map(v_at15, "E5", valid, vels, eta, c_rel, False)["coeff_used"][0, 0]) == 1.0
    assert float(select_d40e_velocity_map(v_at20, "E5", valid, vels, eta, c_rel, False)["coeff_used"][0, 0]) == 0.5

    for m in ("E2", "E3", "E4", "E5"):
        rm = select_d40e_velocity_map(v_noavail, m, valid, vels, eta, c_rel, False)
        assert float(rm["coeff_used"][0, 0]) == 1.0
        assert np.isnan(rm["n_signal"][0, 0])

    # Segment-start is_first=True preserves c=0.5 everywhere, even when N_valid==1 and signal_available=False
    v_first = _synthetic_vol_one_pixel([6.0], [8.0], [1], [1.0], [0], [np.nan], [False])
    for m in PRIMARY_MODES:
        rm = select_d40e_velocity_map(v_first, m, valid, vels, eta, c_rel, True)
        assert float(rm["coeff_used"][0, 0]) == 0.5
        assert float(rm["evidence"][0, 0]) == 2.0


def test_nsignal_kernel_bounds_decay_and_causality() -> None:
    """Verify Numba kernel N_signal bounds, decay sensitivity, NaN on zero, and strict future invariance."""
    n_t, n_r, n_pa = 6, 30, 5
    p = np.zeros((n_t, n_r, n_pa), dtype=np.float32)
    val = np.ones((n_t, n_r, n_pa), dtype=bool)
    ts = np.arange(n_t, dtype=np.float64) * 1800.0
    rad = np.linspace(22.0, 80.0, n_r)

    p[5, 15, 0] = 10.0  # single nonzero current sample -> N_signal = 1.0
    p[:, :, 1] = 0.0    # all zero -> signal_available False, N_signal NaN
    p[:, :, 2] = 2.0    # uniform intensity -> N_signal == N_eff under decay weights (and N_signal_unweighted == N_valid)
    p[5, 15, 3] = 2.0
    p[3, :, 3] = 1.0    # sparse / skewed intensity

    win, _ = get_trailing_window_indices(ts, 5, 6.0)
    vol = compute_d40e_volumes_at_t(p, val, rad, ts, 5, win, np.array([0.0, 200.0]), 8.163, 3.0)

    # Single positive -> N_signal = 1, cur_contrib_frac = 1, largest_contrib_frac = 1
    assert int(vol["n_valid"][0, 15, 0]) == 6
    assert int(vol["n_pos"][0, 15, 0]) == 1
    assert np.isclose(float(vol["n_signal"][0, 15, 0]), 1.0, atol=1e-6)
    assert np.isclose(float(vol["cur_contrib_frac"][0, 15, 0]), 1.0, atol=1e-6)
    assert np.isclose(float(vol["largest_contrib_frac"][0, 15, 0]), 1.0, atol=1e-6)

    # All-zero -> N_signal NaN, N_pos=0, signal_available False
    assert bool(vol["signal_available"][1, 15, 0]) is False
    assert np.isnan(vol["n_signal"][1, 15, 0])
    assert int(vol["n_pos"][1, 15, 0]) == 0

    # Uniform -> at v=0, all intensities identical, so N_signal == N_eff and N_signal_unweighted == N_valid
    assert np.isclose(float(vol["n_signal"][2, 15, 0]), float(vol["n_eff"][2, 15, 0]), atol=1e-6)
    assert np.isclose(float(vol["n_signal_unweighted"][2, 15, 0]), float(vol["n_valid"][2, 15, 0]), atol=1e-5)

    # General ordering: 1 <= N_signal <= N_pos <= N_valid wherever signal_available
    sav = vol["signal_available"]
    assert np.all(vol["n_signal"][sav] >= 1.0 - 1e-6)
    assert np.all(vol["n_signal"][sav] <= vol["n_pos"][sav].astype(np.float64) + 1e-6)
    assert np.all(vol["n_pos"][sav] <= vol["n_valid"][sav])

    # Causality: mutating future frames > cut must produce bit-identical volume, onset, E0..E5, and D4 E_onset
    rng = np.random.default_rng(7)
    p2 = np.maximum(0.0, rng.normal(1.2, 0.6, (8, 25, 6))).astype(np.float32)
    v2 = np.ones((8, 25, 6), dtype=bool)
    ts2 = np.arange(8, dtype=np.float64) * 1800.0
    rad2 = np.linspace(22.0, 70.0, 25)
    cut = 5
    p2_m, v2_m, ts2_m = p2.copy(), v2.copy(), ts2.copy()
    p2_m[cut + 1 :] = 88.0
    v2_m[cut + 1 :] = False
    ts2_m[cut + 1 :] += 7200.0
    w_o, _ = get_trailing_window_indices(ts2, cut, 6.0)
    w_m, _ = get_trailing_window_indices(ts2_m, cut, 6.0)
    vo = compute_d40e_volumes_at_t(p2, v2, rad2, ts2, cut, w_o, VELOCITY, 8.163, 3.0)
    vm = compute_d40e_volumes_at_t(p2_m, v2_m, rad2, ts2_m, cut, w_m, VELOCITY, 8.163, 3.0)
    oo = compute_local_onset_at_t(p2, v2, ts2, cut, w_o, False, 3.0)
    om = compute_local_onset_at_t(p2_m, v2_m, ts2_m, cut, w_m, False, 3.0)
    for k in ("outward", "B0", "n_valid", "n_eff", "n_pos", "n_signal", "signal_available"):
        np.testing.assert_array_equal(vo[k], vm[k])
    for m in PRIMARY_MODES:
        eo = select_d40e_velocity_map(vo, m, v2[cut].T, VELOCITY, oo["eta"], oo["coeff_c2s"], False)
        em = select_d40e_velocity_map(vm, m, v2_m[cut].T, VELOCITY, om["eta"], om["coeff_c2s"], False)
        np.testing.assert_array_equal(eo["evidence"], em["evidence"])
        np.testing.assert_array_equal(eo["velocity"], em["velocity"])
    d4o = compute_d4_onset_field(vo, v2[cut].T, VELOCITY, oo["coeff_c2s"], False)
    d4m = compute_d4_onset_field(vm, v2_m[cut].T, VELOCITY, om["coeff_c2s"], False)
    np.testing.assert_array_equal(d4o["e_onset"], d4m["e_onset"])

    # Invalid current pixel remains invalid/NaN across E0..E5
    vc = v2[cut].T.copy()
    vc[1, 3] = False
    for m in PRIMARY_MODES:
        rm = select_d40e_velocity_map(vo, m, vc, VELOCITY, oo["eta"], oo["coeff_c2s"], False)
        assert bool(rm["valid"][1, 3]) is False and np.isnan(rm["evidence"][1, 3])


def test_real_20101212_pair038_exact_parity_and_motivating_cell() -> None:
    """Verify bit-exact E0==D0 and E1==D2 parity against D40-D, numerical C0/C2-S parity, and Pair038 focused cell."""
    inp = load_inputs("20101212")
    p, val, rad, ts, pairs = inp["polar"][0], inp["polar_valid"], inp["radius_px"], inp["ts"], inp["pair"]
    rsun = float(inp["rsun"])
    i38 = int(np.flatnonzero(pairs == 38)[0])
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)

    vol = compute_d40e_volumes_at_t(p, val, rad, ts, i38, win38, VELOCITY, rsun, 3.0)
    pf = compute_participation_factors(vol["n_valid"], vol["n_eff"], vol["n_signal"], vol["signal_available"], vol["n_signal_unweighted"])
    ons = compute_local_onset_at_t(p, val, ts, i38, win38, bool(inp["first"][i38]), 3.0)
    cur_v = val[i38].T
    res = {m: select_d40e_velocity_map(vol, m, cur_v, VELOCITY, ons["eta"], ons["coeff_c2s"], bool(inp["first"][i38]), _pf_cache=pf) for m in PRIMARY_MODES}

    ok = res["E0"]["valid"]
    with np.load(D40D_OUT / "v01/20101212/D0/evidence.npz") as d0, np.load(D40D_OUT / "v01/20101212/D2/evidence.npz") as d2:
        assert float(np.nanmax(np.abs(res["E0"]["evidence"][ok] - d0["evidence"][i38][ok]))) == 0.0
        assert float(np.nanmax(np.abs(res["E1"]["evidence"][ok] - d2["evidence"][i38][ok]))) == 0.0
        assert np.array_equal(res["E0"]["velocity"][ok], d0["velocity"][i38][ok])
        assert np.array_equal(res["E1"]["velocity"][ok], d2["velocity"][i38][ok])

    with np.load(D40C_OUT / "v01/20101212/C0/evidence.npz") as c0:
        assert float(np.nanmax(np.abs(res["E0"]["evidence"][ok] - c0["evidence"][i38][ok]))) <= 1e-12

    # Global ordering across all valid ordinary pixels on Pair 038
    assert np.all(res["E0"]["evidence"][ok] <= res["E2"]["evidence"][ok] + 1e-7)
    assert np.all(res["E2"]["evidence"][ok] <= res["E3"]["evidence"][ok] + 1e-7)
    assert np.all(res["E3"]["evidence"][ok] <= res["E1"]["evidence"][ok] + 1e-7)
    assert np.all(res["E0"]["evidence"][ok] <= res["E5"]["evidence"][ok] + 1e-7)
    assert np.all(res["E5"]["evidence"][ok] <= res["E4"]["evidence"][ok] + 1e-7)
    assert np.all(res["E4"]["evidence"][ok] <= res["E1"]["evidence"][ok] + 1e-7)

    # Exact audit check on motivating cell PA=51, R=47.125 px
    r_idx = int(np.argmin(np.abs(rad - 47.125)))
    rows = compute_hypothesis_participation_table(p, val, rad, ts, i38, win38, 51, r_idx, VELOCITY, rsun, bool(inp["first"][i38]), 3.0)
    r300 = [x for x in rows if abs(x["velocity"] - 300.0) < 1.0][0]
    r600 = [x for x in rows if abs(x["velocity"] - 600.0) < 1.0][0]
    assert r300["n_valid"] == 4 and np.isclose(r300["n_eff"], 3.8671, atol=1e-3) and np.isclose(r300["n_signal"], 3.7283, atol=1e-3)
    assert np.isclose(r300["p_rel"], 0.9094, atol=1e-3) and np.isclose(r300["p_abs"], 1.0, atol=1e-6)
    assert r600["n_valid"] == 2 and np.isclose(r600["n_signal"], 1.5704, atol=1e-3)
    assert np.isclose(r600["p_rel"], r600["p_abs"], atol=1e-9)

    for m in ("E1", "E3", "E4", "E5"):
        assert float(res[m]["velocity"][51, r_idx]) == 300.0
        assert np.isclose(float(res[m]["evidence"][51, r_idx]), 4.0801115, atol=1e-5)
    assert float(res["E2"]["velocity"][51, r_idx]) == 300.0
    assert np.isclose(float(res["E2"]["evidence"][51, r_idx]), 3.609442, atol=1e-4)


def test_completed_d40e_artifacts_and_d4_isolation() -> None:
    """Verify completed v01 parity, causality, 140 D40-D synthetic SHA-256 locks, and D4==E1 exact isolation."""
    import pandas as pd
    from experiments.ret_tracking.d40e_pipeline import OUT as D40E_OUT

    root = D40E_OUT / "v01"
    if not (root / "baseline_parity.csv").is_file():
        return
    par = pd.read_csv(root / "baseline_parity.csv")
    assert len(par) == 339
    assert (par["e0_d0_bitexact_diff"] == 0.0).all()
    assert (par["e1_d2_bitexact_diff"] == 0.0).all()
    assert (par["e0_c0_tol_diff"] <= 1e-12).all()

    cau = pd.read_csv(root / "causality.csv")
    assert len(cau) == 84 and bool(cau["exact"].all())

    man = pd.read_csv(root / "synthetic_manifest_audit.csv")
    assert int((man["matches_d40d_sha256"] == True).sum()) == 140

    for day in ("20101212", "20240503", "20240510"):
        for fname in ("fits.jsonl.gz", "decisions.jsonl.gz", "track_lifecycle.csv"):
            assert (root / day / "D4" / fname).read_bytes() == (root / day / "E1" / fname).read_bytes()



def test_completed_d40e_v01_parity_and_d4_isolation() -> None:
    """Verify completed v01 artifacts preserve E0==D0, E1==D2, D4==E1, and 84/84 exact causal checks."""
    root = D40E_OUT / "v01"
    if not (root / "20240510/E5/track_lifecycle.csv").is_file():
        return
    for day in ("20101212", "20240503", "20240510"):
        par = pd.read_csv(root / day / "baseline_parity.csv")
        assert (par["e0_d0_bitexact_diff"] == 0.0).all()
        assert (par["e1_d2_bitexact_diff"] == 0.0).all()
        assert (par["e0_c0_tol_diff"] <= 1e-12).all()
        cau = pd.read_csv(root / day / "causality.csv")
        assert len(cau) == 28 and bool(cau["exact"].all())
        for fn in ("fits.jsonl.gz", "decisions.jsonl.gz", "track_lifecycle.csv"):
            assert (root / day / "D4" / fn).read_bytes() == (root / day / "E1" / fn).read_bytes()
