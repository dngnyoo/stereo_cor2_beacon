"""Synthetic controls (20 scenarios) distinguishing end-to-end canonical preprocessing from idealized positive-input controls."""
from __future__ import annotations

import argparse
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d22_online_evidence import PolarGridGeometry, polarities
from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
from experiments.ret_tracking.d31_global import discovery
from experiments.ret_tracking.d31_synthetic import truth_metrics
from experiments.ret_tracking.d32_initial import fit_row
from experiments.ret_tracking.d33_inputs import d29
from experiments.ret_tracking.d33_model import frames_witness
from experiments.ret_tracking.d34_compete import Competition
from experiments.ret_tracking.d40b_static import ESTIMATORS, compute_d40b_volumes_at_t, select_velocity_map
from experiments.ret_tracking.run_d22_online_ret import VELOCITY
from experiments.ret_tracking.run_d40 import OUT as D40_OUT

OUT = D40_OUT.parent / "ret_d40b_static_estimator_ablation"
RSUN = 8.163
SX = 127.5
SY = 127.5
PA = np.arange(360.0)
GRID = PolarGridGeometry(SX, SY)
RADIUS = GRID.r_bins.astype(np.float64)

SCENARIOS = (
    ("narrow_stationary_bright", "end_to_end"),
    ("broad_stationary_bright", "end_to_end"),
    ("narrow_stationary_streamer", "end_to_end"),
    ("diffuse_stationary_background", "end_to_end"),
    ("single_frame_bright_artifact", "end_to_end"),
    ("single_frame_dark_artifact", "end_to_end"),
    ("genuine_narrow_outward_cme", "end_to_end"),
    ("genuine_broad_outward_cme", "end_to_end"),
    ("curved_cme_front", "end_to_end"),
    ("outward_front_plus_diffuse_body", "end_to_end"),
    ("weak_outward_near_bright_stationary_same_pa", "end_to_end"),
    ("strong_stationary_different_radius", "end_to_end"),
    ("stationary_at_current_radius", "end_to_end"),
    ("inner_fov_emergence", "end_to_end"),
    ("single_valid_sample_outward", "idealized_positive"),
    ("unequal_cadence", "end_to_end"),
    ("missing_historical_samples", "end_to_end"),
    ("rapid_outward_cme", "end_to_end"),
    ("slow_outward_cme", "end_to_end"),
    ("two_nearby_directional_cmes", "end_to_end"),
)


def _canonical_preprocess_2d(rd_seq: np.ndarray, val_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact live_tracking_input σ=1 smoothing + global standardization -> D22 polarities positive ST0."""
    n_t = len(rd_seq)
    p_out = np.zeros((n_t, len(RADIUS), 360), dtype=np.float32)
    v_out = np.zeros((n_t, len(RADIUS), 360), dtype=bool)
    for t in range(n_t):
        img = rd_seq[t].astype(np.float32)
        val = val_seq[t].astype(bool)
        num = gaussian_filter(np.where(val, img, 0.0), 1.0, mode="constant", cval=0.0)
        den = gaussian_filter(val.astype(float), 1.0, mode="constant", cval=0.0)
        sm = np.full(img.shape, np.nan, dtype=np.float32)
        good = val & (den > 0)
        sm[good] = (num[good] / den[good]).astype(np.float32)
        fin = sm[good & np.isfinite(sm)]
        z = np.zeros(img.shape, dtype=np.float32)
        if fin.size and float(fin.std()) > 0:
            z[good] = (sm[good] - float(fin.mean())) / float(fin.std())
        vals, mask = polarities(z, val, GRID)
        p_out[t] = vals[0]
        v_out[t] = mask
    return p_out, v_out


def build_scenario(name: str, kind: str) -> dict:
    """Build synthetic sequence with external ground-truth masks and component labels."""
    rng = np.random.default_rng(40)
    n_t = 9
    dt = 1800.0
    times = np.arange(n_t, dtype=np.float64) * dt
    if name == "unequal_cadence":
        times = np.array([0., 1200., 3300., 4500., 6600., 7800., 9900., 11400., 13500.])

    yy, xx = np.indices((256, 256), dtype=np.float64)
    r2d = np.hypot(xx - SX, yy - SY)
    pa2d = (np.degrees(np.arctan2(SX - xx, yy - SY))) % 360.0
    base_val_2d = (r2d >= 22.0) & (r2d <= 122.5)
    val_2d = np.broadcast_to(base_val_2d, (n_t, 256, 256)).copy()

    def adiff(a, b):
        return np.abs((a - b + 180.0) % 360.0 - 180.0)

    def blob2d(pa0, sig_pa, r0, sig_r, amp=1.0):
        return amp * np.exp(-0.5 * (adiff(pa2d, pa0) / sig_pa) ** 2 - 0.5 * ((r2d - r0) / sig_r) ** 2)

    # Polar truth grids (n_t, 360, 101)
    true_cme = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    stat_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    art_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    events_truth = []  # list of dicts per event: id, cpa, sigma, v_true, r_func
    expected_k = np.zeros(n_t, dtype=int)

    if kind == "idealized_positive":
        # Single valid sample outward hypothesis: bright at current frame only near r=28 with fast outward speed
        # and explicit inner valid mask or single-frame segment so winning trajectory has n_valid=1.
        p_pol = np.zeros((n_t, len(RADIUS), 360), dtype=np.float32)
        v_pol = np.ones((n_t, len(RADIUS), 360), dtype=bool)
        # Only current frame t=-1 has an object at PA=45, r=28; earlier frames are empty (so only v>=800 leaves FOV)
        # or masked before t=-1 inside r<28.
        p_pol[-1] = (8.0 * np.exp(-0.5 * ((RADIUS - 28.0) / 2.0) ** 2)[None, :] * np.exp(-0.5 * (adiff(PA, 45.0) / 8.0) ** 2)[:, None]).T
        art_mask[-1] = (adiff(PA, 45.0) <= 16.0)[:, None] & (np.abs(RADIUS - 28.0) <= 4.0)[None, :]
        expected_k[:] = 0
        expected_k[-1] = 1
        return dict(
            name=name, kind=kind, times=times, polar=p_pol, polar_valid=v_pol,
            true_cme=true_cme, stationary=stat_mask, artifact=art_mask,
            events=events_truth, expected_k=expected_k,
        )

    # Generate 2D intensity I_t (plus t=-1 reference image I_{-1}) so RD_t = I_t - I_{t-1}
    t_all = np.r_[times[0] - dt, times]
    imgs = np.zeros((len(t_all), 256, 256), dtype=np.float64)

    def add_moving_2d(cpa, sig_pa, r_start, v_kms, sig_r, amp=1.0, curve=0.0, diffuse_tail=0.0, onset_idx=0):
        vp = float(kms_to_px_per_sec(v_kms, RSUN))
        r_fn = lambda t_sec: r_start + vp * (t_sec - times[0])
        for ti, ts_val in enumerate(t_all):
            if ti - 1 < onset_idx and ti < onset_idx:
                continue
            rc = r_fn(ts_val) + curve * ((adiff(pa2d, cpa) / sig_pa) ** 2)
            imgs[ti] += blob2d(cpa, sig_pa, rc, sig_r, amp)
            if diffuse_tail > 0:
                imgs[ti] += blob2d(cpa, sig_pa * 1.2, rc - 12.0, sig_r * 3.0, amp * diffuse_tail)
        for t in range(n_t):
            if t < onset_idx:
                continue
            rc_t = r_fn(times[t])
            if 22.0 <= rc_t <= 122.5:
                m_pa = adiff(PA, cpa) <= 2.0 * sig_pa
                m_r = np.abs(RADIUS - rc_t) <= 2.5 * sig_r
                if diffuse_tail > 0:
                    m_r = m_r | ((RADIUS >= max(22.0, rc_t - 18.0)) & (RADIUS <= rc_t))
                true_cme[t] |= m_pa[:, None] & m_r[None, :]
                expected_k[t] += 1
        events_truth.append(dict(id=len(events_truth) + 1, cpa=cpa, sigma=sig_pa, v_true=v_kms, r_fn=r_fn, onset=onset_idx))

    def add_stationary_2d(cpa, sig_pa, r0, sig_r, amp=1.0, mod=0.25):
        for ti in range(len(t_all)):
            scale = 1.0 + mod * np.sin(0.9 * ti)
            imgs[ti] += blob2d(cpa, sig_pa, r0, sig_r, amp * scale)
        m_pa = adiff(PA, cpa) <= 2.0 * sig_pa
        m_r = np.abs(RADIUS - r0) <= max(4.0, 2.5 * sig_r)
        stat_mask[:] |= (m_pa[:, None] & m_r[None, :])[None, :, :]

    # Add tiny baseline noise for numerical standardization stability when no signal
    imgs += rng.normal(0.0, 0.005, imgs.shape)

    if name == "narrow_stationary_bright":
        add_stationary_2d(50.0, 4.0, 52.0, 2.5, amp=2.0)
    elif name == "broad_stationary_bright":
        add_stationary_2d(50.0, 18.0, 52.0, 4.0, amp=2.0)
    elif name == "narrow_stationary_streamer":
        for ti in range(len(t_all)):
            scale = 1.0 + 0.25 * np.sin(0.8 * ti)
            imgs[ti] += scale * 1.5 * np.exp(-0.5 * (adiff(pa2d, 75.0) / 3.5) ** 2) * np.exp(-0.5 * ((r2d - 55.0) / 22.0) ** 2)
        stat_mask[:] |= (adiff(PA, 75.0) <= 8.0)[:, None] & ((RADIUS >= 25.0) & (RADIUS <= 90.0))[None, :]
    elif name == "diffuse_stationary_background":
        for ti in range(len(t_all)):
            imgs[ti] += (1.0 + 0.15 * np.cos(0.7 * ti)) * 0.8 * np.exp(-0.5 * ((r2d - 60.0) / 35.0) ** 2)
        stat_mask[:] |= True
    elif name == "single_frame_bright_artifact":
        imgs[6] += blob2d(48.0, 5.0, 55.0, 3.0, amp=4.0)
        art_mask[5] |= (adiff(PA, 48.0) <= 12.0)[:, None] & (np.abs(RADIUS - 55.0) <= 7.0)[None, :]
    elif name == "single_frame_dark_artifact":
        imgs += 1.0
        imgs[6] -= blob2d(48.0, 5.0, 55.0, 3.0, amp=0.9)
        art_mask[6] |= (adiff(PA, 48.0) <= 12.0)[:, None] & (np.abs(RADIUS - 55.0) <= 7.0)[None, :]
    elif name == "genuine_narrow_outward_cme":
        add_moving_2d(42.0, 7.0, 32.0, 400.0, 2.2, amp=1.8)
    elif name == "genuine_broad_outward_cme":
        add_moving_2d(45.0, 18.0, 32.0, 420.0, 3.0, amp=1.8)
    elif name == "curved_cme_front":
        add_moving_2d(45.0, 14.0, 32.0, 400.0, 2.5, amp=1.8, curve=-6.0)
    elif name == "outward_front_plus_diffuse_body":
        add_moving_2d(45.0, 12.0, 36.0, 400.0, 2.2, amp=1.8, diffuse_tail=0.45)
    elif name == "weak_outward_near_bright_stationary_same_pa":
        add_stationary_2d(48.0, 6.0, 34.0, 2.5, amp=3.0)
        add_moving_2d(48.0, 8.0, 42.0, 440.0, 2.5, amp=0.9)
    elif name == "strong_stationary_different_radius":
        add_stationary_2d(50.0, 7.0, 30.0, 2.5, amp=3.2)
        add_moving_2d(50.0, 9.0, 42.0, 400.0, 2.5, amp=1.2)
    elif name == "stationary_at_current_radius":
        add_stationary_2d(50.0, 7.0, 54.0, 2.5, amp=2.5)
        add_moving_2d(50.0, 9.0, 34.0, 440.0, 2.5, amp=1.3)
    elif name == "inner_fov_emergence":
        add_moving_2d(45.0, 10.0, 18.0, 480.0, 2.5, amp=1.8, onset_idx=2)
    elif name == "unequal_cadence":
        add_moving_2d(45.0, 10.0, 32.0, 420.0, 2.5, amp=1.8)
    elif name == "missing_historical_samples":
        add_moving_2d(45.0, 10.0, 32.0, 420.0, 2.5, amp=1.8)
        val_2d[4] = False
        val_2d[6, 130:185, 130:185] = False
    elif name == "rapid_outward_cme":
        add_moving_2d(45.0, 10.0, 26.0, 1100.0, 2.5, amp=1.8)
    elif name == "slow_outward_cme":
        add_moving_2d(45.0, 10.0, 40.0, 140.0, 2.5, amp=1.8)
    elif name == "two_nearby_directional_cmes":
        add_moving_2d(34.0, 7.5, 32.0, 420.0, 2.2, amp=1.8)
        add_moving_2d(62.0, 7.5, 38.0, 380.0, 2.2, amp=1.5)
    else:
        raise ValueError(name)

    rd_seq = np.diff(imgs, axis=0)
    p_pol, v_pol = _canonical_preprocess_2d(rd_seq, val_2d)
    return dict(
        name=name, kind=kind, times=times, polar=p_pol, polar_valid=v_pol,
        true_cme=true_cme, stationary=stat_mask, artifact=art_mask,
        events=events_truth, expected_k=expected_k,
    )


def run(root: Path) -> None:
    t_start = perf_counter()
    loc = root / "synthetic"
    loc.mkdir(parents=True, exist_ok=True)
    obs_rows = []
    track_rows = []
    summary_rows = []

    for name, kind in SCENARIOS:
        sc = build_scenario(name, kind)
        times = sc["times"]
        p = sc["polar"]
        valid = sc["polar_valid"]
        n_t = len(times)
        utc_ns = np.rint(times * 1e9).astype(np.int64)

        per_m = {m: [] for m in ESTIMATORS}
        for i in range(n_t):
            win, _ = get_trailing_window_indices(times, i, 6.0)
            vol = compute_d40b_volumes_at_t(p, valid, RADIUS, times, i, win, VELOCITY, RSUN, 3.0)
            coeff = 0.5 if i == 0 else 1.0
            for m in ESTIMATORS:
                per_m[m].append(select_velocity_map(vol, m, valid[i].T, VELOCITY, coeff))

        for m in ESTIMATORS:
            engine = Competition(PA, RADIUS, VELOCITY, RSUN, "P4", k=1.0, method="C2")
            history = []
            prev = None
            truth_pairs = []
            k_errs = []
            for i in range(n_t):
                sel = per_m[m][i]
                ev = np.where(sel["valid"], np.nan_to_num(sel["evidence"], nan=0.0), 0.0)
                y = ev.sum(axis=1)
                fit = fit_row(y, PA, cut=100)
                params = np.asarray(fit["parameters"], dtype=float).reshape(-1, 3)
                keep = np.asarray(fit["keep"], dtype=bool)
                pk = params[keep]
                w, _, _ = partition(pk, float(fit["background"]), y, PA)
                q_field = w[:, :, None] * ev
                f = Frame(i, int(utc_ns[i]), pk, q_field, sel["valid"])

                if prev is not None and f.utc - prev > 4500 * 10**9:
                    history.clear()
                prev = f.utc
                history = [h for h in history if f.utc - h.utc <= 6 * 3600 * 10**9]
                history.append(f)
                hyp = discovery(history, PA, RADIUS, VELOCITY, RSUN, width=2, score="S2")
                cur = frames_witness(f, PA)
                ids, objs, _, _, _, _, _ = engine.update(f, True, hyp, cur, detail=False)

                k_errs.append(abs(len(pk) - int(sc["expected_k"][i])))

                # Map each fitted component to true event if >= 50% of its mass lies in that event's truth PA/R
                ev_total = float(ev.sum())
                tc_mask = sc["true_cme"][i]
                st_mask = sc["stationary"][i] & (~tc_mask)
                ar_mask = sc["artifact"][i] & (~tc_mask)
                out_mask = ~(tc_mask | st_mask | ar_mask)

                true_ret = float(ev[tc_mask].sum())
                stat_leak = float(ev[st_mask].sum())
                art_leak = float(ev[ar_mask].sum())
                out_leak = float(ev[out_mask].sum())

                # Angular and radial coverage of RET > 0
                pos_cells = ev > 0
                ang_cov = float(pos_cells.any(axis=1).sum())
                rad_cov = float(pos_cells.any(axis=0).sum())
                # Continuous concentration within true CME (fraction of true CME cells with RET>0 & peak share)
                conc = float(ev[tc_mask].sum() / ev_total) if ev_total > 0 else 0.0

                # Velocity error at peak in true CME
                vel_err = np.nan
                ss_bias = np.nan
                if tc_mask.any() and ev[tc_mask].max() > 0:
                    masked_ev = np.where(tc_mask, ev, -1.0)
                    pi, ri = np.unravel_index(np.argmax(masked_ev), ev.shape)
                    v_sel = float(sel["velocity"][pi, ri])
                    # Match closest truth event
                    best_ev = min(sc["events"], key=lambda e: abs((PA[pi] - e["cpa"] + 180) % 360 - 180))
                    vel_err = v_sel - float(best_ev["v_true"])
                if (sel["n_valid"] == 1).any() and (ev[sel["n_valid"] == 1] > 0).any():
                    ss_mask = (sel["n_valid"] == 1) & (ev > 0)
                    ss_bias = float(np.mean(sel["velocity"][ss_mask]))

                obs_rows.append(
                    dict(
                        case=name,
                        kind=kind,
                        estimator=m,
                        frame=i,
                        total_ret=ev_total,
                        true_cme_ret=true_ret,
                        concentration_in_truth=conc,
                        outside_truth_leakage=out_leak,
                        stationary_leakage=stat_leak,
                        artifact_leakage=art_leak,
                        angular_coverage_deg=ang_cov,
                        radial_coverage_px=rad_cov,
                        gaussian_count=len(pk),
                        expected_count=int(sc["expected_k"][i]),
                        velocity_error_kms=vel_err,
                        single_sample_mean_velocity=ss_bias,
                        single_sample_ret=float(ev[sel["n_valid"] == 1].sum()),
                    )
                )

                # Assign true identity for tracking metrics
                true_ids = []
                for slot in range(len(pk)):
                    q_s = q_field[slot]
                    q_tot = float(q_s.sum())
                    matched_id = 0
                    if q_tot > 0:
                        best_frac = 0.0
                        for e in sc["events"]:
                            if i < e["onset"]:
                                continue
                            rc_e = e["r_fn"](times[i])
                            if not (22.0 <= rc_e <= 122.5):
                                continue
                            em = (np.abs((PA - e["cpa"] + 180) % 360 - 180) <= 2.0 * e["sigma"])[:, None] & (
                                np.abs(RADIUS - rc_e) <= 6.0
                            )[None, :]
                            frac = float(q_s[em].sum() / q_tot)
                            if frac > 0.35 and frac > best_frac:
                                best_frac = frac
                                matched_id = e["id"]
                    true_ids.append(matched_id)
                for tid_true, tid_pred in zip(true_ids, ids.tolist()):
                    truth_pairs.append((int(utc_ns[i]), int(tid_true), int(tid_pred)))

            tm = truth_metrics(name, kind, m, truth_pairs)
            tm["estimator"] = m
            tm["wrong_tracks"] = tm["wrong"]
            tm["false_births"] = tm["wrong"]
            tm["incorrect_merges"] = tm["merges"]
            tm["fragmentation"] = tm["fragments"]
            tm["identity_switches"] = tm["id_switches"]
            tm["true_event_coverage"] = float(tm["covered"] / tm["truth"]) if tm["truth"] > 0 else np.nan
            tm["gaussian_count_mae"] = float(np.mean(k_errs))
            track_rows.append(tm)

        print(f"[synthetic] {name} ({kind}) done", flush=True)

    df_obs = pd.DataFrame(obs_rows)
    df_trk = pd.DataFrame(track_rows)
    df_obs.to_csv(loc / "synthetic_metrics.csv", index=False)
    df_trk.to_csv(loc / "synthetic_tracking_metrics.csv", index=False)

    # Aggregated summary per estimator and kind
    sum_obs = df_obs.groupby(["kind", "estimator"], as_index=False).agg(
        total_ret=("total_ret", "sum"),
        true_cme_ret=("true_cme_ret", "sum"),
        mean_concentration=("concentration_in_truth", "mean"),
        stationary_leakage=("stationary_leakage", "sum"),
        artifact_leakage=("artifact_leakage", "sum"),
        outside_truth_leakage=("outside_truth_leakage", "sum"),
        single_sample_ret=("single_sample_ret", "sum"),
        mean_abs_vel_err=("velocity_error_kms", lambda s: float(np.nanmean(np.abs(s))) if np.isfinite(s).any() else np.nan),
        gaussian_count_mae=("gaussian_count", lambda s: np.nan),
    )
    sum_trk = df_trk.groupby(["kind", "estimator"], as_index=False).agg(
        wrong_tracks=("wrong_tracks", "sum"),
        false_births=("false_births", "sum"),
        identity_switches=("identity_switches", "sum"),
        fragmentation=("fragmentation", "sum"),
        incorrect_merges=("incorrect_merges", "sum"),
        true_event_coverage=("true_event_coverage", "mean"),
        gaussian_count_mae=("gaussian_count_mae", "mean"),
    )
    summary = sum_obs.drop(columns=["gaussian_count_mae"]).merge(sum_trk, on=["kind", "estimator"])
    summary.to_csv(loc / "synthetic_summary.csv", index=False)
    (loc / "runtime.json").write_text(
        json.dumps(
            dict(
                seconds=perf_counter() - t_start,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                scenarios=len(SCENARIOS),
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"[synthetic] all {len(SCENARIOS)} controls done in {perf_counter()-t_start:.2f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    run(OUT / a.run_id)


if __name__ == "__main__":
    main()
