#!/usr/bin/env python3
"""RET-D2-B: Minimal Causal Continuous CME Tracker.

Operates identically on D1-E2 and D1-F score volumes:
- Maintains CME-level track states (TENTATIVE, ACTIVE, PREDICTED, TERMINATED).
- Predicts r_hat = r_{t-1} + v_{t-1} * dt using physical UTC timestamps.
- Associates candidates using circular PA overlap, radial residual, and velocity consistency.
- Preserves persistent IDs, logs association ambiguity, and separates observed vs predicted states.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.ret_tracking.d2_continuous_localization import (
    CMECandidate,
    circular_pa_diff_deg,
)
from experiments.ret_tracking.d2_front_kinematics import (
    compute_track_kinematics,
    extract_cme_front,
)
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


@dataclass
class TrackRecord:
    """Single observation or prediction step in a CME track's history."""

    t_idx: int
    pair_idx: int
    timestamp: str
    ts_unix: float
    state: str
    is_observed: bool
    cpa_deg: float
    pa_start_deg: float
    pa_end_deg: float
    width_deg: float
    rep_r_px: float
    r_front_cpa_px: float
    r_front_rep_px: float
    r_front_max_px: float
    v_score_kms: float
    v_weighted_kms: float
    peak_score: float
    integrated_score: float
    support_count: int
    n_eff: float
    ambiguity: float
    front_pas: np.ndarray
    front_r_px: np.ndarray


@dataclass
class CMETrack:
    """Persistent CME track state & history."""

    track_id: int
    cpa_deg: float
    pa_start_deg: float
    pa_end_deg: float
    width_deg: float
    rep_r_px: float
    v_kms: float
    pa_dist: np.ndarray
    state: str = "TENTATIVE"
    n_obs: int = 0
    missed_streak: int = 0
    last_ts_unix: float = 0.0
    history: List[TrackRecord] = field(default_factory=list)


class D2ContinuousTracker:
    """Minimal causal CME-level tracker using continuous evidence distributions."""

    def __init__(
        self,
        rsun_px: float,
        r_min_px: float = 22.0,
        r_max_px: float = 122.5,
        max_pa_dist_deg: float = 45.0,
        max_r_resid_px: float = 22.0,
        max_v_diff_kms: float = 550.0,
        max_missed_frames: int = 2,
    ):
        self.rsun_px = float(rsun_px)
        self.r_min_px = float(r_min_px)
        self.r_max_px = float(r_max_px)
        self.max_pa_dist_deg = float(max_pa_dist_deg)
        self.max_r_resid_px = float(max_r_resid_px)
        self.max_v_diff_kms = float(max_v_diff_kms)
        self.max_missed_frames = int(max_missed_frames)

        self._next_id = 1
        self.active_tracks: List[CMETrack] = []
        self.terminated_tracks: List[CMETrack] = []
        self.all_tracks: Dict[int, CMETrack] = {}
        self.events_log: List[Dict[str, Any]] = []

    @staticmethod
    def _bhattacharyya_pa_sim(p1: np.ndarray, p2: np.ndarray) -> float:
        s1, s2 = float(np.sum(p1)), float(np.sum(p2))
        if s1 <= 0.0 or s2 <= 0.0:
            return 0.0
        q1 = np.maximum(p1, 0.0) / s1
        q2 = np.maximum(p2, 0.0) / s2
        return float(np.sum(np.sqrt(q1 * q2)))

    def _association_cost(self, trk: CMETrack, cand: CMECandidate, dt_sec: float) -> float:
        r_pred = trk.rep_r_px + float(kms_to_px_per_sec(trk.v_kms, self.rsun_px)) * dt_sec
        d_r = abs(cand.rep_r_px - r_pred)
        d_pa = abs(float(circular_pa_diff_deg(cand.cpa_deg, trk.cpa_deg)))
        d_v = abs(cand.rep_v_kms - trk.v_kms)
        sim_pa = self._bhattacharyya_pa_sim(trk.pa_dist, cand.pa_dist)

        # Allow wider CPA tolerance if angular distribution overlap is substantial
        if d_pa > self.max_pa_dist_deg and sim_pa < 0.35:
            return 1e6
        if d_r > self.max_r_resid_px:
            return 1e6
        if d_v > self.max_v_diff_kms:
            return 1e6

        return (d_pa / 25.0) ** 2 + (d_r / 10.0) ** 2 + (d_v / 250.0) ** 2 + (1.0 - sim_pa) * 2.0

    def step(
        self,
        t_idx: int,
        pair_idx: int,
        timestamp: str,
        ts_unix: float,
        candidates: List[CMECandidate],
        current_ev: np.ndarray,
        current_val: np.ndarray,
        r_bins_px: np.ndarray,
    ) -> List[TrackRecord]:
        """Advances causal tracking by one observation timestamp."""
        live = [t for t in self.active_tracks if t.state != "TERMINATED"]
        n_t = len(live)
        n_c = len(candidates)

        matched_t = set()
        matched_c = set()
        ambiguity_map: Dict[int, float] = {}

        if n_t > 0 and n_c > 0:
            cost_mat = np.full((n_t, n_c), 1e6, dtype=np.float64)
            for i, trk in enumerate(live):
                dt_sec = max(0.0, ts_unix - trk.last_ts_unix)
                for j, cand in enumerate(candidates):
                    cost_mat[i, j] = self._association_cost(trk, cand, dt_sec)

            row_ind, col_ind = linear_sum_assignment(cost_mat)
            for i, j in zip(row_ind, col_ind):
                if cost_mat[i, j] < 10.0:
                    matched_t.add(i)
                    matched_c.add(j)
                    # Record ambiguity: 1 / (1 + margin_to_second_best)
                    other_costs = [cost_mat[i, jj] for jj in range(n_c) if jj != j and cost_mat[i, jj] < 1e5]
                    margin = (min(other_costs) - cost_mat[i, j]) if other_costs else 10.0
                    ambiguity_map[i] = float(1.0 / (1.0 + max(0.0, margin)))

        step_records: List[TrackRecord] = []

        # Update matched tracks
        for i in matched_t:
            trk = live[i]
            # Find matched cand
            j = [jj for ii, jj in zip(*linear_sum_assignment(cost_mat)) if ii == i][0] if False else None
        # Rebuild clean mapping
        if n_t > 0 and n_c > 0:
            row_ind, col_ind = linear_sum_assignment(cost_mat)
            match_pairs = [(i, j) for i, j in zip(row_ind, col_ind) if cost_mat[i, j] < 10.0]
        else:
            match_pairs = []

        for i, j in match_pairs:
            trk = live[i]
            cand = candidates[j]
            trk.n_obs += 1
            trk.missed_streak = 0
            trk.state = "ACTIVE" if trk.n_obs >= 2 else "TENTATIVE"
            trk.cpa_deg = cand.cpa_deg
            trk.pa_start_deg = cand.pa_start_deg
            trk.pa_end_deg = cand.pa_end_deg
            trk.width_deg = cand.width_deg
            trk.rep_r_px = cand.rep_r_px
            trk.v_kms = cand.rep_v_kms
            trk.pa_dist = cand.pa_dist
            trk.last_ts_unix = ts_unix

            front = extract_cme_front(
                cand.resp_pa_r, current_ev, current_val, r_bins_px,
                cand.cpa_deg, cand.pa_start_deg, cand.pa_end_deg,
            )
            rec = TrackRecord(
                t_idx=t_idx, pair_idx=pair_idx, timestamp=timestamp, ts_unix=ts_unix,
                state=trk.state, is_observed=True,
                cpa_deg=cand.cpa_deg, pa_start_deg=cand.pa_start_deg, pa_end_deg=cand.pa_end_deg,
                width_deg=cand.width_deg, rep_r_px=cand.rep_r_px,
                r_front_cpa_px=front["r_front_cpa_px"],
                r_front_rep_px=front["r_front_rep_px"],
                r_front_max_px=front["r_front_max_px"],
                v_score_kms=cand.rep_v_kms, v_weighted_kms=cand.v_weighted_kms,
                peak_score=cand.peak_score, integrated_score=cand.integrated_score,
                support_count=cand.support_count, n_eff=cand.n_eff,
                ambiguity=ambiguity_map.get(i, 0.0),
                front_pas=front["supported_pas"],
                front_r_px=front["r_front_px"][front["supported_pas"]],
            )
            trk.history.append(rec)
            step_records.append(rec)

        # Handle unmatched tracks (PREDICTED or TERMINATED)
        still_active: List[CMETrack] = []
        for i, trk in enumerate(live):
            if i in matched_t:
                still_active.append(trk)
                continue
            dt_sec = max(0.0, ts_unix - trk.last_ts_unix)
            r_pred = trk.rep_r_px + float(kms_to_px_per_sec(trk.v_kms, self.rsun_px)) * dt_sec
            trk.missed_streak += 1
            if trk.missed_streak > self.max_missed_frames or r_pred > self.r_max_px or trk.n_obs < 1:
                trk.state = "TERMINATED"
                self.terminated_tracks.append(trk)
                self.events_log.append({"t_idx": t_idx, "track_id": trk.track_id, "event": "TERMINATED"})
            else:
                trk.state = "PREDICTED"
                trk.rep_r_px = r_pred
                trk.last_ts_unix = ts_unix
                rec = TrackRecord(
                    t_idx=t_idx, pair_idx=pair_idx, timestamp=timestamp, ts_unix=ts_unix,
                    state="PREDICTED", is_observed=False,
                    cpa_deg=trk.cpa_deg, pa_start_deg=trk.pa_start_deg, pa_end_deg=trk.pa_end_deg,
                    width_deg=trk.width_deg, rep_r_px=r_pred,
                    r_front_cpa_px=np.nan, r_front_rep_px=np.nan, r_front_max_px=np.nan,
                    v_score_kms=trk.v_kms, v_weighted_kms=trk.v_kms,
                    peak_score=0.0, integrated_score=0.0, support_count=0, n_eff=0.0,
                    ambiguity=1.0, front_pas=np.array([], dtype=np.int32), front_r_px=np.array([], dtype=np.float32),
                )
                trk.history.append(rec)
                step_records.append(rec)
                still_active.append(trk)

        # Initiate new tracks for unmatched candidates
        for j, cand in enumerate(candidates):
            if j in matched_c:
                continue
            tid = self._next_id
            self._next_id += 1
            trk = CMETrack(
                track_id=tid,
                cpa_deg=cand.cpa_deg,
                pa_start_deg=cand.pa_start_deg,
                pa_end_deg=cand.pa_end_deg,
                width_deg=cand.width_deg,
                rep_r_px=cand.rep_r_px,
                v_kms=cand.rep_v_kms,
                pa_dist=cand.pa_dist,
                state="TENTATIVE",
                n_obs=1,
                missed_streak=0,
                last_ts_unix=ts_unix,
            )
            front = extract_cme_front(
                cand.resp_pa_r, current_ev, current_val, r_bins_px,
                cand.cpa_deg, cand.pa_start_deg, cand.pa_end_deg,
            )
            rec = TrackRecord(
                t_idx=t_idx, pair_idx=pair_idx, timestamp=timestamp, ts_unix=ts_unix,
                state="TENTATIVE", is_observed=True,
                cpa_deg=cand.cpa_deg, pa_start_deg=cand.pa_start_deg, pa_end_deg=cand.pa_end_deg,
                width_deg=cand.width_deg, rep_r_px=cand.rep_r_px,
                r_front_cpa_px=front["r_front_cpa_px"],
                r_front_rep_px=front["r_front_rep_px"],
                r_front_max_px=front["r_front_max_px"],
                v_score_kms=cand.rep_v_kms, v_weighted_kms=cand.v_weighted_kms,
                peak_score=cand.peak_score, integrated_score=cand.integrated_score,
                support_count=cand.support_count, n_eff=cand.n_eff,
                ambiguity=0.0,
                front_pas=front["supported_pas"],
                front_r_px=front["r_front_px"][front["supported_pas"]],
            )
            trk.history.append(rec)
            step_records.append(rec)
            still_active.append(trk)
            self.all_tracks[tid] = trk
            self.events_log.append({"t_idx": t_idx, "track_id": tid, "event": "BIRTH"})

        self.active_tracks = still_active
        return step_records

    def summarize_tracks(self) -> List[Dict[str, Any]]:
        """Computes track-level summary statistics & kinematics for all tracks."""
        summaries = []
        for tid, trk in sorted(self.all_tracks.items()):
            obs_recs = [r for r in trk.history if r.is_observed]
            if not obs_recs:
                continue
            kin = compute_track_kinematics(
                [r.ts_unix for r in trk.history],
                [r.r_front_rep_px for r in trk.history],
                [r.is_observed for r in trk.history],
                self.rsun_px,
            )
            dur_hr = (obs_recs[-1].ts_unix - obs_recs[0].ts_unix) / 3600.0
            summaries.append({
                "track_id": tid,
                "n_obs": len(obs_recs),
                "n_total_records": len(trk.history),
                "n_pred_only": len(trk.history) - len(obs_recs),
                "start_time": obs_recs[0].timestamp,
                "end_time": obs_recs[-1].timestamp,
                "duration_hr": round(dur_hr, 2),
                "mean_cpa_deg": round(float(np.mean([r.cpa_deg for r in obs_recs])), 1),
                "mean_width_deg": round(float(np.mean([r.width_deg for r in obs_recs])), 1),
                "mean_v_score_kms": round(float(np.mean([r.v_score_kms for r in obs_recs])), 1),
                "v_fit_kms": round(kin["v_fit_kms"], 1) if np.isfinite(kin["v_fit_kms"]) else np.nan,
                "v_fit_err_kms": round(kin["v_fit_err_kms"], 1) if np.isfinite(kin["v_fit_err_kms"]) else np.nan,
                "fit_resid_px": round(kin["fit_resid_px"], 2) if np.isfinite(kin["fit_resid_px"]) else np.nan,
                "max_peak_score": round(float(max(r.peak_score for r in obs_recs)), 3),
                "final_state": trk.state,
            })
        return summaries
