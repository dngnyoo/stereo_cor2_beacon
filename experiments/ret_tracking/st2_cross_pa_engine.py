#!/usr/bin/env python3
"""RET-ST2: Cross-PA Ridge Association & Spatiotemporal Surface Construction Engine.

Implements:
- UTC trajectory reconstruction from ST1 hypotheses
- ST2-A: Within-PA redundancy analysis & duplicate/overlap consolidation
- ST2-B: Cross-PA compatibility diagnostics (angular, temporal, radial, velocity, spatial evidence continuity)
- ST2-C: Conflict-aware surface association comparing C1 (Geometric), C2 (Geometry+Velocity),
         and C3 (Evidence-Supported Geometry) without transitive over-merging.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


def parse_utc_unix(ts_str: str) -> float:
    """Parses a timestamp string strictly as UTC unix seconds."""
    dt = datetime.fromisoformat(str(ts_str))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def circular_pa_diff_deg(pa1: float, pa2: float) -> float:
    """Circular angular distance in degrees on [0, 360)."""
    d = abs(float(pa1) - float(pa2)) % 360.0
    return min(d, 360.0 - d)


def circular_pa_arc(pa1: int, pa2: int) -> List[int]:
    """Returns integer PA bins along the shortest circular arc between pa1 and pa2 (inclusive)."""
    p1 = int(pa1) % 360
    p2 = int(pa2) % 360
    diff_cw = (p2 - p1) % 360
    diff_ccw = (p1 - p2) % 360
    if diff_cw <= diff_ccw:
        return [(p1 + k) % 360 for k in range(diff_cw + 1)]
    return [(p1 - k) % 360 for k in range(diff_ccw + 1)]


@dataclass
class ReconstructedHypothesis:
    hyp_id: int
    dataset_id: str
    pa_deg: int
    v_kms: float
    t_ref_utc: str
    t_ref_unix: float
    r_ref_px: float
    active_start_utc: str
    active_end_utc: str
    score_a: float
    score_b: float
    score_c: float
    direction_class: str
    obs_indices: Tuple[int, ...]
    r_by_obs: Dict[int, float]
    ev_by_obs: Dict[int, float]


@dataclass
class ConsolidatedRidge:
    ridge_id: int
    dataset_id: str
    pa_deg: int
    v_kms: float
    r_ref_px: float
    t_ref_utc: str
    t_ref_unix: float
    score_a: float
    score_b: float
    score_c: float
    direction_class: str
    orig_hyp_ids: List[int]
    obs_indices: Tuple[int, ...]
    r_by_obs: Dict[int, float]
    ev_by_obs: Dict[int, float]


def reconstruct_hypothesis(
    hyp_id: int,
    row: Dict[str, Any],
    ts_unix_utc: np.ndarray,
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_px: np.ndarray,
    rsun_px: float,
) -> ReconstructedHypothesis:
    """Reconstructs r(t) = r_ref + v*(t - t_ref) over valid observed timestamps in active support."""
    pa = int(row["pa_deg"]) % 360
    v_kms = float(row["v_kms"])
    t_ref_u = parse_utc_unix(row["t_ref_utc"])
    r_ref_px = float(row["r_ref_px"])
    t_s_u = parse_utc_unix(row["active_start_utc"])
    t_e_u = parse_utc_unix(row["active_end_utc"])
    v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))

    r_min, r_max = float(r_px[0]), float(r_px[-1])
    h_pa = vol_ev[:, :, pa]
    v_pa = vol_val[:, :, pa]

    obs_list: List[int] = []
    r_by_obs: Dict[int, float] = {}
    ev_by_obs: Dict[int, float] = {}

    in_active = np.where((ts_unix_utc >= t_s_u - 1.0) & (ts_unix_utc <= t_e_u + 1.0))[0]
    for fi in in_active:
        rk = r_ref_px + v_px_s * (float(ts_unix_utc[fi]) - t_ref_u)
        if r_min <= rk <= r_max:
            if float(np.interp(rk, r_px, v_pa[fi].astype(np.float32))) >= 0.5:
                fi_int = int(fi)
                obs_list.append(fi_int)
                r_by_obs[fi_int] = float(rk)
                ev_by_obs[fi_int] = float(np.interp(rk, r_px, h_pa[fi]))

    return ReconstructedHypothesis(
        hyp_id=hyp_id,
        dataset_id=str(row["dataset_id"]),
        pa_deg=pa,
        v_kms=v_kms,
        t_ref_utc=str(row["t_ref_utc"]),
        t_ref_unix=t_ref_u,
        r_ref_px=r_ref_px,
        active_start_utc=str(row["active_start_utc"]),
        active_end_utc=str(row["active_end_utc"]),
        score_a=float(row["score_a"]),
        score_b=float(row["score_b"]),
        score_c=float(row["score_c"]),
        direction_class=str(row["direction_class"]),
        obs_indices=tuple(obs_list),
        r_by_obs=r_by_obs,
        ev_by_obs=ev_by_obs,
    )


def compute_within_pa_pair_metrics(
    h1: ReconstructedHypothesis,
    h2: ReconstructedHypothesis,
    ts_unix_utc: np.ndarray,
    rsun_px: float,
    tau_r_px: float = 6.0,
    tau_v_kms: float = 80.0,
    min_t_iou: float = 0.4,
) -> Dict[str, Any]:
    """Quantifies within-PA redundancy & classifies geometric/temporal relationship."""
    s1 = set(h1.obs_indices)
    s2 = set(h2.obs_indices)
    shared = sorted(s1 & s2)
    union = sorted(s1 | s2)
    n_shared = len(shared)
    t_iou = float(n_shared) / float(len(union)) if union else 0.0
    overlap_hr = (
        (float(ts_unix_utc[shared[-1]]) - float(ts_unix_utc[shared[0]])) / 3600.0
        if n_shared >= 2 else 0.0
    )

    dv_kms = abs(h1.v_kms - h2.v_kms)

    if n_shared > 0:
        drs = np.array([abs(h1.r_by_obs[i] - h2.r_by_obs[i]) for i in shared], dtype=np.float64)
        dr_signed = np.array([h1.r_by_obs[i] - h2.r_by_obs[i] for i in shared], dtype=np.float64)
        dr_med = float(np.median(drs))
        dr_iqr = float(np.percentile(drs, 75) - np.percentile(drs, 25)) if n_shared >= 2 else 0.0
        dr_min = float(np.min(drs))
        dr_max = float(np.max(drs))
        # Check crossing: sign change in signed separation
        crosses = bool(np.any(dr_signed > 1.0) and np.any(dr_signed < -1.0))
        if n_shared >= 2 and overlap_hr > 0:
            dr_trend_px_hr = float((drs[-1] - drs[0]) / overlap_hr)
        else:
            dr_trend_px_hr = 0.0

        ev1 = np.array([h1.ev_by_obs[i] for i in shared], dtype=np.float64)
        ev2 = np.array([h2.ev_by_obs[i] for i in shared], dtype=np.float64)
        denom = float(np.linalg.norm(ev1) * np.linalg.norm(ev2))
        ev_cos = float(np.dot(ev1, ev2) / denom) if denom > 1e-8 else 0.0
        sample_overlap = float(n_shared) / float(min(len(s1), len(s2))) if min(len(s1), len(s2)) > 0 else 0.0
    else:
        dr_med, dr_iqr, dr_min, dr_max, dr_trend_px_hr = np.nan, np.nan, np.nan, np.nan, np.nan
        crosses = False
        ev_cos, sample_overlap = 0.0, 0.0

    # Check temporal adjacency if disjoint
    gap_hr = np.nan
    extrap_dr = np.nan
    if n_shared == 0 and s1 and s2:
        t1_s, t1_e = float(ts_unix_utc[min(s1)]), float(ts_unix_utc[max(s1)])
        t2_s, t2_e = float(ts_unix_utc[min(s2)]), float(ts_unix_utc[max(s2)])
        if t1_e < t2_s:
            gap_hr = (t2_s - t1_e) / 3600.0
            r1_at_t2s = h1.r_by_obs[max(s1)] + kms_to_px_per_sec(h1.v_kms, rsun_px) * (t2_s - t1_e)
            extrap_dr = abs(r1_at_t2s - h2.r_by_obs[min(s2)])
        elif t2_e < t1_s:
            gap_hr = (t1_s - t2_e) / 3600.0
            r2_at_t1s = h2.r_by_obs[max(s2)] + kms_to_px_per_sec(h2.v_kms, rsun_px) * (t1_s - t2_e)
            extrap_dr = abs(r2_at_t1s - h1.r_by_obs[min(s1)])

    # Classify relationship
    if n_shared == 0:
        if np.isfinite(gap_hr) and gap_hr <= 1.5 and np.isfinite(extrap_dr) and extrap_dr <= tau_r_px and dv_kms <= tau_v_kms:
            rel_class = "temporally_adjacent_segment"
        else:
            rel_class = "unrelated_temporal"
    elif (t_iou >= min_t_iou or sample_overlap >= 0.6) and dr_med <= tau_r_px and dv_kms <= tau_v_kms:
        rel_class = "nearly_identical_duplicate"
    elif crosses:
        rel_class = "crossing"
    elif dr_med > tau_r_px and dv_kms <= tau_v_kms:
        rel_class = "distinct_parallel"
    elif dr_med > tau_r_px and dv_kms > tau_v_kms:
        rel_class = "diverging"
    else:
        rel_class = "diverging" if dv_kms > tau_v_kms else "distinct_parallel"

    return {
        "pa_deg": h1.pa_deg,
        "hyp_id_1": h1.hyp_id,
        "hyp_id_2": h2.hyp_id,
        "n_shared": n_shared,
        "overlap_hr": round(overlap_hr, 2),
        "t_iou": round(t_iou, 3),
        "sample_overlap_frac": round(sample_overlap, 3),
        "dr_median_px": round(dr_med, 2) if np.isfinite(dr_med) else None,
        "dr_iqr_px": round(dr_iqr, 2) if np.isfinite(dr_iqr) else None,
        "dr_trend_px_hr": round(dr_trend_px_hr, 2) if np.isfinite(dr_trend_px_hr) else None,
        "dv_kms": round(dv_kms, 1),
        "ev_cosine_sim": round(ev_cos, 3),
        "gap_hr": round(gap_hr, 2) if np.isfinite(gap_hr) else None,
        "extrap_dr_px": round(extrap_dr, 2) if np.isfinite(extrap_dr) else None,
        "relation_class": rel_class,
    }


def consolidate_within_pa_ridges(
    hyps: List[ReconstructedHypothesis],
    ts_unix_utc: np.ndarray,
    rsun_px: float,
    mode: str = "trajectory_overlap",
    tau_r_px: float = 6.0,
    tau_v_kms: float = 80.0,
    min_t_iou: float = 0.4,
) -> Tuple[List[ConsolidatedRidge], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Consolidates redundant within-PA hypotheses while preserving parallel/diverging ridges."""
    by_pa: Dict[int, List[ReconstructedHypothesis]] = {}
    for h in hyps:
        by_pa.setdefault(h.pa_deg, []).append(h)

    consolidated: List[ConsolidatedRidge] = []
    mapping_rows: List[Dict[str, Any]] = []
    pair_metrics_rows: List[Dict[str, Any]] = []
    next_ridge_id = 1

    for pa in sorted(by_pa.keys()):
        pa_hyps = sorted(by_pa[pa], key=lambda x: x.score_c, reverse=True)
        n = len(pa_hyps)
        used = [False] * n

        # Record pairwise metrics among temporally overlapping or nearby hypotheses
        for i in range(n):
            for j in range(i + 1, n):
                s1, s2 = set(pa_hyps[i].obs_indices), set(pa_hyps[j].obs_indices)
                if not s1 or not s2:
                    continue
                # Quick time filter so we don't compute N^2 on 40h-separated events
                if max(s1) + 3 < min(s2) or max(s2) + 3 < min(s1):
                    continue
                pm = compute_within_pa_pair_metrics(
                    pa_hyps[i], pa_hyps[j], ts_unix_utc, rsun_px,
                    tau_r_px=tau_r_px, tau_v_kms=tau_v_kms, min_t_iou=min_t_iou
                )
                pair_metrics_rows.append(pm)

        for i in range(n):
            if used[i]:
                continue
            anchor = pa_hyps[i]
            used[i] = True
            cluster = [anchor]

            for j in range(i + 1, n):
                if used[j]:
                    continue
                cand = pa_hyps[j]
                if mode == "exact_duplicate":
                    if (
                        abs(anchor.v_kms - cand.v_kms) <= 1.0
                        and set(anchor.obs_indices) == set(cand.obs_indices)
                        and abs(anchor.r_ref_px - cand.r_ref_px) <= 1.0
                    ):
                        used[j] = True
                        cluster.append(cand)
                else:
                    pm = compute_within_pa_pair_metrics(
                        anchor, cand, ts_unix_utc, rsun_px,
                        tau_r_px=tau_r_px, tau_v_kms=tau_v_kms, min_t_iou=min_t_iou
                    )
                    if pm["relation_class"] == "nearly_identical_duplicate":
                        used[j] = True
                        cluster.append(cand)

            # Build consolidated ridge using anchor kinematics + union of cluster obs if desired,
            # keeping anchor's exact physical trajectory and extending only within member obs
            merged_obs = sorted(set().union(*(h.obs_indices for h in cluster)))
            v_px_s = float(kms_to_px_per_sec(anchor.v_kms, rsun_px))
            r_by_obs: Dict[int, float] = {}
            ev_by_obs: Dict[int, float] = {}
            for fi in merged_obs:
                if fi in anchor.r_by_obs:
                    r_by_obs[fi] = anchor.r_by_obs[fi]
                    ev_by_obs[fi] = anchor.ev_by_obs[fi]
                else:
                    # Take member's observed value at that timestamp
                    for mh in cluster:
                        if fi in mh.r_by_obs:
                            r_by_obs[fi] = mh.r_by_obs[fi]
                            ev_by_obs[fi] = mh.ev_by_obs[fi]
                            break

            rid = next_ridge_id
            next_ridge_id += 1
            consolidated.append(
                ConsolidatedRidge(
                    ridge_id=rid,
                    dataset_id=anchor.dataset_id,
                    pa_deg=anchor.pa_deg,
                    v_kms=anchor.v_kms,
                    r_ref_px=anchor.r_ref_px,
                    t_ref_utc=anchor.t_ref_utc,
                    t_ref_unix=anchor.t_ref_unix,
                    score_a=anchor.score_a,
                    score_b=anchor.score_b,
                    score_c=anchor.score_c,
                    direction_class=anchor.direction_class,
                    orig_hyp_ids=[h.hyp_id for h in cluster],
                    obs_indices=tuple(sorted(r_by_obs.keys())),
                    r_by_obs=r_by_obs,
                    ev_by_obs=ev_by_obs,
                )
            )
            for h in cluster:
                mapping_rows.append({
                    "dataset_id": anchor.dataset_id,
                    "pa_deg": anchor.pa_deg,
                    "orig_hyp_id": h.hyp_id,
                    "consolidated_ridge_id": rid,
                    "is_anchor": (h.hyp_id == anchor.hyp_id),
                    "cluster_size": len(cluster),
                })

    return consolidated, mapping_rows, pair_metrics_rows


def compute_cross_pa_compatibility(
    r1: ConsolidatedRidge,
    r2: ConsolidatedRidge,
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_px: np.ndarray,
    ts_unix_utc: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Evaluates cross-PA compatibility across angular, temporal, radial, velocity, and evidence."""
    d_pa = circular_pa_diff_deg(r1.pa_deg, r2.pa_deg)
    s1, s2 = set(r1.obs_indices), set(r2.obs_indices)
    common = sorted(s1 & s2)
    union = sorted(s1 | s2)
    if len(common) == 0:
        return None

    n_common = len(common)
    t_iou = float(n_common) / float(len(union))
    overlap_hr = (float(ts_unix_utc[common[-1]]) - float(ts_unix_utc[common[0]])) / 3600.0 if n_common >= 2 else 0.0

    drs = np.array([abs(r1.r_by_obs[i] - r2.r_by_obs[i]) for i in common], dtype=np.float64)
    dr_med = float(np.median(drs))
    dr_p90 = float(np.percentile(drs, 90))
    dr_iqr = float(np.percentile(drs, 75) - np.percentile(drs, 25)) if n_common >= 2 else 0.0
    dr_trend = float((drs[-1] - drs[0]) / overlap_hr) if (n_common >= 2 and overlap_hr > 0) else 0.0

    dv_kms = abs(r1.v_kms - r2.v_kms)
    v_mean = 0.5 * (abs(r1.v_kms) + abs(r2.v_kms))
    dv_rel = dv_kms / max(v_mean, 50.0)

    # Spatial evidence continuity across the arc & radial span between r1 and r2
    arc_pas = circular_pa_arc(r1.pa_deg, r2.pa_deg)
    bridge_evs: List[float] = []
    valid_checks = 0
    total_checks = 0

    r0, r1_bound = float(r_px[0]), float(r_px[-1])
    dr_step = (r1_bound - r0) / float(len(r_px) - 1)

    for fi in common:
        ra, rb = r1.r_by_obs[fi], r2.r_by_obs[fi]
        r_lo, r_hi = min(ra, rb), max(ra, rb)
        # Sample radial midpoint(s) and endpoints along arc
        r_samples = np.linspace(r_lo, r_hi, max(2, int(np.ceil((r_hi - r_lo) / 2.0)) + 1))
        for pa_k in arc_pas:
            for r_s in r_samples:
                total_checks += 1
                idx_f = (r_s - r0) / dr_step
                i0 = int(np.clip(np.floor(idx_f), 0, len(r_px) - 2))
                w = float(np.clip(idx_f - i0, 0.0, 1.0))
                v_interp = (1.0 - w) * float(vol_val[fi, i0, pa_k]) + w * float(vol_val[fi, i0 + 1, pa_k])
                if v_interp >= 0.5:
                    valid_checks += 1
                    e_interp = (1.0 - w) * float(vol_ev[fi, i0, pa_k]) + w * float(vol_ev[fi, i0 + 1, pa_k])
                    bridge_evs.append(e_interp)

    valid_bridge_frac = float(valid_checks) / float(total_checks) if total_checks > 0 else 0.0
    if len(bridge_evs) > 0:
        ev_bridge_med = float(np.median(bridge_evs))
        ev_bridge_min = float(np.min(bridge_evs))
    else:
        ev_bridge_med, ev_bridge_min = 0.0, 0.0

    if valid_bridge_frac < 0.5:
        ev_class = "invalid_or_unobserved"
    elif ev_bridge_med >= 1.0:
        ev_class = "continuous_evidence"
    elif ev_bridge_med >= 0.4:
        ev_class = "separate_local_ridges"
    else:
        ev_class = "weak_or_missing"

    return {
        "ridge_id_1": r1.ridge_id,
        "ridge_id_2": r2.ridge_id,
        "pa_1": r1.pa_deg,
        "pa_2": r2.pa_deg,
        "d_pa_deg": d_pa,
        "n_common": n_common,
        "t_iou": round(t_iou, 3),
        "overlap_hr": round(overlap_hr, 2),
        "dr_median_px": round(dr_med, 2),
        "dr_p90_px": round(dr_p90, 2),
        "dr_iqr_px": round(dr_iqr, 2),
        "dr_trend_px_hr": round(dr_trend, 2),
        "dv_kms": round(dv_kms, 1),
        "dv_rel": round(dv_rel, 3),
        "valid_bridge_frac": round(valid_bridge_frac, 3),
        "ev_bridge_median": round(ev_bridge_med, 3),
        "ev_bridge_min": round(ev_bridge_min, 3),
        "ev_continuity_class": ev_class,
    }


def associate_surfaces(
    ridges: List[ConsolidatedRidge],
    edges: List[Dict[str, Any]],
    strategy: str = "C3",
    dr_med_max: float = 6.0,
    dr_p90_max: float = 10.0,
    dv_max: float = 150.0,
    ev_bridge_min: float = 0.5,
    min_common: int = 3,
    min_t_iou: float = 0.25,
    prevent_same_pa_conflict: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Associates consolidated ridges into conflict-free spatiotemporal surfaces.

    Compares strategies:
    - C1: Geometric (temporal overlap + radial proximity)
    - C2: Geometry + Velocity (C1 + dv <= dv_max)
    - C3: Evidence-Supported Geometry (C1 + ev_bridge_median >= ev_bridge_min & valid_bridge_frac >= 0.5)

    Prevents transitive over-merging by rejecting edges that would place two distinct
    ridges at the same PA into the same surface.
    """
    ridge_map = {r.ridge_id: r for r in ridges}

    # Filter candidate edges according to strategy
    accepted_candidates: List[Dict[str, Any]] = []
    for e in edges:
        if e["n_common"] < min_common or e["t_iou"] < min_t_iou:
            continue
        if e["dr_median_px"] > dr_med_max or e["dr_p90_px"] > dr_p90_max:
            continue
        if strategy == "C2" and e["dv_kms"] > dv_max:
            continue
        if strategy == "C3" and (e["valid_bridge_frac"] < 0.5 or e["ev_bridge_median"] < ev_bridge_min):
            continue
        accepted_candidates.append(e)

    # Sort edges by geometric + evidence quality (smallest dr_median, highest ev_bridge)
    accepted_candidates.sort(key=lambda x: (x["dr_median_px"], -x["ev_bridge_median"], x["dv_kms"]))

    # Conflict-aware union-find
    parent: Dict[int, int] = {r.ridge_id: r.ridge_id for r in ridges}
    comp_pas: Dict[int, Set[int]] = {r.ridge_id: {r.pa_deg} for r in ridges}
    comp_members: Dict[int, List[int]] = {r.ridge_id: [r.ridge_id] for r in ridges}

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    final_edges: List[Dict[str, Any]] = []
    for e in accepted_candidates:
        u, v = e["ridge_id_1"], e["ridge_id_2"]
        ru, rv = find(u), find(v)
        if ru == rv:
            final_edges.append(e)
            continue
        if prevent_same_pa_conflict and (comp_pas[ru] & comp_pas[rv]):
            # Reject transitive over-merge that would collide two distinct ridges at same PA
            continue
        # Union rv into ru
        parent[rv] = ru
        comp_pas[ru] |= comp_pas[rv]
        comp_members[ru].extend(comp_members[rv])
        del comp_pas[rv]
        del comp_members[rv]
        final_edges.append(e)

    # Assemble surfaces
    surfaces: List[Dict[str, Any]] = []
    roots = sorted(comp_members.keys(), key=lambda rt: len(comp_members[rt]), reverse=True)
    for s_idx, rt in enumerate(roots, start=1):
        m_ids = comp_members[rt]
        m_ridges = [ridge_map[mid] for mid in m_ids]
        pas = sorted({r.pa_deg for r in m_ridges})
        all_obs = sorted(set().union(*(r.obs_indices for r in m_ridges)))
        vs = np.array([r.v_kms for r in m_ridges], dtype=np.float64)
        scs = np.array([r.score_c for r in m_ridges], dtype=np.float64)
        orig_hyps = sorted(set().union(*(r.orig_hyp_ids for r in m_ridges)))

        # Compute angular gaps within surface PA span
        pa_gaps = []
        if len(pas) >= 2:
            for k in range(len(pas) - 1):
                if pas[k + 1] - pas[k] > 1:
                    pa_gaps.append((pas[k], pas[k + 1]))

        surfaces.append({
            "surface_id": f"SURF_{strategy}_{s_idx:04d}",
            "strategy": strategy,
            "n_ridges": len(m_ridges),
            "n_pas": len(pas),
            "pa_min": pas[0],
            "pa_max": pas[-1],
            "pa_list": pas,
            "pa_gaps": pa_gaps,
            "n_obs_frames": len(all_obs),
            "obs_indices": all_obs,
            "v_mean_kms": round(float(np.mean(vs)), 1),
            "v_std_kms": round(float(np.std(vs)), 1),
            "v_min_kms": round(float(np.min(vs)), 1),
            "v_max_kms": round(float(np.max(vs)), 1),
            "max_score_c": round(float(np.max(scs)), 3),
            "mean_score_c": round(float(np.mean(scs)), 3),
            "member_ridge_ids": m_ids,
            "orig_hyp_ids": orig_hyps,
            "ridges": m_ridges,
        })

    return surfaces, final_edges
