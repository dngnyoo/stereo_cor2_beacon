#!/usr/bin/env python3
"""RET-ST3: Temporal Surface Linking & Multi-Component CME Family Association Engine.

Implements:
- Reconstruction of ST2-C3 surfaces from persisted tables + ST0 volumes
- ST3-A: Temporal surface fragmentation analysis (duplicate, continuation, simultaneous, successive, FOV-limited)
- ST3-B: Temporal surface linking comparing T0 (none), T1 (geometric), T2 (evidence-supported)
- ST3-C: Multi-component family compatibility (angular, temporal, radial ordering, expansion, origin, RD evidence)
- ST3-D: Family association comparing F0, F1, F2, F3 with clique-consistency transitive merge prevention.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix


@dataclass
class ST3Surface:
    """Reconstructed ST2-C3 surface with exact observed (t, PA) support."""
    surface_id: str
    dataset_id: str
    member_ridge_ids: List[int]
    orig_hyp_ids: List[int]
    pa_support: Set[int]
    obs_indices: Set[int]
    r_by_t_pa: Dict[Tuple[int, int], float]
    ev_by_t_pa: Dict[Tuple[int, int], float]
    v_by_pa: Dict[int, float]
    v_mean_kms: float
    v_std_kms: float
    max_score_c: float
    t_start_idx: int
    t_end_idx: int
    t_start_unix: float
    t_end_unix: float
    fov_exit_outer: bool
    fov_entry_inner: bool


@dataclass
class LinkedSurface:
    """Temporally linked surface preserving piecewise segment provenance."""
    linked_id: str
    dataset_id: str
    member_surface_ids: List[str]
    member_surfaces: List[ST3Surface]
    pa_support: Set[int]
    obs_indices: Set[int]
    r_by_t_pa: Dict[Tuple[int, int], float]
    ev_by_t_pa: Dict[Tuple[int, int], float]
    segment_velocities_kms: List[float]
    v_mean_kms: float
    v_std_kms: float
    max_score_c: float
    t_start_idx: int
    t_end_idx: int
    t_start_unix: float
    t_end_unix: float


def build_st3_surfaces(
    sm_df,
    st_df,
    ts_str_to_idx: Dict[str, int],
    ts_unix_utc: np.ndarray,
    r_min_px: float = 22.0,
    r_max_px: float = 122.5,
) -> List[ST3Surface]:
    """Reconstructs ST3Surface objects from ST2 membership & trajectory tables."""
    # Group trajectories by surface_id
    traj_groups = {sid: grp for sid, grp in st_df.groupby("surface_id")}
    surfaces: List[ST3Surface] = []

    for _, row in sm_df.iterrows():
        sid = str(row["surface_id"])
        grp = traj_groups.get(sid)
        if grp is None or len(grp) == 0:
            continue

        r_by_t_pa: Dict[Tuple[int, int], float] = {}
        ev_by_t_pa: Dict[Tuple[int, int], float] = {}
        v_by_pa: Dict[int, float] = {}
        pas: Set[int] = set()
        obs: Set[int] = set()

        for _, trow in grp.iterrows():
            ti = ts_str_to_idx.get(str(trow["timestamp_utc"]))
            if ti is None:
                continue
            pa = int(trow["pa_deg"]) % 360
            r_px_val = float(trow["r_px"])
            r_by_t_pa[(ti, pa)] = r_px_val
            ev_by_t_pa[(ti, pa)] = float(trow["ev_intensity"])
            v_by_pa[pa] = float(trow["v_kms"])
            pas.add(pa)
            obs.add(ti)

        if not obs:
            continue
        t_s_i, t_e_i = min(obs), max(obs)
        r_at_start = [r_by_t_pa[(t_s_i, p)] for p in pas if (t_s_i, p) in r_by_t_pa]
        r_at_end = [r_by_t_pa[(t_e_i, p)] for p in pas if (t_e_i, p) in r_by_t_pa]
        fov_entry = bool(r_at_start and np.median(r_at_start) <= r_min_px + 4.0)
        fov_exit = bool(r_at_end and np.median(r_at_end) >= r_max_px - 6.0)

        surfaces.append(
            ST3Surface(
                surface_id=sid,
                dataset_id=str(row["dataset_id"]),
                member_ridge_ids=json.loads(str(row["member_ridge_ids_json"])),
                orig_hyp_ids=json.loads(str(row["orig_hyp_ids_json"])),
                pa_support=pas,
                obs_indices=obs,
                r_by_t_pa=r_by_t_pa,
                ev_by_t_pa=ev_by_t_pa,
                v_by_pa=v_by_pa,
                v_mean_kms=float(row["v_mean_kms"]),
                v_std_kms=float(row["v_std_kms"]),
                max_score_c=float(row["max_score_c"]),
                t_start_idx=t_s_i,
                t_end_idx=t_e_i,
                t_start_unix=float(ts_unix_utc[t_s_i]),
                t_end_unix=float(ts_unix_utc[t_e_i]),
                fov_exit_outer=fov_exit,
                fov_entry_inner=fov_entry,
            )
        )
    return surfaces


def compute_temporal_surface_compatibility(
    s1: ST3Surface,
    s2: ST3Surface,
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    rsun_px: float,
    max_gap_hr: float = 8.0,
) -> Optional[Dict[str, Any]]:
    """ST3-A: Evaluates temporal fragmentation compatibility between two surfaces."""
    shared_pas = sorted(s1.pa_support & s2.pa_support)
    if not shared_pas:
        return None
    union_pas = s1.pa_support | s2.pa_support
    ang_iou = float(len(shared_pas)) / float(len(union_pas))

    # Order chronologically by start time
    if s1.t_start_unix > s2.t_start_unix:
        s1, s2 = s2, s1

    common_t = sorted(s1.obs_indices & s2.obs_indices)
    dt_gap_hr = (s2.t_start_unix - s1.t_end_unix) / 3600.0
    if dt_gap_hr > max_gap_hr:
        return None

    dv_kms = abs(s1.v_mean_kms - s2.v_mean_kms)

    # Common-time radial separation if overlapping
    common_drs = [
        abs(s1.r_by_t_pa[(ti, p)] - s2.r_by_t_pa[(ti, p)])
        for ti in common_t for p in shared_pas
        if (ti, p) in s1.r_by_t_pa and (ti, p) in s2.r_by_t_pa
    ]
    dr_common_med = float(np.median(common_drs)) if common_drs else np.nan

    # Forward / backward trajectory extrapolation across gap or boundary on shared PAs
    fwd_res, bwd_res = [], []
    boundary_evs = []
    valid_b_checks, total_b_checks = 0, 0
    r0, r1_b = float(r_px[0]), float(r_px[-1])
    dr_step = (r1_b - r0) / float(len(r_px) - 1)

    for p in shared_pas:
        t1_p = sorted(ti for (ti, pa) in s1.r_by_t_pa if pa == p)
        t2_p = sorted(ti for (ti, pa) in s2.r_by_t_pa if pa == p)
        if not t1_p or not t2_p:
            continue
        ti_end_1 = t1_p[-1]
        ti_start_2 = t2_p[0]
        dt_p_sec = float(ts_unix_utc[ti_start_2] - ts_unix_utc[ti_end_1])
        r1_end = s1.r_by_t_pa[(ti_end_1, p)]
        r2_start = s2.r_by_t_pa[(ti_start_2, p)]
        v1_px_s = float(kms_to_px_per_sec(s1.v_by_pa[p], rsun_px))
        v2_px_s = float(kms_to_px_per_sec(s2.v_by_pa[p], rsun_px))

        fwd_res.append(abs((r1_end + v1_px_s * dt_p_sec) - r2_start))
        bwd_res.append(abs((r2_start - v2_px_s * dt_p_sec) - r1_end))

        # Check ST0 evidence at boundary / interior gap frames
        if ti_end_1 < ti_start_2:
            for ti_mid in range(ti_end_1, ti_start_2 + 1):
                frac = float(ts_unix_utc[ti_mid] - ts_unix_utc[ti_end_1]) / max(dt_p_sec, 1.0)
                r_mid = r1_end + frac * (r2_start - r1_end)
                if r0 <= r_mid <= r1_b:
                    total_b_checks += 1
                    idx_f = (r_mid - r0) / dr_step
                    i0 = int(np.clip(np.floor(idx_f), 0, len(r_px) - 2))
                    w = float(np.clip(idx_f - i0, 0.0, 1.0))
                    if (1.0 - w) * float(vol_val[ti_mid, i0, p]) + w * float(vol_val[ti_mid, i0 + 1, p]) >= 0.5:
                        valid_b_checks += 1
                        boundary_evs.append((1.0 - w) * float(vol_ev[ti_mid, i0, p]) + w * float(vol_ev[ti_mid, i0 + 1, p]))
        else:
            # Overlapping: sample at overlap midpoint
            ti_mid = common_t[len(common_t) // 2] if common_t else ti_end_1
            if (ti_mid, p) in s1.ev_by_t_pa:
                total_b_checks += 1
                valid_b_checks += 1
                boundary_evs.append(s1.ev_by_t_pa[(ti_mid, p)])

    fwd_med = float(np.median(fwd_res)) if fwd_res else np.nan
    bwd_med = float(np.median(bwd_res)) if bwd_res else np.nan
    mean_pred_res = float(np.nanmean([fwd_med, bwd_med])) if (np.isfinite(fwd_med) or np.isfinite(bwd_med)) else np.nan
    valid_b_frac = float(valid_b_checks) / float(total_b_checks) if total_b_checks > 0 else 0.0
    ev_b_med = float(np.median(boundary_evs)) if boundary_evs else 0.0

    # Classify fragmentation type
    if common_drs and dr_common_med <= 6.0 and dv_kms <= 100.0 and ang_iou >= 0.25:
        frag_class = "duplicate_fragment"
    elif common_drs and dr_common_med > 8.0:
        frag_class = "simultaneous_distinct"
    elif dt_gap_hr >= -1.0 and np.isfinite(mean_pred_res) and mean_pred_res <= 8.0 and dv_kms <= 120.0 and (len(shared_pas) >= 3 or ang_iou >= 0.25):
        if s1.fov_exit_outer:
            frag_class = "fov_limited_exit"
        else:
            frag_class = "temporally_separated_same_surface"
    else:
        frag_class = "separate_successive_cme"

    return {
        "surface_id_1": s1.surface_id,
        "surface_id_2": s2.surface_id,
        "n_shared_pa": len(shared_pas),
        "ang_iou": round(ang_iou, 3),
        "dt_gap_hr": round(dt_gap_hr, 2),
        "n_common_t": len(common_t),
        "dr_common_med_px": round(dr_common_med, 2) if np.isfinite(dr_common_med) else None,
        "fwd_res_px": round(fwd_med, 2) if np.isfinite(fwd_med) else None,
        "bwd_res_px": round(bwd_med, 2) if np.isfinite(bwd_med) else None,
        "mean_pred_res_px": round(mean_pred_res, 2) if np.isfinite(mean_pred_res) else None,
        "dv_kms": round(dv_kms, 1),
        "valid_boundary_frac": round(valid_b_frac, 3),
        "ev_boundary_med": round(ev_b_med, 3),
        "s1_fov_exit_outer": s1.fov_exit_outer,
        "frag_class": frag_class,
    }


def link_temporal_surfaces(
    surfaces: List[ST3Surface],
    temp_edges: List[Dict[str, Any]],
    mode: str = "T2",
    pred_res_max_px: float = 8.0,
    dv_max_kms: float = 120.0,
    ev_bound_min: float = 0.5,
) -> Tuple[List[LinkedSurface], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """ST3-B: Temporal surface linking (T0=none, T1=geometric, T2=evidence-supported)."""
    s_map = {s.surface_id: s for s in surfaces}
    accepted: List[Dict[str, Any]] = []
    ambiguous: List[Dict[str, Any]] = []

    if mode != "T0":
        elig = []
        for e in temp_edges:
            if e["frag_class"] not in ("duplicate_fragment", "temporally_separated_same_surface"):
                continue
            if e["mean_pred_res_px"] is None or e["mean_pred_res_px"] > pred_res_max_px:
                continue
            if e["dv_kms"] > dv_max_kms:
                continue
            if mode == "T2" and (e["valid_boundary_frac"] < 0.5 or e["ev_boundary_med"] < ev_bound_min):
                continue
            elig.append(e)

        # Detect ambiguity (surface with >=2 plausible continuation targets)
        out_deg: Dict[str, int] = {}
        for e in elig:
            out_deg[e["surface_id_1"]] = out_deg.get(e["surface_id_1"], 0) + 1
        for e in elig:
            if out_deg.get(e["surface_id_1"], 0) >= 2:
                ambiguous.append({**e, "ambiguity_type": "multiple_temporal_continuations"})

        elig.sort(key=lambda x: (x["mean_pred_res_px"], x["dv_kms"], -x["ang_iou"]))
        parent = {s.surface_id: s.surface_id for s in surfaces}
        comp_members: Dict[str, List[ST3Surface]] = {s.surface_id: [s] for s in surfaces}

        def find(u: str) -> str:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        def has_simultaneous_collision(m1: List[ST3Surface], m2: List[ST3Surface]) -> bool:
            # Prevent linking if two surfaces collide simultaneously at same (t, PA) with dr > 8 px
            r1 = {k: v for s in m1 for k, v in s.r_by_t_pa.items()}
            for s in m2:
                for k, v2 in s.r_by_t_pa.items():
                    if k in r1 and abs(r1[k] - v2) > 8.0:
                        return True
            return False

        for e in elig:
            ru, rv = find(e["surface_id_1"]), find(e["surface_id_2"])
            if ru == rv:
                continue
            if has_simultaneous_collision(comp_members[ru], comp_members[rv]):
                continue
            parent[rv] = ru
            comp_members[ru].extend(comp_members[rv])
            del comp_members[rv]
            accepted.append(e)
    else:
        comp_members = {s.surface_id: [s] for s in surfaces}

    linked_list: List[LinkedSurface] = []
    roots = sorted(comp_members.keys(), key=lambda rt: (len(comp_members[rt]), comp_members[rt][0].max_score_c), reverse=True)
    for idx, rt in enumerate(roots, start=1):
        m_surfs = sorted(comp_members[rt], key=lambda s: s.t_start_unix)
        pas: Set[int] = set().union(*(s.pa_support for s in m_surfs))
        obs: Set[int] = set().union(*(s.obs_indices for s in m_surfs))
        r_merged: Dict[Tuple[int, int], float] = {}
        ev_merged: Dict[Tuple[int, int], float] = {}
        for s in m_surfs:
            for k, val in s.r_by_t_pa.items():
                if k not in r_merged or s.ev_by_t_pa[k] > ev_merged[k]:
                    r_merged[k] = val
                    ev_merged[k] = s.ev_by_t_pa[k]

        seg_vs = [s.v_mean_kms for s in m_surfs]
        all_vs = [v for s in m_surfs for v in s.v_by_pa.values()]
        linked_list.append(
            LinkedSurface(
                linked_id=f"LNK_{mode}_{idx:04d}",
                dataset_id=m_surfs[0].dataset_id,
                member_surface_ids=[s.surface_id for s in m_surfs],
                member_surfaces=m_surfs,
                pa_support=pas,
                obs_indices=obs,
                r_by_t_pa=r_merged,
                ev_by_t_pa=ev_merged,
                segment_velocities_kms=seg_vs,
                v_mean_kms=round(float(np.mean(all_vs)), 1),
                v_std_kms=round(float(np.std(all_vs)), 1),
                max_score_c=max(s.max_score_c for s in m_surfs),
                t_start_idx=min(s.t_start_idx for s in m_surfs),
                t_end_idx=max(s.t_end_idx for s in m_surfs),
                t_start_unix=min(s.t_start_unix for s in m_surfs),
                t_end_unix=max(s.t_end_unix for s in m_surfs),
            )
        )
    return linked_list, accepted, ambiguous


def compute_family_compatibility(
    l1: LinkedSurface,
    l2: LinkedSurface,
    ts_unix_utc: np.ndarray,
    rsun_px: float,
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_px: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """ST3-C: Computes 6-dimensional multi-component family compatibility diagnostics."""
    # A. Angular Compatibility
    shared_pas = sorted(l1.pa_support & l2.pa_support)
    if not shared_pas:
        return None
    union_pas = l1.pa_support | l2.pa_support
    ang_iou = float(len(shared_pas)) / float(len(union_pas))
    ang_contain = float(len(shared_pas)) / float(min(len(l1.pa_support), len(l2.pa_support)))

    # B. Temporal Compatibility
    common_t = sorted(l1.obs_indices & l2.obs_indices)
    union_t = l1.obs_indices | l2.obs_indices
    t_iou = float(len(common_t)) / float(len(union_t)) if union_t else 0.0
    dt_first_hr = abs(l1.t_start_unix - l2.t_start_unix) / 3600.0
    dt_last_hr = abs(l1.t_end_unix - l2.t_end_unix) / 3600.0

    # Common simultaneous (t, PA) points
    sim_keys = [
        (ti, p) for ti in common_t for p in shared_pas
        if (ti, p) in l1.r_by_t_pa and (ti, p) in l2.r_by_t_pa
    ]
    if len(sim_keys) < 3:
        return None

    # C. Radial Ordering
    signed_diffs = np.array([l1.r_by_t_pa[k] - l2.r_by_t_pa[k] for k in sim_keys], dtype=np.float64)
    if np.median(signed_diffs) >= 0:
        outer_l, inner_l = l1, l2
        d_vals = signed_diffs
    else:
        outer_l, inner_l = l2, l1
        d_vals = -signed_diffs

    d_med = float(np.median(d_vals))
    d_iqr = float(np.percentile(d_vals, 75) - np.percentile(d_vals, 25)) if len(d_vals) >= 2 else 0.0
    n_pos = int(np.sum(d_vals > 1.0))
    n_neg = int(np.sum(d_vals < -1.0))
    ordering_consistency = float(n_pos) / float(len(d_vals))
    n_reversals = n_neg

    # D. Expansion Compatibility
    dv_expansion = outer_l.v_mean_kms - inner_l.v_mean_kms
    # Observed d(t) slope over common timestamps
    t_med_d = []
    for ti in sorted({k[0] for k in sim_keys}):
        vals_t = [outer_l.r_by_t_pa[(ti, p)] - inner_l.r_by_t_pa[(ti, p)] for (t0, p) in sim_keys if t0 == ti]
        if vals_t:
            t_med_d.append((float(ts_unix_utc[ti]), float(np.median(vals_t))))
    if len(t_med_d) >= 2 and (t_med_d[-1][0] - t_med_d[0][0]) > 0:
        dd_dt_px_hr = (t_med_d[-1][1] - t_med_d[0][1]) / ((t_med_d[-1][0] - t_med_d[0][0]) / 3600.0)
    else:
        dd_dt_px_hr = 0.0

    # E. Origin Compatibility (diagnostic linear extrapolation to 2.0 R_sun)
    def est_t_at_r(ls: LinkedSurface, target_rsun: float) -> Optional[float]:
        target_px = target_rsun * rsun_px
        t_ests = []
        for p in shared_pas:
            pts = sorted([(ti, ls.r_by_t_pa[(ti, p)]) for (ti, pa) in ls.r_by_t_pa if pa == p])
            if not pts:
                continue
            t0_i, r0_px = pts[0]
            v_px_s = float(kms_to_px_per_sec(ls.v_mean_kms, rsun_px))
            if v_px_s > 1e-6:
                t_ests.append(float(ts_unix_utc[t0_i]) + (target_px - r0_px) / v_px_s)
        return float(np.median(t_ests)) if t_ests else None

    t_2rs_out = est_t_at_r(outer_l, 2.0)
    t_2rs_in = est_t_at_r(inner_l, 2.0)
    dt_launch_2rsun_hr = abs(t_2rs_out - t_2rs_in) / 3600.0 if (t_2rs_out is not None and t_2rs_in is not None) else np.nan

    # F. Evidence Compatibility between outer and inner
    r0, r1_b = float(r_px[0]), float(r_px[-1])
    dr_step = (r1_b - r0) / float(len(r_px) - 1)
    between_evs = []
    for ti, p in sim_keys[::max(1, len(sim_keys) // 20)]:
        r_mid = 0.5 * (outer_l.r_by_t_pa[(ti, p)] + inner_l.r_by_t_pa[(ti, p)])
        if r0 <= r_mid <= r1_b:
            idx_f = (r_mid - r0) / dr_step
            i0 = int(np.clip(np.floor(idx_f), 0, len(r_px) - 2))
            w = float(np.clip(idx_f - i0, 0.0, 1.0))
            if (1.0 - w) * float(vol_val[ti, i0, p]) + w * float(vol_val[ti, i0 + 1, p]) >= 0.5:
                between_evs.append((1.0 - w) * float(vol_ev[ti, i0, p]) + w * float(vol_ev[ti, i0 + 1, p]))
    ev_between_med = float(np.median(between_evs)) if between_evs else 0.0

    return {
        "linked_id_1": l1.linked_id,
        "linked_id_2": l2.linked_id,
        "outer_id": outer_l.linked_id,
        "inner_id": inner_l.linked_id,
        "n_shared_pa": len(shared_pas),
        "ang_iou": round(ang_iou, 3),
        "ang_containment": round(ang_contain, 3),
        "n_common_t": len(common_t),
        "t_iou": round(t_iou, 3),
        "dt_first_hr": round(dt_first_hr, 2),
        "dt_last_hr": round(dt_last_hr, 2),
        "n_sim_points": len(sim_keys),
        "d_med_px": round(d_med, 2),
        "d_iqr_px": round(d_iqr, 2),
        "ordering_consistency": round(ordering_consistency, 3),
        "n_reversals": n_reversals,
        "dv_expansion_kms": round(dv_expansion, 1),
        "dd_dt_px_hr": round(dd_dt_px_hr, 2),
        "dt_launch_2rsun_hr": round(dt_launch_2rsun_hr, 2) if np.isfinite(dt_launch_2rsun_hr) else None,
        "ev_between_med": round(ev_between_med, 3),
    }


def associate_families(
    linked_surfaces: List[LinkedSurface],
    fam_edges: List[Dict[str, Any]],
    strategy: str = "F3",
    min_ang_contain: float = 0.30,
    min_t_iou: float = 0.20,
    min_ord_consist: float = 0.85,
    min_d_med_px: float = 6.0,
    min_dv_exp_kms: float = -50.0,
    max_dt_launch_hr: float = 4.5,
    prevent_transitive: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """ST3-D: Multi-component family association comparing F0, F1, F2, F3."""
    l_map = {l.linked_id: l for l in linked_surfaces}

    if strategy == "F0":
        fams = [
            {
                "family_id": f"FAM_F0_{i+1:04d}",
                "strategy": "F0",
                "n_components": 1,
                "member_linked_ids": [l.linked_id],
                "member_surfaces": [l],
                "pa_min": min(l.pa_support),
                "pa_max": max(l.pa_support),
                "n_pas": len(l.pa_support),
                "v_list_kms": [l.v_mean_kms],
                "max_score_c": l.max_score_c,
            }
            for i, l in enumerate(linked_surfaces)
        ]
        return fams, [], []

    elig_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    ambig_rows: List[Dict[str, Any]] = []

    for e in fam_edges:
        ok = (e["ang_containment"] >= min_ang_contain or e["ang_iou"] >= 0.20) and (e["t_iou"] >= min_t_iou or e["n_common_t"] >= 3)
        if not ok:
            continue
        if strategy in ("F2", "F3"):
            if e["ordering_consistency"] < min_ord_consist or e["d_med_px"] < min_d_med_px:
                continue
            if e["dv_expansion_kms"] < min_dv_exp_kms:
                continue
        if strategy == "F3":
            dt_l = e["dt_launch_2rsun_hr"]
            if dt_l is not None and dt_l > max_dt_launch_hr:
                continue
        u, v = e["linked_id_1"], e["linked_id_2"]
        key = (min(u, v), max(u, v))
        elig_map[key] = e

    # Detect ambiguous multi-target links
    deg: Dict[str, int] = {}
    for (u, v) in elig_map:
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1
    for (u, v), e in elig_map.items():
        if deg[u] >= 2 or deg[v] >= 2:
            ambig_rows.append({**e, "strategy": strategy, "ambiguity_type": "multi_candidate_family_edge"})

    # Sort eligible edges by strongest containment + ordering consistency
    sorted_edges = sorted(
        elig_map.values(),
        key=lambda x: (-x["ang_containment"], -x["ordering_consistency"], -x["t_iou"])
    )

    parent = {l.linked_id: l.linked_id for l in linked_surfaces}
    comp_members: Dict[str, List[LinkedSurface]] = {l.linked_id: [l] for l in linked_surfaces}

    def find(u: str) -> str:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    accepted_edges: List[Dict[str, Any]] = []
    for e in sorted_edges:
        ru, rv = find(e["linked_id_1"]), find(e["linked_id_2"])
        if ru == rv:
            continue
        if prevent_transitive:
            # Clique consistency check: every pair across comp_members[ru] and comp_members[rv] must be eligible!
            consistent = True
            for m1 in comp_members[ru]:
                for m2 in comp_members[rv]:
                    k = (min(m1.linked_id, m2.linked_id), max(m1.linked_id, m2.linked_id))
                    if k not in elig_map:
                        consistent = False
                        break
                if not consistent:
                    break
            if not consistent:
                continue
        parent[rv] = ru
        comp_members[ru].extend(comp_members[rv])
        del comp_members[rv]
        accepted_edges.append(e)

    families: List[Dict[str, Any]] = []
    roots = sorted(
        comp_members.keys(),
        key=lambda rt: (len(comp_members[rt]), max(l.max_score_c for l in comp_members[rt])),
        reverse=True,
    )
    for idx, rt in enumerate(roots, start=1):
        m_list = sorted(comp_members[rt], key=lambda l: l.v_mean_kms, reverse=True)
        pas = set().union(*(l.pa_support for l in m_list))
        families.append({
            "family_id": f"FAM_{strategy}_{idx:04d}",
            "strategy": strategy,
            "n_components": len(m_list),
            "member_linked_ids": [l.linked_id for l in m_list],
            "member_surfaces": m_list,
            "pa_min": min(pas),
            "pa_max": max(pas),
            "n_pas": len(pas),
            "v_list_kms": [l.v_mean_kms for l in m_list],
            "max_score_c": max(l.max_score_c for l in m_list),
        })

    return families, accepted_edges, ambig_rows
