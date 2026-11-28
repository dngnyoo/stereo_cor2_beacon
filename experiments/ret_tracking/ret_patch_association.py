"""RET-V2 Detection Patch Association & A5b Hybrid Ownership Engine.

Implements direct patch eligibility from RET-V2 continuous observation envelopes
and A5b-inspired ownership arbitration for contested patches.

Supported Configurations:
- O0: Direct assignment for single-track patches; contested left unassigned.
- O1: Hybrid ownership (temporal continuity priority + PA-width normalized angular Voronoi distance).
- O2: Temporal ablation (pure PA-width normalized angular Voronoi distance, temporal priority disabled).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from cme_pipeline.core.stage import DetectionOutput, GeometryContext, TrackingOutput
from cme_pipeline.stages.tracking.adapter import adapt_tracking_output
from cme_pipeline.utils.geometry import circular_diff_deg, minimal_circular_enclosing_arc


STRUCT_8 = np.ones((3, 3), bool)


@dataclass
class ContestedPatchAuditRecord:
    """Detailed record of an individual contested patch arbitration."""
    frame_idx: int
    pair_index: int
    timestamp: str
    patch_r: int
    patch_c: int
    patch_pa: float
    patch_rad: float
    eligible_track_ids: List[int]
    temporal_supporters: List[int]
    individual_distances: Dict[int, float]
    winner_track_id: int
    arbitration_reason: str
    status: str  # RESOLVED or UNASSIGNED


def is_angle_in_arc(theta: np.ndarray | float, pa_start: float, pa_width: float) -> np.ndarray | bool:
    """Returns True if theta falls within the circular arc [pa_start, pa_start + pa_width]."""
    diff = (np.asarray(theta) - pa_start) % 360.0
    return diff <= (pa_width + 1e-5)


def compute_frame_patch_eligibility(
    active_mask: np.ndarray,
    patch_pa: np.ndarray,
    patch_rad: np.ndarray,
    frame_tracks: pd.DataFrame,
    pa_raster: Optional[np.ndarray] = None,
    rad_raster: Optional[np.ndarray] = None,
    mode: str = "patch_center",
) -> Dict[Tuple[int, int], List[int]]:
    """Computes the list of eligible RET track IDs for each active detection patch in a frame.

    Args:
        active_mask: (64, 64) boolean detection mask.
        patch_pa: (64, 64) position angles at patch centers.
        patch_rad: (64, 64) radial distances at patch centers.
        frame_tracks: DataFrame of RET observations in this frame.
        pa_raster: (256, 256) pixel-level PA raster (optional, for footprint mode).
        rad_raster: (256, 256) pixel-level radius raster (optional, for footprint mode).
        mode: 'patch_center' (initial standard) or 'patch_footprint' (sub-patch pixel extent).

    Returns:
        Dict mapping active patch coordinate (r, c) -> list of eligible track IDs.
    """
    eligibility: Dict[Tuple[int, int], List[int]] = {}
    if not active_mask.any() or frame_tracks.empty:
        # All active patches have zero eligible tracks
        act_r, act_c = np.where(active_mask)
        for r, c in zip(act_r, act_c):
            eligibility[(int(r), int(c))] = []
        return eligibility

    act_r, act_c = np.where(active_mask)

    if mode == "patch_center":
        pas = patch_pa[act_r, act_c]
        rads = patch_rad[act_r, act_c]

        # Evaluate each track
        track_elig = []
        for _, trk in frame_tracks.iterrows():
            tid = int(trk["track_id"])
            s = float(trk["pa_start_deg"])
            w = float(trk["pa_width_deg"])
            rm = float(trk["r_min_px"])
            rf = float(trk["r_front_px"])

            in_pa = is_angle_in_arc(pas, s, w)
            in_rad = (rads >= (rm - 1e-4)) & (rads <= (rf + 1e-4))
            track_elig.append((tid, in_pa & in_rad))

        for idx, (r, c) in enumerate(zip(act_r, act_c)):
            e_tids = [tid for tid, mask in track_elig if mask[idx]]
            eligibility[(int(r), int(c))] = e_tids

    elif mode == "patch_footprint":
        if pa_raster is None or rad_raster is None:
            raise ValueError("pa_raster and rad_raster required for patch_footprint mode")

        for r, c in zip(act_r, act_c):
            sub_pa = pa_raster[4*r:4*r+4, 4*c:4*c+4]
            sub_rad = rad_raster[4*r:4*r+4, 4*c:4*c+4]

            e_tids = []
            for _, trk in frame_tracks.iterrows():
                tid = int(trk["track_id"])
                s = float(trk["pa_start_deg"])
                w = float(trk["pa_width_deg"])
                rm = float(trk["r_min_px"])
                rf = float(trk["r_front_px"])

                in_pa = is_angle_in_arc(sub_pa, s, w)
                in_rad = (sub_rad >= (rm - 1e-4)) & (sub_rad <= (rf + 1e-4))
                if (in_pa & in_rad).any():
                    e_tids.append(tid)

            eligibility[(int(r), int(c))] = sorted(e_tids)
    else:
        raise ValueError(f"Unknown eligibility mode: {mode}")

    return eligibility


def arbitrate_patch_ownership(
    frame_idx: int,
    pair_index: int,
    timestamp: str,
    active_mask: np.ndarray,
    eligibility: Dict[Tuple[int, int], List[int]],
    frame_tracks: pd.DataFrame,
    patch_pa: np.ndarray,
    patch_rad: np.ndarray,
    prev_ownership: Optional[np.ndarray],
    config_mode: str = "O1",
    min_pa_width_deg: float = 8.0,
) -> Tuple[np.ndarray, List[ContestedPatchAuditRecord]]:
    """Assigns patch ownership for a frame under the specified configuration.

    Configurations:
    - 'O0': Direct assignment if len(eligible) == 1; contested remain unassigned (0).
    - 'O1': Direct assignment + A5b Hybrid arbitration (Temporal priority + PA-width normalized angular Voronoi).
    - 'O2': Direct assignment + Pure PA-width normalized angular Voronoi (Temporal priority disabled).

    Returns:
        (ownership_mask, list_of_audit_records)
    """
    ownership = np.zeros((64, 64), dtype=np.int32)
    audit_records: List[ContestedPatchAuditRecord] = []

    # Map track metadata for fast lookup
    track_meta: Dict[int, Dict[str, float]] = {}
    for _, trk in frame_tracks.iterrows():
        tid = int(trk["track_id"])
        cpa = float(trk["cpa_deg"])
        w = max(float(trk["pa_width_deg"]), min_pa_width_deg)
        track_meta[tid] = {"cpa": cpa, "width": w}

    # Precompute dilated previous ownership masks for temporal adjacency check if needed
    prev_masks: Dict[int, np.ndarray] = {}
    if prev_ownership is not None and config_mode == "O1":
        for tid in track_meta:
            m = (prev_ownership == tid)
            if m.any():
                prev_masks[tid] = m

    for (r, c), cand_tids in eligibility.items():
        ppa = float(patch_pa[r, c])
        prad = float(patch_rad[r, c])

        if len(cand_tids) == 0:
            # Zero eligible tracks: unassigned
            ownership[r, c] = 0

        elif len(cand_tids) == 1:
            # Single eligible track: direct assignment
            ownership[r, c] = cand_tids[0]

        else:
            # Contested patch: multiple eligible tracks
            if config_mode == "O0":
                # O0: Leave contested patches unassigned
                ownership[r, c] = 0
                audit_records.append(
                    ContestedPatchAuditRecord(
                        frame_idx=frame_idx,
                        pair_index=pair_index,
                        timestamp=timestamp,
                        patch_r=r,
                        patch_c=c,
                        patch_pa=ppa,
                        patch_rad=prad,
                        eligible_track_ids=cand_tids,
                        temporal_supporters=[],
                        individual_distances={tid: float(abs(circular_diff_deg(ppa, track_meta[tid]["cpa"])) / track_meta[tid]["width"]) for tid in cand_tids},
                        winner_track_id=0,
                        arbitration_reason="O0_DIRECT_ASSIGNMENT_UNCONTESTED_ONLY",
                        status="UNASSIGNED",
                    )
                )

            elif config_mode in ("O1", "O2"):
                # O1 / O2 arbitration
                # Compute individual normalized distances: d_i^*(p) = |circ_diff(ppa, cpa_i)| / w_i
                distances: Dict[int, float] = {}
                for tid in cand_tids:
                    diff = abs(circular_diff_deg(ppa, track_meta[tid]["cpa"]))
                    w = track_meta[tid]["width"]
                    distances[tid] = float(diff / w)

                winner_tid = 0
                reason = ""
                supporters: List[int] = []

                if config_mode == "O1" and prev_ownership is not None:
                    # Step 1: Check previous frame direct ownership support
                    direct_prev_owners = [tid for tid in cand_tids if prev_ownership[r, c] == tid]
                    if len(direct_prev_owners) == 1:
                        winner_tid = direct_prev_owners[0]
                        reason = "PREVIOUS_FRAME_DIRECT_OWNERSHIP"
                        supporters = direct_prev_owners
                    elif len(direct_prev_owners) == 0:
                        # Check 8-connected adjacency to previous frame ownership
                        adj_prev_owners = []
                        for tid in cand_tids:
                            if tid in prev_masks:
                                rm = max(0, r - 1)
                                rp = min(64, r + 2)
                                cm = max(0, c - 1)
                                cp = min(64, c + 2)
                                if prev_masks[tid][rm:rp, cm:cp].any():
                                    adj_prev_owners.append(tid)
                        if len(adj_prev_owners) == 1:
                            winner_tid = adj_prev_owners[0]
                            reason = "PREVIOUS_FRAME_ADJACENT_CONTINUITY"
                            supporters = adj_prev_owners

                # Step 2: If not resolved by temporal continuity, apply A5b PA-width Voronoi distance
                if winner_tid == 0:
                    sorted_tids = sorted(cand_tids, key=lambda tid: (distances[tid], tid))
                    best_tid = sorted_tids[0]
                    runner_up_tid = sorted_tids[1]

                    d_best = distances[best_tid]
                    d_runner = distances[runner_up_tid]

                    # Deterministic assignment by minimum normalized distance
                    winner_tid = best_tid
                    if abs(d_runner - d_best) < 1e-4:
                        reason = "A5B_VORONOI_TIE_BREAK_LOWER_TID"
                    else:
                        reason = "A5B_PA_WIDTH_NORMALIZED_CPA"

                ownership[r, c] = winner_tid
                audit_records.append(
                    ContestedPatchAuditRecord(
                        frame_idx=frame_idx,
                        pair_index=pair_index,
                        timestamp=timestamp,
                        patch_r=r,
                        patch_c=c,
                        patch_pa=ppa,
                        patch_rad=prad,
                        eligible_track_ids=cand_tids,
                        temporal_supporters=supporters,
                        individual_distances=distances,
                        winner_track_id=winner_tid,
                        arbitration_reason=reason,
                        status="RESOLVED" if winner_tid > 0 else "UNASSIGNED",
                    )
                )

    return ownership, audit_records


def run_patch_association_experiment(
    det_out: DetectionOutput,
    tracks_df: pd.DataFrame,
    config_mode: str = "O1",
    eligibility_mode: str = "patch_center",
    min_pa_width_deg: float = 8.0,
) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame, float]:
    """Runs patch association across full 63-frame sequence under specified configuration.

    Returns:
        (track_ownership_masks, frame_diagnostics_df, contested_audit_df, runtime_seconds)
    """
    start_t = time.perf_counter()
    n_frames = len(det_out.manifest_df)
    masks = np.zeros((n_frames, 64, 64), dtype=np.int32)

    patch_pa = det_out.geometry.patch_pa
    patch_rad = det_out.geometry.patch_rad
    pa_raster = getattr(det_out.geometry, "pa_raster", None)
    rad_raster = getattr(det_out.geometry, "radius_raster", None)

    all_audits: List[ContestedPatchAuditRecord] = []
    diag_rows: List[Dict[str, Any]] = []

    prev_ownership = None

    for f_idx in range(n_frames):
        p_row = det_out.manifest_df.iloc[f_idx]
        p_idx = int(p_row["pair_index"])
        ts_str = str(p_row["end_time"])

        act_m = det_out.patch_activation_grid4[f_idx]
        n_act = int(act_m.sum())

        f_tracks = tracks_df[tracks_df["frame_idx"] == f_idx].copy()

        # Step 1: Compute eligibility
        elig = compute_frame_patch_eligibility(
            active_mask=act_m,
            patch_pa=patch_pa,
            patch_rad=patch_rad,
            frame_tracks=f_tracks,
            pa_raster=pa_raster,
            rad_raster=rad_raster,
            mode=eligibility_mode,
        )

        # Count eligibility distribution
        n_zero = sum(1 for e in elig.values() if len(e) == 0)
        n_one = sum(1 for e in elig.values() if len(e) == 1)
        n_multi = sum(1 for e in elig.values() if len(e) > 1)

        # Step 2: Arbitrate ownership
        f_own, f_audits = arbitrate_patch_ownership(
            frame_idx=f_idx,
            pair_index=p_idx,
            timestamp=ts_str,
            active_mask=act_m,
            eligibility=elig,
            frame_tracks=f_tracks,
            patch_pa=patch_pa,
            patch_rad=patch_rad,
            prev_ownership=prev_ownership,
            config_mode=config_mode,
            min_pa_width_deg=min_pa_width_deg,
        )

        masks[f_idx] = f_own
        all_audits.extend(f_audits)

        n_assigned = int(np.count_nonzero(f_own))
        n_resolved = sum(1 for a in f_audits if a.winner_track_id > 0)
        n_unassigned_contested = sum(1 for a in f_audits if a.winner_track_id == 0)

        # Track changes from previous frame
        if prev_ownership is not None:
            both_owned = (prev_ownership > 0) & (f_own > 0)
            ownership_changes = int((prev_ownership[both_owned] != f_own[both_owned]).sum())
        else:
            ownership_changes = 0

        prev_ownership = f_own

        diag_rows.append({
            "frame_idx": f_idx,
            "pair_index": p_idx,
            "timestamp": ts_str,
            "active_detection_patches": n_act,
            "zero_eligible_patches": n_zero,
            "one_eligible_patches": n_one,
            "multi_eligible_patches": n_multi,
            "total_assigned_patches": n_assigned,
            "contested_resolved_patches": n_resolved,
            "contested_unassigned_patches": n_unassigned_contested,
            "ownership_changes_from_prev": ownership_changes,
            "active_ret_tracks_count": len(f_tracks),
            "active_ret_track_ids": str(f_tracks["track_id"].tolist()),
        })

    runtime = time.perf_counter() - start_t
    df_diag = pd.DataFrame(diag_rows)

    audit_data = []
    for a in all_audits:
        rec = {
            "frame_idx": a.frame_idx,
            "pair_index": a.pair_index,
            "timestamp": a.timestamp,
            "patch_r": a.patch_r,
            "patch_c": a.patch_c,
            "patch_pa": a.patch_pa,
            "patch_rad": a.patch_rad,
            "eligible_track_ids": str(a.eligible_track_ids),
            "temporal_supporters": str(a.temporal_supporters),
            "winner_track_id": a.winner_track_id,
            "arbitration_reason": a.arbitration_reason,
            "status": a.status,
        }
        for tid, d in a.individual_distances.items():
            rec[f"dist_track_{tid}"] = d
        audit_data.append(rec)
    df_audit = pd.DataFrame(audit_data)

    return masks, df_diag, df_audit, runtime


def build_adapted_tracking_output(
    det_out: DetectionOutput,
    tracks_df: pd.DataFrame,
    ownership_masks: np.ndarray,
    tracking_method: str = "RET-V2-Hybrid-A5b",
    birth_gate_px: float = 30.0,
) -> TrackingOutput:
    """Wraps RET-V2 state history and ownership masks into the canonical TrackingOutput schema."""
    man_df = det_out.manifest_df.reset_index(drop=True)
    pair_to_fidx = {int(r["pair_index"]): idx for idx, r in man_df.iterrows()}

    # Compute per-track birth metrics and PA extent
    obs_rows = []
    for _, trk in tracks_df.iterrows():
        p_idx = int(trk["frame_idx"]) + 1
        f_idx = pair_to_fidx.get(p_idx, int(trk["frame_idx"]))
        tid = int(trk["track_id"])

        obs_rows.append({
            "pair_index": p_idx,
            "timestamp": str(trk["timestamp"]),
            "track_id": tid,
            "state": "OBSERVED",
            "central_pa": float(trk["cpa_deg"]),
            "tracked_cpa": float(trk["cpa_deg"]),
            "pa_min": float(trk["pa_start_deg"]),
            "pa_max": float(trk["pa_end_deg"]),
            "radial_front": float(trk["r_front_px"]),
            "front_radius": float(trk["r_front_px"]),
            "r_min": float(trk["r_min_px"]),
            "birth_r_min_px": float(trk["r_min_px"]),
            "num_patches": int((ownership_masks[f_idx] == tid).sum()),
            "component_id": int(trk.get("candidate_id", tid)),
            "v_r_instant": float(trk.get("v_r_instant", 0.0)),
            "total_lobe_evidence": float(trk.get("total_lobe_evidence", 0.0)),
        })

    df_states = pd.DataFrame(obs_rows)

    # First observation birth radius per track
    first_rmin = df_states.groupby("track_id")["birth_r_min_px"].first().to_dict()
    df_states["birth_r_min_px"] = df_states["track_id"].map(first_rmin)
    df_states["is_solar_root_anchor"] = df_states["birth_r_min_px"] <= birth_gate_px

    raw_output = TrackingOutput(
        manifest_df=man_df,
        track_states_df=df_states,
        patch_component_labels=det_out.raw_component_labels,
        patch_activation_grid4=det_out.patch_activation_grid4,
        frame_cache=det_out.frame_cache,
        geometry=det_out.geometry,
        total_tracks=int(tracks_df["track_id"].nunique()),
        anchor_tracks=[tid for tid, rm in first_rmin.items() if rm <= birth_gate_px],
        track_ownership_masks=ownership_masks,
        tracking_method=tracking_method,
        dataset_metadata=det_out.dataset_metadata,
    )

    return adapt_tracking_output(raw_output, max_birth_radius_px=birth_gate_px)
