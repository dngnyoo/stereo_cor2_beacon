"""Optimized R1: sparse diagnostics and predicate-limited percentile.
Reference implementation remains v03.

A5b Ownership-Aware Signed Dynamic PA Patch Recovery Stage (R1).

Preserves R0 Signed Dynamic PA geometry, local median/MAD normalization,
P04 95th-percentile scoring, T24_p04 thresholding, signed global Z-score
verification, and 8-connected propagation while enforcing:
1. Immutable original A5b ownership protection (both admitted and non-admitted).
2. Pre-propagation exclusion of foreign-owned original patches.
3. Simultaneous frame-level proposals across eligible admitted Tracks.
4. Joint A5b PA-width-normalized circular CPA distance allocation for contested patches.
5. Post-allocation 8-connected seed connectivity verification without reassignment.
6. Finalized-mask-only dynamic PA history updates and shared ownership map.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import binary_propagation
from cme_pipeline.core.sparse_masks import SparseFrameMask

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.context import PipelineContext
from cme_pipeline.core.stage import PipelineStage, RecoveryOutput, TrackingOutput
from cme_pipeline.utils.geometry import circular_diff_deg, minimal_circular_enclosing_arc
from cme_pipeline.utils.io import compute_dict_hash

STRUCT_8 = np.ones((3, 3), dtype=bool)


@dataclass
class A5bOwnershipRecoveryResult:
    """Track-resolved and union outputs of A5b ownership-aware Recovery."""

    union_mask: np.ndarray
    shared_ownership_masks: np.ndarray
    track_final_masks: Dict[int, np.ndarray]
    track_provisional_masks: Dict[int, np.ndarray]
    track_allocated_masks: Dict[int, np.ndarray]
    track_removed_conn_masks: Dict[int, np.ndarray]
    track_roi_masks: Dict[int, np.ndarray]
    dynamic_patch_history: Dict[int, Dict[str, Any]]
    track_frame_records: List[Dict[str, Any]]
    contested_records: List[Dict[str, Any]]
    profile_seconds: Dict[str, float]


def _resolve_a5b_track_state(
    tid: int,
    p_idx: int,
    s_row: pd.Series,
    all_obs_states: pd.DataFrame,
    pair_to_fidx: Dict[int, int],
    track_ownership_all: np.ndarray,
    patch_pa: np.ndarray,
    min_pa_width_deg: float,
) -> Tuple[float, float, float, bool]:
    """Resolve Step-3 causal A5b tracked_cpa and previous observed PA width."""
    prev_obs = all_obs_states[
        (all_obs_states["track_id"] == tid) & (all_obs_states["pair_index"] < p_idx)
    ].sort_values("pair_index")

    if len(prev_obs) > 0:
        last_row = prev_obs.iloc[-1]
        last_p = int(last_row["pair_index"])
        last_f = pair_to_fidx[last_p]
        tracked_cpa = float(last_row["tracked_cpa"])
        prev_mask = track_ownership_all[last_f] == tid
        if prev_mask.sum() > 0:
            arc = minimal_circular_enclosing_arc(patch_pa[prev_mask], margin_deg=0.0)
            prev_width = float(arc["arc_span"])
            eff_width = max(prev_width, float(min_pa_width_deg))
            return tracked_cpa, prev_width, eff_width, False
        return tracked_cpa, 0.0, float(min_pa_width_deg), True

    # First observation of this Track: no previous observed mask; use min_pa_width_deg fallback.
    return float(s_row["tracked_cpa"]), 0.0, float(min_pa_width_deg), True


def _compute_radial_gate(
    tid: int,
    p_idx: int,
    s_row: pd.Series,
    sub_states: pd.DataFrame,
    occulter_inner_radius_px: float,
    radial_window_px: float,
) -> Tuple[float, float]:
    """Compute canonical Option B radial gate [r_gate_min, r_gate_max]."""
    rf_col = "radial_front" if "radial_front" in s_row else "front_radius"
    curr_rf = float(s_row[rf_col])
    prev_s = sub_states[
        (sub_states["track_id"] == tid) & (sub_states["pair_index"] < p_idx)
    ].sort_values("pair_index")

    if len(prev_s) >= 2:
        p1 = prev_s.iloc[-1]
        p0 = prev_s.iloc[-2]
        dt_obs = float(p1["pair_index"] - p0["pair_index"]) * 0.5
        v_obs = (float(p1[rf_col]) - float(p0[rf_col])) / max(dt_obs, 0.1)
        dt_curr = float(p_idx - p1["pair_index"]) * 0.5
        exp_rf = float(p1[rf_col]) + max(0.0, v_obs) * dt_curr
    elif len(prev_s) == 1:
        exp_rf = float(prev_s.iloc[-1][rf_col])
    else:
        exp_rf = curr_rf

    return float(occulter_inner_radius_px), float(exp_rf + radial_window_px)


def run_optimized_a5b_ownership_recovery_for_tracks(
    df_states: pd.DataFrame,
    patch_labels_all: np.ndarray,
    grid4_all: np.ndarray,
    frame_cache: List[Dict[str, Any]],
    pa_raster: np.ndarray,
    radius_raster: np.ndarray,
    patch_pa: np.ndarray,
    patch_rad: np.ndarray,
    target_track_ids: Sequence[int],
    occulter_inner_radius_px: float = 16.326,
    radial_window_px: float = 13.35,
    pa_margin_deg: float = 5.0,
    min_pa_width_deg: float = 8.0,
    track_ownership_all: Optional[np.ndarray] = None,
    track_order: Optional[Sequence[int]] = None,
) -> A5bOwnershipRecoveryResult:
    """Execute R1 A5b ownership-aware Signed Dynamic PA Patch Recovery."""
    if track_ownership_all is None:
        raise ValueError("A5b ownership-aware Recovery requires track_ownership_all")

    started = perf_counter()
    profile = dict(history_index=0.0, frame_common=0.0, local_background=0.0, local_p95=0.0, propagation=0.0, allocation=0.0, finalize=0.0)
    n_pairs = len(frame_cache)
    target_tids = sorted({int(t) for t in target_track_ids})
    union_mask = np.zeros((n_pairs, 64, 64), dtype=bool)
    shared_ownership_masks = np.zeros((n_pairs, 64, 64), dtype=np.int32)

    track_final_masks = {tid: SparseFrameMask((n_pairs, 64, 64)) for tid in target_tids}
    track_provisional_masks = {tid: SparseFrameMask((n_pairs, 64, 64)) for tid in target_tids}
    track_allocated_masks = {tid: SparseFrameMask((n_pairs, 64, 64)) for tid in target_tids}
    track_removed_conn_masks = {tid: SparseFrameMask((n_pairs, 64, 64)) for tid in target_tids}
    track_roi_masks = {tid: SparseFrameMask((n_pairs, 64, 64)) for tid in target_tids}

    dynamic_patch_history: Dict[int, Dict[str, Any]] = {}
    track_frame_records: List[Dict[str, Any]] = []
    contested_records: List[Dict[str, Any]] = []

    sub_states = df_states[
        df_states["track_id"].isin(target_tids) & (df_states["state"] == "OBSERVED")
    ].copy()
    all_obs_states = df_states[df_states["state"] == "OBSERVED"].copy()
    pair_to_fidx = {int(fc["pair_idx"]): idx for idx, fc in enumerate(frame_cache)}

    tick = perf_counter()
    # Preserve the reference helper sort and strict previous-pair semantics.
    by_track = {int(t): g for t, g in all_obs_states.groupby("track_id", sort=False)}
    by_pair = {int(p): g for p, g in sub_states.groupby("pair_index", sort=False)}
    empty = sub_states.iloc[:0]
    profile["history_index"] = perf_counter() - tick

    for f_idx, fc in enumerate(frame_cache):
        p_idx = int(fc["pair_idx"])
        usable = fc["usable"]
        smoothed = fc["smoothed"]
        frac_val = fc["frac_val"]
        t24_p04 = float(fc["r_th"]["T24_p04"])

        cur_states = by_pair.get(p_idx, empty)
        cur_own = track_ownership_all[f_idx]

        avail_tids = [int(t) for t in sorted(cur_states["track_id"].unique())]
        if track_order is not None:
            order_pos = {int(t): idx for idx, t in enumerate(track_order)}
            avail_tids = sorted(avail_tids, key=lambda t: (order_pos.get(t, 10**9), t))

        frame_seed: Dict[int, np.ndarray] = {}
        frame_provisional: Dict[int, np.ndarray] = {}
        frame_meta: Dict[int, Dict[str, Any]] = {}

        if not avail_tids:
            continue
        tick = perf_counter()
        z_glob_blocks = fc["z_global"].reshape(64, 4, 64, 4).transpose(0, 2, 1, 3)
        with np.errstate(all="ignore"):
            p_glob_mean = np.nanmean(z_glob_blocks.reshape(64, 64, 16), axis=2)
        profile["frame_common"] += perf_counter() - tick

        # Step 1-3: Simultaneous independent proposals with pre-propagation foreign exclusion
        for tid in avail_tids:
            s_row = cur_states[cur_states["track_id"] == tid].iloc[0]
            seed_patches = cur_own == tid
            if seed_patches.sum() == 0:
                continue

            tick = perf_counter()
            if tid in dynamic_patch_history:
                prev_info = dynamic_patch_history[tid]
                pa_s = (float(prev_info["pa_min"]) - pa_margin_deg) % 360.0
                pa_e = (float(prev_info["pa_max"]) + pa_margin_deg) % 360.0
            else:
                pa_s = (float(s_row["pa_min"]) - pa_margin_deg) % 360.0
                pa_e = (float(s_row["pa_max"]) + pa_margin_deg) % 360.0

            span = (pa_e - pa_s) % 360.0
            if span <= 0.0:
                span = 360.0
            c_pa = (pa_s + span / 2.0) % 360.0

            sec_mask = (np.abs(circular_diff_deg(pa_raster, c_pa)) <= (span / 2.0)) & usable
            sec_vals = smoothed[sec_mask & np.isfinite(smoothed)]
            if len(sec_vals) > 1:
                l_med = float(np.median(sec_vals))
                l_mad = float(np.median(np.abs(sec_vals - l_med)))
                l_rob = float(1.4826 * l_mad) if l_mad > 0 else float(np.std(sec_vals, ddof=1))
            else:
                l_med, l_rob = 0.0, 1.0

            z_local = np.zeros_like(smoothed)
            z_local[sec_mask] = (smoothed[sec_mask] - l_med) / max(l_rob, 1e-4)

            r_gate_min, r_gate_max = _compute_radial_gate(
                tid, p_idx, s_row, by_track[tid], occulter_inner_radius_px, radial_window_px
            )
            p_in_gate = (
                (patch_rad >= r_gate_min)
                & (patch_rad <= r_gate_max)
                & (np.abs(circular_diff_deg(patch_pa, c_pa)) <= (span / 2.0))
            )

            profile["local_background"] += perf_counter() - tick
            tick = perf_counter()
            # Only patches able to pass every other original predicate need P95.
            # Keep original numpy percentile interpolation, dtype and NaN semantics.
            foreign_owned = (cur_own > 0) & (cur_own != tid)
            eligible = p_in_gate & (frac_val >= 0.5) & (p_glob_mean > 0.0) & (~foreign_owned)
            cand_prop = np.zeros((64, 64), dtype=bool)
            if eligible.any():
                z_loc_blocks = (
                    np.where(usable, np.abs(z_local), np.nan)
                    .reshape(64, 4, 64, 4).transpose(0, 2, 1, 3)
                    .reshape(64, 64, 16)
                )
                with np.errstate(all="ignore"):
                    cand_prop[eligible] = np.nanpercentile(z_loc_blocks[eligible], 95.0, axis=1) > t24_p04
            profile["local_p95"] += perf_counter() - tick
            tick = perf_counter()
            prov_track = binary_propagation(
                seed_patches, mask=cand_prop | seed_patches, structure=STRUCT_8
            )

            profile["propagation"] += perf_counter() - tick
            tick = perf_counter()
            frame_seed[tid] = seed_patches
            frame_provisional[tid] = prov_track
            track_provisional_masks[tid][f_idx] = prov_track
            track_roi_masks[tid][f_idx] = p_in_gate

            tracked_cpa_used, prev_w, eff_w, fb_used = _resolve_a5b_track_state(
                tid=tid,
                p_idx=p_idx,
                s_row=s_row,
                all_obs_states=by_track[tid],
                pair_to_fidx=pair_to_fidx,
                track_ownership_all=track_ownership_all,
                patch_pa=patch_pa,
                min_pa_width_deg=min_pa_width_deg,
            )
            frame_meta[tid] = {
                "r_gate_min": r_gate_min,
                "r_gate_max": r_gate_max,
                "bg_pa_s": pa_s,
                "bg_pa_e": pa_e,
                "bg_c_pa": c_pa,
                "bg_span": span,
                "tracked_cpa_used": tracked_cpa_used,
                "prev_obs_pa_width": prev_w,
                "effective_pa_width": eff_w,
                "width_fallback_used": fb_used,
            }

                profile["history_index"] += perf_counter() - tick

        active_tids_f = sorted(frame_provisional.keys())
        if not active_tids_f:
            continue

        # Step 4-5: Joint A5b competitive allocation for contested patches
        tick = perf_counter()
        frame_allocated: Dict[int, np.ndarray] = {}
        claim_counts = np.zeros((64, 64), dtype=np.int32)
        for tid in active_tids_f:
            claim_counts += frame_provisional[tid].astype(np.int32)

        for tid in active_tids_f:
            frame_allocated[tid] = frame_provisional[tid] & (claim_counts == 1)

        for r, c in zip(*np.nonzero(claim_counts >= 2)):
            orig_owner = int(cur_own[r, c])
            if orig_owner != 0:
                raise AssertionError(
                    f"Frame {p_idx}: originally owned patch ({r},{c}, owner={orig_owner}) "
                    "had multiple Recovery claimants"
                )
            claimants = [tid for tid in active_tids_f if frame_provisional[tid][r, c]]
            ppa = float(patch_pa[r, c])
            dists = {
                tid: abs(float(circular_diff_deg(ppa, frame_meta[tid]["tracked_cpa_used"])))
                / frame_meta[tid]["effective_pa_width"]
                for tid in claimants
            }
            winner_tid = min(claimants, key=lambda tid: (dists[tid], tid))
            frame_allocated[winner_tid][r, c] = True
            contested_records.append({
                "f_idx": f_idx,
                "pair_index": p_idx,
                "row": int(r),
                "col": int(c),
                "patch_pa": ppa,
                "patch_rad": float(patch_rad[r, c]),
                "orig_owner": orig_owner,
                "claimant_track_ids": ",".join(str(t) for t in sorted(claimants)),
                "n_claimants": len(claimants),
                "winner_track_id": int(winner_tid),
                "winner_norm_dist": float(dists[winner_tid]),
            })

        profile["allocation"] += perf_counter() - tick
        tick = perf_counter()
        # Step 6-7: Post-allocation 8-connectivity verification & finalized history update
        for tid in active_tids_f:
            alloc = frame_allocated[tid]
            seeds = frame_seed[tid]
            verified = binary_propagation(seeds, mask=alloc | seeds, structure=STRUCT_8)
            removed = alloc & (~verified)

            track_allocated_masks[tid][f_idx] = alloc
            track_removed_conn_masks[tid][f_idx] = removed
            track_final_masks[tid][f_idx] = verified
            union_mask[f_idx] |= verified

            existing = shared_ownership_masks[f_idx][verified]
            if np.any(existing != 0):
                raise AssertionError(
                    f"Frame {p_idx}: duplicate final Recovery ownership for track {tid}"
                )
            shared_ownership_masks[f_idx][verified] = tid

            rec_sup = np.kron(verified, np.ones((4, 4), bool)) & usable
            if rec_sup.sum() > 0:
                y_pts, x_pts = np.nonzero(rec_sup)
                pas = pa_raster[y_pts, x_pts]
                arc = minimal_circular_enclosing_arc(pas, margin_deg=0.0)
                dynamic_patch_history[tid] = {
                    "pa_min": float(arc["arc_start"]),
                    "pa_max": float(arc["arc_end"]),
                    "c_pa": float(arc["arc_center"]),
                    "span": float(arc["arc_span"]),
                }

            fm = frame_meta[tid]
            track_frame_records.append({
                "f_idx": f_idx,
                "pair_index": p_idx,
                "track_id": tid,
                **fm,
                "n_seed": int(seeds.sum()),
                "n_roi": int(track_roi_masks[tid][f_idx].sum()),
                "n_provisional": int(frame_provisional[tid].sum()),
                "n_allocated": int(alloc.sum()),
                "n_removed_conn": int(removed.sum()),
                "n_final": int(verified.sum()),
            })

        profile["finalize"] += perf_counter() - tick

    profile["total"] = perf_counter() - started
    return A5bOwnershipRecoveryResult(
        union_mask=union_mask,
        shared_ownership_masks=shared_ownership_masks,
        track_final_masks=track_final_masks,
        track_provisional_masks=track_provisional_masks,
        track_allocated_masks=track_allocated_masks,
        track_removed_conn_masks=track_removed_conn_masks,
        track_roi_masks=track_roi_masks,
        dynamic_patch_history=dynamic_patch_history,
        track_frame_records=track_frame_records,
        contested_records=contested_records,
        profile_seconds=profile,
    )


def resolve_effective_min_pa_width_deg(
    tracking_output: TrackingOutput, config: PipelineConfig
) -> float:
    """Resolve effective A5b minimum PA width parameter without silent mismatch."""
    rec_val = getattr(config.recovery, "min_pa_width_deg", None)
    if rec_val is not None:
        return float(rec_val)
    tr_params = getattr(tracking_output, "tracking_parameters", None) or {}
    if "min_pa_width_deg" in tr_params:
        return float(tr_params["min_pa_width_deg"])
    return float(getattr(config.tracking, "min_pa_width_deg", 8.0))


class OptimizedA5bOwnershipPARecoveryRunner:
    """Picklable R1 A5b ownership-aware Recovery operator."""

    def __init__(self, tracking_output: TrackingOutput, config: PipelineConfig):
        self.track_states_df = tracking_output.track_states_df
        self.patch_component_labels = tracking_output.patch_component_labels
        self.track_ownership_masks = getattr(tracking_output, "track_ownership_masks", None)
        if self.track_ownership_masks is None:
            self.track_ownership_masks = getattr(tracking_output, "ownership_masks", None)
        self.patch_activation_grid4 = tracking_output.patch_activation_grid4
        self.frame_cache = tracking_output.frame_cache
        self.geometry = tracking_output.geometry
        self.config = config
        self.min_pa_width_deg = resolve_effective_min_pa_width_deg(tracking_output, config)

    def run_with_details(self, target_tids: Sequence[int]) -> A5bOwnershipRecoveryResult:
        return run_optimized_a5b_ownership_recovery_for_tracks(
            df_states=self.track_states_df,
            patch_labels_all=self.patch_component_labels,
            grid4_all=self.patch_activation_grid4,
            frame_cache=self.frame_cache,
            pa_raster=self.geometry.pa_raster,
            radius_raster=self.geometry.radius_raster,
            patch_pa=self.geometry.patch_pa,
            patch_rad=self.geometry.patch_rad,
            target_track_ids=target_tids,
            occulter_inner_radius_px=self.geometry.occulter_inner_radius_px,
            radial_window_px=self.config.recovery.radial_window_px,
            pa_margin_deg=self.config.recovery.pa_margin_deg,
            min_pa_width_deg=self.min_pa_width_deg,
            track_ownership_all=self.track_ownership_masks,
        )

    def __call__(self, target_tids: List[int]) -> np.ndarray:
        return self.run_with_details(target_tids).union_mask


class OptimizedA5bOwnershipPARecoveryStage(PipelineStage):
    """Executes R1 A5b Ownership-Aware Signed Dynamic PA Patch Recovery."""

    name: str = "recovery"
    version: str = "1.0.0"

    def compute_fingerprint(
        self, inputs: TrackingOutput, config: PipelineConfig, context: PipelineContext
    ) -> str:
        desc = {
            "stage": self.name,
            "version": self.version,
            "method": config.recovery.method,
            "radial_window_px": config.recovery.radial_window_px,
            "pa_margin_deg": config.recovery.pa_margin_deg,
            "gaussian_sigma": config.recovery.gaussian_sigma,
            "min_pa_width_deg": resolve_effective_min_pa_width_deg(inputs, config),
            "upstream_manifest_len": len(inputs.manifest_df),
            "upstream_tracking_method": getattr(inputs, "tracking_method", None),
            "upstream_total_tracks": inputs.total_tracks,
        }
        return compute_dict_hash(desc)

    def run(
        self, inputs: TrackingOutput, config: PipelineConfig, context: PipelineContext
    ) -> RecoveryOutput:
        context.info("Running OptimizedA5bOwnershipPARecoveryStage (signed_dynamic_pa_a5b_ownership)...")
        runner = OptimizedA5bOwnershipPARecoveryRunner(inputs, config)
        context.info(
            f"OptimizedA5bOwnershipPARecoveryStage initialized runner (min_pa_width_deg={runner.min_pa_width_deg})."
        )
        return RecoveryOutput(
            tracking_output=inputs,
            recovery_func=runner,
            target_track_ids=None,
            recovered_patch_masks=None,
            total_recovered_patches=0,
        )
