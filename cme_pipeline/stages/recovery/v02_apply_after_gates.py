"""Execute Signed PA Recovery only after the Family Gates have admitted tracks.

Input/output is SizeGateOutput to preserve existing segmentation contracts.
Pure SizeGateStage never invokes this module.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from cme_pipeline.core.stage import PipelineStage, SizeGateOutput
from cme_pipeline.stages.recovery.v01_signed_pa_recovery import DynamicPARecoveryRunner
from cme_pipeline.stages.recovery.v03_a5b_ownership_recovery import (
    A5bOwnershipPARecoveryRunner,
    resolve_effective_min_pa_width_deg,
)
from cme_pipeline.utils.io import compute_dict_hash


class ApplyRecoveryAfterGatesStage(PipelineStage):
    name = "recovery_apply"
    version = "1.1.0"

    def compute_fingerprint(self, inputs, config, context):
        if not isinstance(inputs, SizeGateOutput):
            raise TypeError("Recovery application requires a completed SizeGateOutput")
        desc = {
            "stage": self.name,
            "version": "1.0.0" if config.recovery.method == "signed_dynamic_pa" else self.version,
            "method": config.recovery.method,
            "radial_window_px": config.recovery.radial_window_px,
            "pa_margin_deg": config.recovery.pa_margin_deg,
            "gaussian_sigma": config.recovery.gaussian_sigma,
            "admitted_family_ids": sorted(inputs.admitted_family_ids),
            "admitted_track_ids": sorted(inputs.admitted_track_ids),
            "upstream_size_gate_threshold": inputs.min_detected_patches,
        }
        if config.recovery.method == "signed_dynamic_pa_a5b_ownership":
            tracking = inputs.birth_gate_output.association_output.tracking_output
            desc["min_pa_width_deg"] = resolve_effective_min_pa_width_deg(tracking, config)
        return compute_dict_hash(desc)

    def run(self, inputs: SizeGateOutput, config, context) -> SizeGateOutput:
        if not isinstance(inputs, SizeGateOutput):
            raise TypeError("Recovery application requires a completed SizeGateOutput")
        context.info("Running Recovery independently AFTER Family Size/Persistence Gates...")
        assoc = inputs.birth_gate_output.association_output
        tracking = assoc.tracking_output
        existing = assoc.recovery_output
        runner = (existing.recovery_func if existing is not None and
                  existing.recovery_func is not None else None)
        if runner is None:
            if config.recovery.method == "signed_dynamic_pa_a5b_ownership":
                runner = A5bOwnershipPARecoveryRunner(tracking, config)
            elif config.recovery.method == "signed_dynamic_pa":
                runner = DynamicPARecoveryRunner(tracking, config)
            else:
                raise ValueError(f"Unsupported recovery method: {config.recovery.method!r}")

        n_frames = len(tracking.manifest_df)
        stage_dir = context.stages_dir / self.name
        stage_dir.mkdir(parents=True, exist_ok=True)

        if isinstance(runner, A5bOwnershipPARecoveryRunner):
            # R1 global Track-level execution first; derive all Family masks from shared ownership map.
            if inputs.admitted_track_ids:
                res = runner.run_with_details(inputs.admitted_track_ids)
                union = res.union_mask
                shared_own = res.shared_ownership_masks
                track_final = res.track_final_masks
                contested_records = res.contested_records
                track_frame_records = res.track_frame_records
                pruned_conn = sum(int(m.sum()) for m in res.track_removed_conn_masks.values())
            else:
                union = np.zeros((n_frames, 64, 64), dtype=bool)
                shared_own = np.zeros((n_frames, 64, 64), dtype=np.int32)
                track_final = {}
                contested_records = []
                track_frame_records = []
                pruned_conn = 0

            if union.shape != (n_frames, 64, 64) or shared_own.shape != (n_frames, 64, 64):
                raise ValueError("Recovery mask and ownership map must have shape (N,64,64)")

            families = {}
            for fid in inputs.admitted_family_ids:
                members = [int(tid) for tid in assoc.family_members[fid]
                           if int(tid) in inputs.admitted_track_ids]
                rec = np.isin(shared_own, members) if members else np.zeros_like(union)
                if rec.shape != union.shape:
                    raise ValueError(f"Invalid Family recovery shape for {fid}")
                families["rec_" + fid] = rec

            np.save(stage_dir / "recovered_patch_masks.npy", union)
            np.save(stage_dir / "recovered_track_ownership_masks.npy", shared_own)
            np.savez_compressed(stage_dir / "family_recovered_patch_masks.npz", **families)
            np.savez_compressed(
                stage_dir / "track_recovered_patch_masks.npz",
                **{f"T{int(tid):02d}": m for tid, m in sorted(track_final.items())},
            )
            pd.DataFrame(contested_records).to_csv(
                stage_dir / "recovery_contested_patches.csv", index=False
            )
            pd.DataFrame(track_frame_records).to_csv(
                stage_dir / "recovery_track_frame_diagnostics.csv", index=False
            )

            # Historical paths retained for downstream consumers.
            np.save(context.arrays_dir / "recovered_patch_masks_pipeline_b_full_day.npy", union)
            np.save(context.arrays_dir / "recovered_track_ownership_masks.npy", shared_own)
            np.savez_compressed(context.arrays_dir / "family_recovered_patch_masks.npz", **families)

            total = int(union.sum())
            diag = {
                "method": "signed_dynamic_pa_a5b_ownership",
                "min_pa_width_deg": float(runner.min_pa_width_deg),
                "contested_provisional_patches": int(len(contested_records)),
                "connectivity_pruned_patches": int(pruned_conn),
                "total_roi_area_patches": int(sum(int(r["n_roi"]) for r in track_frame_records)),
            }
            context.info(
                f"R1 Ownership-aware Recovery applied: {total} cumulative patches "
                f"(contested={diag['contested_provisional_patches']}, pruned_conn={pruned_conn})."
            )
            return replace(
                inputs,
                recovered_patch_masks=union,
                family_recovered_patch_masks=families,
                total_recovered_patches=total,
                recovered_track_ownership_masks=shared_own,
                recovered_track_masks=track_final,
                recovery_diagnostics=diag,
            )

        # Canonical R0 execution path (unchanged for backward compatibility & existing tests)
        if inputs.admitted_track_ids:
            union = runner(inputs.admitted_track_ids)
        else:
            union = np.zeros((n_frames, 64, 64), dtype=bool)
        if union.shape != (n_frames, 64, 64):
            raise ValueError("Recovery mask must have shape (N,64,64)")

        families = {}
        for fid in inputs.admitted_family_ids:
            members = [tid for tid in assoc.family_members[fid]
                       if tid in inputs.admitted_track_ids]
            rec = runner(members) if members else np.zeros_like(union)
            if rec.shape != union.shape:
                raise ValueError(f"Invalid Family recovery shape for {fid}")
            families["rec_" + fid] = rec

        np.save(stage_dir / "recovered_patch_masks.npy", union)
        np.savez_compressed(stage_dir / "family_recovered_patch_masks.npz", **families)

        # Historical paths retained for downstream consumers.
        np.save(context.arrays_dir / "recovered_patch_masks_pipeline_b_full_day.npy", union)
        np.savez_compressed(context.arrays_dir / "family_recovered_patch_masks.npz", **families)
        total = int(union.sum())
        context.info(f"Recovery applied: {total} cumulative patches across admitted tracks.")
        return replace(
            inputs, recovered_patch_masks=union,
            family_recovered_patch_masks=families,
            total_recovered_patches=total,
        )
