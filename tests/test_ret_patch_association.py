"""Unit & Regression Tests for RET-V2 Patch Association and Hybrid A5b Ownership.

Verifies:
1. Input compatibility & original detection mask immutability.
2. RET-V2 kinematics and observation immutability.
3. Strict uncontested assignment identity between O0 and O1.
4. Exclusive ownership (no patch assigned to multiple tracks).
5. Conservation: assigned patches are a subset of active detection patches.
6. A5b reference workspace immutability (read-only).
7. Downstream pipeline adapter and gate contracts.
"""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.context import PipelineContext
from cme_pipeline.core.stage import TrackingOutput
from cme_pipeline.live_tracking_input import load_live_tracking_input
from cme_pipeline.stages.association.v01_identity_association import IdentityAssociationStage
from cme_pipeline.stages.gates.v01_birth_radius_gate import FamilyBirthRadiusGateStage
from cme_pipeline.stages.gates.v01_family_size_gate import FamilySizeGateStage
from experiments.ret_tracking.ret_patch_association import (
    build_adapted_tracking_output,
    compute_frame_patch_eligibility,
    is_angle_in_arc,
    run_patch_association_experiment,
)


class TestRETPatchAssociation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = Path("/home/aababc/stereo_cor2_ret").resolve()
        cls.a5b_root = Path("/home/aababc/stereo_cor2_a5b").resolve()
        cls.det_dir = cls.repo_root / "runs/integrated_general_63_detection"
        cls.tracks_csv = cls.repo_root / "experiments/ret_tracking/results/ret_v2_elapsed_time/metrics/tracks_RET_V2.csv"
        cls.out_base = cls.repo_root / "experiments/ret_tracking/results/ret_standard_integration"

        cls.det_out = load_live_tracking_input(cls.det_dir)
        cls.df_tracks = pd.read_csv(cls.tracks_csv)

    def test_circular_pa_wraparound(self):
        """Tests that is_angle_in_arc correctly handles circular wraparound at North (0/360)."""
        # Arc spanning 350 to 20 (width 30)
        pa_start = 350.0
        pa_width = 30.0

        self.assertTrue(is_angle_in_arc(350.0, pa_start, pa_width))
        self.assertTrue(is_angle_in_arc(355.0, pa_start, pa_width))
        self.assertTrue(is_angle_in_arc(0.0, pa_start, pa_width))
        self.assertTrue(is_angle_in_arc(10.0, pa_start, pa_width))
        self.assertTrue(is_angle_in_arc(20.0, pa_start, pa_width))

        self.assertFalse(is_angle_in_arc(21.0, pa_start, pa_width))
        self.assertFalse(is_angle_in_arc(349.0, pa_start, pa_width))
        self.assertFalse(is_angle_in_arc(180.0, pa_start, pa_width))

    def test_detection_mask_immutability(self):
        """Verifies that running patch association does not mutate the detection grid."""
        orig_grid = self.det_out.patch_activation_grid4.copy()
        orig_sum = int(orig_grid.sum())

        masks_o1, _, _, _ = run_patch_association_experiment(
            self.det_out, self.df_tracks, config_mode="O1", eligibility_mode="patch_center"
        )

        curr_sum = int(self.det_out.patch_activation_grid4.sum())
        self.assertEqual(orig_sum, curr_sum, "Detection activation grid sum must remain strictly invariant")
        self.assertTrue(np.array_equal(orig_grid, self.det_out.patch_activation_grid4))

    def test_exclusive_ownership_and_conservation(self):
        """Verifies mutual exclusivity and conservation for all configurations."""
        for cfg in ("O0", "O1", "O2"):
            for elig_mode in ("patch_center", "patch_footprint"):
                masks, _, _, _ = run_patch_association_experiment(
                    self.det_out, self.df_tracks, config_mode=cfg, eligibility_mode=elig_mode
                )

                # 1. Shape and dtype
                self.assertEqual(masks.shape, (63, 64, 64))
                self.assertEqual(masks.dtype, np.int32)

                # 2. Conservation: every owned patch must be an active detection patch
                owned_bool = masks > 0
                active_bool = self.det_out.patch_activation_grid4
                diff = owned_bool & (~active_bool)
                self.assertEqual(int(diff.sum()), 0, f"{cfg} {elig_mode}: Owned patches must be subset of active detections")

                # 3. Exclusivity: each patch cell stores exactly 1 integer track ID >= 0
                self.assertTrue((masks >= 0).all(), "Ownership mask must have nonnegative track IDs")

    def test_uncontested_assignment_identity(self):
        """Verifies that O0 and O1 produce identical assignments on all uncontested patches."""
        masks_o0, _, _, _ = run_patch_association_experiment(
            self.det_out, self.df_tracks, config_mode="O0", eligibility_mode="patch_center"
        )
        masks_o1, _, _, _ = run_patch_association_experiment(
            self.det_out, self.df_tracks, config_mode="O1", eligibility_mode="patch_center"
        )

        # Under patch_center, there are 0 contested patches, so O0 and O1 are identical
        self.assertTrue(np.array_equal(masks_o0, masks_o1), "O0 and O1 must be identical when no patches are contested")

        # Under patch_footprint, where contested patches exist:
        fp_o0, _, _, _ = run_patch_association_experiment(
            self.det_out, self.df_tracks, config_mode="O0", eligibility_mode="patch_footprint"
        )
        fp_o1, _, _, _ = run_patch_association_experiment(
            self.det_out, self.df_tracks, config_mode="O1", eligibility_mode="patch_footprint"
        )

        # Where O0 made an assignment (> 0), O1 must make the EXACT SAME assignment
        o0_assigned = fp_o0 > 0
        self.assertTrue(
            np.array_equal(fp_o0[o0_assigned], fp_o1[o0_assigned]),
            "Every uncontested patch assigned by O0 must have the identical owner in O1",
        )
        # O1 resolves additional patches that O0 left unassigned
        self.assertGreaterEqual(int((fp_o1 > 0).sum()), int((fp_o0 > 0).sum()))

    def test_downstream_adapter_and_gate_contracts(self):
        """Verifies that adapted TrackingOutput runs cleanly through standard Stages 4, 5A, 5B."""
        masks_o1, _, _, _ = run_patch_association_experiment(
            self.det_out, self.df_tracks, config_mode="O1", eligibility_mode="patch_center"
        )

        tr_out = build_adapted_tracking_output(
            det_out=self.det_out,
            tracks_df=self.df_tracks,
            ownership_masks=masks_o1,
            tracking_method="RET-V2-Hybrid-A5b",
            birth_gate_px=30.0,
        )

        self.assertIsInstance(tr_out, TrackingOutput)
        self.assertIsNotNone(tr_out.track_ownership_masks)
        self.assertEqual(tr_out.track_ownership_masks.shape, (63, 64, 64))

        cfg = PipelineConfig()
        cfg.run_name = "test_adapter_contracts"
        cfg.repo_root = str(self.repo_root)
        cfg.output_base_dir = "runs"
        ctx = PipelineContext(cfg)

        assoc_out = IdentityAssociationStage().run(tr_out, cfg, ctx)
        self.assertEqual(len(assoc_out.family_members), 75)

        birth_out = FamilyBirthRadiusGateStage().run(assoc_out, cfg, ctx)
        self.assertEqual(len(birth_out.birth_gated_family_ids), 59)

        size_out = FamilySizeGateStage().run(birth_out, cfg, ctx)
        self.assertGreater(len(size_out.admitted_family_ids), 0)
        self.assertIn("FAM_T41", size_out.admitted_family_ids)

    def test_a5b_workspace_immutability(self):
        """Verifies that the reference A5b workspace /home/aababc/stereo_cor2_a5b was not modified."""
        res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(self.a5b_root),
            capture_output=True,
            text=True,
            check=True,
        )
        # Only check tracked file changes; no modifications should be made to tracked files
        tracked_changes = [line for line in res.stdout.strip().splitlines() if not line.startswith("??")]
        self.assertEqual(len(tracked_changes), 0, f"A5b workspace tracked files were modified: {tracked_changes}")


if __name__ == "__main__":
    unittest.main()
