"""Integration and stage-level unit test for A5b-NR2 Tracking Stage."""

from __future__ import annotations

import unittest
from tempfile import TemporaryDirectory
from frozen_detection_fixture import load_frozen_detection_inputs
import numpy as np

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.context import PipelineContext
from cme_pipeline.stages.tracking.v12_score_aware_redesigned_a5b import PAWidthWeightedCPAScoreAwareTrackingStage
from cme_pipeline.stages.tracking.adapter import adapt_tracking_output


class TestA5bNR2TrackingStage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = PipelineConfig()
        cls.cfg.tracking.method = "a5b_nr2"
        output = TemporaryDirectory()
        cls.addClassCleanup(output.cleanup)
        cls.cfg.output_base_dir = output.name
        cls.cfg.run_name = cls.__name__
        cls.ctx = PipelineContext(cls.cfg)
        stage = PAWidthWeightedCPAScoreAwareTrackingStage()
        cls.raw_out = stage.run(load_frozen_detection_inputs(cls.cfg, cls.ctx), cls.cfg, cls.ctx)
        cls.adapted_out = adapt_tracking_output(cls.raw_out)

    def test_stage_output_contract(self):
        self.assertGreater(self.raw_out.total_tracks, 0)
        self.assertEqual(self.raw_out.tracking_method, "a5b_nr2")
        self.assertIsNotNone(self.raw_out.track_ownership_masks)
        masks = self.raw_out.track_ownership_masks
        self.assertTrue(np.all(masks >= 0))
        self.assertFalse(np.array_equal(self.raw_out.patch_component_labels, self.raw_out.track_ownership_masks))

    def test_diagnostics_df_contract_and_no_zero_collapse(self):
        df = getattr(self.raw_out, "normalized_candidate_scores_df", None)
        self.assertIsNotNone(df)
        self.assertGreater(len(df), 0)

        self.assertTrue((df["C"] > 0.0).all())
        self.assertTrue((df["A"] > 0.0).all())
        self.assertTrue((df["K"] > 0.0).all())
        self.assertTrue((df["D"] > 0.0).all())
        self.assertTrue((df["candidate_score"] > 0.0).all())
        self.assertTrue((df["candidate_score"] <= 1.0).all())

    def test_score_aware_contested_allocations_recorded(self):
        df_contested = getattr(self.raw_out, "contested_allocation_df", None)
        self.assertIsNotNone(df_contested)
        if len(df_contested) > 0:
            self.assertIn("candidate_score", df_contested.columns)
            self.assertIn("score_beta", df_contested.columns)
            self.assertTrue((df_contested["method"] == "A5b_NR2_Score_Aware_PA_Width_CPA").all())


if __name__ == "__main__":
    unittest.main()


def test_tracking_rejects_implicit_detection(tmp_path):
    import pytest
    from cme_pipeline.stages.tracking.v07_pa_width_weighted_cpa import PAWidthWeightedCPAAdaptiveROITrackingStage
    from cme_pipeline.stages.tracking.v12_score_aware_redesigned_a5b import PAWidthWeightedCPAScoreAwareTrackingStage
    from types import SimpleNamespace
    cfg = PipelineConfig()
    ctx = SimpleNamespace(info=lambda message: None)
    for stage in (PAWidthWeightedCPAAdaptiveROITrackingStage(), PAWidthWeightedCPAScoreAwareTrackingStage()):
        with pytest.raises(TypeError, match="explicit DetectionOutput"):
            stage.run(None, cfg, ctx)
