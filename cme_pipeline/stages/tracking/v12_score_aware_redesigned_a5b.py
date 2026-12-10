"""Compatibility alias for cme_pipeline.stages.tracking.score_weighted."""
import sys
from cme_pipeline.stages.tracking import score_weighted as implementation

implementation.PAWidthWeightedCPAScoreAwareTrackingStage = implementation.ScoreWeightedTrackingStage

sys.modules[__name__] = implementation
