"""Compatibility alias for cme_pipeline.stages.tracking.distance_based."""
import sys
from cme_pipeline.stages.tracking import distance_based as implementation

implementation.PAWidthWeightedCPAAdaptiveROITrackingStage = implementation.DistanceBasedTrackingStage

sys.modules[__name__] = implementation
