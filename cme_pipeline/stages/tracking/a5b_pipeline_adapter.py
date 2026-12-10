"""Compatibility alias for cme_pipeline.stages.tracking.tracking_adapter."""
import sys
from cme_pipeline.stages.tracking import tracking_adapter as implementation

implementation.adapt_a5b_tracking_output = implementation.adapt_tracking_output_for_pipeline

sys.modules[__name__] = implementation
