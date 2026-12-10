"""Compatibility alias for cme_pipeline.stages.filtering.size_filter."""
import sys
from cme_pipeline.stages.filtering import size_filter as implementation

implementation.FamilySizeGateStage = implementation.SizeFilterStage

sys.modules[__name__] = implementation
