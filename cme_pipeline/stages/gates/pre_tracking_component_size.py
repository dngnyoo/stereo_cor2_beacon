"""Compatibility alias for cme_pipeline.stages.filtering.pre_tracking_component_size."""
import sys
from cme_pipeline.stages.filtering import pre_tracking_component_size as implementation

sys.modules[__name__] = implementation
