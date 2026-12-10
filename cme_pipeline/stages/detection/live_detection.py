"""Compatibility alias for cme_pipeline.stages.detection.detection."""
import sys
from cme_pipeline.stages.detection import detection as implementation

sys.modules[__name__] = implementation
