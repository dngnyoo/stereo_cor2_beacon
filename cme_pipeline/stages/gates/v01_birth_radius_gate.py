"""Compatibility alias for cme_pipeline.stages.filtering.birth_filter."""
import sys
from cme_pipeline.stages.filtering import birth_filter as implementation

implementation.FamilyBirthRadiusGateStage = implementation.BirthFilterStage

sys.modules[__name__] = implementation
