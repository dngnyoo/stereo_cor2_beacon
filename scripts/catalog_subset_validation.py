"""Compatibility entry point for cme_pipeline.stages.validation.catalog_subset_validation."""
import sys
from cme_pipeline.stages.validation import catalog_subset_validation as implementation

sys.modules[__name__] = implementation
