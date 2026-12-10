"""Compatibility alias for cme_pipeline.stages.tracking.evidence_scoring."""
import sys
from cme_pipeline.stages.tracking import evidence_scoring as implementation

implementation.compute_nr_score = implementation.compute_evidence_score

sys.modules[__name__] = implementation
