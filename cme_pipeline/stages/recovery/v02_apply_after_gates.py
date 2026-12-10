"""Compatibility alias for cme_pipeline.stages.recovery.recovery_stage."""
import sys
from cme_pipeline.stages.recovery import recovery_stage as implementation

implementation.ApplyRecoveryAfterGatesStage = implementation.RecoveryStage

sys.modules[__name__] = implementation
