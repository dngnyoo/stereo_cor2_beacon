"""Compatibility alias for cme_pipeline.stages.recovery.recovery_adapter."""
import sys
from cme_pipeline.stages.recovery import recovery_adapter as implementation

implementation.save_joint_recovery = implementation.save_ownership_recovery

sys.modules[__name__] = implementation
