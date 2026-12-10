"""Compatibility alias for cme_pipeline.stages.recovery.pa_based."""
import sys
from cme_pipeline.stages.recovery import pa_based as implementation

implementation.DynamicPARecoveryRunner = implementation.PABasedRecoveryRunner
implementation.SignedPARecoveryStage = implementation.PABasedRecoveryStage
implementation.run_dynamic_patch_recovery_for_tracks = implementation.recover_by_pa

sys.modules[__name__] = implementation
