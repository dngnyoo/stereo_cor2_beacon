"""Tracking stages, compatibility adapter, and algorithm registry for CME Pipeline."""

from cme_pipeline.stages.tracking.distance_based import DistanceBasedTrackingStage
from cme_pipeline.stages.tracking.adapter import (
    adapt_tracking_output,
    get_track_observed_mask,
    get_track_family_observed_mask,
)
from cme_pipeline.stages.tracking.registry import (
    TrackingMethodSpec,
    register_tracking_method,
    get_tracking_stage,
    get_tracking_spec,
    list_tracking_methods,
    resolve_tracking_method_name,
    resolve_and_validate_tracking_parameters,
)

__all__ = [
    "DistanceBasedTrackingStage",
    "adapt_tracking_output",
    "get_track_observed_mask",
    "get_track_family_observed_mask",
    "TrackingMethodSpec",
    "register_tracking_method",
    "get_tracking_stage",
    "get_tracking_spec",
    "list_tracking_methods",
    "resolve_tracking_method_name",
    "resolve_and_validate_tracking_parameters",
]
