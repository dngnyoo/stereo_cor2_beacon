"""Shared track state, component records, and radial histogram utilities."""
from __future__ import annotations

from dataclasses import asdict as asdict_rec, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np

STRUCT_8 = np.ones((3, 3), bool)
MAX_CADENCE_GAP_SEC = 4500.0  # 75 min
BIRTH_GATE_THRESHOLD_PX = 30.0
ALPHA_CPA_EMA = 0.1
DEFAULT_ROI_HALF_WIDTH_DEG = 15.0
ROI_PADDING_DEG = 5.0
MAX_MISSED_FRAMES = 3

@dataclass
class HTMRecord:
    """Radial activity profile and kinematic metrics for a single frame."""
    pair_index: int
    timestamp: datetime
    raw_radial_activity: np.ndarray        # Histogram of active patches in PA ROI
    accepted_connected_patches: np.ndarray # Histogram of 8-connected patches
    assigned_track_components: np.ndarray  # Histogram of final owned patches
    observed_radial_front_px: float       # Max radius of observed patches
    observed_radial_min_px: float         # Min radius of observed patches
    temporal_continuity_score: float      # Overlap / kinematic continuity


@dataclass
class AdaptiveTrack:
    """Adaptive PA-ROI Track object with full lifecycle and HTM history."""
    track_id: int
    birth_pair_id: int
    birth_time: datetime
    birth_r_min_px: float
    is_anchor: bool

    # Immutable Birth Geometry
    original_birth_pa: float          # Direction of min-radius solar root patch (Immutable)
    original_birth_cpa: float         # Central PA of seed component at birth (Immutable)
    initial_angular_extent: float     # Initial angular span (deg)
    initial_birth_roi: Tuple[float, float] # (center_pa, half_width_deg)

    # Dynamic / Adaptive State
    adaptive_active_roi: Tuple[float, float] # (center_pa, half_width_deg)
    tracked_cpa: float                # EMA smoothed CPA (alpha=0.1)
    observed_cpa: float               # Instantaneous CPA of current observed component

    # History
    history: List[Dict[str, Any]] = field(default_factory=list)
    htm_history: List[HTMRecord] = field(default_factory=list)
    missed: int = 0
    terminated: bool = False

def compute_radial_histogram(radii: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Computes histogram of radial positions along radial bins."""
    if len(radii) == 0:
        return np.zeros(len(bins) - 1, dtype=int)
    counts, _ = np.histogram(radii, bins=bins)
    return counts

@dataclass
class A4ComponentRecord:
    """Record of an individual component owned by a track in a frame."""
    pair_index: int
    track_id: int
    component_id: int
    num_patches: int
    cpa: float
    r_front: float
    r_min: float
    do_cnt: int
    adj_cnt: int
    match_score: float
    mask: np.ndarray
    is_leading_front: bool = False


@dataclass
class A4TrackHistory:
    """History entry for a multi-component track at a specific time step."""
    pair_index: int
    timestamp: datetime
    state: str  # OBSERVED or PREDICTED_ONLY
    union_mask: np.ndarray
    central_pa: float
    tracked_cpa: float
    num_components: int
    total_patches: int
    leading_front_radius: float
    leading_front_state: str  # OBSERVED or PREDICTED
    leading_front_comp_id: int
    components: List[A4ComponentRecord] = field(default_factory=list)


@dataclass
class MultiComponentDecisionRecord:
    """Record of a component matching evaluation."""
    pair_index: int
    timestamp: str
    track_id: int
    candidate_comp_id: int
    num_patches: int
    front_radius: float
    radial_min: float
    cpa: float
    direct_overlap_patches: int
    adjacent_overlap_patches: int
    overlap_score: float
    cpa_diff_deg: float
    angular_score: float
    radial_displacement: float
    kinematic_score: float
    front_bonus: float
    total_match_score: float
    is_accepted: bool
    rejection_reason: str

@dataclass
class ContestedAllocationRecord:
    """Record of a contested component patch allocation event."""
    pair_index: int
    timestamp: str
    comp_id: int
    total_patches: int
    track_id: int
    prev_pa_width: float
    quota_fraction: float
    target_patches: int
    allocated_patches: int
    tracked_cpa: float
