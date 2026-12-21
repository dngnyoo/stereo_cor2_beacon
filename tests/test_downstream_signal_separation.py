"""Regression tests verifying score-scale separation across tracking input and segmentation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.context import PipelineContext
from cme_pipeline.core.stage import (
    AssociationOutput,
    BirthFilterOutput,
    GeometryContext,
    SizeFilterOutput,
    TrackingOutput,
)
from cme_pipeline.stages.segmentation.segmentation import IslandFirstSegmentationStage


def test_segmentation_prefers_segmentation_signal_over_z_global(tmp_path):
    n = 1
    pa = np.zeros((256, 256), dtype=float)
    rad = np.full((256, 256), 50.0, dtype=float)
    geom = GeometryContext(
        sx=128.0, sy=128.0, rsun_px=15.0, occulter_inner_radius_px=22.0,
        occulter_r_min_px=22.0, fov_r_max_px=122.5,
        pa_raster=pa, radius_raster=rad,
        patch_pa=np.zeros((64, 64)), patch_rad=np.full((64, 64), 50.0),
        patch_x=np.zeros((64, 64)), patch_y=np.zeros((64, 64)),
        wcs_header_str="",
    )
    # Unsigned positive z_global everywhere, but negative segmentation_signal in half the image.
    z_unsigned = np.full((256, 256), 0.7, dtype=np.float32)
    z_seg = np.full((256, 256), -1.0, dtype=np.float32)
    z_seg[100:140, 100:140] = 2.0  # 1600 px > min_island_area

    manifest = pd.DataFrame([{"pair_index": 1, "end_time": "2010-12-12T00:00:00"}])
    rec_union = np.ones((1, 64, 64), dtype=bool)
    fc = [{
        "pair_idx": 1, "f_idx": 0, "timestamp": "2010-12-12T00:00:00",
        "usable": np.ones((256, 256), dtype=bool),
        "z_global": z_unsigned,
        "segmentation_signal": z_seg,
        "is_large_gap": False,
    }]
    tr = TrackingOutput(
        manifest_df=manifest, track_states_df=pd.DataFrame(), total_tracks=0,
        tracking_parameters={}, frame_cache=fc, geometry=geom, dataset_metadata={},
        track_ownership_masks=np.zeros((1, 64, 64), dtype=np.int32),
        patch_component_labels=np.zeros((1, 64, 64), dtype=np.int32),
        patch_activation_grid4=np.zeros((1, 64, 64), dtype=bool),
    )
    assoc = AssociationOutput(
        tracking_output=tr, recovery_output=None,
        track_to_family={}, family_members={}, family_anchors={},
        edges_df=pd.DataFrame(), track_membership_df=pd.DataFrame(),
    )
    birth = BirthFilterOutput(
        association_output=assoc, birth_gated_family_ids=[],
        max_birth_radius_px=30.0,
    )
    size = SizeFilterOutput(
        birth_gate_output=birth, admitted_family_ids=[], admitted_track_ids=[],
        family_summary_df=pd.DataFrame(), size_gate_decisions_df=pd.DataFrame(),
        recovered_patch_masks=rec_union, family_recovered_patch_masks={},
        total_recovered_patches=int(rec_union.sum()),
    )
    cfg = PipelineConfig()
    cfg.repo_root = str(tmp_path)
    cfg.output_base_dir = "runs"
    cfg.run_name = "test"
    ctx = PipelineContext(cfg, write_legacy_stage_outputs=False)
    out = IslandFirstSegmentationStage().run(size, cfg, ctx)
    # Must segment ONLY the 1600 px positive region of segmentation_signal, NOT the whole 65536 px FOV!
    assert int(out.final_pixel_segmentation_union.sum()) == 1600
