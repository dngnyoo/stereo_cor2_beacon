"""Zero detections still produce valid stage artifacts and evaluation inputs."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from frozen_detection_fixture import load_frozen_detection_inputs
from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.context import PipelineContext
from cme_pipeline.orchestration.standard_continuous_validation import align_period
from cme_pipeline.orchestration.standard_recovery_parent import (
    identity_masks,
    validate_saved_gate_decisions,
)
from cme_pipeline.orchestration.standard_upstream_parent import restore_association
from cme_pipeline.stages.association.identity import IdentityAssociationStage
from cme_pipeline.stages.filtering.birth_filter import BirthFilterStage
from cme_pipeline.stages.filtering.size_filter import SizeFilterStage
from cme_pipeline.stages.tracking.adapter import adapt_tracking_output
from cme_pipeline.stages.tracking.registry import get_tracking_stage


@pytest.mark.parametrize("method", ["a5b", "a5b_nr2"])
def test_empty_tracking_outputs_survive_saved_schema(tmp_path, method):
    cfg = PipelineConfig()
    cfg.tracking.method = method
    cfg.output_base_dir = str(tmp_path)
    cfg.run_name = f"empty-tracking-{method}"
    ctx = PipelineContext(cfg)
    fixture = load_frozen_detection_inputs(cfg, ctx)
    detected = replace(
        fixture,
        patch_activation_grid4=np.zeros_like(fixture.patch_activation_grid4),
        raw_component_labels=np.zeros_like(fixture.raw_component_labels),
    )

    tracked = adapt_tracking_output(get_tracking_stage(method).run(detected, cfg, ctx))
    assert tracked.total_tracks == 0
    assert not tracked.track_ownership_masks.any()
    assert tracked.track_states_df.empty
    assert {"state", "track_id", "pair_index", "birth_r_min_px"} <= set(tracked.track_states_df)
    associated = IdentityAssociationStage().run(tracked, cfg, ctx)
    membership = pd.read_csv(ctx.tables_dir / "02_full_day_e1_track_states.csv")
    restored = restore_association(membership, associated.edges_df, tracked, birth_radius_px=30)
    birth = BirthFilterStage().run(restored, cfg, ctx)
    SizeFilterStage().run(birth, cfg, ctx)
    summary = pd.read_csv(ctx.tables_dir / "04_full_day_family_summary.csv")
    admitted, tracks = validate_saved_gate_decisions(
        summary, {"family_ids": [], "track_ids": []}, restored, config=None
    )
    assert not admitted and not tracks
    union, families = identity_masks(restored, admitted, sparse=True)
    assert not union.any()
    assert not families
    with pytest.raises(ValueError, match="Family set"):
        validate_saved_gate_decisions(
            summary, {"family_ids": [], "track_ids": []},
            replace(restored, family_members={"FAM_T01": [1]}), config=None,
        )


def test_empty_ours_scores_against_observed_reference():
    t = pd.Timestamp("2024-05-10T12:00:00Z")
    anchors = pd.DataFrame({"pair_index": [1], "stamp": [t]})
    raw = pd.DataFrame(columns=["timestamp", "cpa_deg", "angular_width_deg", "front_rsun"])
    reference = pd.DataFrame({"stamp": [t], "cpa": [90.], "width": [30.], "height": [5.]})
    settings = {"global_frames": {"absence_policy": "report-union"}}
    scored, _ = align_period(raw, anchors, {"SEEDS": reference}, {"SEEDS": {"20240510"}}, settings)
    assert scored.iloc[0][["events_a", "events_b", "status"]].tolist() == [0, 1, "SCORED"]
    assert scored.iloc[0].angular_iou == 0

    empty, report = align_period(raw, anchors.iloc[:0], {"SEEDS": reference},
                                 {"SEEDS": {"20240510"}}, settings)
    assert empty.empty
    assert "status" in empty
    assert report["anchors"] == 0


@pytest.mark.parametrize("usable,expected", [
    (True, "NO_TRACKS"),
    (False, "NO_ELIGIBLE_OBSERVATIONS"),
])
def test_tracking_metadata_distinguishes_empty_observations(tmp_path, monkeypatch, usable, expected):
    import json

    from cme_pipeline.core.standard_config import StandardConfig
    from cme_pipeline.orchestration import standard_runner

    cfg = PipelineConfig()
    cfg.tracking.method = "a5b_nr2"
    cfg.output_base_dir = str(tmp_path)
    cfg.run_name = "empty-metadata-fixture"
    fixture = load_frozen_detection_inputs(cfg, PipelineContext(cfg))
    manifest = fixture.manifest_df.iloc[:1].assign(
        usable_detection=usable, warmup_or_eval="EVALUATION",
        observation_status="VALID" if usable else "WARMUP",
    )
    detected = replace(
        fixture,
        manifest_df=manifest,
        frame_cache=[dict(fixture.frame_cache[0], usable_detection=usable,
                          observation_status="VALID" if usable else "WARMUP")],
        patch_activation_grid4=np.zeros((1, 64, 64), dtype=bool),
        raw_component_labels=np.full((1, 64, 64), 0 if usable else -1, dtype=np.int32),
    )
    monkeypatch.setattr(standard_runner, "load_live_tracking_input", lambda _: detected)
    monkeypatch.setattr(standard_runner, "complete_stage", lambda *args: None)
    run = tmp_path / "runs" / "empty"
    standard = StandardConfig(tmp_path / "cfg.yaml", {
        "experiment": {"date": "20101212"}, "tracking": {"method": "score_weighted"},
    })
    tracked, outputs = standard_runner.execute_tracking(
        run, standard, cfg, tmp_path, {"enabled": False}, {}, {},
    )
    meta = json.loads((run / outputs["tracking_provenance"]).read_text())
    assert tracked.total_tracks == 0
    assert meta["method"] == "score_weighted"
    assert meta["eligible_evaluation_pairs"] == int(usable)
    assert meta["empty_result_status"] == expected
