"""Production integration and regression tests for promoted R1 Recovery (`signed_dynamic_pa_a5b_ownership`)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.pipeline import resolve_stages
from cme_pipeline.core.run_layout import verify_stage
from cme_pipeline.core.standard_config import StandardConfig
from cme_pipeline.core.stage import AssociationOutput, BirthGateOutput, SizeGateOutput, TrackingOutput
from cme_pipeline.stages.recovery.v01_signed_pa_recovery import SignedPARecoveryStage
from cme_pipeline.stages.recovery.v02_apply_after_gates import ApplyRecoveryAfterGatesStage
from cme_pipeline.stages.recovery.v03_a5b_ownership_recovery import (
    A5bOwnershipPARecoveryStage,
    run_a5b_ownership_recovery_for_tracks,
)
from cme_pipeline.stages.registry import resolve_stage
from cme_pipeline.standard_catalog_parent import execute_from_segmentation
from cme_pipeline.standard_plan import build_plan
from cme_pipeline.standard_recovery_parent import execute_from_gates
from cme_pipeline.standard_seeds_validation_parent import execute_from_catalog
from cme_pipeline.standard_segmentation_parent import execute_from_recovery

from cme_pipeline.utils.geometry import minimal_circular_enclosing_arc


def _make_north_up_geometry():
    """Independent synthetic 256-pixel north-up geometry; no research checkout required."""
    sx = sy = 127.5
    yy, xx = np.indices((256, 256), dtype=float)
    py, px = np.indices((64, 64), dtype=float)
    px, py = px * 4.0 + 1.5, py * 4.0 + 1.5
    return {
        "pa_raster": np.degrees(np.arctan2(sx - xx, yy - sy)) % 360.0,
        "radius_raster": np.hypot(xx - sx, yy - sy),
        "patch_pa": np.degrees(np.arctan2(sx - px, py - sy)) % 360.0,
        "patch_rad": np.hypot(px - sx, py - sy),
    }


def _make_state_row(geom, tid, pair, mask, cpa):
    assert np.any(mask), "synthetic seed must be nonempty"
    arc = minimal_circular_enclosing_arc(geom["patch_pa"][mask])
    front = float(geom["patch_rad"][mask].max())
    return {
        "track_id": tid, "pair_index": pair, "state": "OBSERVED",
        "tracked_cpa": cpa, "pa_min": arc["arc_start"], "pa_max": arc["arc_end"],
        "radial_front": front, "front_radius": front,
    }


def _build_frame_cache_entry(geom, frame_index, pair, signal):
    """Strong deterministic positive patch signals on an otherwise zero background."""
    smoothed = np.repeat(np.repeat(signal.astype(float) * 10.0, 4, axis=0), 4, axis=1)
    usable = (geom["radius_raster"] >= 16.326) & (geom["radius_raster"] <= 122.5)
    frac_val = usable.reshape(64, 4, 64, 4).mean(axis=(1, 3))
    return {
        "pair_idx": pair, "usable": usable, "smoothed": smoothed,
        "frac_val": frac_val, "z_global": np.where(usable, smoothed, np.nan),
        "r_th": {"T24_p04": 0.5},
    }

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_GATES_20101212 = Path(
    "/home/aababc/stereo_cor2_catalog/runs/20101212_external_e2e_001/stage_runs/05_gates"
)
RESEARCH_R1_DIR = REPO_ROOT / "experiments/recovery_research/R1_a5b_ownership"
RESEARCH_R0_DIR = REPO_ROOT / "experiments/recovery_research/R0_baseline"
SEEDS_20101212_CSV = Path("/home/aababc/stereo_cor2_clean/data/catalogs/seeds/20101212/seeds_frames.csv")


def test_r1_defaults_and_explicit_r0_compatibility(tmp_path: Path):
    cfg = PipelineConfig()
    assert cfg.recovery.method == "signed_dynamic_pa_a5b_ownership"
    assert isinstance(resolve_stages(cfg)[1], A5bOwnershipPARecoveryStage)

    cfg.recovery.method = "signed_dynamic_pa"
    assert isinstance(resolve_stage("recovery", "signed_dynamic_pa"), SignedPARecoveryStage)
    stages = resolve_stages(cfg)
    assert isinstance(stages[1], SignedPARecoveryStage)
    assert isinstance(stages[5], ApplyRecoveryAfterGatesStage)

    std_cfg = StandardConfig.load(REPO_ROOT / "configs/20101212_full.yaml")
    assert std_cfg.method("recovery") == "signed_dynamic_pa_a5b_ownership"
    implicit = tmp_path / "implicit.yaml"
    implicit.write_text('experiment:\n  date: "20101212"\n')
    assert StandardConfig.load(implicit).method("recovery") == "signed_dynamic_pa_a5b_ownership"
    explicit = tmp_path / "legacy.yaml"
    explicit.write_text('experiment:\n  date: "20101212"\nrecovery:\n  method: signed_dynamic_pa\n')
    assert StandardConfig.load(explicit).method("recovery") == "signed_dynamic_pa"


def test_r1_method_selection_and_config_validation(tmp_path: Path):
    r1_cfg_path = REPO_ROOT / "configs/20101212_r1_a5b_ownership.yaml"
    std_cfg = StandardConfig.load(r1_cfg_path)
    assert std_cfg.method("recovery") == "signed_dynamic_pa_a5b_ownership"

    pipe_cfg = PipelineConfig()
    pipe_cfg.recovery.method = "signed_dynamic_pa_a5b_ownership"
    assert isinstance(
        resolve_stage("recovery", "signed_dynamic_pa_a5b_ownership"),
        A5bOwnershipPARecoveryStage,
    )
    stages = resolve_stages(pipe_cfg)
    assert isinstance(stages[1], A5bOwnershipPARecoveryStage)

    # Reject min_pa_width_deg on R0 and invalid min_pa_width_deg on R1
    bad_r0 = tmp_path / "bad_r0.yaml"
    bad_r0.write_text(
        'experiment:\n  date: "20101212"\n'
        'recovery:\n  method: signed_dynamic_pa\n  inner_radius_px: 16.326\n  min_pa_width_deg: 8.0\n'
    )
    with pytest.raises(ValueError, match="Unsupported Recovery parameters"):
        execute_from_gates(
            StandardConfig.load(bad_r0),
            input_run=tmp_path / "missing",
            until="recovery",
            run_dir=tmp_path / "out_r0",
        )

    bad_r1 = tmp_path / "bad_r1.yaml"
    bad_r1.write_text(
        'experiment:\n  date: "20101212"\n'
        'recovery:\n  method: signed_dynamic_pa_a5b_ownership\n  inner_radius_px: 16.326\n  min_pa_width_deg: -1.0\n'
    )
    with pytest.raises(ValueError, match="min_pa_width_deg"):
        execute_from_gates(
            StandardConfig.load(bad_r1),
            input_run=tmp_path / "missing",
            until="recovery",
            run_dir=tmp_path / "out_r1",
        )


def test_production_r1_ownership_order_tie_connectivity_and_history():
    geom = _make_north_up_geometry()
    p_pa = geom["patch_pa"]
    p_rad = geom["patch_rad"]

    # 1. Non-admitted Track 9 bridge protection + Track 1 vs Track 2 competition + connectivity
    own = np.zeros((2, 64, 64), dtype=np.int32)
    # Frame 0: T1 wide [85..115], T2 narrow [77..82]
    s1_f0 = (p_rad >= 25.0) & (p_rad <= 30.0) & (p_pa >= 85.0) & (p_pa <= 115.0)
    s2_f0 = (p_rad >= 25.0) & (p_rad <= 30.0) & (p_pa >= 77.0) & (p_pa <= 82.0)
    own[0][s1_f0] = 1
    own[0][s2_f0] = 2

    # Frame 1: T1, T2, and non-admitted T9 at PA ~ 105..114
    s1_f1 = (p_rad >= 30.0) & (p_rad <= 35.0) & (p_pa >= 98.0) & (p_pa <= 104.0)
    s2_f1 = (p_rad >= 30.0) & (p_rad <= 35.0) & (p_pa >= 77.0) & (p_pa <= 82.0)
    s9_f1 = (p_rad >= 28.0) & (p_rad <= 38.0) & (p_pa >= 105.0) & (p_pa <= 115.0)
    assert s9_f1.any()
    own[1][s1_f1] = 1
    own[1][s2_f1] = 2
    own[1][s9_f1] = 9

    sig0 = s1_f0 | s2_f0
    sig1 = (p_rad >= 30.0) & (p_rad <= 40.0) & (p_pa >= 75.0) & (p_pa <= 112.0)

    df_states = pd.DataFrame([
        _make_state_row(geom, 1, 1, s1_f0, 100.0),
        _make_state_row(geom, 2, 1, s2_f0, 80.0),
        _make_state_row(geom, 1, 2, s1_f1, 100.5),
        _make_state_row(geom, 2, 2, s2_f1, 79.5),
        _make_state_row(geom, 9, 2, s9_f1, 106.5),
    ])
    cache = [
        _build_frame_cache_entry(geom, 0, 1, sig0),
        _build_frame_cache_entry(geom, 1, 2, sig1),
    ]

    res_12 = run_a5b_ownership_recovery_for_tracks(
        df_states=df_states,
        patch_labels_all=own,
        grid4_all=own > 0,
        frame_cache=cache,
        pa_raster=geom["pa_raster"],
        radius_raster=geom["radius_raster"],
        patch_pa=p_pa,
        patch_rad=p_rad,
        target_track_ids=[1, 2],
        track_ownership_all=own,
        track_order=[1, 2],
    )
    res_21 = run_a5b_ownership_recovery_for_tracks(
        df_states=df_states,
        patch_labels_all=own,
        grid4_all=own > 0,
        frame_cache=cache,
        pa_raster=geom["pa_raster"],
        radius_raster=geom["radius_raster"],
        patch_pa=p_pa,
        patch_rad=p_rad,
        target_track_ids=[1, 2],
        track_ownership_all=own,
        track_order=[2, 1],
    )
    assert np.array_equal(res_12.shared_ownership_masks, res_21.shared_ownership_masks)
    assert np.array_equal(res_12.union_mask, res_21.union_mask)
    # Non-admitted Track 9 patches strictly protected
    assert not np.any(res_12.union_mask[1] & s9_f1)
    # Original seeds preserved
    assert np.all(s1_f1 <= res_12.track_final_masks[1][1])
    assert np.all(s2_f1 <= res_12.track_final_masks[2][1])
    # Exclusive ownership
    assert not np.any(res_12.track_final_masks[1] & res_12.track_final_masks[2])

    # 2. Verify ApplyRecoveryAfterGatesStage produces consistent Track and Family masks
    man_df = pd.DataFrame({"pair_index": [1, 2]})
    tr = TrackingOutput(
        manifest_df=man_df,
        track_states_df=df_states,
        patch_component_labels=own,
        patch_activation_grid4=own > 0,
        frame_cache=cache,
        geometry=type(
            "G",
            (),
            {
                "pa_raster": geom["pa_raster"],
                "radius_raster": geom["radius_raster"],
                "patch_pa": p_pa,
                "patch_rad": p_rad,
                "occulter_inner_radius_px": 16.326,
            },
        )(),
        total_tracks=3,
        track_ownership_masks=own,
        tracking_parameters={"min_pa_width_deg": 8.0},
    )
    assoc = AssociationOutput(
        tracking_output=tr,
        recovery_output=None,
        track_to_family={1: "FAM_T01", 2: "FAM_T02", 9: "FAM_T09"},
        family_members={"FAM_T01": [1], "FAM_T02": [2], "FAM_T09": [9]},
        family_anchors={"FAM_T01": [1], "FAM_T02": [2]},
        edges_df=pd.DataFrame(),
        track_membership_df=pd.DataFrame(),
        candidate_family_count=3,
    )
    birth = BirthGateOutput(association_output=assoc, birth_gated_family_ids=["FAM_T01", "FAM_T02"])
    gated = SizeGateOutput(
        birth_gate_output=birth,
        admitted_family_ids=["FAM_T01", "FAM_T02"],
        admitted_track_ids=[1, 2],
        family_summary_df=pd.DataFrame(),
        size_gate_decisions_df=pd.DataFrame(),
    )
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        for sub in ("stages", "tables", "arrays"):
            (p / sub).mkdir()
        ctx = type(
            "Ctx",
            (),
            {
                "stages_dir": p / "stages",
                "tables_dir": p / "tables",
                "arrays_dir": p / "arrays",
                "info": lambda self, msg: None,
            },
        )()
        cfg = PipelineConfig()
        cfg.recovery.method = "signed_dynamic_pa_a5b_ownership"
        out = ApplyRecoveryAfterGatesStage().run(gated, cfg, ctx)
        assert out.recovered_track_ownership_masks is not None
        assert np.array_equal(out.recovered_patch_masks, res_12.union_mask)
        assert np.array_equal(out.family_recovered_patch_masks["rec_FAM_T01"], res_12.track_final_masks[1])
        assert np.array_equal(out.family_recovered_patch_masks["rec_FAM_T02"], res_12.track_final_masks[2])
        assert not np.any(
            out.family_recovered_patch_masks["rec_FAM_T01"]
            & out.family_recovered_patch_masks["rec_FAM_T02"]
        )


@pytest.mark.skipif(
    not FROZEN_GATES_20101212.is_dir() or not RESEARCH_R1_DIR.is_dir(),
    reason="Frozen 2010-12-12 benchmark or research R1 artifacts not present",
)
def test_standard_pipeline_r1_exact_parity_and_r0_compat(tmp_path: Path):
    loader = pytest.importorskip("experiments.recovery_research.src.loader")
    modes = pytest.importorskip("experiments.recovery_research.src.recovery_modes")
    load_frozen_benchmark = loader.load_frozen_benchmark
    run_recovery_mode = modes.run_recovery_mode
    gates_snap = json.loads((FROZEN_GATES_20101212 / "config_snapshot.json").read_text())

    def _make_std_cfg(method: str, extra_rec: dict | None = None) -> StandardConfig:
        data = json.loads(json.dumps(gates_snap))
        data["recovery"] = {
            "method": method,
            "inner_radius_px": 16.326,
            "radial_window_px": 13.35,
            "pa_margin_deg": 5.0,
            "gaussian_sigma": 1.0,
            **(extra_rec or {}),
        }
        data["segmentation"] = {
            "method": "island_first",
            "min_island_area_px": 16,
            "max_hole_fill_px": 16,
            "occulter_r_min_px": 22.0,
            "fov_r_max_px": 122.5,
        }
        data["catalog"] = {
            "method": "event_kinematics",
            "rsun_px": 8.440511373511905,
            "solar_radius_km": 695700.0,
        }
        data["validation"] = {
            "method": "seeds",
            "catalogs": ["SEEDS"],
            "seeds_frames_csv": str(SEEDS_20101212_CSV),
            "max_time_delta_sec": 900.0,
            "min_mean_iou": 0.1,
            "min_common_frames": 1,
        }
        cfg_file = tmp_path / f"{method}.yaml"
        cfg_file.write_text(json.dumps(data))
        return StandardConfig(path=cfg_file, data=data)

    # 1. Execute standard R1 chain: gates -> recovery -> segmentation -> catalog -> validation
    cfg_r1 = _make_std_cfg("signed_dynamic_pa_a5b_ownership", {"min_pa_width_deg": 8.0})
    r1_rec_run = execute_from_gates(
        cfg_r1, input_run=FROZEN_GATES_20101212, until="recovery", run_dir=tmp_path / "r1_rec"
    )
    r1_seg_run = execute_from_recovery(
        cfg_r1, input_run=r1_rec_run, until="segmentation", run_dir=tmp_path / "r1_seg"
    )
    r1_cat_run = execute_from_segmentation(
        cfg_r1, input_run=r1_seg_run, until="catalog", run_dir=tmp_path / "r1_cat"
    )
    r1_val_run = execute_from_catalog(
        cfg_r1, input_run=r1_cat_run, until="validation", run_dir=tmp_path / "r1_val"
    )

    rec_meta = verify_stage(r1_rec_run, "recovery")
    assert rec_meta["implementation"] == "signed_dynamic_pa_a5b_ownership:apply_after_gates"
    rec_summary = json.loads((r1_rec_run / rec_meta["outputs"]["recovery_metrics"]["path"]).read_text())
    assert rec_summary["recovered_patches_all_frames"] == 3607
    assert rec_summary["ownership_diagnostics"]["contested_provisional_patches"] == 28
    assert rec_summary["ownership_diagnostics"]["connectivity_pruned_patches"] == 1
    assert rec_summary["ownership_diagnostics"]["total_roi_area_patches"] == 13324

    # Bit-for-bit array parity against research R1
    prod_union = np.load(r1_rec_run / rec_meta["outputs"]["recovered_patch_masks"]["path"])
    res_union = np.load(RESEARCH_R1_DIR / "union_recovered_masks.npy")
    assert np.array_equal(prod_union, res_union)

    prod_own = np.load(r1_rec_run / rec_meta["outputs"]["recovered_track_ownership"]["path"])
    res_own = np.load(RESEARCH_R1_DIR / "shared_ownership_masks.npy")
    assert np.array_equal(prod_own, res_own)

    with np.load(r1_rec_run / rec_meta["outputs"]["family_recovered_patch_masks"]["path"]) as pf, \
         np.load(RESEARCH_R1_DIR / "family_recovered_masks.npz") as rf:
        assert set(pf.files) == set(rf.files)
        for k in pf.files:
            assert np.array_equal(pf[k], rf[k])

    with np.load(r1_rec_run / rec_meta["outputs"]["track_recovered_patch_masks"]["path"]) as pt, \
         np.load(RESEARCH_R1_DIR / "track_final_masks.npz") as rt:
        assert set(pt.files) == set(rt.files)
        for k in pt.files:
            assert np.array_equal(pt[k], rt[k])

    # Downstream segmentation & catalog parity
    seg_meta = verify_stage(r1_seg_run, "segmentation")
    prod_seg = np.load(r1_seg_run / seg_meta["outputs"]["pixel_masks"]["path"])
    res_seg = np.load(RESEARCH_R1_DIR / "downstream/seg_run/artifacts/arrays/final_pixel_segmentation_union.npy")
    assert int(prod_seg.sum()) == 37462
    assert np.array_equal(prod_seg, res_seg)

    cat_meta = verify_stage(r1_cat_run, "catalog")
    prod_events = pd.read_csv(r1_cat_run / cat_meta["outputs"]["events"]["path"])
    res_events = pd.read_csv(RESEARCH_R1_DIR / "downstream/catalog/cme_event_catalog.csv")
    pd.testing.assert_frame_equal(prod_events, res_events)

    prod_frames = pd.read_csv(r1_cat_run / cat_meta["outputs"]["height_time"]["path"])
    res_frames = pd.read_csv(RESEARCH_R1_DIR / "downstream/catalog/cme_frame_measurements.csv")
    pd.testing.assert_frame_equal(prod_frames, res_frames)

    val_meta = verify_stage(r1_val_run, "validation")
    val_sum = json.loads((r1_val_run / val_meta["outputs"]["evaluation_metrics"]["path"]).read_text())
    assert val_sum["matched_events"] == 4

    # 2. Execute standard R0 chain to verify R0 backward compatibility
    cfg_r0 = _make_std_cfg("signed_dynamic_pa")
    r0_rec_run = execute_from_gates(
        cfg_r0, input_run=FROZEN_GATES_20101212, until="recovery", run_dir=tmp_path / "r0_rec"
    )
    r0_seg_run = execute_from_recovery(
        cfg_r0, input_run=r0_rec_run, until="segmentation", run_dir=tmp_path / "r0_seg"
    )
    r0_meta = verify_stage(r0_rec_run, "recovery")
    assert r0_meta["implementation"] == "signed_dynamic_pa:apply_after_gates"
    r0_union = np.load(r0_rec_run / r0_meta["outputs"]["recovered_patch_masks"]["path"])
    assert np.array_equal(r0_union, np.load(RESEARCH_R0_DIR / "union_recovered_masks.npy"))
    assert int(r0_union.sum()) == 3622

    r0_seg_meta = verify_stage(r0_seg_run, "segmentation")
    r0_seg = np.load(r0_seg_run / r0_seg_meta["outputs"]["pixel_masks"]["path"])
    assert int(r0_seg.sum()) == 37675

    # 3. Verify dynamic PA history & track-frame diagnostics parity with research R1
    frozen = load_frozen_benchmark(REPO_ROOT / "experiments/recovery_research/configs/recovery_experiment_20101212.yaml")
    tr = frozen.association_output.tracking_output
    prod_r1 = run_a5b_ownership_recovery_for_tracks(
        df_states=tr.track_states_df,
        patch_labels_all=tr.patch_component_labels,
        grid4_all=tr.patch_activation_grid4,
        frame_cache=tr.frame_cache,
        pa_raster=tr.geometry.pa_raster,
        radius_raster=tr.geometry.radius_raster,
        patch_pa=tr.geometry.patch_pa,
        patch_rad=tr.geometry.patch_rad,
        target_track_ids=frozen.admitted_track_ids,
        occulter_inner_radius_px=tr.geometry.occulter_inner_radius_px,
        radial_window_px=frozen.pipeline_config.recovery.radial_window_px,
        pa_margin_deg=frozen.pipeline_config.recovery.pa_margin_deg,
        min_pa_width_deg=frozen.min_pa_width_deg,
        track_ownership_all=tr.track_ownership_masks,
    )
    res_r1 = run_recovery_mode(
        "R1",
        df_states=tr.track_states_df,
        patch_labels_all=tr.patch_component_labels,
        frame_cache=tr.frame_cache,
        pa_raster=tr.geometry.pa_raster,
        patch_pa=tr.geometry.patch_pa,
        patch_rad=tr.geometry.patch_rad,
        patch_x=tr.geometry.patch_x,
        patch_y=tr.geometry.patch_y,
        sx=tr.geometry.sx,
        sy=tr.geometry.sy,
        target_track_ids=frozen.admitted_track_ids,
        family_members=frozen.association_output.family_members,
        admitted_family_ids=frozen.admitted_family_ids,
        track_ownership_all=tr.track_ownership_masks,
        occulter_inner_radius_px=tr.geometry.occulter_inner_radius_px,
        radial_window_px=frozen.pipeline_config.recovery.radial_window_px,
        pa_margin_deg=frozen.pipeline_config.recovery.pa_margin_deg,
        min_pa_width_deg=frozen.min_pa_width_deg,
    )
    df_prod_diag = pd.DataFrame(prod_r1.track_frame_records)
    df_res_diag = pd.DataFrame(res_r1.track_frame_records)
    for col in ("bg_pa_s", "bg_pa_e", "bg_c_pa", "bg_span", "n_roi", "n_provisional", "n_allocated", "n_removed_conn", "n_final"):
        assert np.allclose(df_prod_diag[col].to_numpy(float), df_res_diag[col].to_numpy(float))


def test_production_r1_tie_break_connectivity_and_finalized_history():
    geom = _make_north_up_geometry()
    p_pa = geom["patch_pa"]
    p_rad = geom["patch_rad"]

    # Deterministic tie-break + first-obs min_pa_width fallback
    own_tie = np.zeros((1, 64, 64), dtype=np.int32)
    own_tie[0, 31, 24] = 1
    own_tie[0, 33, 24] = 2
    cpa_mid = float(p_pa[32, 24])
    sig_tie = np.zeros((64, 64), dtype=bool)
    sig_tie[31:34, 24] = True
    df_tie = pd.DataFrame([
        _make_state_row(geom, 1, 1, own_tie[0] == 1, cpa_mid),
        _make_state_row(geom, 2, 1, own_tie[0] == 2, cpa_mid),
    ])
    df_tie["pa_min"] = cpa_mid - 10.0
    df_tie["pa_max"] = cpa_mid + 10.0
    res_tie = run_a5b_ownership_recovery_for_tracks(
        df_states=df_tie,
        patch_labels_all=own_tie,
        grid4_all=own_tie > 0,
        frame_cache=[_build_frame_cache_entry(geom, 0, 1, sig_tie)],
        pa_raster=geom["pa_raster"],
        radius_raster=geom["radius_raster"],
        patch_pa=p_pa,
        patch_rad=p_rad,
        target_track_ids=[1, 2],
        track_ownership_all=own_tie,
        track_order=[2, 1],
    )
    assert res_tie.shared_ownership_masks[0, 32, 24] == 1
    assert all(r["width_fallback_used"] for r in res_tie.track_frame_records)

    # Connectivity verification + finalized history update check
    own_conn = np.zeros((2, 64, 64), dtype=np.int32)
    own_conn[0, 31, 25] = 1
    own_conn[0, 33, 24] = 2
    own_conn[1, 31, 25] = 1
    own_conn[1, 33, 24] = 2
    sig_conn = np.zeros((64, 64), dtype=bool)
    sig_conn[31, 25] = True
    sig_conn[33, 24] = True
    sig_conn[32, 24] = True  # contested bridge
    sig_conn[31, 23] = True  # far patch disconnected if T1 loses (32,24)

    pa_t1 = float(p_pa[31, 25])
    pa_bridge = float(p_pa[32, 24])
    pa_t2 = float(p_pa[33, 24])
    df_conn = pd.DataFrame([
        {
            **_make_state_row(geom, 1, 1, own_conn[0] == 1, pa_t1),
            "pa_min": min(pa_bridge, float(p_pa[31, 23]), pa_t1) - 1.0,
            "pa_max": max(pa_bridge, float(p_pa[31, 23]), pa_t1) + 1.0,
            "radial_front": 60.0,
            "front_radius": 60.0,
        },
        {
            **_make_state_row(geom, 2, 1, own_conn[0] == 2, pa_bridge),
            "pa_min": min(pa_t2, pa_bridge) - 4.0,
            "pa_max": pa_bridge - 5.0 + 0.01,
            "radial_front": 60.0,
            "front_radius": 60.0,
        },
        {
            **_make_state_row(geom, 1, 2, own_conn[1] == 1, pa_t1),
            "radial_front": 60.0,
            "front_radius": 60.0,
        },
        {
            **_make_state_row(geom, 2, 2, own_conn[1] == 2, pa_bridge),
            "radial_front": 60.0,
            "front_radius": 60.0,
        },
    ])
    res_conn = run_a5b_ownership_recovery_for_tracks(
        df_states=df_conn,
        patch_labels_all=own_conn,
        grid4_all=own_conn > 0,
        frame_cache=[
            _build_frame_cache_entry(geom, 0, 1, sig_conn),
            _build_frame_cache_entry(geom, 1, 2, sig_conn),
        ],
        pa_raster=geom["pa_raster"],
        radius_raster=geom["radius_raster"],
        patch_pa=p_pa,
        patch_rad=p_rad,
        target_track_ids=[1, 2],
        track_ownership_all=own_conn,
    )
    # T1 provisionally claimed (31,23) at frame 0, lost bridge (32,24) to T2, and was pruned by connectivity!
    assert res_conn.track_provisional_masks[1][0, 31, 23]
    assert res_conn.track_removed_conn_masks[1][0, 31, 23]
    assert not res_conn.track_final_masks[1][0, 31, 23]
    # Frame 1 dynamic history for T1 came from finalized frame 0 (without 32,24 or 31,23)
    t1_f1 = [r for r in res_conn.track_frame_records if r["f_idx"] == 1 and r["track_id"] == 1][0]
    assert abs(t1_f1["bg_span"] - 10.0) < 25.0  # bounded to T1 seed span + 2*5 deg, not provisional


def test_r1_standard_plan_compatibility():
    cfg = StandardConfig.load(REPO_ROOT / "configs/20101212_r1_a5b_ownership.yaml")
    plan = build_plan(cfg, "validation")
    rec_step = [s for s in plan["stages"] if s["name"] == "recovery"][0]
    assert rec_step["method"] == "signed_dynamic_pa_a5b_ownership"
