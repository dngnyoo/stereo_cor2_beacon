import json

import pytest

from cme_pipeline.core.run_layout import (
    prepare_stage_run,
    check_stage_destination,
)
from cme_pipeline.core.standard_config import StandardConfig
from cme_pipeline.orchestration import standard_unified_orchestrator as orch


def test_reject_missing_predecessor(tmp_path):
    root = tmp_path / "run"

    with pytest.raises(ValueError):
        prepare_stage_run(
            root,
            "recovery",
            {},
            "test",
            {},
            unified=True,
        )

    assert not root.exists()


def test_reject_wrong_predecessor(tmp_path):
    root = tmp_path / "run"

    with pytest.raises(ValueError):
        prepare_stage_run(
            root,
            "recovery",
            {},
            "test",
            {
                "input_run": str(tmp_path / "parent"),
                "input_stage": "tracking",
            },
            unified=True,
        )

    assert not root.exists()


def test_reject_self_inheritance(tmp_path):
    root = tmp_path / "run"

    with pytest.raises(ValueError):
        prepare_stage_run(
            root,
            "recovery",
            {},
            "test",
            {
                "input_run": str(root),
                "input_stage": "filtering",
            },
            unified=True,
        )

    assert not root.exists()


def test_failed_stage_recording(tmp_path, monkeypatch):
    root = tmp_path / "failed_run"

    cfg = StandardConfig.load("configs/default.yaml")

    def injected_failure(config, *, run_dir, **kwargs):
        prepare_stage_run(
            run_dir,
            "preprocessing",
            config.data,
            "test",
            {},
            unified=True,
        )

        raise RuntimeError("Injected preprocessing failure")

    monkeypatch.setattr(
        orch,
        "execute_upstream",
        injected_failure,
    )

    with pytest.raises(
        RuntimeError,
        match="Injected preprocessing failure",
    ):
        orch.run_full_unified(
            cfg,
            until="validation",
            run_dir=root,
            visualize="off",
        )

    manifest = json.loads(
        (root / "run_manifest.json").read_text()
    )

    metadata = json.loads(
        (root / "01_preprocessing/metadata.json").read_text()
    )

    summary = json.loads(
        (root / "full_run_summary.json").read_text()
    )

    assert manifest["stages"]["preprocessing"] == "FAILED"
    assert metadata["status"] == "FAILED"
    assert summary["status"] == "FAILED"

    assert all(
        status == "NOT_RUN"
        for name, status in manifest["stages"].items()
        if name != "preprocessing"
    )

    with pytest.raises(ValueError):
        check_stage_destination(
            root,
            "detection",
            unified=True,
        )

    with pytest.raises(FileExistsError):
        orch.run_full_unified(
            cfg,
            until="validation",
            run_dir=root,
            visualize="off",
        )


def test_period_scalar_geometry_fails_before_output(tmp_path):
    cfg = StandardConfig.load("configs/default.yaml")
    cfg.data["catalog"]["rsun_px"] = 8.44
    root = tmp_path / "full"
    with pytest.raises(ValueError, match="per-observation"):
        orch.run_full_unified(cfg, until="catalog", run_dir=root)
    assert not root.exists()


def test_imported_daily_catalog_requires_geometry(tmp_path):
    cfg = StandardConfig.load("configs/default.yaml")
    exp = cfg.data["experiment"]
    exp.pop("start_date")
    exp.pop("end_date")
    cfg.data["input"] = {"preprocessed_dir": str(tmp_path / "input")}
    root = tmp_path / "full"
    with pytest.raises(ValueError, match="rsun_px"):
        orch.run_full_unified(cfg, until="catalog", run_dir=root)
    assert not root.exists()


def test_unified_full_stage_order(tmp_path, monkeypatch):
    from cme_pipeline.core import stage_lineage
    from cme_pipeline.core.standard_stages import STAGES

    cfg = StandardConfig.load("configs/default.yaml")
    root = tmp_path / "full"
    names = [s.name.value for s in STAGES]
    calls = []
    completed = []

    def prep(config, *, until, run_dir, visualize, p16_visualize, unified):
        assert until == "filtering"
        assert visualize == p16_visualize == "off"
        assert unified and run_dir == root
        run_dir.mkdir()
        (run_dir / "run_manifest.json").write_text("{}")
        calls.append(until)
        completed.extend(names[:5])

    def child(stage):
        def call(config, *, input_run, until, run_dir, visualize, unified):
            assert until == stage
            assert input_run == run_dir == root
            assert visualize == "off" and unified
            calls.append(stage)
            completed.append(stage)
        return call

    monkeypatch.setattr(orch, "execute_upstream", prep)
    monkeypatch.setattr(orch, "verify_stage", lambda root, stage: None)
    monkeypatch.setattr(stage_lineage, "completed_stage_runs",
                        lambda root: dict.fromkeys(completed, root))
    for attr, stage in (
        ("execute_from_filtering", "recovery"),
        ("execute_from_recovery", "segmentation"),
        ("execute_from_segmentation", "catalog"),
        ("execute_from_catalog", "validation"),
    ):
        monkeypatch.setattr(orch, attr, child(stage))

    assert orch.run_full_unified(cfg, until="validation", run_dir=root) == root
    assert calls == names[4:]
    summary = json.loads((root / "full_run_summary.json").read_text())
    assert summary["status"] == "COMPLETED"
    assert [row["stage"] for row in summary["steps"]] == names
    assert summary["steps"][0]["parent_run"] is None
    assert all(row["parent_run"] == str(root) for row in summary["steps"][1:])
    assert len(summary["execution_groups"]) == 5
    assert summary["evaluation_start_date"] == cfg.data["experiment"]["start_date"]
    assert not (root / "stage_runs").exists()
    assert "rsun_px" not in cfg.data["catalog"]


def test_failure_before_run_initialization(tmp_path, monkeypatch):
    root = tmp_path / "failed"
    cfg = StandardConfig.load("configs/default.yaml")

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(orch, "execute_upstream", fail)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        orch.run_full_unified(cfg, until="validation", run_dir=root)
    assert not root.exists()
