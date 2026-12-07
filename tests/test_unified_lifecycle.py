import json

import pytest

from cme_pipeline.core.run_layout import (
    prepare_stage_run,
    check_stage_destination,
)
from cme_pipeline.core.standard_config import StandardConfig
from cme_pipeline import standard_unified_orchestrator as orch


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
                "input_stage": "gates",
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
        "execute_to_gates",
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
