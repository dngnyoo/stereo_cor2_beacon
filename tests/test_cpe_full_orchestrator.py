"""Control-flow tests for the continuous full runner; scientific stages mocked."""
import json
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from types import SimpleNamespace

import pytest

from cme_pipeline.standard_full_orchestrator import run_full_continuous


def config():
    return SimpleNamespace(
        data={"experiment": {"date": "20101212", "start_date": "20101211",
                             "end_date": "20101212"},
              "input": {"raw_dir": "/raw"}, "catalog": {"method": "event_kinematics"}},
        method=lambda stage: "external_catalogs",
        vis_mode=lambda stage, override: override or "off",
    )


def test_full_continuous_groups(tmp_path):
    root = tmp_path / "full"
    cfg = config()
    calls = []

    def runner(stage):
        def call(config, *, until, run_dir, visualize, input_run=None, **kwargs):
            assert until == stage
            assert visualize == ("all" if stage == "validation" else "off")
            Path(run_dir).mkdir()
            calls.append((stage, input_run, Path(run_dir)))
            return Path(run_dir)
        return call

    targets = [
        ("cme_pipeline.standard_full_orchestrator.execute_to_gates", "detection"),
        ("cme_pipeline.standard_upstream_parent.execute_from_detection", "gates"),
        ("cme_pipeline.standard_recovery_parent.execute_from_gates", "recovery"),
        ("cme_pipeline.standard_segmentation_parent.execute_from_recovery", "segmentation"),
        ("cme_pipeline.standard_catalog_parent.execute_from_segmentation", "catalog"),
        ("cme_pipeline.standard_seeds_validation_parent.execute_from_catalog", "validation"),
    ]
    with ExitStack() as stack:
        for path, stage in targets:
            stack.enter_context(patch(path, side_effect=runner(stage)))
        verify = stack.enter_context(patch("cme_pipeline.standard_full_orchestrator.verify_stage"))
        actual = run_full_continuous(cfg, until="validation", run_dir=root, visualize="all")
    assert actual == root
    assert len(calls) == 6
    assert calls[0][1] is None
    for previous, current in zip(calls, calls[1:]):
        assert current[1] == previous[2]
    assert verify.call_count == 9
    assert "rsun_px" not in cfg.data["catalog"]
    summary = json.loads((root / "full_run_summary.json").read_text())
    assert summary["status"] == "COMPLETED"
    assert len(summary["steps"]) == 9
    assert len(summary["execution_groups"]) == 6
    assert summary["evaluation_start_date"] == "20101211"
    assert summary["evaluation_end_date"] == "20101212"


def test_period_scalar_geometry_fails_before_output(tmp_path):
    cfg = config()
    cfg.data["catalog"]["rsun_px"] = 8.44
    root = tmp_path / "full"
    with pytest.raises(ValueError, match="per-observation"):
        run_full_continuous(cfg, until="catalog", run_dir=root)
    assert not root.exists()


def test_period_failed_run_preserves_summary(tmp_path):
    root = tmp_path / "failed"
    with patch("cme_pipeline.standard_full_orchestrator.execute_to_gates",
               side_effect=RuntimeError("synthetic failure")):
        with pytest.raises(RuntimeError, match="synthetic failure"):
            run_full_continuous(config(), until="validation", run_dir=root)
    summary = json.loads((root / "full_run_summary.json").read_text())
    assert summary["status"] == "FAILED"
    assert "synthetic failure" in summary["error"]
    assert summary["steps"] == []
