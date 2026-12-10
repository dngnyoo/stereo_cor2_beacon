import json
from pathlib import Path

import pytest

from cme_pipeline.core.standard_config import StandardConfig
from cme_pipeline.orchestration import standard_upstream_parent as runner


def test_period_parent_lineage(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    detector = parent / "detector"
    detector.mkdir()
    (detector / "patch_state_p04.npy").touch()
    (parent / "run_manifest.json").write_text(json.dumps({
        "stages": {"detection": "COMPLETED"}
    }))
    experiment = {"date": "20101212", "start_date": "20101211",
                  "end_date": "20101212"}
    config = StandardConfig(path=Path("config.yaml"), data={"experiment": experiment})
    (parent / "config_snapshot.json").write_text(json.dumps(config.data))
    meta = {"detector": "d4", "requested_date": "20101212",
            "evaluation_start_date": "20101211", "evaluation_end_date": "20101212"}
    (detector / "detection_metadata.json").write_text(json.dumps(meta))
    monkeypatch.setattr(runner, "verify_stage", lambda *args: {
        "implementation": "d4", "parameters": {},
        "outputs": {"patch_activation": {"path": "detector/patch_state_p04.npy"}}
    })
    assert runner.resolve_detection_parent(config, parent)[1] == detector
    wrong = StandardConfig(path=Path("wrong.yaml"), data={
        "experiment": dict(experiment, start_date="20101210")
    })
    with pytest.raises(ValueError, match="evaluation period"):
        runner.resolve_detection_parent(wrong, parent)
    legacy = StandardConfig(path=Path("legacy.yaml"), data={
        "experiment": {"date": "20101212"}
    })
    with pytest.raises(ValueError, match="evaluation period"):
        runner.resolve_detection_parent(legacy, parent)
    meta["evaluation_start_date"] = "20101210"
    (detector / "detection_metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="metadata period"):
        runner.resolve_detection_parent(config, parent)
