import json
import numpy as np
import pandas as pd
import pytest

from cme_pipeline.stages.detection.p16_qc_tracking_input import run


@pytest.mark.parametrize("period", [False, True])
def test_qc_scope(tmp_path, monkeypatch, period):
    from types import SimpleNamespace
    from cme_pipeline.stages.tracking import live_tracking_input
    src = tmp_path / "detection"
    pre = tmp_path / "pre"
    src.mkdir()
    pre.mkdir()
    stamps = ["2010-12-10T12:00:00", "2010-12-11T12:00:00",
              "2010-12-12T12:00:00"]
    manifest = pd.DataFrame({"pair_index": [1, 2, 3], "end_time": stamps})
    manifest.to_csv(pre / "01_rd_manifest.csv", index=False)
    summary = manifest.assign(status=["WARMUP", "VALID", "VALID"],
                              usable_detection=[False, True, True])
    summary.to_csv(src / "frame_detection_summary.csv", index=False)
    meta = {"detector": "d4", "requested_date": "20101212", "input_dir": str(pre)}
    if period:
        meta.update(evaluation_start_date="20101211", evaluation_end_date="20101212")
    (src / "detection_metadata.json").write_text(json.dumps(meta))
    arrays = np.zeros((3, 64, 64), dtype=np.int8)
    arrays[0] = -1
    np.save(src / "patch_state_p04.npy", arrays)
    np.save(src / "patch_component_labels.npy", arrays.astype(np.int32))
    metrics = manifest.assign(detection_status=summary.status,
                              p16_normalized_weighted_tile_variance=0.5)
    if not period:
        metrics = metrics.iloc[2:]
    csv = tmp_path / "metrics.csv"
    metrics.to_csv(csv, index=False)
    def fake_loader(path):
        result = pd.read_csv(path / "frame_detection_summary.csv")
        return SimpleNamespace(dataset_metadata={"n_unavailable": int((result.status != "VALID").sum())})
    monkeypatch.setattr(live_tracking_input, "load_live_tracking_input", fake_loader)
    out = run(src, csv, tmp_path / "qc")
    result = pd.read_csv(out / "frame_detection_summary.csv")
    assert result.status.tolist() == ["WARMUP", "SPATIAL_QC" if period else "VALID", "SPATIAL_QC"]
    assert np.array_equal(np.load(src / "patch_state_p04.npy"), arrays)
    assert len(pd.read_csv(out / "normalized_qc_decisions.csv")) == (3 if period else 1)
