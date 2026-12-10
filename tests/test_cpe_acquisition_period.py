from datetime import datetime
from pathlib import Path
import json

import pytest

from cme_pipeline.stages.preprocessing import data_preparation as prep


def test_period_acquisition(monkeypatch, tmp_path):
    calls = []
    records = [
        {"file": str(tmp_path / (day + ".fts")),
         "date_obs": datetime.strptime(day, "%Y%m%d").isoformat()}
        for day in ("20110830", "20110901", "20111115", "20111130")
    ]

    def download(day, product, output_dir):
        calls.append(day)
        return [Path(output_dir) / (day + ".fts")]

    monkeypatch.setattr(prep, "download_cor2", download)
    monkeypatch.setattr(prep, "inspect_fits", lambda paths, **kwargs: records)
    path = prep.prepare_source(
        date="20111130", start_date="20110901",
        source="download", product="test", input_dir=None,
        output_dir=tmp_path, warmup_days=2,
    )
    data = json.loads(path.read_text())
    assert len(calls) == 93
    assert calls[0] == "20110830"
    assert calls[-1] == "20111130"
    assert calls == data["included_dates"]
    assert data["evaluation_start_date"] == "20110901"
    assert data["evaluation_end_date"] == "20111130"
    assert data["acquisition_start_date"] == "20110830"


def test_period_rejects_reversed_dates(tmp_path):
    with pytest.raises(ValueError, match="start_date"):
        prep.prepare_source(
            date="20110901", start_date="20110902",
            source="local", product="d7", input_dir=tmp_path,
            output_dir=tmp_path,
        )


def test_legacy_acquisition(monkeypatch, tmp_path):
    calls = []
    def download(day, product, output_dir):
        calls.append(day)
        return [Path(output_dir) / (day + ".fts")]
    monkeypatch.setattr(prep, "download_cor2", download)
    monkeypatch.setattr(prep, "inspect_fits", lambda paths, **kwargs: [
        {"file": "test.fts", "date_obs": "2010-12-12T00:00:00"}
    ])
    path = prep.prepare_source(
        date="20101212", source="download", product="test",
        input_dir=None, output_dir=tmp_path, warmup_days=2,
    )
    data = json.loads(path.read_text())
    assert calls == ["20101210", "20101211", "20101212"]
    assert "evaluation_start_date" not in data
