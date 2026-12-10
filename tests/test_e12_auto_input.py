import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import requests
from astropy.io import fits

from cme_pipeline.stages.preprocessing import e12_input
from cme_pipeline.stages.preprocessing.data_preparation import download_cor2


def make_fits(root, source, stamp, *, shape=(256, 256), offset=0):
    path = root / source / stamp.strftime("%Y%m%d") / stamp.strftime("%Y%m%d_%H%M%S_d7c2A.fts")
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU(np.zeros(shape, dtype=np.int16))
    hdu.header["DATE-OBS"] = (stamp + timedelta(seconds=offset)).isoformat()
    hdu.writeto(path)
    return path


def test_local_and_download_same_e12_selection(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    # One provisional observation on day one, then a strict midnight pair.
    start = datetime(2024, 1, 1, 23, 54, 24, 6000)
    times = [start + timedelta(minutes=30*i) for i in range(6)]
    make_fits(raw, "science", times[0])
    make_fits(raw, "science", times[1], offset=10)
    make_fits(raw, "beacon", times[1])
    make_fits(raw, "science", times[2], shape=(1024, 1024))
    make_fits(raw, "science", times[3])
    make_fits(raw, "science", times[4])
    make_fits(raw, "beacon", times[4])
    make_fits(raw, "science", times[5])
    calls = []

    def fake_download(day, product, directory, *, allow_empty):
        assert allow_empty
        calls.append((day, product))
        return sorted(directory.glob("*.fts"))

    monkeypatch.setattr(e12_input, "download_cor2", fake_download)
    kwargs = dict(raw_root=raw, date="20240102", start_date="20240102", warmup_days=1)
    local = e12_input.prepare_local_e12(**kwargs, output_dir=tmp_path/"local")
    downloaded = e12_input.prepare_local_e12(**kwargs, output_dir=tmp_path/"download", download=True)
    a = json.loads(local.read_text())["cadence_selection"]
    b = json.loads(downloaded.read_text())["cadence_selection"]
    assert a == b
    assert a["n_pairs"] == 3
    assert a["n_removed_pairs"] == 2
    assert a["pairs"][0]["start_time"].startswith("2024-01-01")
    assert a["pairs"][0]["end_time"].startswith("2024-01-02")
    assert len(calls) == 4
    with (local.parent/"combined_input_manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["selection_reason"] == "BEACON_FALLBACK"
    assert rows[4]["selection_reason"] == "SCIENCE_PREFERRED"
    with (local.parent/"cadence_phase_details.csv").open() as stream:
        phases = list(csv.DictReader(stream))
    assert len(phases) == 2
    assert phases[0]["phase_supported"] == "False"
    assert round(float(phases[0]["phase_sec"])*1e6) == 1464006000


class ListingSession:
    def __init__(self, status, body=""):
        self.status, self.body = status, body

    def get(self, url, **kwargs):
        response = requests.Response()
        response.status_code = self.status
        response.url = url
        response._content = self.body.encode()
        response._content_consumed = True
        return response


@pytest.mark.parametrize("status", [200, 404])
def test_empty_archive_opt_in(tmp_path, status):
    session = ListingSession(status, "<html><a href='../'>Parent Directory</a></html>")
    assert download_cor2("20240101", "science_raw", tmp_path,
                         session=session, allow_empty=True) == []
    with pytest.raises((ValueError, requests.HTTPError)):
        download_cor2("20240101", "science_raw", tmp_path, session=session)


def test_permission_error_not_empty(tmp_path):
    with pytest.raises(requests.HTTPError):
        download_cor2("20240101", "science_raw", tmp_path,
                      session=ListingSession(403), allow_empty=True)
