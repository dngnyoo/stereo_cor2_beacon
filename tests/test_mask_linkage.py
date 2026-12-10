"""Small independent fixture for the Stage 07 observation linkage contract."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from cme_pipeline.core.run_layout import initialize_run, complete_stage, _hash_file
from cme_pipeline.core.sparse_masks import SparseFrameMask, save_sparse_masks
from cme_pipeline.stages.segmentation.mask_linkage import write_linkage


@pytest.fixture
def saved_inputs(tmp_path):
    root = tmp_path / "upstream"
    initialize_run(root, {}, "TEST", {})
    raw = tmp_path / "science"
    raw.mkdir()
    times = ["2010-12-12T00:00:00", "2010-12-12T00:30:00",
             "2010-12-12T01:00:00"]
    observations = []
    for i, time in enumerate(times):
        path = raw / f"observation_{i}.fts"
        header = fits.Header()
        header["DATE-OBS"] = time
        header["DSUN_OBS"] = 1.45e11
        header["HGLN_OBS"] = 85.0 + i
        header["HGLT_OBS"] = -7.0
        header.add_history("first history")
        header.add_history("second history")
        fits.PrimaryHDU(np.zeros((2, 2), dtype=np.int16), header).writeto(path)
        observations.append(path)
    rows = pd.DataFrame({
        "pair_index": [1, 2], "rd_pair_id": ["a", "b"],
        "start_time": times[:-1], "end_time": times[1:],
        "start_file": list(map(str, observations[:-1])),
        "end_file": list(map(str, observations[1:])),
        "date_str": [20101212, 20101212], "delta_t_min": [30., 30.],
        "unit": ["DN/s", "DN/s"],
    })
    shape = (2, 256, 256)
    np.save(root / "rd.npy", np.zeros(shape, dtype=np.float32))
    np.save(root / "valid.npy", np.ones(shape, dtype=bool))
    rows.to_csv(root / "rd.csv", index=False)
    wcs = fits.Header()
    wcs["CTYPE1"] = "HPLN-TAN"
    wcs["CTYPE2"] = "HPLT-TAN"
    wcs["CRPIX1"] = 127.6
    wcs["CRPIX2"] = 128.5
    wcs["CRVAL1"] = 0.
    wcs["CRVAL2"] = 0.
    wcs["CDELT1"] = .0326666667
    wcs["CDELT2"] = .0326666667
    wcs["CUNIT1"] = "deg"
    wcs["CUNIT2"] = "deg"
    (root / "wcs.txt").write_text(wcs.tostring(sep="\n", padding=False))
    (root / "pre.json").write_text(json.dumps({"calibration_method": "secchi_idl_e12"}))
    complete_stage(root, "preprocessing", {}, {
        "rd": "rd.npy", "valid_mask": "valid.npy", "manifest": "rd.csv",
        "geometry": "wcs.txt", "source_provenance": "pre.json",
    }, "test", {})
    (root / "placeholder").write_text("fixture")
    complete_stage(root, "tracking", {}, {
        "track_states": "placeholder", "track_ownership": "placeholder",
        "tracking_provenance": "placeholder",
    }, "test", {})
    qc = rows[["pair_index", "end_time"]].copy()
    qc["status"] = ["WARMUP", "VALID"]
    qc["usable_detection"] = [False, True]
    qc["in_requested_date"] = [False, True]
    qc.to_csv(root / "qc.csv", index=False)
    complete_stage(root, "detection", {}, {
        "patch_activation": "placeholder", "component_labels": "placeholder",
        "frame_qc": "qc.csv", "detection_scores": "placeholder",
    }, "test", {})
    track = rows.copy()
    track["f_idx"] = [0, 1]
    track["observation_status"] = qc["status"]
    track["usable_detection"] = qc["usable_detection"]
    track["warmup_or_eval"] = ["WARMUP", "EVALUATION"]
    union = np.zeros(shape, dtype=bool)
    union[1, 120, 130] = True
    union[1, 120, 131] = True
    np.save(root / "union.npy", union)
    family = SparseFrameMask(shape)
    family[1] = union[1]
    save_sparse_masks(root / "families.npz", {"mask_FAM_T01": family})
    return root, track, union


def test_linkage_automatic_and_replay(saved_inputs, tmp_path):
    root, track, union = saved_inputs
    before = {p: _hash_file(p) for p in root.rglob("*") if p.is_file()}
    for name, supplied in (("automatic", track), ("replay", None)):
        dest = tmp_path / name
        files = write_linkage(root, dest, root / "union.npy", root / "families.npz",
                              tracking_manifest=supplied)
        assert len(files) == 5
        frames = pd.read_csv(files["mask_frame_manifest"])
        families = pd.read_csv(files["family_frame_manifest"])
        headers = [json.loads(s) for s in files["observation_headers"].read_text().splitlines()]
        meta = json.loads(files["linkage_metadata"].read_text())
        assert frames.mask_index.tolist() == [0, 1]
        assert frames.rd_index.tolist() == [0, 1]
        assert frames.segmented_pixels.tolist() == [0, 2]
        assert frames.observation_status.tolist() == ["WARMUP", "VALID"]
        assert frames.end_observation_id.iloc[0] == frames.start_observation_id.iloc[1]
        assert len(headers) == 3
        assert set(frames.start_observation_id) | set(frames.end_observation_id) == {
            h["observation_id"] for h in headers}
        assert families.mask_key.tolist() == ["mask_FAM_T01"]
        assert families.mask_index.tolist() == [1]
        assert families.active_pixels.tolist() == [2]
        assert (dest / frames.rd_array_path.iloc[0]).resolve() == root / "rd.npy"
        assert (dest / frames.union_mask_path.iloc[0]).resolve() == root / "union.npy"
        for h in headers:
            assert _hash_file((dest / h["fits_path"]).resolve()) == h["fits_sha256"]
            reconstructed = fits.Header.fromstring(h["header_text"], sep="\n")
            assert list(reconstructed["HISTORY"]) == ["first history", "second history"]
        for name, item in meta["source_artifacts"].items():
            assert _hash_file((dest / item["path"]).resolve()) == item["sha256"], name
        for name, sha in meta["exports"].items():
            assert _hash_file(dest / name) == sha
        assert files["mask_wcs_header"].read_bytes() == (root / "wcs.txt").read_bytes()
        with pytest.raises(FileExistsError):
            write_linkage(root, dest, root / "union.npy", root / "families.npz")
    assert all(_hash_file(p) == sha for p, sha in before.items())


def test_linkage_rejects_misaligned_frames(saved_inputs, tmp_path):
    root, track, _ = saved_inputs
    track = track.iloc[::-1].reset_index(drop=True)
    dest = tmp_path / "bad"
    with pytest.raises(ValueError, match="manifest mismatch"):
        write_linkage(root, dest, root / "union.npy", root / "families.npz",
                      tracking_manifest=track)
    assert not dest.exists()


def test_linkage_rejects_missing_original_fits(saved_inputs, tmp_path):
    root, track, _ = saved_inputs
    Path(track.start_file.iloc[0]).unlink()
    dest = tmp_path / "bad"
    with pytest.raises(FileNotFoundError):
        write_linkage(root, dest, root / "union.npy", root / "families.npz",
                      tracking_manifest=track)
    assert not dest.exists()
