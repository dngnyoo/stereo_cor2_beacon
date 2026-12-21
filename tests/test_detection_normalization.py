"""Unit and regression tests for selectable detection normalization (N0-N3R)."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np
import pytest

from cme_pipeline.stages.detection.detection import _smooth_and_z, run_detection
from cme_pipeline.stages.detection.normalization import (
    BOUNDED_CDF_METHODS,
    NORMALIZATION_METHODS,
    build_normalization_bundle,
    normalize_smoothed,
)


def _synthetic_frame(seed: int = 20261221):
    rng = np.random.default_rng(seed)
    img = rng.normal(0.0, 12.0, size=(256, 256))
    y, x = np.indices(img.shape)
    r = np.hypot(x - 128.0, y - 128.0)
    valid = (r >= 22.0) & (r <= 122.0)
    img[128, 180] = 0.0
    return img, valid


@pytest.mark.parametrize("method", NORMALIZATION_METHODS)
def test_all_methods_preserve_mask_and_finiteness(method):
    img, valid = _synthetic_frame()
    out, center, scale, score_scale, params = normalize_smoothed(img, valid, method=method)
    assert out is not None
    assert out.shape == img.shape
    assert np.isnan(out[~valid]).all()
    assert np.isfinite(out[valid]).all()
    assert np.isfinite(center) and np.isfinite(scale) and scale > 0
    if method in BOUNDED_CDF_METHODS:
        assert score_scale == "bounded_signed_cdf"
        assert float(np.max(np.abs(out[valid]))) <= 1.0 + 1e-12
        assert out[128, 180] == 0.0
        assert np.all(out[valid & (img > 0.0)] >= 0.0)
        assert np.all(out[valid & (img < 0.0)] <= 0.0)
    else:
        assert score_scale == "unbounded_z"


def test_n3r_uses_physical_zero_not_median_and_resists_outlier():
    # Shift distribution strongly positive so median != 0.
    rng = np.random.default_rng(99)
    img = rng.normal(25.0, 10.0, size=(64, 64))
    valid = np.ones(img.shape, dtype=bool)
    img[20, 20] = 0.0
    img[20, 21] = -2.0
    img[20, 22] = 2.0

    # N1 centers at median (~25), so physical 0 maps negative (~-2.5).
    n1, med, mad, _, _ = normalize_smoothed(img, valid, method="global_median_mad")
    assert med > 15.0
    assert n1[20, 20] < -1.0

    # N3-R keeps physical 0 anchored at 0.0 even when median != 0.
    n3r, center, half_range, _, resolved = normalize_smoothed(
        img, valid, method="robust_masked_signed_clahe", params={"range_mad_k": 6.0}
    )
    assert center == 0.0
    assert half_range == pytest.approx(6.0 * mad, rel=1e-12)
    assert resolved["frame_median_reference"] == pytest.approx(med, rel=1e-12)
    assert n3r[20, 20] == 0.0
    assert n3r[20, 21] <= 0.0
    assert n3r[20, 22] >= 0.0

    # Flipping a single extreme outlier leaves N3-R range & output unchanged (clipped to +-k*MAD).
    img_a = img.copy()
    img_b = img.copy()
    img_a[0, 0] = 1e9
    img_b[0, 0] = -1e9
    out_a, _, hr_a, _, _ = normalize_smoothed(
        img_a, valid, method="robust_masked_signed_clahe", params={"range_mad_k": 6.0}
    )
    out_b, _, hr_b, _, _ = normalize_smoothed(
        img_b, valid, method="robust_masked_signed_clahe", params={"range_mad_k": 6.0}
    )
    assert hr_a == pytest.approx(hr_b, rel=1e-3)
    # Excluding the flipped pixel itself, maps match closely despite the 1-sample median shift.
    sel = valid.copy()
    sel[0, 0] = False
    assert np.allclose(out_a[sel], out_b[sel], atol=5e-3)


def test_n3r_avoids_bright_cme_range_inflation_relative_to_n3():
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 10.0, size=(256, 256))
    valid = np.ones(base.shape, dtype=bool)
    bright = base.copy()
    # Add a bright localized CME (~2% of pixels, larger than P99.5 cutoff).
    bright[100:136, 100:136] = 400.0
    _, _, q_n3, _, _ = normalize_smoothed(bright, valid, method="masked_signed_clahe")
    _, _, q_n3r, _, _ = normalize_smoothed(
        bright, valid, method="robust_masked_signed_clahe", params={"range_mad_k": 6.0}
    )
    assert q_n3 > 300.0
    assert q_n3r < 100.0


def test_bundle_keeps_segmentation_signal_independent():
    img, valid = _synthetic_frame()
    bundle_n0 = build_normalization_bundle(img, img, valid, method="global_zscore")
    bundle_n3r = build_normalization_bundle(
        img, img, valid, method="robust_masked_signed_clahe", params={"range_mad_k": 6.0}
    )
    assert bundle_n3r.score_scale == "bounded_signed_cdf"
    assert np.array_equal(bundle_n3r.segmentation_signal, bundle_n0.segmentation_signal, equal_nan=True)
    assert not np.allclose(bundle_n3r.detection_activity[valid], bundle_n3r.segmentation_signal[valid])


def test_run_detection_default_matches_explicit_global_zscore(tmp_path: Path):
    pre = tmp_path / "preprocessed"
    pre.mkdir()
    rng = np.random.default_rng(11)
    rd = rng.normal(0.0, 5.0, size=(4, 256, 256)).astype(np.float32)
    valid = np.ones(rd.shape, dtype=bool)
    np.save(pre / "north_up_RD_DNs_per_second.npy", rd)
    np.save(pre / "north_up_pair_valid_masks.npy", valid)
    (pre / "preprocessing_metadata.json").write_text(
        json.dumps({"unit": "DN/s", "msb_applied": False, "requested_date": "20240511"})
    )
    rows = []
    t0 = datetime(2024, 5, 10, 0, 24)
    for i in range(4):
        t = t0 + timedelta(hours=12 * i)
        rows.append({
            "pair_index": i + 1,
            "start_time": (t - timedelta(minutes=30)).isoformat(),
            "end_time": t.isoformat(),
            "date_str": int(t.strftime("%Y%m%d")),
        })
    with (pre / "01_rd_manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    out_default = run_detection(pre, absolute_p04_floor=0.5, output_dir=tmp_path / "d0")
    out_explicit = run_detection(
        pre, absolute_p04_floor=0.5, output_dir=tmp_path / "d1",
        normalization_method="global_zscore",
    )
    assert np.array_equal(
        np.load(out_default / "patch_state_p04.npy"),
        np.load(out_explicit / "patch_state_p04.npy"),
    )
    assert np.array_equal(
        np.load(out_default / "patch_component_labels.npy"),
        np.load(out_explicit / "patch_component_labels.npy"),
    )
    assert (out_default / "frame_detection_summary.csv").read_text() == (
        out_explicit / "frame_detection_summary.csv"
    ).read_text()
    # Metadata omits normalization_method for canonical N0 default.
    assert "normalization_method" not in json.loads((out_default / "detection_metadata.json").read_text())

    # Experimental N3-R runs end-to-end and records provenance.
    out_n3r = run_detection(
        pre, absolute_p04_floor=0.1, output_dir=tmp_path / "n3r",
        normalization_method="robust_masked_signed_clahe",
        normalization_params={"range_mad_k": 6.0},
    )
    meta = json.loads((out_n3r / "detection_metadata.json").read_text())
    assert meta["normalization_method"] == "robust_masked_signed_clahe"
    assert meta["normalization_score_scale"] == "bounded_signed_cdf"
    assert meta["normalization_params"]["range_mad_k"] == 6.0

    # _smooth_and_z rejects unknown methods.
    with pytest.raises(ValueError):
        _smooth_and_z(rd[0], valid[0], denoiser="gaussian", normalization_method="unknown")
