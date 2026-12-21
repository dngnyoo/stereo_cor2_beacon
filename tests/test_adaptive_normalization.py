"""Numerical invariant and edge-case tests for P0/P1 normalization helpers."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.experiment_adaptive_normalization import (
    _clip_histogram,
    reference_clahe,
    robust_z,
)


def test_clip_histogram_conserves_mass_and_respects_cap():
    for hist in (
        np.array([100, 0, 0, 0, 0, 0, 0, 0]),
        np.array([500, 300, 10, 5, 1, 0, 0, 0]),
        np.array([12, 12, 12, 12]),
    ):
        for limit in (0.005, 0.01, 0.25, 1.0):
            clipped = _clip_histogram(hist, limit)
            cap = max(int(np.ceil(hist.sum() / len(hist))), int(np.ceil(limit * hist.sum())))
            assert int(clipped.sum()) == int(hist.sum())
            assert np.all(clipped >= 0)
            assert np.all(clipped <= cap)


def test_masked_signed_clahe_invariants_and_extreme_invalid():
    rng = np.random.default_rng(42)
    img = rng.normal(0.0, 20.0, size=(64, 64))
    valid = np.ones(img.shape, dtype=bool)
    valid[:, :10] = False
    valid[26:38, 26:38] = False  # synthetic occulter
    img[15, 20] = 0.0
    img[~valid] = 1e15  # extreme invalid values must be ignored

    out1 = reference_clahe(img, valid, tile=32, clip_limit=0.01, bins=256, masked=True, signed=True)
    img2 = img.copy()
    img2[~valid] = -1e15
    out2 = reference_clahe(img2, valid, tile=32, clip_limit=0.01, bins=256, masked=True, signed=True)

    assert out1.shape == img.shape
    assert np.isnan(out1[~valid]).all()
    assert np.isfinite(out1[valid]).all()
    assert out1[15, 20] == 0.0
    assert np.all(out1[valid & (img > 0)] >= 0.0)
    assert np.all(out1[valid & (img < 0)] <= 0.0)
    assert float(np.max(np.abs(out1[valid]))) <= 1.0
    assert np.array_equal(out1, out2, equal_nan=True)


def test_masked_signed_clahe_monotonic_on_global_ramp():
    x = np.linspace(-100.0, 100.0, 64 * 64).reshape(64, 64)
    valid = np.ones(x.shape, dtype=bool)
    out = reference_clahe(x, valid, tile=64, clip_limit=0.01, bins=256, masked=True, signed=True)
    flat_out = out.ravel()
    assert np.all(np.diff(flat_out) >= -1e-12)
    assert out[0, 0] == pytest.approx(-1.0, abs=1e-6)
    assert out[-1, -1] == pytest.approx(1.0, abs=1e-6)


def test_clahe_edge_cases():
    shape = (64, 64)
    # All-invalid
    all_bad = np.zeros(shape, dtype=bool)
    assert np.isnan(reference_clahe(np.ones(shape), all_bad)).all()
    # Constant nonzero and all-zero
    valid = np.ones(shape, dtype=bool)
    assert np.all(reference_clahe(np.zeros(shape), valid, masked=True, signed=True) == 0.0)
    assert np.all(reference_clahe(np.full(shape, 5.0), valid, masked=True, signed=True) == 0.0)
    assert np.all(reference_clahe(np.zeros(shape), valid, masked=False, signed=False) == 0.5)
    # Sparse valid tile (<32 valid pixels) falls back cleanly
    sparse_v = np.zeros(shape, dtype=bool)
    sparse_v[:32, :32] = True
    sparse_v[40:42, 40:44] = True  # only 8 valid pixels in bottom-right tile
    rng = np.random.default_rng(7)
    arr = rng.normal(size=shape)
    out = reference_clahe(arr, sparse_v, tile=32, masked=True, signed=True)
    assert np.isfinite(out[sparse_v]).all()
    assert np.isnan(out[~sparse_v]).all()
    # Strong positive and negative single-pixel outliers
    arr_out = arr.copy()
    arr_out[5, 5] = 1e9
    arr_out[10, 10] = -1e9
    out_pos_neg = reference_clahe(arr_out, valid, tile=32, masked=True, signed=True)
    assert np.isfinite(out_pos_neg).all()
    assert float(np.max(np.abs(out_pos_neg))) <= 1.0


def test_robust_z_edge_cases():
    valid = np.ones((16, 16), dtype=bool)
    # Constant image -> zero MAD -> returns NaN map cleanly
    out_const, med, scale = robust_z(np.full((16, 16), 3.0), valid)
    assert np.isnan(out_const).all()
    assert med == 3.0
    assert scale == 0.0
    # All invalid
    out_inv, med_i, scale_i = robust_z(np.ones((16, 16)), np.zeros((16, 16), dtype=bool))
    assert np.isnan(out_inv).all()
    assert np.isnan(med_i) and np.isnan(scale_i)
    # Single extreme outlier does not distort MAD scale significantly
    rng = np.random.default_rng(123)
    clean = rng.normal(0.0, 10.0, size=(64, 64))
    dirty = clean.copy()
    dirty[0, 0] = 60000.0
    _, _, s_clean = robust_z(clean, np.ones(clean.shape, dtype=bool))
    _, _, s_dirty = robust_z(dirty, np.ones(dirty.shape, dtype=bool))
    assert abs(s_dirty - s_clean) / s_clean < 0.02
