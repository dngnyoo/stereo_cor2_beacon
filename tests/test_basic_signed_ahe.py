"""Numerical invariant and edge-case tests for S2 (basic signed AHE)."""
from __future__ import annotations

import numpy as np
import pytest

from cme_pipeline.stages.detection.normalization import basic_signed_ahe, normalize_smoothed


def test_basic_signed_ahe_mask_zero_sign_and_bounds():
    rng = np.random.default_rng(2026)
    img = rng.normal(0.0, 15.0, size=(64, 64))
    valid = np.ones(img.shape, dtype=bool)
    valid[:, :8] = False
    valid[28:36, 28:36] = False
    img[12, 20] = 0.0
    img[~valid] = 1e12

    a = basic_signed_ahe(img, valid, tile=32, min_sign_samples=32)
    img2 = img.copy()
    img2[~valid] = -1e12
    b = basic_signed_ahe(img2, valid, tile=32, min_sign_samples=32)

    assert a.shape == img.shape
    assert np.isnan(a[~valid]).all()
    assert np.isfinite(a[valid]).all()
    assert a[12, 20] == 0.0
    assert np.all(a[valid & (img > 0.0)] >= 0.0)
    assert np.all(a[valid & (img < 0.0)] <= 0.0)
    assert float(np.max(np.abs(a[valid]))) <= 1.0
    # Deterministic and completely invariant to invalid pixels.
    assert np.array_equal(a, b, equal_nan=True)


def test_basic_signed_ahe_monotonic_and_ties():
    # Single tile to test pure ECDF monotonicity and symmetric tie handling.
    x = np.linspace(-50.0, 50.0, 64 * 64).reshape(64, 64)
    valid = np.ones(x.shape, dtype=bool)
    out = basic_signed_ahe(x, valid, tile=64, min_sign_samples=16)
    assert np.all(np.diff(out.ravel()) >= -1e-12)

    # All identical positive values -> tied mid-rank == 0.5
    const_pos = np.full((64, 64), 7.5)
    out_pos = basic_signed_ahe(const_pos, valid, tile=32, min_sign_samples=32)
    assert np.allclose(out_pos, 0.5, atol=1e-12)
    # All identical negative values -> tied mid-rank == -0.5
    const_neg = np.full((64, 64), -7.5)
    out_neg = basic_signed_ahe(const_neg, valid, tile=32, min_sign_samples=32)
    assert np.allclose(out_neg, -0.5, atol=1e-12)
    # All zero -> exact zero
    out_zero = basic_signed_ahe(np.zeros((64, 64)), valid, tile=32, min_sign_samples=32)
    assert np.all(out_zero == 0.0)


def test_basic_signed_ahe_sparse_tiles_and_extreme_values():
    rng = np.random.default_rng(7)
    img = rng.normal(0.0, 10.0, size=(64, 64))
    valid = np.zeros(img.shape, dtype=bool)
    valid[:32, :32] = True
    valid[40:44, 40:44] = True  # only 16 valid pixels (< 32) -> fallback to global ECDF
    out = basic_signed_ahe(img, valid, tile=32, min_sign_samples=32)
    assert np.isnan(out[~valid]).all()
    assert np.isfinite(out[valid]).all()

    # Extreme values stay bounded in [-1, 1] without throwing off valid pixels.
    full_v = np.ones(img.shape, dtype=bool)
    dirty = img.copy()
    dirty[5, 5] = 1e9
    dirty[10, 10] = -1e9
    od = basic_signed_ahe(dirty, full_v, tile=32, min_sign_samples=32)
    assert np.isfinite(od).all()
    assert float(np.max(np.abs(od))) <= 1.0
    assert od[5, 5] > 0.9
    assert od[10, 10] < -0.9

    # All-invalid returns all NaN
    assert np.isnan(basic_signed_ahe(img, np.zeros_like(full_v))).all()


def test_basic_signed_ahe_tile_boundary_continuity():
    # Smooth gradient across tile seam at column/row 32 must have no jump discontinuity.
    y, x = np.indices((64, 64), dtype=float)
    img = (x - 31.5) * 2.0 + 0.5 * (y - 31.5)
    valid = np.ones(img.shape, dtype=bool)
    out = basic_signed_ahe(img, valid, tile=32, min_sign_samples=16)
    seam_jump = float(np.mean(np.abs(out[:, 32] - out[:, 31])))
    interior_jump = float(np.mean(np.abs(out[:, 20] - out[:, 19])))
    assert seam_jump < max(5.0 * interior_jump, 0.15)


def test_normalize_smoothed_registers_basic_signed_ahe():
    rng = np.random.default_rng(1)
    img = rng.normal(0.0, 5.0, size=(64, 64))
    valid = np.ones(img.shape, dtype=bool)
    out, center, scale, score_scale, params = normalize_smoothed(
        img, valid, method="basic_signed_ahe", params={"tile": 32, "min_sign_samples": 32}
    )
    assert out is not None
    assert center == 0.0
    assert scale == 1.0
    assert score_scale == "bounded_signed_cdf"
    assert params["tile"] == 32
