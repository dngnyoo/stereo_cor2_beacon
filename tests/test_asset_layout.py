"""Tests for reorganized calibration and frozen reference locations."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_assets_present():
    assert (ROOT / "validation/frozen/20101212/experiments").is_dir()
    assert (ROOT / "validation/frozen/20101212/catalogs").is_dir()


def test_calibration_assets_present():
    assert (ROOT / "Calibration/cor2A_mask.fts").is_file()
    assert (ROOT / "Calibration/backgrounds/monthly_min/a").is_dir()


def test_official_mask_configuration():
    from cme_pipeline.stages.preprocessing.north_up_preprocessing import (
        COR2A_MASK_SHA256, load_cor2_mask,
    )

    data, path, digest = load_cor2_mask()
    assert path == (ROOT / "Calibration/cor2A_mask.fts").resolve()
    assert data.shape == (2048, 2048)
    assert digest == COR2A_MASK_SHA256
