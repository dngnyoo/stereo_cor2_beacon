"""Unit tests for L7-H selective RD extraction, mask alignment, and review queue."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.render_l7h_cases import build_radius_grid, pick_contact_indices, verify_checksums
from scripts.server_extract_rd_frames import sha256_file


def test_pick_contact_indices_bounds():
    assert pick_contact_indices(5, max_panels=12) == [0, 1, 2, 3, 4]
    sel = pick_contact_indices(48, max_panels=12)
    assert len(sel) == 12
    assert sel[0] == 0 and sel[-1] == 47
    assert sel == sorted(sel)


def test_build_radius_grid_center_zero():
    g = build_radius_grid((256, 256), rsun_px=8.48)
    assert g.shape == (256, 256)
    assert g[128, 127] < 0.2


def test_verify_checksums_roundtrip(tmp_path: Path):
    f = tmp_path / "sample.bin"
    f.write_bytes(b"stereo-cor2-test")
    digest = sha256_file(f)
    (tmp_path / "extraction_checksums.sha256").write_text(f"{digest}  sample.bin\n", encoding="utf-8")
    ok, rows = verify_checksums(tmp_path)
    assert ok is True
    assert len(rows) == 1 and rows[0]["ok"] is True


def test_pilot_manifest_and_review_queue_integrity():
    root = Path("results/l7_case_visualization_001")
    pilot = json.loads((root / "extraction_manifests/pilot_request.json").read_text(encoding="utf-8"))
    assert pilot["total_unique_frames"] == 130
    assert len(pilot["years"]) == 5

    queue = pd.read_csv(root / "case_visual_review_queue.csv")
    assert queue["in_primary_review_queue"].all()

    rev = pd.read_csv(root / "review/human_review_sheet.csv")
    assert (rev["rd_only_review_status"] == "PENDING_HUMAN_REVIEW").all()
    assert (rev["seg_review_status"] == "PENDING_HUMAN_REVIEW").all()
    assert (rev["external_agreement_status"] == "PENDING_HUMAN_REVIEW").all()
    assert rev["rd_only_visible_cme"].isna().all()
