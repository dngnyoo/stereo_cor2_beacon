"""Offline detector tests for causal T24, D4 hierarchy and unavailable states."""
import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from cme_pipeline.stages.detection.detection import (
    _pure_hierarchy, _threshold, _outer_background_p95, run_detection,
)


class TestDetectorCore(unittest.TestCase):
    def test_robust_threshold(self):
        self.assertAlmostEqual(_threshold(np.ones(10)), 1.0)

    def test_t24_mad_multiplier_is_configurable_and_default_unchanged(self):
        scores = np.array([1., 2., 3., 4., 7.])
        median = float(np.median(scores))
        mad = float(np.median(np.abs(scores - median)))
        self.assertAlmostEqual(_threshold(scores), median + 3 * 1.4826 * mad)
        self.assertAlmostEqual(_threshold(scores, 4), median + 4 * 1.4826 * mad)
        self.assertGreater(_threshold(scores, 4), _threshold(scores, 3))
        with self.assertRaises(ValueError):
            _threshold(scores, -1)
        with self.assertRaises(ValueError):
            _threshold(scores, float("nan"))

    def test_outer_p95_uses_full_annulus_distribution(self):
        scores = np.ones((64, 64))
        accepted = np.ones((64, 64), dtype=bool)
        y, x = np.indices((64, 64), dtype=float)
        r = np.hypot((x + .5) * 4 - 128., (y + .5) * 4 - 128.)
        ring = (r >= 88) & (r <= 116)
        scores[ring] = 3 + x[ring] / 10
        floor, count = _outer_background_p95(scores, accepted)
        self.assertEqual(count, int(ring.sum()))
        self.assertAlmostEqual(floor, float(np.percentile(scores[ring], 95)))

    def test_hierarchy_requires_same_parent(self):
        flat = {16: np.zeros((16, 16), bool),
                8: np.zeros((32, 32), bool),
                4: np.zeros((64, 64), bool)}
        flat[16][6, 6] = True
        flat[8][14, 14] = True  # p16 neighbor rather than same parent
        flat[4][28, 28] = True
        self.assertFalse(_pure_hierarchy(flat)[4][28, 28])
        flat[16][7, 7] = True
        self.assertTrue(_pure_hierarchy(flat)[4][28, 28])

    def test_warmup_and_requested_day_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "preprocessed"
            inp.mkdir()
            rng = np.random.default_rng(7)
            rd = np.stack([
                rng.normal(0, 1, (256, 256)).astype("f4")
                for _ in range(3)
            ])
            np.save(inp / "north_up_RD_DNs_per_second.npy", rd)
            np.save(inp / "north_up_pair_valid_masks.npy",
                    np.ones(rd.shape, dtype=bool))
            (inp / "preprocessing_metadata.json").write_text(json.dumps({
                "unit": "DN/s", "msb_applied": False, "requested_date": "20240511"
            }))
            rows = []
            start = datetime(2024, 5, 10, 0, 23, 54)
            for i in range(3):
                t = start + timedelta(hours=12 * i)
                rows.append({
                    "pair_index": i + 1,
                    "start_time": (t - timedelta(minutes=30)).isoformat(),
                    "end_time": t.isoformat(),
                    "date_str": int(t.strftime("%Y%m%d"))
                })
            with (inp / "01_rd_manifest.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            out = run_detection(inp, method="d4", absolute_p04_floor=0.5, requested_date="20240511")
            states = np.load(out / "patch_state_p04.npy")
            self.assertEqual(json.loads((out / "detection_metadata.json").read_text())["t24_mad_multiplier"], 3.0)
            second = run_detection(inp, method="d4", absolute_p04_floor=0.5, requested_date="20240511",
                                   t24_mad_multiplier=4, output_dir=root / "d4_4mad")
            self.assertEqual(json.loads((second / "detection_metadata.json").read_text())["t24_mad_multiplier"], 4.0)
            summary = list(csv.DictReader((second / "frame_detection_summary.csv").open()))
            self.assertTrue(all(float(row["t24_mad_multiplier"]) == 4.0 for row in summary))
            self.assertEqual(states.shape, (3, 64, 64))
            self.assertTrue(np.all(states[0] == -1))
            self.assertTrue(np.all(states[1] == -1))
            self.assertEqual(json.loads((out / "detection_metadata.json").read_text())["detector"], "detection")
            from cme_pipeline.diagnostics.detection_diagnostics import save_detection_diagnostics
            images = save_detection_diagnostics(out, date="20240511", all_frames=True)
            self.assertEqual(len(images), 1)
            self.assertTrue(images[0].is_file())
            with self.assertRaises(FileExistsError):
                save_detection_diagnostics(out, date="20240511", all_frames=True)



if __name__ == "__main__":
    unittest.main()
