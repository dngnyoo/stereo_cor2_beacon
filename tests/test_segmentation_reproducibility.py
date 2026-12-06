"""Bit-exact downstream regression on explicitly identified 32-pair replay."""
import hashlib
import json
import os
import unittest
from pathlib import Path
import numpy as np

REFERENCE = Path("validation/frozen/20101212/full_day_pipeline_validation/01_full_day_pipeline/results/science_arrays")
REPLAY = Path(os.environ.get("COR2_FROZEN_REPLAY_RUN", "runs/frozen_replay_e1_downstream"))

@unittest.skipUnless(os.environ.get("COR2_RUN_HISTORICAL") == "1" or "COR2_FROZEN_REPLAY_RUN" in os.environ,
                     "Historical replay: set COR2_RUN_HISTORICAL=1 and supply original reference artifacts")
class TestSegmentationReproducibility(unittest.TestCase):
    def check_array(self, name, shape, count, sha256):
        self.assertNotEqual(REPLAY.resolve(), Path("runs/baseline_rule_b").resolve(),
                            "General baseline is not a frozen replay")
        summary = REPLAY / "frozen_replay_summary.json"
        self.assertTrue(summary.is_file(), f"Replay provenance missing: {summary}")
        meta = json.loads(summary.read_text())
        self.assertEqual(meta["eval_pairs"], 32)
        self.assertEqual(meta["e1_tracks"], 219)
        self.assertEqual(meta["admitted_families"], 15)
        self.assertEqual(meta["admitted_tracks"], 37)
        self.assertTrue(meta["source"]["detection_dir"])
        self.assertTrue(meta["source"]["recomputed_track_states"])
        hist, actual = REFERENCE / name, REPLAY / "arrays" / name
        self.assertTrue(hist.is_file(), f"Historical file missing: {hist}")
        self.assertTrue(actual.is_file(), f"Replay file missing: {actual}")
        self.assertNotEqual(hist.resolve(), actual.resolve())
        self.assertEqual(hashlib.sha256(hist.read_bytes()).hexdigest(), sha256)
        a, b = np.load(hist, allow_pickle=False), np.load(actual, allow_pickle=False)
        self.assertEqual(a.shape, shape)
        self.assertEqual(b.shape, shape)
        self.assertEqual(a.dtype, b.dtype)
        self.assertEqual(int(a.sum()), count)
        self.assertEqual(int(b.sum()), count)
        self.assertTrue(np.array_equal(a, b),
                        f"Bitwise mismatch: {np.count_nonzero(a != b)} entries")

    def test_recovered_patch_masks_reproducibility(self):
        self.check_array("recovered_patch_masks_pipeline_b_full_day.npy", (32, 64, 64), 5174,
                         "576aef8a37d2c69a0651b673577b64b0815cf6d6989192447c7563315b6ffd27")

    def test_final_pixel_segmentation_reproducibility(self):
        self.check_array("final_pixel_segmentation_union.npy", (32, 256, 256), 50665,
                         "64e96cb269712253218f320857a6fa10e877484b65e826632f5d199823e53260")

if __name__ == "__main__":
    unittest.main()
