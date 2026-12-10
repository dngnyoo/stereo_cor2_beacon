"""D4 parameter validation and rejection of retired methods."""
import unittest

from cme_pipeline.stages.detection.detection import run_detection


class TestD4AbsoluteFloor(unittest.TestCase):
    def test_d4_requires_floor(self):
        with self.assertRaisesRegex(ValueError, "requires finite"):
            run_detection("/does/not/exist", method="d4", floor_mode="outer_p95")

    def test_d4_requires_outer_p95(self):
        with self.assertRaisesRegex(ValueError, "requires floor_mode=outer_p95"):
            run_detection("/does/not/exist", method="d4", floor_mode="frame_median",
                          absolute_p04_floor=0.5)

    def test_d4_rejects_invalid_floor(self):
        for val in (-0.1, float("nan"), float("inf")):
            with self.subTest(val=val), self.assertRaises(ValueError):
                run_detection("/does/not/exist", method="d4", floor_mode="outer_p95",
                              absolute_p04_floor=val)

    def test_c3_is_retired(self):
        with self.assertRaisesRegex(ValueError, "Only the detection method is supported"):
            run_detection("/does/not/exist", method="c3", floor_mode="outer_p95",
                          absolute_p04_floor=0.5)

    def test_c0_is_retired(self):
        with self.assertRaisesRegex(ValueError, "Only the detection method is supported"):
            run_detection("/does/not/exist", method="c0", absolute_p04_floor=0.5)


if __name__ == "__main__":
    unittest.main()
