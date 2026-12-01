"""
Unit tests verifying that FallbackSpeedEstimator strictly acts as a NOT_MEASURED
failure reporter and never fabricates speeds, hashes, priors, or canonical calibrations.
"""

import unittest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import speed.fallback_speed_estimator as fallback_mod
from speed.fallback_speed_estimator import FallbackSpeedEstimator


class DummyMetadata:
    def __init__(self, width=1920, height=1080, fps=60.0, total_frames=60, file_hash="abcdef1234567890"):
        self.width = width
        self.height = height
        self.fps = fps
        self.total_frames = total_frames
        self.file_hash = file_hash
        self.file_name = "test_delivery.mp4"
        self.duration_seconds = total_frames / fps


class TestStrictNoFallbackSpeedEstimator(unittest.TestCase):
    def test_no_canonical_synthetic_generators_present(self):
        self.assertFalse(hasattr(fallback_mod, "create_canonical_camera_model"))
        self.assertFalse(hasattr(fallback_mod, "create_canonical_drs_line"))
        self.assertFalse(hasattr(fallback_mod, "create_canonical_reprojection_report"))

    def test_fallback_always_returns_not_measured_and_null_speed(self):
        estimator = FallbackSpeedEstimator()
        meta_a = DummyMetadata(file_hash="aaaa1111")
        meta_b = DummyMetadata(file_hash="bbbb2222")

        res_a = estimator.estimate_fallback(metadata=meta_a, radar_speed=145.0)
        res_b = estimator.estimate_fallback(metadata=meta_b, radar_speed=None)

        for res in (res_a, res_b):
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertFalse(res["is_measured"])
            self.assertIsNone(res["speed_kmh"])
            self.assertFalse(res["release_speed"].is_valid)
            self.assertEqual(res["release_speed"].status, "NOT_MEASURED")
            self.assertIsNone(res["c1_c2_result"])
            self.assertIsNone(res["trajectory_result"])
            self.assertEqual(res["qc_result"].status, "NOT_MEASURED")
            self.assertFalse(res["qc_result"].is_measured)


if __name__ == "__main__":
    unittest.main()
