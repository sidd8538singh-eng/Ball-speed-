"""
Integration Tests for Backend API, Live Service, and Two-Stump DRS Setup Validation.
"""

import os
import sys
import unittest
import cv2
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from fastapi.testclient import TestClient
from backend.app import app
from backend.live_service import LiveCameraService


class TestStrictAPIAndSetup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def _build_calib_payload(self, cam_pos):
        w, h = 1280, 720
        fx = 1400.0
        K = np.array([[fx, 0, w / 2.0], [0, fx, h / 2.0], [0, 0, 1]], dtype=np.float64)
        pitch = np.radians(8.5)
        R_pitch = np.array([
            [1.0, 0.0, 0.0],
            [0.0, np.cos(pitch), -np.sin(pitch)],
            [0.0, np.sin(pitch), np.cos(pitch)],
        ])
        R_w2c = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) @ R_pitch.T
        rvec, _ = cv2.Rodrigues(R_w2c)
        C = np.array(cam_pos, dtype=np.float64)
        tvec = -R_w2c @ C

        obj_pts = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.711],
            [0.0, 20.12, 0.0],
            [0.0, 20.12, 0.711],
        ], dtype=np.float64)
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, None)
        p = proj.reshape((-1, 2))

        return {
            "image_points": {
                "near_base": [float(p[0, 0]), float(p[0, 1])],
                "near_top": [float(p[1, 0]), float(p[1, 1])],
                "far_base": [float(p[2, 0]), float(p[2, 1])],
                "far_top": [float(p[3, 0]), float(p[3, 1])],
            },
            "image_width": w,
            "image_height": h,
            "initial_focal_length_px": fx,
        }

    def test_calibrate_accepts_camera_behind_near_stumps_at_any_distance(self):
        """Camera behind near stumps (>= 0m) passes both Stumps & DRS stages regardless of distance."""
        for pos in ([0.0, -4.5, 2.0], [0.0, -7.5, 2.0], [1.5, -10.5, 2.4]):
            payload = self._build_calib_payload(pos)
            res = self.client.post("/api/calibrate", json=payload)
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertTrue(data["success"], msg=f"Expected behind-stumps calibration at {pos} to succeed: {data.get('message')}")
            self.assertEqual(data["stumps_calibration_status"], "VALID")
            self.assertEqual(data["drs_line_calibration_status"], "VALID")
            self.assertEqual(data["combined_calibration_status"], "VALID")

    def test_calibrate_rejects_camera_in_front_of_stumps(self):
        """Camera in front of near stumps (Y > 0) must fail Stage 1 and block Stage 2."""
        for bad_pos in ([0.0, 1.5, 2.0], [0.5, 3.0, 2.0]):
            payload = self._build_calib_payload(bad_pos)
            res = self.client.post("/api/calibrate", json=payload)
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertFalse(data["success"], msg=f"Expected in-front camera position {bad_pos} to be rejected")
            self.assertEqual(data["stumps_calibration_status"], "INVALID")
            self.assertEqual(data["drs_line_calibration_status"], "INVALID")
            self.assertEqual(data["combined_calibration_status"], "INVALID")
            self.assertIn("INVALID_CAMERA_SETUP", data.get("message", ""))

    def test_live_service_telemetry_never_fabricates_speed(self):
        """LiveCameraService returns NOT_MEASURED and None speeds on blank frame."""
        live = LiveCameraService()
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        telemetry = live.process_live_frame(blank)
        dash = telemetry["speed_dashboard"]
        self.assertEqual(dash["measurement_status"], "NOT_MEASURED")
        self.assertIsNone(dash["release_speed_kmh"])
        self.assertIsNone(dash["current_speed_kmh"])
        self.assertIsNone(dash["c1_c2_speed_kmh"])
        self.assertFalse(telemetry["calibration_status"]["is_calibrated"])


if __name__ == "__main__":
    unittest.main()
