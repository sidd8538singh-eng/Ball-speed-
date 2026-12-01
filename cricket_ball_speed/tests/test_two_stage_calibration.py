"""
Tests for the Mandatory Two-Stage Automatic Calibration System:
  - Stage 1: Stumps Calibration (near/far wickets, landmarks, confidence, 20.12m, 0-6m behind near wicket, pose & reprojection)
  - Stage 2: DRS Line Calibration (runs ONLY after Stage 1 succeeds; 20.12m axis, direction, perspective, scale, camera consistency, reprojection & uncertainty)
  - Combined Validation: Separate statuses and diagnostics; NOT_MEASURED whenever either stage fails; optional pitch/bowler preserved.
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np

CBS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(CBS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if CBS_DIR not in sys.path:
    sys.path.insert(0, CBS_DIR)

from cricket_ball_speed.main import CricketSpeedPipeline
from ball_processing.ball_observations import BallObservation
from calibration.automatic_stump_calibration import (
    AutomaticStumpDetectionResult,
    WicketObservation,
)
from calibration.calibration_manager import CalibrationManager
from calibration.camera_model import CameraModel
from calibration.drs_line import DRSLine, DRSLineValidator
from calibration.pitch_geometry import PitchDetectionResult
from calibration.reprojection import ReprojectionReport
from calibration.world_coordinates import WorldPitchGeometry
from detection.ball_detector import BallDetector


def _make_cam(
    width: int = 1280,
    height: int = 720,
    fx: float = 750.0,
    cam_pos: tuple = (0.0, -4.5, 2.0),
    tilt_deg: float = -8.0,
) -> CameraModel:
    cx, cy = width / 2.0, height / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    pitch_rad = np.radians(tilt_deg)
    R_pitch = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(pitch_rad), -np.sin(pitch_rad)],
        [0.0, np.sin(pitch_rad), np.cos(pitch_rad)],
    ], dtype=np.float64)
    R_w2c = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float64) @ R_pitch.T
    rvec, _ = cv2.Rodrigues(R_w2c)
    C = np.array(cam_pos, dtype=np.float64)
    tvec = -R_w2c @ C
    return CameraModel(K, np.zeros(5, dtype=np.float64), rvec, tvec, width, height)


def _stump_res(cam: CameraModel, include_far: bool = True, near_conf: float = 0.92, far_conf: float = 0.88) -> AutomaticStumpDetectionResult:
    nb = cam.project_point(np.array([0.0, 0.0, 0.0]))
    nt = cam.project_point(np.array([0.0, 0.0, 0.711]))
    near_h = float(max(20.0, abs(nb[1] - nt[1])))
    near_w = WicketObservation(
        stump_type="near",
        bbox=[float(nb[0] - 12), float(nt[1]), float(nb[0] + 12), float(nb[1])],
        confidence=near_conf,
        base_center=(float(nb[0]), float(nb[1])),
        top_center=(float(nt[0]), float(nt[1])),
        height_px=near_h,
        width_px=24.0,
    )
    far_w = None
    drs = None
    if include_far:
        fb = cam.project_point(np.array([0.0, 20.12, 0.0]))
        ft = cam.project_point(np.array([0.0, 20.12, 0.711]))
        far_h = float(max(8.0, abs(fb[1] - ft[1])))
        far_w = WicketObservation(
            stump_type="far",
            bbox=[float(fb[0] - 5), float(ft[1]), float(fb[0] + 5), float(fb[1])],
            confidence=far_conf,
            base_center=(float(fb[0]), float(fb[1])),
            top_center=(float(ft[0]), float(ft[1])),
            height_px=far_h,
            width_px=10.0,
        )
        drs = DRSLineValidator.validate(near_w.base_center, far_w.base_center, cam.width, cam.height, near_conf, far_conf)
    return AutomaticStumpDetectionResult(
        frame_index=0,
        image_width=cam.width,
        image_height=cam.height,
        wickets=[near_w] + ([far_w] if far_w else []),
        near_wicket=near_w,
        far_wicket=far_w,
        drs_line=drs,
        status="CALIBRATION_READY" if include_far else "ONE_WICKET_DETECTED",
        confidence_score=0.90 if include_far else 0.45,
        message="stub_stumps",
    )


def _create_video(path: str, num_frames: int = 16, fps: float = 60.0) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, fps, (1280, 720))
    for _ in range(num_frames):
        frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
        for x, y in [(60, 60), (1220, 60), (60, 660), (1220, 660)]:
            cv2.rectangle(frame, (x - 15, y - 15), (x + 15, y + 15), (100, 100, 100), 2)
        out.write(frame)
    out.release()


class TestTwoStageAutomaticCalibration(unittest.TestCase):
    def test_camera_config_and_validator_have_no_max_distance_cap(self):
        import yaml
        from calibration.calibration_validator import CalibrationValidator
        cfg_path = os.path.join(CBS_DIR, "config", "camera_config.yaml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cam_cfg = yaml.safe_load(f)
        mount = cam_cfg["camera_mounting"]
        self.assertTrue(mount["require_behind_near_wicket"])
        self.assertNotIn("max_camera_to_near_wicket_m", mount)

        val = CalibrationValidator()
        self.assertEqual(val.min_dist, 0.0)
        self.assertIsNone(val.max_dist)

    def test_valid_two_stage_calibration_behind_near_wicket_any_distance(self):
        for setback_m, tilt_deg in ((4.5, -8.0), (8.5, -5.0)):
            cam = _make_cam(cam_pos=(0.0, -setback_m, 2.0), tilt_deg=tilt_deg)
            st = _stump_res(cam, include_far=True)
            with tempfile.TemporaryDirectory() as tmp:
                mgr = CalibrationManager(storage_dir=tmp)
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                with patch.object(mgr.stump_detector, "detect_frame", return_value=st), \
                     patch.object(mgr.pitch_engine, "detect_pitch", return_value=PitchDetectionResult(
                         is_detected=False, corners=None, notes="Pitch unavailable"
                     )):
                    res = mgr.auto_calibrate_frame(frame, frame_index=0, video_hash=f"valid_{setback_m}")

                self.assertTrue(res.success, msg=f"Expected behind-wicket camera at {setback_m}m to pass: {res.message}")
                self.assertEqual(res.stumps_calibration_status, "VALID")
                self.assertEqual(res.drs_line_calibration_status, "VALID")
                self.assertEqual(res.combined_calibration_status, "VALID")
                self.assertEqual(res.pitch_status, "UNAVAILABLE")

                s1 = res.stumps_calibration_report.to_dict()
                self.assertTrue(s1["camera_behind_near_wicket"])
                self.assertGreaterEqual(s1["camera_distance_to_near_wicket_m"], 0.0)
                self.assertTrue(s1["wicket_distance_valid"])
                self.assertIn("centre", s1["near_wicket_landmarks"])
                self.assertIn("centre", s1["far_wicket_landmarks"])

                s2 = res.drs_line_calibration_report.to_dict()
                self.assertEqual(s2["physical_distance_m"], 20.12)
                self.assertGreater(s2["pixel_length"], 50.0)
                self.assertGreater(s2["perspective_ratio"], 1.0)
                self.assertGreater(s2["near_scale_px_per_m"], s2["far_scale_px_per_m"])
                self.assertLess(s2["reprojection_error_px"], 2.0)
                self.assertTrue(s2["geometrically_consistent_with_stage1"])

    def test_stage1_fails_in_front_of_near_wicket_blocks_stage2(self):
        cam = _make_cam(cam_pos=(0.0, 2.0, 2.0), tilt_deg=-8.0)
        drs = DRSLine(near_point=(640.0, 620.0), far_point=(640.0, 410.0), real_distance_m=20.12, is_valid=True)
        reproj = ReprojectionReport({}, 0.4, 0.4, 0.4, "near_base", 0.95, True)
        mgr = CalibrationManager(stumps_model_path="models/non_existent.pt", pitch_model_path=None)
        ok, err, details = mgr.validate_camera_setup(camera_model=cam, reprojection_report=reproj, drs_line=drs)

        self.assertFalse(ok)
        self.assertEqual(details["stumps_calibration_status"], "INVALID")
        self.assertEqual(details["drs_line_calibration_status"], "INVALID")
        self.assertEqual(details["combined_calibration_status"], "INVALID")
        self.assertFalse(details["stumps_calibration_report"]["camera_behind_near_wicket"])
        self.assertIn("INVALID_CAMERA_SETUP", err)
        self.assertIn("blocked because Stage 1", details["drs_line_calibration_report"]["rejection_reason"])

    def test_stage1_fails_low_confidence_or_missing_wicket_blocks_stage2(self):
        cam = _make_cam(cam_pos=(0.0, -4.5, 2.0), tilt_deg=-8.0)
        low_conf = _stump_res(cam, include_far=True, far_conf=0.05)
        only_near = _stump_res(cam, include_far=False)
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CalibrationManager(storage_dir=tmp)
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)

            with patch.object(mgr.stump_detector, "detect_frame", return_value=low_conf), \
                 patch.object(mgr.pitch_engine, "detect_pitch", return_value=PitchDetectionResult(is_detected=False)):
                res_low = mgr.auto_calibrate_frame(frame, frame_index=0, video_hash="low_conf")
            self.assertFalse(res_low.success)
            self.assertEqual(res_low.stumps_calibration_status, "INVALID")
            self.assertEqual(res_low.drs_line_calibration_status, "INVALID")
            self.assertEqual(res_low.combined_calibration_status, "INVALID")

            with patch.object(mgr.stump_detector, "detect_frame", return_value=only_near):
                res_one = mgr.auto_calibrate_frame(frame, frame_index=0, video_hash="one_wkt")
            self.assertFalse(res_one.success)
            self.assertEqual(res_one.stumps_calibration_status, "INVALID")
            self.assertEqual(res_one.drs_line_calibration_status, "INVALID")
            self.assertEqual(res_one.combined_calibration_status, "INVALID")

    def test_stage1_passes_but_stage2_fails_returns_combined_invalid_and_not_measured(self):
        cam = _make_cam(cam_pos=(0.0, -4.5, 2.0), tilt_deg=-8.0)
        nb = cam.project_point(np.array([0.0, 0.0, 0.0]))
        nt = cam.project_point(np.array([0.0, 0.0, 0.711]))
        fb = cam.project_point(np.array([0.0, 20.12, 0.0]))
        ft = cam.project_point(np.array([0.0, 20.12, 0.711]))

        # Stage 1 points valid, but Stage 2 DRS line diverges drastically from far wicket centre
        mismatched_drs = DRSLine(
            near_point=(float(nb[0]), float(nb[1])),
            far_point=(float(fb[0] + 120.0), float(fb[1])),
            real_distance_m=20.12,
            is_valid=True,
        )
        reproj = ReprojectionReport({}, 0.3, 0.3, 0.3, "near_base", 0.96, True)
        pts = {"near_base": nb, "near_top": nt, "far_base": fb, "far_top": ft}

        mgr = CalibrationManager(stumps_model_path="models/non_existent.pt", pitch_model_path=None)
        ok, err, details = mgr.validate_camera_setup(
            camera_model=cam,
            reprojection_report=reproj,
            drs_line=mismatched_drs,
            image_points=pts,
        )
        self.assertFalse(ok)
        self.assertEqual(details["stumps_calibration_status"], "VALID")
        self.assertEqual(details["drs_line_calibration_status"], "INVALID")
        self.assertEqual(details["combined_calibration_status"], "INVALID")
        self.assertIn("INVALID_CAMERA_SETUP", err)

        # Verify pipeline returns NOT_MEASURED and persists separate stage statuses to JSON
        with tempfile.TemporaryDirectory() as tmp:
            vid = os.path.join(tmp, "stage2_fail.mp4")
            _create_video(vid, num_frames=16, fps=60.0)
            payload = {
                "success": True,
                "camera_parameters": cam.to_dict(),
                "reprojection_report": reproj.to_dict(),
                "drs_line": mismatched_drs.to_dict(),
                "image_points": {k: list(v) for k, v in pts.items()},
            }
            pipe = CricketSpeedPipeline(config_dir=os.path.join(CBS_DIR, "config"))
            res = pipe.process_delivery(
                video_path=vid,
                custom_calibration_data=payload,
                output_dir=os.path.join(tmp, "out"),
                generate_videos=False,
                ball_detector=BallDetector(model_path="models/non_existent_ball.pt", use_tiling=False),
            )
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertEqual(res["stumps_calibration_status"], "VALID")
            self.assertEqual(res["drs_line_calibration_status"], "INVALID")
            self.assertEqual(res["combined_calibration_status"], "INVALID")
            self.assertIsNone(res["release_speed_kmh"])
            self.assertIsNone(res["c1_c2_speed_kmh"])

            with open(res["json_report"], "r", encoding="utf-8") as f:
                jdata = json.load(f)
            self.assertEqual(jdata["calibration"]["stumps_calibration_status"], "VALID")
            self.assertEqual(jdata["calibration"]["drs_line_calibration_status"], "INVALID")
            self.assertEqual(jdata["calibration"]["combined_calibration_status"], "INVALID")


if __name__ == "__main__":
    unittest.main()
