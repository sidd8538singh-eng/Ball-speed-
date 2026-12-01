"""
Tests for Graceful Degradation of Optional Models (Pitch and Bowler),
Independent C1-C2 Calculation when Release Identification Fails, and
Separate Status Reporting (Model Availability / Calibration Validity / Measurement Validity).
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import openpyxl
import yaml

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
from calibration.drs_line import DRSLineValidator
from calibration.pitch_geometry import PitchCorners, PitchDetectionResult
from detection.ball_detector import BallDetector
from detection.model_validator import ModelValidator


def _make_gt_camera(
    width: int = 1280,
    height: int = 720,
    fx: float = 750.0,
    cam_pos: tuple = (0.0, -5.2, 2.0),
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


def _make_custom_calib(cam: CameraModel) -> dict:
    p_near = cam.project_point(np.array([0.0, 0.0, 0.0]))
    p_near_top = cam.project_point(np.array([0.0, 0.0, 0.711]))
    p_far = cam.project_point(np.array([0.0, 20.12, 0.0]))
    p_far_top = cam.project_point(np.array([0.0, 20.12, 0.711]))
    drs = DRSLineValidator.validate(p_near, p_far, cam.width, cam.height)
    return {
        "success": True,
        "camera_parameters": cam.to_dict(),
        "reprojection_report": {
            "per_point_errors_px": {"near_base": 0.4},
            "mean_error_px": 0.4,
            "median_error_px": 0.4,
            "max_error_px": 0.4,
            "rmse_px": 0.4,
            "worst_point": "near_base",
            "confidence_score": 0.96,
            "is_acceptable": True,
        },
        "drs_line": drs.to_dict(),
        "image_points": {
            "near_base": list(p_near),
            "near_top": list(p_near_top),
            "far_base": list(p_far),
            "far_top": list(p_far_top),
        },
    }


def _create_blank_video(filepath: str, num_frames: int = 24, fps: float = 60.0) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(filepath, fourcc, fps, (1280, 720))
    for _idx in range(num_frames):
        frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
        for x, y in [(60, 60), (1220, 60), (60, 660), (1220, 660)]:
            cv2.circle(frame, (x, y), 10, (80, 80, 80), -1)
            cv2.rectangle(frame, (x - 20, y - 20), (x + 20, y + 20), (110, 110, 110), 2)
        out.write(frame)
    out.release()


def _build_ball_detector_for_arc(
    cam: CameraModel,
    p0: np.ndarray,
    v0: np.ndarray,
    start_frame: int,
    end_frame: int,
    fps: float = 60.0,
) -> BallDetector:
    det = BallDetector(model_path="models/non_existent_ball.pt", use_tiling=False)
    g = np.array([0.0, 0.0, -9.80665], dtype=np.float64)
    for idx in range(start_frame, end_frame):
        ts = idx / fps
        dt = (idx - start_frame) / fps
        pos = p0 + v0 * dt + 0.5 * g * (dt ** 2)
        u, v = cam.project_point(pos)
        z_cam = float((cam.R @ (pos - cam.optical_centre))[2])
        diam_px = max(4.0, (cam.fx * 0.0715) / max(0.5, z_cam))
        r = diam_px / 2.0
        obs = BallObservation.from_bbox(
            frame_idx=idx,
            timestamp_sec=ts,
            bbox=[u - r, v - r, u + r, v + r],
            confidence=0.90,
            detection_source="yolo_stub",
        )
        obs.apparent_diameter_px = diam_px
        obs.quality_score = 0.90
        det.inject_detections(idx, [obs])
    return det


def _make_stump_det_result(cam: CameraModel, include_far: bool = True) -> AutomaticStumpDetectionResult:
    nb = cam.project_point(np.array([0.0, 0.0, 0.0]))
    nt = cam.project_point(np.array([0.0, 0.0, 0.711]))
    near_h = float(max(20.0, abs(nb[1] - nt[1])))
    near_w = 24.0
    near_w_obs = WicketObservation(
        stump_type="near",
        bbox=[float(nb[0] - near_w / 2.0), float(nt[1]), float(nb[0] + near_w / 2.0), float(nb[1])],
        confidence=0.92,
        base_center=(float(nb[0]), float(nb[1])),
        top_center=(float(nt[0]), float(nt[1])),
        height_px=near_h,
        width_px=near_w,
    )
    far_w_obs = None
    drs = None
    if include_far:
        fb = cam.project_point(np.array([0.0, 20.12, 0.0]))
        ft = cam.project_point(np.array([0.0, 20.12, 0.711]))
        far_h = float(max(10.0, abs(fb[1] - ft[1])))
        far_w = 10.0
        far_w_obs = WicketObservation(
            stump_type="far",
            bbox=[float(fb[0] - far_w / 2.0), float(ft[1]), float(fb[0] + far_w / 2.0), float(fb[1])],
            confidence=0.88,
            base_center=(float(fb[0]), float(fb[1])),
            top_center=(float(ft[0]), float(ft[1])),
            height_px=far_h,
            width_px=far_w,
        )
        drs = DRSLineValidator.validate((float(nb[0]), float(nb[1])), (float(fb[0]), float(fb[1])), cam.width, cam.height)
    wickets_list = [near_w_obs] + ([far_w_obs] if far_w_obs is not None else [])
    return AutomaticStumpDetectionResult(
        frame_index=0,
        image_width=cam.width,
        image_height=cam.height,
        wickets=wickets_list,
        near_wicket=near_w_obs,
        far_wicket=far_w_obs,
        drs_line=drs,
        status="CALIBRATION_READY" if include_far else "ONE_WICKET_DETECTED",
        confidence_score=0.90 if include_far else 0.50,
        message="stub_stumps",
    )


class TestOptionalModelGracefulDegradation(unittest.TestCase):
    def test_config_marks_bowler_and_pitch_optional(self):
        cfg_path = os.path.join(CBS_DIR, "config", "model_config.yaml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.assertTrue(cfg["models"]["ball"]["required"])
        self.assertTrue(cfg["models"]["stumps"]["required"])
        self.assertFalse(cfg["models"]["pitch"]["required"])
        self.assertFalse(cfg["models"]["bowler"]["required"])
        self.assertEqual(ModelValidator.MANDATORY_MODELS, ["ball", "stumps"])
        self.assertEqual(set(ModelValidator.OPTIONAL_MODELS), {"pitch", "bowler"})

    def test_pitch_unavailable_continues_with_two_stump_calibration(self):
        cam = _make_gt_camera()
        stump_res = _make_stump_det_result(cam, include_far=True)
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CalibrationManager(storage_dir=tmp)
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            with patch.object(mgr.stump_detector, "detect_frame", return_value=stump_res), \
                 patch.object(mgr.pitch_engine, "detect_pitch", return_value=PitchDetectionResult(
                     is_detected=False, corners=None, notes="Pitch model missing"
                 )):
                res = mgr.auto_calibrate_frame(frame, frame_index=0, video_hash="abc123")
            self.assertTrue(res.success)
            self.assertEqual(res.pitch_status, "UNAVAILABLE")
            self.assertIsNotNone(res.camera_model)

    def test_pitch_invalid_ignored_and_falls_back_to_wicket_calibration(self):
        cam = _make_gt_camera()
        stump_res = _make_stump_det_result(cam, include_far=True)
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CalibrationManager(storage_dir=tmp)
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)

            # Case A: pitch corners explicitly invalid
            bad_corners = PitchCorners(
                pitch_left_near=(100.0, 500.0), pitch_right_near=(1100.0, 500.0),
                pitch_left_far=(500.0, 200.0), pitch_right_far=(700.0, 200.0),
                confidence=0.45, source="mock", is_valid=False, alignment_error_deg=25.0
            )
            with patch.object(mgr.stump_detector, "detect_frame", return_value=stump_res), \
                 patch.object(mgr.pitch_engine, "detect_pitch", return_value=PitchDetectionResult(
                     is_detected=True, corners=bad_corners, notes="Invalid pitch"
                 )):
                res_a = mgr.auto_calibrate_frame(frame, frame_index=0, video_hash="def456")
            self.assertTrue(res_a.success)
            self.assertEqual(res_a.pitch_status, "INVALID")

            # Case B: corrupted pitch corners marked valid initially, rejected by 8-point PnP -> falls back to 4-point
            corrupt_valid_corners = PitchCorners(
                pitch_left_near=(10.0, 10.0), pitch_right_near=(20.0, 10.0),
                pitch_left_far=(15.0, 20.0), pitch_right_far=(25.0, 20.0),
                confidence=0.80, source="mock", is_valid=True, alignment_error_deg=1.0
            )
            with patch.object(mgr.stump_detector, "detect_frame", return_value=stump_res), \
                 patch.object(mgr.pitch_engine, "detect_pitch", return_value=PitchDetectionResult(
                     is_detected=True, corners=corrupt_valid_corners, notes="Corrupt corners"
                 )):
                res_b = mgr.auto_calibrate_frame(frame, frame_index=0, video_hash="ghi789")
            self.assertTrue(res_b.success)
            self.assertEqual(res_b.pitch_status, "INVALID")

    def test_pitch_missing_and_single_wicket_returns_not_measured(self):
        cam = _make_gt_camera()
        only_near = _make_stump_det_result(cam, include_far=False)
        with tempfile.TemporaryDirectory() as tmp:
            vid = os.path.join(tmp, "missing_far.mp4")
            _create_blank_video(vid, num_frames=12, fps=60.0)
            pipe = CricketSpeedPipeline(config_dir=os.path.join(CBS_DIR, "config"))
            with patch.object(pipe.calib_manager.stump_detector, "detect_frame", return_value=only_near), \
                 patch.object(pipe.calib_manager.pitch_engine, "detect_pitch", return_value=PitchDetectionResult(
                     is_detected=False, corners=None, notes="Pitch missing"
                 )):
                res = pipe.process_delivery(
                    video_path=vid,
                    output_dir=os.path.join(tmp, "out"),
                    generate_videos=False,
                    ball_detector=BallDetector(model_path="models/non_existent_ball.pt", use_tiling=False),
                )
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertEqual(res["release_speed_status"], "NOT_MEASURED")
            self.assertEqual(res["c1_c2_speed_status"], "NOT_MEASURED")
            self.assertIsNone(res["release_speed_kmh"])
            self.assertIsNone(res["c1_c2_speed_kmh"])
            self.assertFalse(res["calibration_validity"]["is_valid"])

    def test_bowler_and_pitch_unavailable_still_measures_cleanly(self):
        cam = _make_gt_camera()
        calib = _make_custom_calib(cam)
        fps = 60.0
        p0 = np.array([0.0, 1.0, 2.10])
        v0 = np.array([0.0, 36.0, -1.8])
        ball_det = _build_ball_detector_for_arc(cam, p0, v0, start_frame=2, end_frame=18, fps=fps)

        with tempfile.TemporaryDirectory() as tmp:
            vid = os.path.join(tmp, "valid_no_optional.mp4")
            _create_blank_video(vid, num_frames=22, fps=fps)
            pipe = CricketSpeedPipeline(config_dir=os.path.join(CBS_DIR, "config"))
            res = pipe.process_delivery(
                video_path=vid,
                custom_calibration_data=calib,
                output_dir=os.path.join(tmp, "out"),
                generate_videos=False,
                ball_detector=ball_det,
            )

            self.assertEqual(res["status"], "MEASURED")
            self.assertEqual(res["pitch_status"], "UNAVAILABLE")
            self.assertEqual(res["bowler_status"], "UNAVAILABLE")
            self.assertEqual(res["model_availability"]["pitch"]["status"], "UNAVAILABLE")
            self.assertEqual(res["model_availability"]["bowler"]["status"], "UNAVAILABLE")
            self.assertFalse(res["model_availability"]["pitch"]["required"])
            self.assertFalse(res["model_availability"]["bowler"]["required"])
            self.assertTrue(res["calibration_validity"]["is_valid"])
            self.assertEqual(res["measurement_validity"]["release_speed_status"], "MEASURED")
            self.assertEqual(res["measurement_validity"]["c1_c2_speed_status"], "MEASURED")
            self.assertIsNotNone(res["release_speed_kmh"])
            self.assertIsNotNone(res["c1_c2_speed_kmh"])
            self.assertAlmostEqual(res["release_speed_kmh"], 129.8, delta=5.0)

    def test_release_unidentifiable_rejects_release_but_measures_valid_c1_c2(self):
        cam = _make_gt_camera(fx=750.0, cam_pos=(1.2, -5.2, 2.0), tilt_deg=-8.0)
        calib = _make_custom_calib(cam)
        fps = 60.0
        # Mid-pitch descending flight starting well past release zone & below release height
        p_start = np.array([0.0, 9.5, 0.70])
        v_start = np.array([0.0, 35.0, -2.5])
        ball_det = _build_ball_detector_for_arc(cam, p_start, v_start, start_frame=4, end_frame=17, fps=fps)

        with tempfile.TemporaryDirectory() as tmp:
            vid = os.path.join(tmp, "mid_pitch_only.mp4")
            _create_blank_video(vid, num_frames=20, fps=fps)
            pipe = CricketSpeedPipeline(config_dir=os.path.join(CBS_DIR, "config"))
            res = pipe.process_delivery(
                video_path=vid,
                custom_calibration_data=calib,
                output_dir=os.path.join(tmp, "out"),
                generate_videos=False,
                ball_detector=ball_det,
            )

            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertEqual(res["release_speed_status"], "NOT_MEASURED")
            self.assertIsNone(res["release_speed_kmh"])
            self.assertIsNotNone(res["measurement_validity"]["release_rejection_reason"])
            self.assertEqual(res["c1_c2_speed_status"], "MEASURED")
            self.assertIsNotNone(res["c1_c2_speed_kmh"])
            self.assertGreaterEqual(res["c1_c2_speed_kmh"], 80.0)
            self.assertLessEqual(res["c1_c2_speed_kmh"], 150.0)

            with open(res["json_report"], "r", encoding="utf-8") as f:
                jdata = json.load(f)
            sm = jdata["speed_measurement"]
            self.assertEqual(sm["release_speed_status"], "NOT_MEASURED")
            self.assertEqual(sm["c1_c2_speed_status"], "MEASURED")
            self.assertIsNone(sm["release_speed"])
            self.assertIsNotNone(sm["c1_c2_speed"])
            self.assertIn("model_availability", sm)
            self.assertIn("calibration_validity", sm)
            self.assertIn("measurement_validity", sm)

            wb = openpyxl.load_workbook(res["excel_report"])
            ws = wb["Delivery Speed Audit"]
            # Col 4 = Calculated Speed (Release), Col 5 = C1-C2 Avg Speed
            self.assertEqual(ws.cell(row=2, column=4).value, "NOT_MEASURED")
            self.assertIsInstance(ws.cell(row=2, column=5).value, (int, float))

    def test_release_event_none_still_computes_independent_c1_c2(self):
        from release.release_detector import ReleaseDetector, ReleaseEvent
        cam = _make_gt_camera(fx=750.0, cam_pos=(1.2, -5.2, 2.0), tilt_deg=-8.0)
        calib = _make_custom_calib(cam)
        fps = 60.0
        p0 = np.array([0.0, 2.0, 2.05])
        v0 = np.array([0.0, 36.0, -1.8])
        ball_det = _build_ball_detector_for_arc(cam, p0, v0, start_frame=3, end_frame=18, fps=fps)

        invalid_rel = ReleaseEvent(
            frame_index=-1, timestamp_sec=0.0, c1_pixel=(0.0, 0.0),
            confidence=0.1, hand_position_pixel=None, is_valid=False, status="NOT_MEASURED",
            rejection_reason="AMBIGUOUS_RELEASE",
        )
        with tempfile.TemporaryDirectory() as tmp:
            vid = os.path.join(tmp, "no_release_event.mp4")
            _create_blank_video(vid, num_frames=22, fps=fps)
            pipe = CricketSpeedPipeline(config_dir=os.path.join(CBS_DIR, "config"))
            with patch.object(ReleaseDetector, "detect_release_from_observations", return_value=invalid_rel):
                res = pipe.process_delivery(
                    video_path=vid,
                    custom_calibration_data=calib,
                    output_dir=os.path.join(tmp, "out"),
                    generate_videos=False,
                    ball_detector=ball_det,
                )
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertEqual(res["release_speed_status"], "NOT_MEASURED")
            self.assertIsNone(res["release_speed_kmh"])
            self.assertEqual(res["c1_c2_speed_status"], "MEASURED")
            self.assertIsNotNone(res["c1_c2_speed_kmh"])
            self.assertAlmostEqual(res["c1_c2_speed_kmh"], 129.8, delta=6.0)

    def test_release_unidentifiable_and_short_c1_c2_rejects_both(self):
        cam = _make_gt_camera()
        calib = _make_custom_calib(cam)
        fps = 60.0
        # Only ~2.9m observed baseline mid-pitch -> < 4.0m min_distance_m -> C1-C2 must also be NOT_MEASURED
        p_start = np.array([0.0, 9.5, 1.10])
        v_start = np.array([0.0, 35.0, -3.2])
        ball_det = _build_ball_detector_for_arc(cam, p_start, v_start, start_frame=4, end_frame=10, fps=fps)

        with tempfile.TemporaryDirectory() as tmp:
            vid = os.path.join(tmp, "short_mid_pitch.mp4")
            _create_blank_video(vid, num_frames=14, fps=fps)
            pipe = CricketSpeedPipeline(config_dir=os.path.join(CBS_DIR, "config"))
            res = pipe.process_delivery(
                video_path=vid,
                custom_calibration_data=calib,
                output_dir=os.path.join(tmp, "out"),
                generate_videos=False,
                ball_detector=ball_det,
            )

            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertEqual(res["release_speed_status"], "NOT_MEASURED")
            self.assertEqual(res["c1_c2_speed_status"], "NOT_MEASURED")
            self.assertIsNone(res["release_speed_kmh"])
            self.assertIsNone(res["c1_c2_speed_kmh"])


if __name__ == "__main__":
    unittest.main()
