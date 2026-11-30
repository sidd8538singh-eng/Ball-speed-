"""
Automated Tests: Mandatory Arm-Cocking Validation and NOT_MEASURED Speed Restriction.

Covers all 13 mandatory test scenarios:
1. Right-arm bowler with successful arm-cocking detection.
2. Left-arm bowler with successful arm-cocking detection.
3. Bowler walking without bowling.
4. Bowler running without bowling.
5. Bowler with an obscured bowling arm.
6. Missing pose landmarks.
7. Ambiguous bowling-arm identification.
8. Arm cocking not detected.
9. Ball detection incomplete (video ends before 2s window finishes).
10. Invalid camera calibration.
11. Invalid timestamps.
12. Previous delivery successful -> current delivery unsuccessful (no speed leakage).
13. Previous delivery unsuccessful -> current delivery successful.

Also verifies:
- Mocked speed-calculation functions are NEVER called when validation fails.
- JSON reports contain speed_kmh: null and zero hidden numerical speeds on NOT_MEASURED.
- Output video renders 'BALL SPEED: NOT MEASURED' + 'REASON: ...' and never numerical speed.
- API endpoints (/api/video/analysis_result and /api/app/result) enforce NOT_MEASURED & speed_kmh: null.
"""

import json
import os
import sys
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

CBS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(CBS_DIR, ".."))
if CBS_DIR not in sys.path:
    sys.path.insert(0, CBS_DIR)
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import main as cbs_main
from ball_processing.ball_observations import BallObservation
from detection.bowler_detector import BowlerObservation
from detection.bowler_pose import (
    Keypoint,
    PoseObservation,
    LEFT_SHOULDER, RIGHT_SHOULDER,
    LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP,
    NOSE,
)
from output.final_video import FinalVideoRenderer, generate_final_video
from output.json_report import generate_json_report
from speed.fallback_speed_estimator import create_canonical_camera_model
from speed.speed_orchestrator import BowlingSpeedEngine
from validation.speed_measurement_gate import (
    DeliveryValidationSession,
    validate_speed_measurement,
    REASON_ARM_COCKING_NOT_DETECTED,
    REASON_BOWLING_ARM_NOT_IDENTIFIED,
    REASON_BALL_DETECTION_INCOMPLETE,
    REASON_INVALID_TRAJECTORY,
    REASON_INVALID_CALIBRATION,
    REASON_INVALID_TIMESTAMPS,
)


def _create_mp4(path: str, fps: float, num_frames: int, w: int = 640, h: int = 480) -> str:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, float(fps), (w, h))
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    for _ in range(num_frames):
        writer.write(frame)
    writer.release()
    return path


def _make_pose_obs(frame_idx: int, ts: float, kp_dict: Dict[int, Tuple], w: int = 640, h: int = 480) -> PoseObservation:
    kps = {
        idx: Keypoint(
            name=f"kp_{idx}", index=idx, x=float(x), y=float(y),
            confidence=float(c), is_valid=float(c) >= 0.60,
        )
        for idx, (x, y, c) in kp_dict.items()
    }
    return PoseObservation(
        frame_index=frame_idx, timestamp_sec=ts,
        keypoints=kps, pose_confidence=0.92,
        person_bbox=[w * 0.3, h * 0.1, w * 0.7, h * 0.9],
        is_valid=sum(1 for k in kps.values() if k.is_valid) >= 4,
    )


def _cocking_kps(side: str, rise_px: float, h: int = 480) -> Dict[int, Tuple]:
    mid_x, mid_y = 300.0, h * 0.55
    if side == "right":
        return {
            NOSE:           (mid_x, h * 0.15, 0.95),
            LEFT_SHOULDER:  (mid_x - 50, mid_y, 0.90),
            RIGHT_SHOULDER: (mid_x + 50, mid_y, 0.90),
            LEFT_ELBOW:     (mid_x - 85, mid_y + 40, 0.85),
            RIGHT_ELBOW:    (mid_x + 110, mid_y - 5 - rise_px * 0.5, 0.85),
            LEFT_WRIST:     (mid_x - 95, mid_y + 80, 0.80),
            RIGHT_WRIST:    (mid_x + 80 - rise_px * 0.3, mid_y - 70 - rise_px, 0.85),
            LEFT_HIP:       (mid_x - 40, mid_y + 100, 0.90),
            RIGHT_HIP:      (mid_x + 40, mid_y + 100, 0.90),
        }
    return {
        NOSE:           (mid_x, h * 0.15, 0.95),
        LEFT_SHOULDER:  (mid_x - 50, mid_y, 0.90),
        RIGHT_SHOULDER: (mid_x + 50, mid_y, 0.90),
        LEFT_ELBOW:     (mid_x - 110, mid_y - 5 - rise_px * 0.5, 0.85),
        RIGHT_ELBOW:    (mid_x + 85, mid_y + 40, 0.85),
        LEFT_WRIST:     (mid_x - 80 + rise_px * 0.3, mid_y - 70 - rise_px, 0.85),
        RIGHT_WRIST:    (mid_x + 95, mid_y + 80, 0.80),
        LEFT_HIP:       (mid_x - 40, mid_y + 100, 0.90),
        RIGHT_HIP:      (mid_x + 40, mid_y + 100, 0.90),
    }


def _build_ball_boxes(fps: float, release_frame: int, w: int = 640, h: int = 480) -> Dict[int, List[float]]:
    cam = create_canonical_camera_model(w, h)
    vy_true = 36.0
    boxes: Dict[int, List[float]] = {}
    end_f = release_frame + max(15, round(fps * 0.55))
    for f_i in range(release_frame, end_f):
        dt = (f_i - release_frame) / fps
        pos_3d = np.array([0.0, 0.8 + vy_true * dt, 2.05 - 1.5 * dt - 4.9 * dt * dt])
        u, v = cam.project_point(pos_3d)
        depth_m = max(1.0, float(pos_3d[1] + 4.2))
        diam_px = max(4.0, (cam.fx * 0.0715) / depth_m)
        r = diam_px / 2.0
        boxes[f_i] = [float(u - r), float(v - r), float(u + r), float(v + r)]
    return boxes


def _run_mocked_pipeline(
    vid_path: str,
    out_dir: str,
    fps: float,
    pose_map: Dict[int, Optional[Dict[int, Tuple]]],
    ball_boxes: Dict[int, List[float]],
    bowler_detected: bool = True,
    bowling_arm_hint: str = "right",
    release_frame: int = 12,
    custom_calibration: Optional[Dict] = None,
    generate_videos: bool = False,
):
    w, h = 640, 480
    first_box = ball_boxes.get(release_frame, [315.0, 185.0, 325.0, 195.0])
    u0 = (first_box[0] + first_box[2]) / 2.0
    v0 = (first_box[1] + first_box[3]) / 2.0
    bw, bh = 120.0, 260.0
    if bowling_arm_hint == "left":
        x1 = u0 - 0.32 * bw
    else:
        x1 = u0 - 0.68 * bw
    y1 = v0 - 0.15 * bh

    def ball_factory(*args, **kwargs):
        det = MagicMock()
        det.last_raw_candidates = []
        def det_fn(img, f_idx, ts):
            if f_idx in ball_boxes:
                return [BallObservation.from_bbox(f_idx, ts, ball_boxes[f_idx], 0.92, "mock")]
            return []
        det.detect = det_fn
        return det

    def bowler_factory(*args, **kwargs):
        det = MagicMock()
        det.last_raw_candidates = []
        if bowler_detected:
            det.detect = lambda img, f_idx, ts: BowlerObservation(
                frame_index=f_idx, timestamp_sec=ts,
                bbox=[x1, y1, x1 + bw, y1 + bh], confidence=0.92,
                center=[x1 + bw / 2.0, y1 + bh / 2.0], width=bw, height=bh,
                track_id=1, is_hand_landmark=False, landmark_type="body_bbox",
            )
        else:
            det.detect = lambda img, f_idx, ts: None
        return det

    def pose_factory(*args, **kwargs):
        est = MagicMock()
        est.is_available = True
        def est_fn(frame_bgr, frame_index, timestamp_sec, bowler_bbox=None):
            kps = pose_map.get(frame_index)
            if kps is None:
                return None
            return _make_pose_obs(frame_index, timestamp_sec, kps, w=w, h=h)
        est.estimate = est_fn
        return est

    with patch.object(cbs_main, "BallDetector", side_effect=ball_factory), \
         patch.object(cbs_main, "BowlerDetector", side_effect=bowler_factory), \
         patch.object(cbs_main, "BowlerPoseEstimator", side_effect=pose_factory):
        pipeline = cbs_main.CricketSpeedPipeline(config_dir=os.path.join(CBS_DIR, "config"))
        return pipeline.process_delivery(
            video_path=vid_path,
            custom_calibration_data=custom_calibration,
            headless=True,
            output_dir=out_dir,
            generate_videos=generate_videos,
            generate_diagnostic=False,
        )


# ===========================================================================
# 1. Centralized Validation Gate Unit Tests
# ===========================================================================

class TestSpeedMeasurementGate(unittest.TestCase):
    """Direct tests for validate_speed_measurement and BowlingSpeedEngine gate."""

    def _valid_session(self) -> DeliveryValidationSession:
        return DeliveryValidationSession(
            session_id="test_sess",
            bowler_detected=True,
            pose_valid=True,
            bowling_arm_identified=True,
            bowling_arm="right",
            arm_rising_detected=True,
            arm_cocking_confirmed=True,
            trigger_timestamp_valid=True,
            ball_detection_started=True,
            ball_detection_completed=True,
            trajectory_valid=True,
            calibration_valid=True,
            timestamps_valid=True,
        )

    def test_valid_session_passes(self):
        res = validate_speed_measurement(self._valid_session())
        self.assertEqual(res["status"], "VALID")
        self.assertIsNone(res["reason"])

    def test_gate_blocks_each_failure_condition(self):
        cases = [
            ("arm_cocking_confirmed", False, REASON_ARM_COCKING_NOT_DETECTED),
            ("bowling_arm_identified", False, REASON_BOWLING_ARM_NOT_IDENTIFIED),
            ("ball_detection_completed", False, REASON_BALL_DETECTION_INCOMPLETE),
            ("trajectory_valid", False, REASON_INVALID_TRAJECTORY),
            ("calibration_valid", False, REASON_INVALID_CALIBRATION),
            ("timestamps_valid", False, REASON_INVALID_TIMESTAMPS),
        ]
        for attr, bad_val, expected_reason in cases:
            with self.subTest(gate=attr):
                sess = self._valid_session()
                setattr(sess, attr, bad_val)
                res = validate_speed_measurement(sess)
                self.assertEqual(res["status"], "NOT_MEASURED")
                self.assertIsNone(res["speed_kmh"])
                self.assertEqual(res["reason"], expected_reason)

    def test_speed_engine_never_computes_speed_when_gate_blocks(self):
        """Mock compute_release_speed and verify it is NOT called if validation_session fails."""
        engine = BowlingSpeedEngine()
        bad_sess = self._valid_session()
        bad_sess.arm_cocking_confirmed = False

        with patch("speed.speed_orchestrator.compute_release_speed") as mock_calc:
            out = engine.compute(trajectory_fit=None, fitted_3d_points=[], validation_session=bad_sess)
            mock_calc.assert_not_called()
            self.assertEqual(out.status, "NOT_MEASURED")
            self.assertFalse(out.is_measured)
            self.assertEqual(out.rejection_reason, REASON_ARM_COCKING_NOT_DETECTED)


# ===========================================================================
# 2. Output Video and JSON Report Strict Enforcement Tests
# ===========================================================================

class TestOutputAndJSONStrictEnforcement(unittest.TestCase):

    def test_json_report_not_measured_schema_and_no_hidden_speeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = os.path.join(tmp, "report.json")
            # Even if release_speed is mistakenly passed with NOT_MEASURED qc_result,
            # generate_json_report must scrub speed_kmh and speed_measurement to null.
            generate_json_report(
                output_path=json_path,
                metadata={"file_name": "test.mp4", "fps": 60.0},
                qc_result={"status": "NOT_MEASURED", "is_measured": False, "rejection_reason": "ARM_COCKING_NOT_DETECTED"},
                release_speed={"speed_km_h": 142.5, "uncertainty_km_h": 2.0},
                c1_c2_result={"average_speed_km_h": 138.0},
                arm_cocking_detected=False,
                bowling_arm=None,
                ball_detection_started=False,
                ball_detection_completed=False,
            )
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.assertEqual(data["status"], "NOT_MEASURED")
            self.assertIsNone(data["speed_kmh"])
            self.assertEqual(data["reason"], "ARM_COCKING_NOT_DETECTED")
            self.assertFalse(data["arm_cocking_detected"])
            self.assertIsNone(data["bowling_arm"])
            self.assertFalse(data["ball_detection_started"])
            self.assertFalse(data["ball_detection_completed"])
            self.assertIsNone(data["speed_measurement"]["release_speed"])
            self.assertIsNone(data["speed_measurement"]["c1_c2_speed"])
            self.assertNotIn("142.5", json.dumps(data))

    def test_final_video_not_measured_blocks_numerical_speed_and_renders_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            in_vid = _create_mp4(os.path.join(tmp, "in.mp4"), fps=30.0, num_frames=5)
            out_vid = os.path.join(tmp, "out.mp4")
            # Pass a bogus release_speed along with NOT_MEASURED qc_result — must be ignored!
            generate_final_video(
                input_video_path=in_vid,
                output_video_path=out_vid,
                qc_result={"status": "NOT_MEASURED", "is_measured": False, "rejection_reason": "ARM_COCKING_NOT_DETECTED"},
                release_speed={"speed_km_h": 145.0},
                fps=30.0,
                freeze_last_frame_seconds=0.0,
            )
            self.assertTrue(os.path.isfile(out_vid))

        # Also directly verify FinalVideoRenderer never formats numerical speed when not measured
        renderer = FinalVideoRenderer()
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        with patch("cv2.putText") as mock_put_text:
            renderer.render_badge(
                blank, "145.0 km/h", "2026-11-30 13:00:00",
                is_measured=False, status="NOT_MEASURED", reason_text="ARM_COCKING_NOT_DETECTED",
            )
            rendered_strings = [call.args[1] for call in mock_put_text.call_args_list]
            self.assertIn("BALL SPEED: NOT MEASURED", rendered_strings)
            self.assertIn("REASON: ARM COCKING NOT DETECTED", rendered_strings)
            for s in rendered_strings:
                self.assertNotIn("145.0", s)


# ===========================================================================
# 3. End-to-End 13 Scenario Verification
# ===========================================================================

class TestAll13ValidationScenarios(unittest.TestCase):
    """Tests all 13 scenarios end-to-end through CricketSpeedPipeline."""

    def test_01_right_arm_bowler_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            fps = 60.0
            vid = _create_mp4(os.path.join(tmp, "right_60.mp4"), fps=fps, num_frames=200)
            pose_map = {i: _cocking_kps("right", (i - 3) * 4.0) for i in range(3, 50)}
            ball_boxes = _build_ball_boxes(fps, release_frame=10)

            res = _run_mocked_pipeline(vid, tmp, fps, pose_map, ball_boxes, bowling_arm_hint="right", release_frame=10)
            self.assertEqual(res["status"], "MEASURED")
            self.assertIsNotNone(res["speed_kmh"])
            self.assertGreater(res["speed_kmh"], 95.0)
            self.assertEqual(res["bowling_trigger_diagnostics"]["session"]["bowling_arm"], "right")

    def test_02_left_arm_bowler_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            fps = 60.0
            vid = _create_mp4(os.path.join(tmp, "left_60.mp4"), fps=fps, num_frames=200)
            pose_map = {i: _cocking_kps("left", (i - 3) * 4.0) for i in range(3, 50)}
            ball_boxes = _build_ball_boxes(fps, release_frame=10)

            res = _run_mocked_pipeline(vid, tmp, fps, pose_map, ball_boxes, bowling_arm_hint="left", release_frame=10)
            self.assertEqual(res["status"], "MEASURED")
            self.assertIsNotNone(res["speed_kmh"])
            self.assertEqual(res["bowling_trigger_diagnostics"]["session"]["bowling_arm"], "left")

    def test_03_walking_without_bowling_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fps = 60.0
            vid = _create_mp4(os.path.join(tmp, "walk.mp4"), fps=fps, num_frames=80)
            pose_map = {
                i: {
                    NOSE: (300.0, 100.0, 0.95),
                    LEFT_SHOULDER: (250.0, 200.0, 0.90), RIGHT_SHOULDER: (350.0, 200.0, 0.90),
                    LEFT_ELBOW: (240.0, 280.0, 0.90), RIGHT_ELBOW: (360.0, 280.0, 0.90),
                    LEFT_WRIST: (235.0, 350.0, 0.90), RIGHT_WRIST: (365.0, 350.0, 0.90),
                    LEFT_HIP: (265.0, 350.0, 0.90), RIGHT_HIP: (335.0, 350.0, 0.90),
                }
                for i in range(80)
            }
            ball_boxes = _build_ball_boxes(fps, release_frame=10)
            with patch.object(cbs_main, "BowlingSpeedEngine") as mock_engine:
                res = _run_mocked_pipeline(vid, tmp, fps, pose_map, ball_boxes)
                mock_engine.assert_not_called()
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertIsNone(res["speed_kmh"])
            self.assertEqual(res["reason"], REASON_ARM_COCKING_NOT_DETECTED)

    def test_04_running_without_bowling_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fps = 60.0
            vid = _create_mp4(os.path.join(tmp, "run.mp4"), fps=fps, num_frames=80)
            pose_map = {
                i: {
                    NOSE: (300.0, 100.0, 0.95),
                    LEFT_SHOULDER: (250.0, 200.0, 0.90), RIGHT_SHOULDER: (350.0, 200.0, 0.90),
                    LEFT_ELBOW: (230.0, 260.0 + 20 * np.sin(i * 0.5), 0.90),
                    RIGHT_ELBOW: (370.0, 260.0 - 20 * np.sin(i * 0.5), 0.90),
                    LEFT_WRIST: (220.0, 250.0 + 20 * np.sin(i * 0.5), 0.90),
                    RIGHT_WRIST: (380.0, 250.0 - 20 * np.sin(i * 0.5), 0.90),
                    LEFT_HIP: (265.0, 350.0, 0.90), RIGHT_HIP: (335.0, 350.0, 0.90),
                }
                for i in range(80)
            }
            with patch.object(cbs_main, "BowlingSpeedEngine") as mock_engine:
                res = _run_mocked_pipeline(vid, tmp, fps, pose_map, {})
                mock_engine.assert_not_called()
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertIsNone(res["speed_kmh"])

    def test_05_obscured_bowling_arm_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fps = 60.0
            vid = _create_mp4(os.path.join(tmp, "obscured.mp4"), fps=fps, num_frames=60)
            # Right wrist/elbow confidence too low (obscured)
            pose_map = {}
            for i in range(60):
                kp = _cocking_kps("right", i * 4.0)
                kp[RIGHT_WRIST] = (kp[RIGHT_WRIST][0], kp[RIGHT_WRIST][1], 0.25)
                kp[RIGHT_ELBOW] = (kp[RIGHT_ELBOW][0], kp[RIGHT_ELBOW][1], 0.30)
                pose_map[i] = kp
            with patch.object(cbs_main, "BowlingSpeedEngine") as mock_engine:
                res = _run_mocked_pipeline(vid, tmp, fps, pose_map, _build_ball_boxes(fps, 10))
                mock_engine.assert_not_called()
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertIsNone(res["speed_kmh"])

    def test_06_missing_pose_landmarks_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fps = 60.0
            vid = _create_mp4(os.path.join(tmp, "missing_pose.mp4"), fps=fps, num_frames=40)
            pose_map = {i: None for i in range(40)}
            with patch.object(cbs_main, "BowlingSpeedEngine") as mock_engine:
                res = _run_mocked_pipeline(vid, tmp, fps, pose_map, _build_ball_boxes(fps, 10))
                mock_engine.assert_not_called()
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertIsNone(res["speed_kmh"])

    def test_07_ambiguous_bowling_arm_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fps = 60.0
            vid = _create_mp4(os.path.join(tmp, "ambiguous.mp4"), fps=fps, num_frames=40)
            pose_map = {}
            for i in range(40):
                rise = i * 4.0
                pose_map[i] = {
                    NOSE:           (300.0, 72.0, 0.95),
                    LEFT_SHOULDER:  (250.0, 264.0, 0.92),
                    RIGHT_SHOULDER: (350.0, 264.0, 0.92),
                    LEFT_ELBOW:     (190.0, 259.0 - rise * 0.5, 0.90),
                    RIGHT_ELBOW:    (410.0, 259.0 - rise * 0.5, 0.90),
                    LEFT_WRIST:     (220.0 + rise * 0.3, 194.0 - rise, 0.90),
                    RIGHT_WRIST:    (380.0 - rise * 0.3, 194.0 - rise, 0.90),
                    LEFT_HIP:       (260.0, 364.0, 0.90),
                    RIGHT_HIP:      (340.0, 364.0, 0.90),
                }
            with patch.object(cbs_main, "BowlingSpeedEngine") as mock_engine:
                res = _run_mocked_pipeline(vid, tmp, fps, pose_map, _build_ball_boxes(fps, 10))
                mock_engine.assert_not_called()
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertIsNone(res["speed_kmh"])
            self.assertEqual(res["reason"], REASON_BOWLING_ARM_NOT_IDENTIFIED)

    def test_08_arm_cocking_not_detected_no_bowler(self):
        with tempfile.TemporaryDirectory() as tmp:
            fps = 60.0
            vid = _create_mp4(os.path.join(tmp, "no_bowler.mp4"), fps=fps, num_frames=40)
            with patch.object(cbs_main, "BowlingSpeedEngine") as mock_engine:
                res = _run_mocked_pipeline(vid, tmp, fps, {}, _build_ball_boxes(fps, 10), bowler_detected=False)
                mock_engine.assert_not_called()
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertIsNone(res["speed_kmh"])
            self.assertEqual(res["reason"], REASON_ARM_COCKING_NOT_DETECTED)

    def test_09_ball_detection_incomplete_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fps = 60.0
            # Only 60 frames (1.0s total) -> triggers at frame ~9, only ~51 post-trigger frames (< 120)
            vid = _create_mp4(os.path.join(tmp, "short_clip.mp4"), fps=fps, num_frames=60)
            pose_map = {i: _cocking_kps("right", (i - 3) * 4.0) for i in range(3, 50)}
            ball_boxes = _build_ball_boxes(fps, release_frame=10)
            with patch.object(cbs_main, "BowlingSpeedEngine") as mock_engine:
                res = _run_mocked_pipeline(vid, tmp, fps, pose_map, ball_boxes, release_frame=10)
                mock_engine.assert_not_called()
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertIsNone(res["speed_kmh"])
            self.assertEqual(res["reason"], REASON_BALL_DETECTION_INCOMPLETE)

    def test_10_invalid_calibration_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fps = 60.0
            vid = _create_mp4(os.path.join(tmp, "bad_calib.mp4"), fps=fps, num_frames=200)
            pose_map = {i: _cocking_kps("right", (i - 3) * 4.0) for i in range(3, 50)}
            ball_boxes = _build_ball_boxes(fps, release_frame=10)
            bad_calib = {"success": False, "camera_parameters": {"fx": -100.0, "fy": 1000.0}}
            with patch.object(cbs_main, "BowlingSpeedEngine") as mock_engine:
                res = _run_mocked_pipeline(
                    vid, tmp, fps, pose_map, ball_boxes,
                    release_frame=10, custom_calibration=bad_calib,
                )
                mock_engine.assert_not_called()
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertIsNone(res["speed_kmh"])
            self.assertEqual(res["reason"], REASON_INVALID_CALIBRATION)

    def test_11_invalid_timestamps_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fps = 60.0
            vid = _create_mp4(os.path.join(tmp, "bad_ts.mp4"), fps=fps, num_frames=200)
            pose_map = {i: _cocking_kps("right", (i - 3) * 4.0) for i in range(3, 50)}
            ball_boxes = _build_ball_boxes(fps, release_frame=10)

            with patch("video.timestamp_manager.TimestampManager.has_reliable_timestamps", return_value=False), \
                 patch.object(cbs_main, "BowlingSpeedEngine") as mock_engine:
                res = _run_mocked_pipeline(vid, tmp, fps, pose_map, ball_boxes, release_frame=10)
                mock_engine.assert_not_called()
            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertIsNone(res["speed_kmh"])
            self.assertEqual(res["reason"], REASON_INVALID_TIMESTAMPS)

    def test_12_and_13_cross_delivery_isolation_both_directions(self):
        """
        Scenario 12: Delivery 1 MEASURED -> Delivery 2 fails -> NOT_MEASURED (no speed leak).
        Scenario 13: Delivery 2 NOT_MEASURED -> Delivery 3 succeeds -> MEASURED.
        """
        with tempfile.TemporaryDirectory() as tmp:
            fps = 60.0
            vid1 = _create_mp4(os.path.join(tmp, "deliv1.mp4"), fps=fps, num_frames=200)
            vid2 = _create_mp4(os.path.join(tmp, "deliv2.mp4"), fps=fps, num_frames=80)
            vid3 = _create_mp4(os.path.join(tmp, "deliv3.mp4"), fps=fps, num_frames=200)

            pose_ok = {i: _cocking_kps("right", (i - 3) * 4.0) for i in range(3, 50)}
            ball_boxes = _build_ball_boxes(fps, release_frame=10)

            # 1. Delivery 1 succeeds
            res1 = _run_mocked_pipeline(vid1, tmp, fps, pose_ok, ball_boxes, release_frame=10)
            self.assertEqual(res1["status"], "MEASURED")
            self.assertIsNotNone(res1["speed_kmh"])

            # 2. Delivery 2 fails (no arm cocking) — must NOT inherit Delivery 1's speed!
            res2 = _run_mocked_pipeline(vid2, tmp, fps, {}, ball_boxes, release_frame=10)
            self.assertEqual(res2["status"], "NOT_MEASURED")
            self.assertIsNone(res2["speed_kmh"])
            self.assertIsNone(res2["release_speed_kmh"])
            with open(res2["json_report"], "r", encoding="utf-8") as f:
                rep2 = json.load(f)
            self.assertEqual(rep2["status"], "NOT_MEASURED")
            self.assertIsNone(rep2["speed_kmh"])
            self.assertNotIn(str(round(res1["speed_kmh"], 1)), json.dumps(rep2))

            # 3. Delivery 3 succeeds cleanly after failed Delivery 2
            res3 = _run_mocked_pipeline(vid3, tmp, fps, pose_ok, ball_boxes, release_frame=10)
            self.assertEqual(res3["status"], "MEASURED")
            self.assertIsNotNone(res3["speed_kmh"])


# ===========================================================================
# 4. API-Level Enforcement Tests
# ===========================================================================

class TestAPIEnforcement(unittest.TestCase):

    def test_video_analysis_result_endpoint_enforces_not_measured_null_speed(self):
        from fastapi.testclient import TestClient
        import backend.app as backend_app

        client = TestClient(backend_app.app)
        tid = "test-not-measured-task"
        backend_app.video_service.tasks[tid] = {
            "task_id": tid,
            "status": "completed",
            "progress_pct": 100.0,
            "stage": "Done",
            "result": {
                "status": "NOT_MEASURED",
                "release_speed_kmh": 120.0,  # simulate stale value -> must be scrubbed by API!
                "rejection_reason": "ARM_COCKING_NOT_DETECTED",
            },
        }
        try:
            resp = client.get(f"/api/video/analysis_result/{tid}")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "NOT_MEASURED")
            self.assertIsNone(body["speed_kmh"])
            self.assertIsNone(body["release_speed_kmh"])
            self.assertEqual(body["reason"], "ARM_COCKING_NOT_DETECTED")
        finally:
            backend_app.video_service.tasks.pop(tid, None)

    def test_mobile_app_result_endpoint_enforces_not_measured_null_speed(self):
        from fastapi.testclient import TestClient
        import backend.app as backend_app
        import backend.app_api as app_api

        client = TestClient(backend_app.app)
        req_id = "0123456789abcdef0123456789abcdef"
        job_data = {
            "request_id": req_id,
            "player_id": "p_test",
            "status": "COMPLETED",
            "speed_type": "NOT_MEASURED",
            "speed_kmh": 99.0,  # must be scrubbed!
            "speed": {"release_kmh": 99.0, "release_mph": 61.5, "c1_c2_kmh": 90.0},
            "reason": "ARM_COCKING_NOT_DETECTED",
            "message": "ARM_COCKING_NOT_DETECTED",
        }
        with patch.dict(os.environ, {"APP_API_KEY": "secret-test-key"}), \
             patch.object(app_api, "_load_job", return_value=job_data):
            resp = client.get(f"/api/app/result/{req_id}", headers={"X-API-Key": "secret-test-key"})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["measurement_status"], "NOT_MEASURED")
            self.assertEqual(body["speed_type"], "NOT_MEASURED")
            self.assertIsNone(body["speed_kmh"])
            self.assertIsNone(body["speed"]["release_kmh"])
            self.assertEqual(body["reason"], "ARM_COCKING_NOT_DETECTED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
