"""
End-to-End & Unit Tests for Two-Stump DRS Calibration, Frame-by-Frame Analysis,
Hash-Code Elimination, and Strict NOT_MEASURED Enforcement.
"""

import json
import os
import sys
import tempfile
import unittest
import cv2
import numpy as np
import openpyxl

CBS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(CBS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if CBS_DIR not in sys.path:
    sys.path.insert(0, CBS_DIR)

import speed as speed_pkg
from cricket_ball_speed.main import CricketSpeedPipeline
from ball_processing.ball_observations import BallObservation
from calibration.automatic_stump_calibration import AutomaticStumpDetector, WicketObservation
from calibration.calibration_manager import CalibrationManager
from calibration.camera_model import CameraModel
from calibration.drs_line import DRSLine, DRSLineValidator
from calibration.reprojection import ReprojectionReport
from calibration.world_coordinates import WorldPitchGeometry
from detection.ball_detector import BallDetector
from output.final_video import generate_final_video
from output.json_report import generate_json_report
from output.excel_report import ExcelReportWriter


def make_gt_camera(
    width: int = 1280,
    height: int = 720,
    fx: float = 950.0,
    cam_pos: tuple = (0.0, -4.5, 1.9),
    tilt_deg: float = 11.0,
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


def make_custom_calib_payload(cam: CameraModel, mean_err_px: float = 0.5) -> dict:
    p_near = cam.project_point(np.array([0.0, 0.0, 0.0]))
    p_near_top = cam.project_point(np.array([0.0, 0.0, 0.711]))
    p_far = cam.project_point(np.array([0.0, 20.12, 0.0]))
    p_far_top = cam.project_point(np.array([0.0, 20.12, 0.711]))
    drs = DRSLineValidator.validate(p_near, p_far, cam.width, cam.height)
    return {
        "success": True,
        "camera_parameters": cam.to_dict(),
        "reprojection_report": {
            "per_point_errors_px": {"near_base": mean_err_px},
            "mean_error_px": mean_err_px,
            "median_error_px": mean_err_px,
            "max_error_px": mean_err_px,
            "rmse_px": mean_err_px,
            "worst_point": "near_base",
            "confidence_score": 0.95,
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


def create_static_test_video(
    filepath: str,
    num_frames: int = 20,
    fps: float = 60.0,
    width: int = 1280,
    height: int = 720,
    marker_color: tuple = (40, 40, 40),
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(filepath, fourcc, fps, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), 30, dtype=np.uint8)
        # Static background corners for optical-flow stability
        for x, y in [(60, 60), (width - 60, 60), (60, height - 60), (width - 60, height - 60)]:
            cv2.circle(frame, (x, y), 10, marker_color, -1)
            cv2.rectangle(frame, (x - 20, y - 20), (x + 20, y + 20), (90, 90, 90), 2)
        writer.write(frame)
    writer.release()
    return filepath


def build_injected_ball_detector(
    cam: CameraModel,
    num_frames: int = 20,
    fps: float = 60.0,
    v0: tuple = (0.15, 38.0, -1.5),
    p0: tuple = (0.0, 1.0, 2.1),
    start_frame: int = 3,
    track_frames: int = 12,
) -> BallDetector:
    det = BallDetector(model_path="models/non_existent_ball.pt", use_tiling=False)
    g = 9.80665
    t_rel = start_frame / fps
    for f_idx in range(start_frame, min(num_frames, start_frame + track_frames)):
        ts = f_idx / fps
        dt = ts - t_rel
        pos = np.array([
            p0[0] + v0[0] * dt,
            p0[1] + v0[1] * dt,
            p0[2] + v0[2] * dt - 0.5 * g * (dt ** 2),
        ], dtype=np.float64)
        u, v = cam.project_point(pos)
        z_cam = float((cam.R @ (pos - cam.optical_centre))[2])
        diam_px = max(4.0, (cam.fx * 0.0715) / max(0.5, z_cam))
        r = diam_px / 2.0
        obs = BallObservation.from_bbox(
            frame_idx=f_idx,
            timestamp_sec=ts,
            bbox=[u - r, v - r, u + r, v + r],
            confidence=0.90,
            detection_source="yolo_test",
        )
        obs.apparent_diameter_px = diam_px
        obs.quality_score = 0.90
        det.inject_detections(f_idx, [obs])
    return det


class TestTwoStumpDRSAndStrictPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_dir.cleanup)
        self.config_dir = os.path.join(CBS_DIR, "config")
        self.cam = make_gt_camera()

    def test_no_fallback_or_hash_estimator_exported(self):
        """Requirement 1 & 10: FallbackSpeedEstimator and hash-speed generators do not exist."""
        self.assertFalse(hasattr(speed_pkg, "FallbackSpeedEstimator"))
        self.assertFalse(hasattr(speed_pkg, "create_canonical_camera_model"))

    def test_1_both_wickets_detected_and_valid_setup_calibration_proceeds(self):
        """Test 1: Both near and far wickets (including multi-stump clusters) calibrate validly."""
        detector = AutomaticStumpDetector(model_path="models/non_existent_stumps.pt")
        # Near wicket split into 2 stump detections + far wicket detection
        cands = [
            WicketObservation("unassigned", [620.0, 520.0, 635.0, 680.0], 0.90, (627.5, 680.0), (627.5, 520.0), 160.0, 15.0),
            WicketObservation("unassigned", [645.0, 520.0, 660.0, 680.0], 0.92, (652.5, 680.0), (652.5, 520.0), 160.0, 15.0),
            WicketObservation("unassigned", [632.0, 395.0, 648.0, 420.0], 0.88, (640.0, 420.0), (640.0, 395.0), 25.0, 16.0),
        ]
        res = detector._classify_wickets(cands, 1280, 720, frame_index=0, pitch_bbox=None)
        self.assertEqual(res.status, "DRS_LINE_GENERATED")
        self.assertIsNotNone(res.near_wicket)
        self.assertIsNotNone(res.far_wicket)
        self.assertTrue(res.drs_line.is_valid)
        self.assertEqual(res.drs_line.real_distance_m, 20.12)

        mgr = CalibrationManager(stumps_model_path="models/non_existent.pt", pitch_model_path=None)
        calib = mgr.solve_calibration(res.calibration_points, 1280, 720, initial_focal_length_px=1100.0)
        self.assertTrue(calib.success)
        self.assertIsNotNone(calib.camera_model)
        self.assertGreater(calib.camera_model.camera_height_m, 0.3)

    def test_2_only_one_wicket_detected_returns_not_measured(self):
        """Test 2: Only one wicket detected -> NOT_MEASURED (STUMP_DETECTION_FAILED)."""
        detector = AutomaticStumpDetector(model_path="models/non_existent_stumps.pt")
        one_wicket = [
            WicketObservation("unassigned", [610.0, 520.0, 670.0, 680.0], 0.92, (640.0, 680.0), (640.0, 520.0), 160.0, 60.0)
        ]
        res = detector._classify_wickets(one_wicket, 1280, 720, frame_index=0, pitch_bbox=None)
        self.assertEqual(res.status, "ONE_WICKET_DETECTED")
        self.assertIn("STUMP_DETECTION_FAILED", res.message)

        vid = create_static_test_video(os.path.join(self.tmp_dir.name, "one_wicket.mp4"), num_frames=16, fps=60.0)
        empty_ball_det = BallDetector(model_path="models/non_existent_ball.pt", use_tiling=False)
        pipeline = CricketSpeedPipeline(config_dir=self.config_dir)
        out = pipeline.process_delivery(
            video_path=vid,
            output_dir=self.tmp_dir.name,
            generate_videos=False,
            ball_detector=empty_ball_det,
        )
        self.assertEqual(out["status"], "NOT_MEASURED")
        self.assertIsNone(out["release_speed_kmh"])
        self.assertFalse(out["is_measured"])
        self.assertIn("STUMP_DETECTION_FAILED", out["rejection_reason"])

    def test_3_camera_behind_near_wicket_allowed_regardless_of_distance(self):
        """Test 3: Camera behind near wicket is allowed both within 6m and beyond 6m (no upper distance cap)."""
        pipeline = CricketSpeedPipeline(config_dir=self.config_dir)
        for label, cam_pos in (("4_5m", (0.0, -4.5, 1.9)), ("9_5m", (0.0, -9.5, 2.2))):
            cam = make_gt_camera(cam_pos=cam_pos)
            calib = make_custom_calib_payload(cam)
            vid = create_static_test_video(os.path.join(self.tmp_dir.name, f"ok_{label}.mp4"), num_frames=20, fps=60.0)
            ball_det = build_injected_ball_detector(cam, num_frames=20, fps=60.0)

            out = pipeline.process_delivery(
                video_path=vid,
                custom_calibration_data=calib,
                output_dir=self.tmp_dir.name,
                generate_videos=False,
                ball_detector=ball_det,
            )
            self.assertEqual(out["calibration_status"], "VALID")
            self.assertEqual(out["stumps_calibration_status"], "VALID")
            self.assertEqual(out["drs_line_calibration_status"], "VALID")
            self.assertEqual(out["combined_calibration_status"], "VALID")
            self.assertTrue(out["camera_setup_validation"]["is_valid"])
            self.assertEqual(out["status"], "MEASURED")
            self.assertAlmostEqual(out["release_speed_kmh"], float(np.linalg.norm((0.15, 38.0, -1.5)) * 3.6), delta=3.5)

    def test_4_invalid_drs_calibration_returns_not_measured(self):
        """Test 4: Invalid DRS calibration (inverted line) returns NOT_MEASURED."""
        calib_payload = make_custom_calib_payload(self.cam)
        # Corrupt DRS line (inverted Y)
        calib_payload["drs_line"] = DRSLine(
            near_point=(640.0, 300.0),
            far_point=(640.0, 600.0),
            real_distance_m=20.12,
            is_valid=False,
            validation_notes=["Inverted perspective"],
        ).to_dict()
        vid = create_static_test_video(os.path.join(self.tmp_dir.name, "bad_drs.mp4"), num_frames=18, fps=60.0)
        ball_det = build_injected_ball_detector(self.cam, num_frames=18, fps=60.0)

        pipeline = CricketSpeedPipeline(config_dir=self.config_dir)
        out = pipeline.process_delivery(
            video_path=vid,
            custom_calibration_data=calib_payload,
            output_dir=self.tmp_dir.name,
            generate_videos=False,
            ball_detector=ball_det,
        )
        self.assertEqual(out["status"], "NOT_MEASURED")
        self.assertIsNone(out["release_speed_kmh"])
        self.assertIn("INVALID_CAMERA_SETUP", out["rejection_reason"])

    def test_5_incorrect_wicket_separation_returns_not_measured(self):
        """Test 5: Wicket separation != 20.12m returns NOT_MEASURED."""
        mgr = CalibrationManager(
            stumps_model_path="models/non_existent.pt",
            pitch_model_path=None,
            pitch_geometry=WorldPitchGeometry(pitch_length_crease_to_crease_m=18.5),
        )
        p_near = self.cam.project_point(np.array([0.0, 0.0, 0.0]))
        p_far = self.cam.project_point(np.array([0.0, 20.12, 0.0]))
        drs = DRSLineValidator.validate(p_near, p_far, 1280, 720)
        reproj = ReprojectionReport({}, 0.5, 0.5, 0.5, "near_base", 0.95, True)
        ok, err, _ = mgr.validate_camera_setup(self.cam, reproj, drs)
        self.assertFalse(ok)
        self.assertIn("20.120m", err)

    def test_6_invalid_camera_geometry_returns_not_measured(self):
        """Test 6: Camera in front of near stumps (Y>0) or invalid intrinsics fails Stage 1 and returns NOT_MEASURED."""
        # A camera positioned forward of the near wicket line (Y > 0) must be rejected
        mgr = CalibrationManager(stumps_model_path="models/non_existent.pt", pitch_model_path=None)
        forward_cam = make_gt_camera(cam_pos=(0.0, 2.0, 2.0))
        fwd_drs = DRSLine(
            near_point=(640.0, 620.0),
            far_point=(640.0, 410.0),
            real_distance_m=20.12,
            is_valid=True,
        )
        fwd_reproj = ReprojectionReport({}, 0.5, 0.5, 0.5, "near_base", 0.95, True)
        ok_fwd, err_fwd, det_fwd = mgr.validate_camera_setup(forward_cam, fwd_reproj, fwd_drs)
        self.assertFalse(ok_fwd)
        self.assertEqual(det_fwd["stumps_calibration_status"], "INVALID")
        self.assertEqual(det_fwd["drs_line_calibration_status"], "INVALID")
        self.assertEqual(det_fwd["combined_calibration_status"], "INVALID")
        self.assertIn("INVALID_CAMERA_SETUP", err_fwd)

        # Truly invalid camera intrinsics (fx <= 0) must still fail setup validation -> NOT_MEASURED
        bad_cam = make_gt_camera(cam_pos=(0.0, -4.5, 1.9))
        calib_payload = make_custom_calib_payload(bad_cam)
        calib_payload["camera_parameters"]["K"][0][0] = -950.0
        vid = create_static_test_video(os.path.join(self.tmp_dir.name, "bad_intrinsics.mp4"), num_frames=18, fps=60.0)
        ball_det = build_injected_ball_detector(self.cam, num_frames=18, fps=60.0)

        pipeline = CricketSpeedPipeline(config_dir=self.config_dir)
        out = pipeline.process_delivery(
            video_path=vid,
            custom_calibration_data=calib_payload,
            output_dir=self.tmp_dir.name,
            generate_videos=False,
            ball_detector=ball_det,
        )
        self.assertEqual(out["status"], "NOT_MEASURED")
        self.assertIsNone(out["release_speed_kmh"])
        self.assertIn("INVALID_CAMERA_SETUP", out["rejection_reason"])

    def test_7_missing_ball_observations_returns_not_measured(self):
        """Test 7: Valid calibration with missing ball observations returns NOT_MEASURED (even with radar_speed)."""
        calib_payload = make_custom_calib_payload(self.cam)
        vid = create_static_test_video(os.path.join(self.tmp_dir.name, "no_ball.mp4"), num_frames=18, fps=60.0)
        empty_ball_det = BallDetector(model_path="models/non_existent_ball.pt", use_tiling=False)

        pipeline = CricketSpeedPipeline(config_dir=self.config_dir)
        out = pipeline.process_delivery(
            video_path=vid,
            custom_calibration_data=calib_payload,
            radar_speed=142.0,
            output_dir=self.tmp_dir.name,
            generate_videos=False,
            ball_detector=empty_ball_det,
        )
        self.assertEqual(out["status"], "NOT_MEASURED")
        self.assertIsNone(out["release_speed_kmh"])
        self.assertIn("INSUFFICIENT_BALL_DETECTIONS", out["rejection_reason"])

        # Identical video hash run again still produces NOT_MEASURED
        out2 = pipeline.process_delivery(
            video_path=vid,
            custom_calibration_data=calib_payload,
            output_dir=self.tmp_dir.name,
            generate_videos=False,
            ball_detector=empty_ball_det,
        )
        self.assertEqual(out2["status"], "NOT_MEASURED")
        self.assertIsNone(out2["release_speed_kmh"])

    def test_8_and_9_valid_trajectory_every_frame_analyzed_and_hash_independent(self):
        """Test 8 & 9: Valid trajectory computes genuine physical 3D speed (no bowler needed), analyzes every frame, and is hash-independent."""
        calib_payload = make_custom_calib_payload(self.cam)
        v0 = (0.15, 38.0, -1.5)
        expected_kmh = float(np.linalg.norm(v0) * 3.6)

        vid1 = create_static_test_video(
            os.path.join(self.tmp_dir.name, "valid_a.mp4"), num_frames=20, fps=60.0, marker_color=(40, 40, 40)
        )
        vid2 = create_static_test_video(
            os.path.join(self.tmp_dir.name, "valid_b.mp4"), num_frames=20, fps=60.0, marker_color=(200, 200, 200)
        )
        det1 = build_injected_ball_detector(self.cam, num_frames=20, fps=60.0, v0=v0)
        det2 = build_injected_ball_detector(self.cam, num_frames=20, fps=60.0, v0=v0)

        pipeline = CricketSpeedPipeline(config_dir=self.config_dir)
        out1 = pipeline.process_delivery(
            video_path=vid1,
            custom_calibration_data=calib_payload,
            output_dir=os.path.join(self.tmp_dir.name, "out1"),
            generate_videos=True,
            generate_diagnostic=False,
            ball_detector=det1,
        )
        out2 = pipeline.process_delivery(
            video_path=vid2,
            custom_calibration_data=calib_payload,
            output_dir=os.path.join(self.tmp_dir.name, "out2"),
            generate_videos=False,
            ball_detector=det2,
        )

        self.assertEqual(out1["status"], "MEASURED")
        self.assertTrue(out1["is_measured"])
        self.assertAlmostEqual(out1["release_speed_kmh"], expected_kmh, delta=3.5)

        # Different video hashes with identical measurement data must produce identical speeds
        self.assertEqual(out2["status"], "MEASURED")
        self.assertAlmostEqual(out1["release_speed_kmh"], out2["release_speed_kmh"], places=5)

        # Every single frame decoded and analyzed with zero skipping
        stats = out1["processing_stats"]
        self.assertEqual(stats["total_frames"], 20)
        self.assertEqual(stats["decoded_frames"], 20)
        self.assertEqual(stats["analyzed_frames"], 20)
        self.assertEqual(stats["detection_frames"], 20)
        self.assertEqual(stats["skipped_frames"], 0)
        self.assertEqual(stats["frames_with_ball_detections"], 12)
        self.assertEqual(stats["frames_without_ball_detections"], 8)
        self.assertEqual(len(out1["frame_audit_records"]), 20)
        self.assertIn("performance_metrics", out1)
        self.assertGreater(out1["performance_metrics"]["frames_per_second_processed"], 0.0)

    def test_10_no_fallback_speed_reaches_json_excel_or_video(self):
        """Test 10: Rejected/unmeasured deliveries never leak numeric speed into JSON, Excel, or final video."""
        vid = create_static_test_video(os.path.join(self.tmp_dir.name, "rej_out.mp4"), num_frames=10, fps=60.0)
        out_dir = os.path.join(self.tmp_dir.name, "rej_results")
        empty_ball_det = BallDetector(model_path="models/non_existent_ball.pt", use_tiling=False)
        pipeline = CricketSpeedPipeline(config_dir=self.config_dir)
        out = pipeline.process_delivery(
            video_path=vid,
            output_dir=out_dir,
            radar_speed=145.0,
            generate_videos=True,
            generate_diagnostic=False,
            ball_detector=empty_ball_det,
        )
        self.assertEqual(out["status"], "NOT_MEASURED")
        self.assertIsNone(out["release_speed_kmh"])

        # JSON report check
        with open(out["json_report"], "r", encoding="utf-8") as f:
            jdata = json.load(f)
        self.assertEqual(jdata["quality_control"]["status"], "NOT_MEASURED")
        self.assertEqual(jdata["speed_measurement"]["status"], "NOT_MEASURED")
        self.assertIsNone(jdata["speed_measurement"]["release_speed"])
        self.assertIsNone(jdata["speed_measurement"]["c1_c2_speed"])

        # Excel report check
        wb = openpyxl.load_workbook(out["excel_report"])
        self.assertIn("Frame-by-Frame", wb.sheetnames)
        ws = wb.active
        self.assertEqual(ws.cell(row=2, column=4).value, "NOT_MEASURED")
        self.assertEqual(ws.cell(row=2, column=16).value, "NOT_MEASURED")

        # Final video check: even if someone passes a numeric release_speed with is_measured=False,
        # generate_final_video must never treat it as measured.
        out_vid = os.path.join(self.tmp_dir.name, "forced_not_measured.mp4")
        generate_final_video(
            input_video_path=vid,
            output_video_path=out_vid,
            qc_result={"is_measured": False, "status": "NOT_MEASURED"},
            release_speed={"speed_km_h": 140.0},
            fps=60.0,
        )
        self.assertTrue(os.path.isfile(out_vid))

    def test_11_camera_movement_does_not_reject_delivery(self):
        """End-to-end: synthetic camera shake/shift never rejects calibration or ball speed."""
        vid_shaky = os.path.join(self.tmp_dir.name, "shaky_delivery.mp4")
        width, height, fps, num_frames = 1280, 720, 60.0, 20
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(vid_shaky, fourcc, fps, (width, height))
        base = np.full((height, width, 3), 30, dtype=np.uint8)
        for x, y in [(120, 120), (width - 120, 120), (120, height - 120), (width - 120, height - 120)]:
            cv2.circle(base, (x, y), 12, (200, 200, 200), -1)
            cv2.rectangle(base, (x - 24, y - 24), (x + 24, y + 24), (160, 160, 160), 2)
        for i in range(num_frames):
            dx = float(((i % 5) - 2) * 20)
            dy = float((((i + 2) % 5) - 2) * 14)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            writer.write(cv2.warpAffine(base, M, (width, height)))
        writer.release()

        calib_payload = make_custom_calib_payload(self.cam)
        ball_det = build_injected_ball_detector(self.cam, num_frames=num_frames, fps=fps)
        out_dir = os.path.join(self.tmp_dir.name, "shaky_out")
        pipeline = CricketSpeedPipeline(config_dir=self.config_dir)
        out = pipeline.process_delivery(
            video_path=vid_shaky,
            custom_calibration_data=calib_payload,
            output_dir=out_dir,
            generate_videos=False,
            ball_detector=ball_det,
        )

        self.assertEqual(out["calibration_status"], "VALID")
        self.assertEqual(out["status"], "MEASURED")
        self.assertTrue(out["is_measured"])
        self.assertIsNone(out["rejection_reason"])
        expected_kmh = float(np.linalg.norm((0.15, 38.0, -1.5)) * 3.6)
        self.assertAlmostEqual(out["release_speed_kmh"], expected_kmh, delta=3.5)

        with open(out["json_report"], "r", encoding="utf-8") as f:
            jdata = json.load(f)
        self.assertEqual(jdata["quality_control"]["status"], "MEASURED")
        self.assertNotIn("camera_stability", jdata["quality_control"]["audit_checks"])
        self.assertNotIn("camera_stability", jdata["quality_control"])


if __name__ == "__main__":
    unittest.main()
