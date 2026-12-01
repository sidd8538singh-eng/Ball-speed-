"""
Unit Tests for Production Architecture Upgrades:
- Tracking subsystem (BallTracker occlusion & reacquisition, StumpsTracker drift, PitchTracker, TrackingManager)
- No-downscale high-resolution tiled inference on 1080p pitch corridor
- Motion-blur-aware apparent diameter estimation
- C1-C2 strict real-observation filtering (never selects predicted/rejected points)
- Bowler-free SpeedMeasurementGate
- Dual-sheet Excel report (Summary + Frame-by-Frame) and JSON telemetry fields
- Configurable installation constraints
"""

import json
import os
import sys
import tempfile
import unittest
import numpy as np
import openpyxl

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ball_processing.ball_observations import BallObservation
from ball_processing.apparent_diameter import ApparentDiameterEstimator
from detection.tiled_inference import TiledInferenceEngine
from detection.stumps_detector import StumpsObservation
from tracking.tracking_manager import TrackingManager
from reconstruction.ball_3d import Ball3DPoint
from speed.c1_c2_speed import C1C2SpeedCalculator
from validation.speed_measurement_gate import DeliveryValidationSession, validate_speed_measurement
from output.excel_report import ExcelReportWriter
from output.json_report import generate_json_report


class TestProductionUpgrades(unittest.TestCase):
    def test_tiled_inference_never_downscales_corridor_tiles(self):
        engine = TiledInferenceEngine(
            tile_width=640,
            tile_height=640,
            overlap_x=0.20,
            overlap_y=0.20,
            upscale_factor=1.0,
            use_pitch_corridor=True,
        )
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        tiles = engine.get_tiles(1920, 1080)
        self.assertGreaterEqual(len(tiles), 4)
        for t in tiles:
            crop, scale = engine.extract_and_prepare_tile(frame, t)
            self.assertGreaterEqual(scale, 1.0)
            self.assertLessEqual(crop.shape[0], 640)
            self.assertLessEqual(crop.shape[1], 640)

    def test_apparent_diameter_handles_motion_blur_elongation(self):
        est = ApparentDiameterEstimator()
        round_d, ar_round = est.compute_apparent_diameter(12.0, 12.0)
        blur_d, ar_blur = est.compute_apparent_diameter(12.0, 28.0)
        self.assertAlmostEqual(round_d, 12.0, places=3)
        self.assertLess(ar_round, 1.05)
        self.assertGreater(ar_blur, 2.0)
        self.assertAlmostEqual(blur_d, 12.0, places=3)

    def test_ball_tracker_reacquires_after_short_occlusion_without_faking_predictions(self):
        tm = TrackingManager(max_consecutive_predictions=2, max_reacquire_frames=6, max_pixel_distance=80.0)
        frames = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        # Occlude frames 4, 5, 6 (exceeds max_consecutive_predictions=2 -> LOST then REACQUIRED at frame 7)
        occluded = {4, 5, 6}
        statuses = []
        for f in frames:
            ts = f / 60.0
            if f in occluded:
                cands = []
            else:
                v = 600.0 - 20.0 * f
                cands = [BallObservation.from_bbox(f, ts, [634.0, v - 6.0, 646.0, v + 6.0], 0.90)]
            rec = tm.step_frame(f, ts, cands, cands, cands, [])
            statuses.append(rec["frame_status"])

        self.assertEqual(tm.ball_tracker.reacquired_count, 1)
        self.assertIn("BALL_REACQUIRED", statuses)
        self.assertIn("BALL_PREDICTED", statuses)
        for p in tm.ball_tracker.get_all_points():
            if p.point_type == "PREDICTED":
                self.assertFalse(p.is_real_detection)

    def test_stumps_tracker_flags_camera_drift(self):
        tm = TrackingManager(max_stump_drift_px=10.0)
        tm.stumps_tracker.set_reference_landmarks((640.0, 660.0), (640.0, 410.0))
        s_ok = [StumpsObservation(0, 0.0, [620.0, 520.0, 660.0, 662.0], 0.9, "near")]
        r1 = tm.stumps_tracker.update(0, s_ok)
        self.assertFalse(tm.stumps_tracker.drift_detected)
        self.assertLess(r1["drift_px"], 5.0)

        s_drift = [StumpsObservation(5, 0.083, [648.0, 520.0, 688.0, 662.0], 0.9, "near")]
        r2 = tm.stumps_tracker.update(5, s_drift)
        self.assertTrue(tm.stumps_tracker.drift_detected)
        self.assertGreater(r2["drift_px"], 20.0)

    def test_c1_c2_never_selects_predicted_or_rejected_points(self):
        calc = C1C2SpeedCalculator(target_distance_m=6.5, min_distance_m=4.0, max_distance_m=9.0)
        c1 = np.array([0.0, 1.0, 2.0])
        pts = [
            Ball3DPoint(1, 0.0, np.array([0.0, 1.0, 2.0]), np.array([0.02, 0.05, 0.02]), "ray_fitted", "OBSERVED", True),
            Ball3DPoint(5, 0.16, np.array([0.0, 7.5, 1.8]), np.array([0.05, 0.15, 0.05]), "kalman_3d", "PREDICTED", False),
        ]
        res = calc.compute_c1_c2(c1, 0.0, pts)
        self.assertFalse(res.is_valid)
        self.assertEqual(res.status, "NOT_MEASURED")

    def test_bowler_free_speed_measurement_gate(self):
        good = DeliveryValidationSession(
            calibration_valid=True,
            both_wickets_visible=True,
            camera_stable=True,
            timestamps_valid=True,
            ball_detection_started=True,
            ball_detection_completed=True,
            real_detections_sufficient=True,
            trajectory_valid=True,
            depth_observable=True,
            uncertainty_acceptable=True,
        )
        self.assertEqual(validate_speed_measurement(good)["status"], "VALID")

        bad_ts = DeliveryValidationSession(**{**good.__dict__, "timestamps_valid": False})
        out = validate_speed_measurement(bad_ts)
        self.assertEqual(out["status"], "NOT_MEASURED")
        self.assertIsNone(out["speed_kmh"])

    def test_dual_sheet_excel_and_frame_audit_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            xlsx = os.path.join(tmp, "out.xlsx")
            ew = ExcelReportWriter(xlsx)
            ew.add_delivery_row({"filename": "a.mp4", "final_status": "NOT_MEASURED", "rejection_reason": "TEST"})
            ew.add_frame_rows([
                {
                    "frame_index": 0,
                    "timestamp_sec": 0.0,
                    "frame_status": "NO_BALL_DETECTION",
                    "observation_status": "NO_DETECTION",
                    "track_id": None,
                    "refined_center": None,
                    "tracked_center": None,
                    "confidence": None,
                    "is_real_detection": False,
                    "rejection_reason": None,
                }
            ])
            ew.save()

            wb = openpyxl.load_workbook(xlsx)
            self.assertIn("Delivery Speed Audit", wb.sheetnames)
            self.assertIn("Frame-by-Frame", wb.sheetnames)
            self.assertEqual(wb["Frame-by-Frame"].max_row, 2)

            jp = os.path.join(tmp, "out.json")
            generate_json_report(
                output_path=jp,
                frame_audit_records=[{"frame_index": 0, "frame_status": "NO_BALL_DETECTION"}],
                tracking_summary={"ball_reacquired_count": 0},
                performance_metrics={"avg_inference_ms": 12.3},
            )
            data = json.load(open(jp, "r", encoding="utf-8"))
            self.assertEqual(len(data["frame_audit_records"]), 1)
            self.assertEqual(data["performance_metrics"]["avg_inference_ms"], 12.3)


if __name__ == "__main__":
    unittest.main()
