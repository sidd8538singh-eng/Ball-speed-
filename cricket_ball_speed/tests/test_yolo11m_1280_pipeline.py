"""
Tests for YOLO11m 1280x1280 Production Ball Detection, Rectangular/Square Tiled Inference,
Weighted Box Fusion / Merging, Centre Refinement Uncertainty, 7 Tracking States,
FastAPI Integration, and 1280 Benchmark Suite.
"""

import json
import os
import sys
import tempfile
import unittest
import cv2
import numpy as np
import yaml

CBS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(CBS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if CBS_DIR not in sys.path:
    sys.path.insert(0, CBS_DIR)

from cricket_ball_speed.main import CricketSpeedPipeline
from ball_processing.ball_observations import BallObservation
from ball_processing.bbox_refinement import BoundingBoxRefiner
from benchmarks.benchmark_1280 import run_benchmark
from calibration.camera_model import CameraModel
from calibration.drs_line import DRSLineValidator
from detection.ball_detector import BallDetector
from detection.inference_config import (
    PRODUCTION_INFERENCE_SIZE,
    PRODUCTION_INPUT_SIZE,
    coerce_1280_size,
    load_inference_config,
)
from detection.tiled_inference import (
    TiledInferenceEngine,
    letterbox_tile,
    merge_candidate_observations,
    restore_tile_coordinates,
)
from tracking.ball_tracker import (
    BallTracker,
    OBS_STATUS_DETECTED,
    OBS_STATUS_FILTERED,
    OBS_STATUS_LOST,
    OBS_STATUS_PREDICTED,
    OBS_STATUS_REACQUIRED,
    OBS_STATUS_REFINED,
    OBS_STATUS_REJECTED,
)


def _make_cam_behind_4_5m() -> CameraModel:
    w, h, fx = 1280, 720, 750.0
    K = np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    tilt = np.radians(-8.0)
    R_pitch = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(tilt), -np.sin(tilt)], [0.0, np.sin(tilt), np.cos(tilt)]])
    R_w2c = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]) @ R_pitch.T
    rvec, _ = cv2.Rodrigues(R_w2c)
    C = np.array([0.0, -4.5, 2.0], dtype=np.float64)
    tvec = -R_w2c @ C
    return CameraModel(K, np.zeros(5, dtype=np.float64), rvec, tvec, w, h)


class TestYOLO11m1280Pipeline(unittest.TestCase):
    def test_phase1_centralized_1280_config_and_zero_640(self):
        cfg_path = os.path.join(CBS_DIR, "config", "model_config.yaml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f)

        inf_cfg = load_inference_config(raw_cfg)
        self.assertEqual(inf_cfg.imgsz, 1280)
        self.assertEqual(inf_cfg.input_size, (1280, 1280))
        self.assertEqual(inf_cfg.tile_width, 1280)
        self.assertEqual(inf_cfg.tile_height, 1280)
        self.assertFalse(inf_cfg.tiled_enabled)
        self.assertEqual(inf_cfg.ball_class_id, 0)
        self.assertEqual(inf_cfg.model_architecture, "YOLO11m")

        with self.assertRaises(ValueError):
            coerce_1280_size(640)

        det = BallDetector(model_path=os.path.join(CBS_DIR, "models", "nonexistent_ball.pt"))
        self.assertEqual(det.imgsz, PRODUCTION_INFERENCE_SIZE)
        self.assertEqual(det.input_size, PRODUCTION_INPUT_SIZE)
        self.assertFalse(det.use_tiling)
        self.assertEqual((det.tile_w, det.tile_h), PRODUCTION_INPUT_SIZE)
        self.assertEqual(det.target_classes, [0])

        # Empty frame handling & timing recording
        empty_fr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        out = det.detect(empty_fr, frame_idx=0, timestamp_sec=0.0)
        self.assertEqual(out, [])
        self.assertGreaterEqual(det.last_inference_time_ms, 0.0)
        self.assertEqual(len(det.inference_times_ms), 1)

    def test_phase2_rectangular_and_square_1280_tiles_padding_letterbox_restore(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # Rectangular 960x540 tiles with 20% and 25% overlap, letterboxed to 1280x1280
        for overlap in (0.20, 0.25):
            eng = TiledInferenceEngine(
                tile_width=960,
                tile_height=540,
                overlap_x=overlap,
                overlap_y=overlap,
                model_inference_size=1280,
                pad_boundaries=True,
                letterbox_to_model=True,
                use_pitch_corridor=False,
            )
            tiles = eng.get_tiles(1920, 1080)
            self.assertEqual(max(t[2] for t in tiles), 1920)
            self.assertEqual(max(t[3] for t in tiles), 1080)

            crop, scale, pad_l, pad_t = eng._prepare_tile_with_meta(frame, (0, 0, 960, 540))
            self.assertEqual(crop.shape[:2], (1280, 1280))

            # Place a synthetic 12x12 box centered at original pixel (400, 270) inside tile (0, 0, 960, 540)
            orig_box = [394.0, 264.0, 406.0, 276.0]
            det_in_1280 = [
                orig_box[0] * scale + pad_l,
                orig_box[1] * scale + pad_t,
                orig_box[2] * scale + pad_l,
                orig_box[3] * scale + pad_t,
            ]
            restored = restore_tile_coordinates(
                det_in_1280, tile_x1=0.0, tile_y1=0.0,
                upscale_factor=scale, pad_left=pad_l, pad_top=pad_t,
                frame_w=1920, frame_h=1080,
            )
            for a, b in zip(restored, orig_box):
                self.assertAlmostEqual(a, b, places=3)

        # Boundary padding check when tile exceeds edge or smaller crop extracted
        sq_eng = TiledInferenceEngine(
            tile_width=1280, tile_height=1280, overlap_x=0.20, overlap_y=0.20, pad_boundaries=True
        )
        edge_crop, _ = sq_eng.extract_and_prepare_tile(frame, (1000, 200, 1920, 1080))
        self.assertEqual(edge_crop.shape[:2], (1280, 1280))

        # Verify letterbox helper directly
        rect = np.zeros((540, 960, 3), dtype=np.uint8)
        lb_img, lb_s, lb_pl, lb_pt = letterbox_tile(rect, (1280, 1280))
        self.assertEqual(lb_img.shape[:2], (1280, 1280))
        self.assertAlmostEqual(lb_s, 1280.0 / 960.0, places=5)
        self.assertAlmostEqual(lb_pl, 0.0, places=5)
        self.assertAlmostEqual(lb_pt, 280.0, places=5)

    def test_phase3_wbf_merging_and_validated_centre_refinement(self):
        c1 = BallObservation.from_bbox(3, 0.05, [600.0, 400.0, 614.0, 414.0], 0.90, "tile_x0_y0")
        c2 = BallObservation.from_bbox(3, 0.05, [602.0, 401.0, 616.0, 415.0], 0.60, "tile_x320_y0")
        merged = merge_candidate_observations([c1, c2], iou_threshold=0.35, merge_method="wbf")
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].extra["merge_method"], "wbf")
        self.assertEqual(merged[0].extra["corroboration_count"], 2)
        self.assertEqual(merged[0].extra["original_bbox"], [600.0, 400.0, 614.0, 414.0])
        self.assertEqual(merged[0].extra["original_center"], [607.0, 407.0])

        refiner = BoundingBoxRefiner(padding_px=6)
        # Case A: high-contrast circle -> subpixel precision validated
        img_circle = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.circle(img_circle, (50, 50), 6, (255, 255, 255), -1)
        obs_ok = BallObservation.from_bbox(1, 0.016, [43.0, 43.0, 59.0, 59.0], 0.90, "full_frame")
        ref_ok = refiner.refine(img_circle, obs_ok)
        self.assertTrue(ref_ok.extra["subpixel_precision_validated"])
        self.assertLess(ref_ok.extra["center_uncertainty_px"], 0.75)

        # Case B: uniform blank image -> must NOT claim validated subpixel precision
        img_blank = np.full((100, 100, 3), 120, dtype=np.uint8)
        ref_blank = refiner.refine(img_blank, obs_ok)
        self.assertFalse(ref_blank.extra["subpixel_precision_validated"])
        self.assertEqual(ref_blank.extra["precision_mode"], "BBOX_CENTROID_UNVALIDATED")
        self.assertGreaterEqual(ref_blank.extra["center_uncertainty_px"], 0.75)

        d_dict = ref_ok.to_dict()
        for key in ("original_bbox", "refined_bbox", "original_center", "refined_center", "center_uncertainty_px", "tile_id"):
            self.assertIn(key, d_dict)

    def test_phase4_all_tracking_states_and_real_only_constraint(self):
        tracker = BallTracker(max_consecutive_predictions=1, max_reacquire_frames=5, max_pixel_distance=80.0)
        # Frames 0..3 normal detections -> FILTERED; frame 4 predicted -> PREDICTED;
        # frames 5..6 occluded beyond limit -> frame 5 triggers LOST; frame 7 bad outlier -> REJECTED;
        # frame 8 valid continuation -> REACQUIRED.
        for f in range(4):
            obs = BallObservation.from_bbox(f, f / 60.0, [634.0, 400.0 + f * 15.0, 646.0, 412.0 + f * 15.0], 0.9)
            tracker.record_raw_and_refined(f, [obs], [obs])
            tracker.update_frame(f, f / 60.0, [obs], [])
        self.assertIn(OBS_STATUS_FILTERED, tracker.frame_observation_statuses.values())
        self.assertEqual(len(tracker.raw_detections[0]), 1)
        self.assertEqual(len(tracker.refined_detections[0]), 1)

        tracker.update_frame(4, 4 / 60.0, [], [])
        self.assertEqual(tracker.frame_observation_statuses[4], OBS_STATUS_PREDICTED)

        tracker.update_frame(5, 5 / 60.0, [], [])
        self.assertEqual(tracker.frame_observation_statuses[5], OBS_STATUS_LOST)

        bad_obs = BallObservation.from_bbox(6, 6 / 60.0, [100.0, 100.0, 112.0, 112.0], 0.7)
        bad_obs.mark_rejected("OUTLIER")
        tracker.update_frame(6, 6 / 60.0, [], [bad_obs])
        self.assertEqual(tracker.frame_observation_statuses[6], OBS_STATUS_REJECTED)

        reacq_obs = BallObservation.from_bbox(7, 7 / 60.0, [634.0, 400.0 + 7 * 15.0, 646.0, 412.0 + 7 * 15.0], 0.9)
        tracker.update_frame(7, 7 / 60.0, [reacq_obs], [])
        self.assertEqual(tracker.frame_observation_statuses[7], OBS_STATUS_REACQUIRED)

        real_only = tracker.get_real_detected_points()
        for pt in real_only:
            self.assertTrue(pt.is_real_detection)
            self.assertNotEqual(pt.point_type, "PREDICTED")

    def test_phase5_and_6_end_to_end_1280_and_benchmark(self):
        cam = _make_cam_behind_4_5m()
        nb = cam.project_point(np.array([0.0, 0.0, 0.0]))
        nt = cam.project_point(np.array([0.0, 0.0, 0.711]))
        fb = cam.project_point(np.array([0.0, 20.12, 0.0]))
        ft = cam.project_point(np.array([0.0, 20.12, 0.711]))
        drs = DRSLineValidator.validate(nb, fb, cam.width, cam.height)
        calib = {
            "success": True,
            "camera_parameters": cam.to_dict(),
            "reprojection_report": {
                "per_point_errors_px": {"near_base": 0.4},
                "mean_error_px": 0.4, "median_error_px": 0.4,
                "max_error_px": 0.4, "rmse_px": 0.4,
                "worst_point": "near_base", "confidence_score": 0.96, "is_acceptable": True,
            },
            "drs_line": drs.to_dict(),
            "image_points": {
                "near_base": list(nb), "near_top": list(nt),
                "far_base": list(fb), "far_top": list(ft),
            },
        }

        fps = 60.0
        p0 = np.array([0.0, 1.0, 2.10])
        v0 = np.array([0.0, 36.0, -1.8])
        g = np.array([0.0, 0.0, -9.80665])

        det = BallDetector(
            model_path="models/non_existent_ball.pt",
            input_size=(1280, 1280),
            use_tiling=False,
        )
        for idx in range(2, 18):
            ts = idx / fps
            dt = (idx - 2) / fps
            pos = p0 + v0 * dt + 0.5 * g * (dt ** 2)
            u, v = cam.project_point(pos)
            z_cam = float((cam.R @ (pos - cam.optical_centre))[2])
            diam = max(4.0, (cam.fx * 0.0715) / max(0.5, z_cam))
            r = diam * 0.5
            obs = BallObservation.from_bbox(idx, ts, [u - r, v - r, u + r, v + r], 0.92, "full_frame")
            obs.apparent_diameter_px = diam
            obs.quality_score = 0.92
            det.inject_detections(idx, [obs])

        with tempfile.TemporaryDirectory() as tmp:
            vid = os.path.join(tmp, "e2e_1280.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            wr = cv2.VideoWriter(vid, fourcc, fps, (1280, 720))
            for _ in range(20):
                fr = np.full((720, 1280, 3), 35, dtype=np.uint8)
                for cx, cy in [(60, 60), (1220, 60), (60, 660), (1220, 660)]:
                    cv2.rectangle(fr, (cx - 15, cy - 15), (cx + 15, cy + 15), (110, 110, 110), 2)
                wr.write(fr)
            wr.release()

            pipe = CricketSpeedPipeline(config_dir=os.path.join(CBS_DIR, "config"))
            res = pipe.process_delivery(
                video_path=vid,
                custom_calibration_data=calib,
                output_dir=os.path.join(tmp, "out"),
                generate_videos=False,
                ball_detector=det,
            )

            self.assertEqual(res["status"], "MEASURED")
            self.assertEqual(res["stumps_calibration_status"], "VALID")
            self.assertEqual(res["drs_line_calibration_status"], "VALID")
            self.assertEqual(res["combined_calibration_status"], "VALID")
            self.assertEqual(res["performance_metrics"]["inference_config"]["imgsz"], 1280)
            self.assertFalse(res["performance_metrics"]["inference_config"]["use_tiling"])
            self.assertTrue(os.path.isfile(res["json_report"]))

        # Verify benchmark suite executes across all 5 1280 configurations cleanly
        bench = run_benchmark(width=1920, height=1080, num_frames=16, fps=60.0)
        self.assertEqual(len(bench["results"]), 5)
        for row in bench["results"]:
            self.assertEqual(row["inference_size"], 1280)
            self.assertIn("mAP50", row)
            self.assertIn("small_ball_recall", row)


if __name__ == "__main__":
    unittest.main()
