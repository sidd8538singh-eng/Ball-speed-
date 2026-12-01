"""
Cricket Ball Speed Measurement System - Main Orchestrator.
Production-grade 3D cricket bowling speed measurement and quality control pipeline.
Uses automatic two-stump DRS calibration and frame-by-frame YOLO ball analysis.
"""

import argparse
import os
import sys
import time
import logging
from typing import Optional, Dict, Any, Tuple, List
import yaml
import cv2
import numpy as np
import torch

# Multi-threading optimization for CPU inference
torch.set_num_threads(8)
cv2.setNumThreads(4)

# Ensure current module directory is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from video.video_loader import VideoLoader
from video.frame_decoder import FrameDecoder
from video.timestamp_manager import TimestampManager
from calibration.world_coordinates import WorldPitchGeometry
from calibration.manual_calibration_ui import load_calibration_file
from calibration.camera_model import CameraModel
from calibration.reprojection import ReprojectionReport
from calibration.calibration_manager import CalibrationManager, CalibrationResult
from calibration.drs_line import DRSLine, DRSLineValidator
from detection.ball_detector import BallDetector
from detection.inference_config import load_inference_config, PRODUCTION_INFERENCE_SIZE
from detection.stumps_detector import StumpsDetector
from detection.pitch_detector import PitchDetector
from detection.detection_manager import DetectionManager
from detection.model_validator import ModelValidator
from ball_processing.bbox_refinement import BoundingBoxRefiner
from ball_processing.observation_quality import ObservationQualityAssessor
from ball_processing.outlier_rejection import OutlierRejector
from tracking.tracking_manager import TrackingManager
from release.release_detector import ReleaseEvent, ReleaseDetector
from reconstruction.trajectory_fitting import TrajectoryFitter, TrajectoryFitResult
from speed.release_speed import ReleaseSpeedResult
from speed.c1_c2_speed import C1C2SpeedResult, C1C2SpeedCalculator
from speed.framewise_speed import FramewiseSpeedReport
from speed.speed_orchestrator import BowlingSpeedEngine
from validation.quality_control import QualityControlPipeline, QualityControlResult
from output.final_video import generate_final_video
from output.diagnostic_video import generate_diagnostic_video
from output.json_report import generate_json_report
from output.excel_report import ExcelReportWriter


def setup_logger(log_level: str = "INFO", log_dir: str = "storage/logs") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("CricketBallSpeed")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s", datefmt="%H:%M:%S")

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(os.path.join(log_dir, "cricket_speed.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def load_yaml(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class CricketSpeedPipeline:
    """End-to-end processing pipeline for a cricket bowling video."""

    def __init__(self, config_dir: str = "config"):
        self.config_dir = config_dir
        self.settings = load_yaml(os.path.join(config_dir, "settings.yaml"))
        self.cam_config = load_yaml(os.path.join(config_dir, "camera_config.yaml"))
        self.model_config = load_yaml(os.path.join(config_dir, "model_config.yaml"))
        self.val_config = load_yaml(os.path.join(config_dir, "validation_config.yaml"))

        # Physical geometry (strict 20.12m wicket-to-wicket DRS separation)
        phys = self.cam_config.get("physical_dimensions", {})
        self.geometry = WorldPitchGeometry(
            pitch_length_crease_to_crease_m=phys.get("pitch_length_crease_to_crease_m", phys.get("wicket_distance_m", 20.12)),
            pitch_width_m=phys.get("pitch_width_m", 3.048),
            stump_height_m=phys.get("stump_height_m", 0.711),
            ball_diameter_m=phys.get("ball_diameter_m", 0.0715),
        )

        log_cfg = self.settings.get("system", {})
        self.logger = setup_logger(
            log_level=log_cfg.get("log_level", "INFO"),
            log_dir=log_cfg.get("log_dir", "storage/logs")
        )

        calib_dir = self.settings.get("system", {}).get("calibration_dir", "storage/calibration")
        if not os.path.isabs(calib_dir):
            calib_dir = os.path.join(current_dir, calib_dir)

        models_cfg = self.model_config.get("models", {})
        stumps_p = models_cfg.get("stumps", {}).get("path", "models/stumps.pt")
        pitch_p = models_cfg.get("pitch", {}).get("path", "models/pitch.pt")
        if not os.path.isabs(stumps_p):
            stumps_p = os.path.join(current_dir, stumps_p)
        if not os.path.isabs(pitch_p):
            pitch_p = os.path.join(current_dir, pitch_p)

        self.calib_manager = CalibrationManager(
            stumps_model_path=stumps_p,
            pitch_model_path=pitch_p if os.path.isfile(pitch_p) else None,
            storage_dir=calib_dir,
            pitch_geometry=self.geometry,
            max_reprojection_error_px=self.cam_config.get("calibration_constraints", {}).get("max_mean_reprojection_error_px", 6.0),
            device=self.model_config.get("inference", {}).get("device", "auto")
        )
        cam_mount = self.cam_config.get("camera_mounting", {})
        self.calib_manager.validator.min_height = float(cam_mount.get("camera_height_min_m", 0.30))
        self.calib_manager.validator.max_height = float(cam_mount.get("camera_height_max_m", 5.00))
        self._require_behind_near_wicket = bool(cam_mount.get("require_behind_near_wicket", True))
        self.calib_manager.validator.min_dist = 0.0
        self.calib_manager.validator.max_dist = None

    @staticmethod
    def speed_overlay_anchor_frame(
        release_event: Optional[Any],
        peak_frame: Optional[int] = None,
        fps: float = 0.0,
        total_frames: int = 0
    ) -> Optional[int]:
        """
        Frame at which the measured ball trajectory starts; the speed overlay is timed from it.
        Returns None when no valid measured release/trajectory start exists.
        """
        if (
            release_event is not None
            and getattr(release_event, "is_valid", False)
            and getattr(release_event, "status", "NOT_MEASURED") == "MEASURED"
            and getattr(release_event, "observation_mode", "NOT_OBSERVED") != "NOT_OBSERVED"
            and getattr(release_event, "frame_index", None) is not None
            and release_event.frame_index >= 0
        ):
            return int(release_event.frame_index)
        return None

    def _validate_loaded_calibration(
        self,
        camera_model: Optional[CameraModel],
        reproj_report: Optional[ReprojectionReport],
        drs_line: Optional[DRSLine],
        image_points: Optional[Dict[str, Optional[Tuple[float, float]]]] = None,
    ) -> Tuple[bool, Optional[str], Dict[str, Any], Optional[DRSLine]]:
        """Validates custom or locked calibration against mandatory camera setup rules."""
        if camera_model is not None and drs_line is None:
            try:
                p_near = camera_model.project_point(np.array([0.0, 0.0, 0.0], dtype=np.float64))
                p_far = camera_model.project_point(np.array([0.0, float(self.geometry.L), 0.0], dtype=np.float64))
                drs_line = DRSLineValidator.validate(
                    near_base=p_near,
                    far_base=p_far,
                    image_width=camera_model.width,
                    image_height=camera_model.height,
                )
            except Exception:
                drs_line = None

        is_ok, err_msg, details = self.calib_manager.validate_camera_setup(
            camera_model=camera_model,
            reprojection_report=reproj_report,
            drs_line=drs_line,
            image_points=image_points,
            require_behind_near_wicket=bool(getattr(self, "_require_behind_near_wicket", True)),
        )
        return is_ok, err_msg, details, drs_line

    @staticmethod
    def _compute_max_consecutive_misses(tracked_points: List[Any]) -> int:
        """
        Computes the largest consecutive prediction-only gap strictly between
        real ball detections (excluding trailing post-flight predictions after
        the final real detection).
        """
        real_indices = [i for i, pt in enumerate(tracked_points) if getattr(pt, "is_real_detection", False)]
        if len(real_indices) < 2:
            return 0
        first_i, last_i = real_indices[0], real_indices[-1]
        max_misses = 0
        cur_misses = 0
        for pt in tracked_points[first_i: last_i + 1]:
            if getattr(pt, "is_real_detection", False):
                cur_misses = 0
            else:
                cur_misses += 1
                if cur_misses > max_misses:
                    max_misses = cur_misses
        return max_misses

    def process_delivery(
        self,
        video_path: str,
        calibration_path: Optional[str] = None,
        custom_calibration_data: Optional[Dict[str, Any]] = None,
        calibrate_only: bool = False,
        headless: bool = True,
        force_manual: bool = False,
        radar_speed: Optional[float] = None,
        output_dir: Optional[str] = None,
        generate_videos: bool = True,
        generate_diagnostic: bool = True,
        progress_callback: Optional[Any] = None,
        ball_detector: Optional[BallDetector] = None,
    ) -> Dict[str, Any]:
        """Runs complete two-stump DRS calibration, frame-by-frame ball analysis, and speed measurement."""
        self.logger.info(f"Opening video: {video_path}")
        if progress_callback:
            progress_callback(5.0, "Opening video and reading metadata")
        video_cfg = self.settings.get("video", {})
        results_dir = output_dir or self.settings.get("system", {}).get("results_dir", "storage/results")
        os.makedirs(results_dir, exist_ok=True)

        # 1. Video Loading and Metadata
        loader = VideoLoader(
            video_path=video_path,
            min_fps=video_cfg.get("min_fps", 59.0),
            target_fps=video_cfg.get("target_fps", 120.0),
            check_stability=video_cfg.get("check_camera_stability", True),
            max_displacement_px=video_cfg.get("max_camera_displacement_px", 3.5),
        )
        metadata = loader.metadata
        self.logger.info(
            f"Video Info: {metadata.width}x{metadata.height} @ {metadata.fps:.2f} FPS, "
            f"Total Frames: {metadata.total_frames}, Hash: {metadata.file_hash[:10]}..."
        )
        if loader.fps_warning:
            self.logger.warning(loader.fps_warning)

        if progress_callback:
            progress_callback(12.0, "Running two-stump DRS calibration & camera setup validation")

        # 2. Automatic Two-Stump DRS Calibration & Mandatory Setup Validation
        raw_calib_dir = self.settings.get("system", {}).get("calibration_dir", "storage/calibration")
        if os.path.isabs(raw_calib_dir):
            calib_dir = raw_calib_dir
        else:
            calib_dir = os.path.join(current_dir, raw_calib_dir) if not os.path.isdir(raw_calib_dir) else raw_calib_dir
        os.makedirs(calib_dir, exist_ok=True)

        if calibration_path:
            locked_calib_path = calibration_path
        else:
            candidate_paths = [
                os.path.join(calib_dir, f"{metadata.file_hash}.json"),
                os.path.join(current_dir, "storage", "calibration", f"{metadata.file_hash}.json"),
                os.path.join("storage", "calibration", f"{metadata.file_hash}.json")
            ]
            locked_calib_path = candidate_paths[0]
            for cp in candidate_paths:
                if os.path.isfile(cp):
                    locked_calib_path = cp
                    break

        camera_model: Optional[CameraModel] = None
        reproj_report: Optional[ReprojectionReport] = None
        drs_line: Optional[DRSLine] = None
        camera_setup_valid: bool = False
        setup_rejection_reason: Optional[str] = None
        setup_details: Dict[str, Any] = {}
        near_wicket_detected: bool = False
        far_wicket_detected: bool = False
        pitch_status: str = "UNAVAILABLE"
        bowler_status: str = "UNAVAILABLE"

        # Priority A: User-supplied / caller-supplied calibration
        if custom_calibration_data:
            self.logger.info("Validating supplied custom calibration against two-stump DRS setup rules...")
            try:
                cam_params = custom_calibration_data.get("camera_parameters", {})
                if cam_params:
                    camera_model = CameraModel.from_dict(cam_params)
                reproj_data = custom_calibration_data.get("reprojection_report", {})
                if reproj_data:
                    reproj_report = ReprojectionReport.from_dict(reproj_data)
                elif custom_calibration_data.get("reprojection_error_px") is not None:
                    reproj_report = ReprojectionReport(
                        mean_error_px=float(custom_calibration_data.get("reprojection_error_px", 0.0)),
                        max_error_px=float(custom_calibration_data.get("max_reprojection_error_px", 0.0)),
                        per_point_errors=custom_calibration_data.get("per_point_errors", {}),
                        is_acceptable=bool(custom_calibration_data.get("success", True))
                    )
                if custom_calibration_data.get("drs_line"):
                    drs_line = DRSLine.from_dict(custom_calibration_data["drs_line"])
                img_pts = custom_calibration_data.get("image_points")
                if custom_calibration_data.get("pitch_status") in ("VALID", "INVALID", "UNAVAILABLE"):
                    pitch_status = custom_calibration_data["pitch_status"]
                elif custom_calibration_data.get("pitch_corners"):
                    pc_dict = custom_calibration_data["pitch_corners"]
                    pitch_status = "VALID" if (isinstance(pc_dict, dict) and pc_dict.get("is_valid", True)) else "INVALID"
                camera_setup_valid, setup_rejection_reason, setup_details, drs_line = self._validate_loaded_calibration(
                    camera_model, reproj_report, drs_line, img_pts
                )
                near_wicket_detected = bool(
                    (img_pts and img_pts.get("near_base") is not None)
                    or (drs_line is not None and drs_line.is_valid)
                )
                far_wicket_detected = bool(
                    (img_pts and img_pts.get("far_base") is not None)
                    or (drs_line is not None and drs_line.is_valid)
                )
                if not camera_setup_valid:
                    self.logger.warning(f"Supplied calibration rejected: {setup_rejection_reason}")
            except Exception as e:
                setup_rejection_reason = f"INVALID_CAMERA_SETUP: Could not parse calibration data ({e})"
                self.logger.warning(setup_rejection_reason)
                camera_model = None

        # Priority B: Locked persistent calibration for this exact video SHA-256 hash
        if camera_model is None and not custom_calibration_data and os.path.isfile(locked_calib_path):
            self.logger.info(f"Loading existing locked calibration for video {metadata.file_hash[:8]}: {locked_calib_path}")
            try:
                calib_data = load_calibration_file(locked_calib_path)
                camera_model = CameraModel.from_dict(calib_data["camera_parameters"])
                reproj_dict = calib_data.get("reprojection_report", {})
                reproj_report = ReprojectionReport.from_dict(reproj_dict) if reproj_dict else None
                if calib_data.get("drs_line"):
                    drs_line = DRSLine.from_dict(calib_data["drs_line"])
                if calib_data.get("pitch_status") in ("VALID", "INVALID", "UNAVAILABLE"):
                    pitch_status = calib_data["pitch_status"]
                elif calib_data.get("pitch_corners"):
                    pc_dict = calib_data["pitch_corners"]
                    pitch_status = "VALID" if (isinstance(pc_dict, dict) and pc_dict.get("is_valid", True)) else "INVALID"
                img_pts = calib_data.get("image_points")
                camera_setup_valid, setup_rejection_reason, setup_details, drs_line = self._validate_loaded_calibration(
                    camera_model, reproj_report, drs_line, img_pts
                )
                near_wicket_detected = bool(
                    (img_pts and img_pts.get("near_base") is not None)
                    or (drs_line is not None and drs_line.is_valid)
                )
                far_wicket_detected = bool(
                    (img_pts and img_pts.get("far_base") is not None)
                    or (drs_line is not None and drs_line.is_valid)
                )
                if not camera_setup_valid:
                    self.logger.warning(f"Locked calibration rejected by setup validation: {setup_rejection_reason}")
                    camera_model = None
            except Exception as e:
                setup_rejection_reason = f"INVALID_CAMERA_SETUP: Failed to load locked calibration ({e})"
                camera_model = None

        # Priority C: Automatic Two-Stump & DRS Calibration (sequential frames, never interval-sampled)
        if camera_model is None and not custom_calibration_data:
            self.logger.info("Executing Automatic Two-Stump & DRS Calibration sequentially...")
            calib_scan_limit = min(max(1, metadata.total_frames), 60)
            calib_decoder = FrameDecoder(video_path, TimestampManager(metadata.fps))
            last_calib_res: Optional[CalibrationResult] = None
            try:
                for f_idx, _ts, s_frame in calib_decoder.iter_frames(start_frame=0, end_frame=calib_scan_limit, step=1):
                    stump_check = self.calib_manager.stump_detector.detect_frame(s_frame, frame_index=f_idx)
                    if stump_check.near_wicket is not None:
                        near_wicket_detected = True
                    if stump_check.far_wicket is not None:
                        far_wicket_detected = True
                    if stump_check.drs_line is not None:
                        drs_line = stump_check.drs_line

                    res = self.calib_manager.auto_calibrate_frame(
                        frame_bgr=s_frame,
                        frame_index=f_idx,
                        video_hash=metadata.file_hash
                    )
                    last_calib_res = res
                    if getattr(res, "pitch_status", None) in ("VALID", "INVALID", "UNAVAILABLE"):
                        pitch_status = res.pitch_status
                    if res.success and res.camera_model is not None:
                        camera_model = res.camera_model
                        reproj_report = res.reprojection_report
                        drs_line = res.drs_line
                        camera_setup_valid, setup_rejection_reason, setup_details, drs_line = self._validate_loaded_calibration(
                            camera_model, reproj_report, drs_line, res.image_points
                        )
                        if camera_setup_valid:
                            c_pos = camera_model.optical_centre
                            self.logger.info(
                                f"Two-stump DRS calibration succeeded on frame {f_idx}! "
                                f"Mean reproj error: {res.reprojection_report.mean_error_px:.2f}px, "
                                f"CamPos: ({c_pos[0]:.2f}, {c_pos[1]:.2f}, {c_pos[2]:.2f})m"
                            )
                            break
                        else:
                            camera_model = None
            finally:
                calib_decoder.release()

            if not camera_setup_valid:
                if not near_wicket_detected or not far_wicket_detected:
                    setup_rejection_reason = (
                        "STUMP_DETECTION_FAILED: Both near and far wickets must be detected for two-stump DRS calibration."
                    )
                elif last_calib_res is not None and last_calib_res.message:
                    setup_rejection_reason = last_calib_res.message
                elif setup_rejection_reason is None:
                    setup_rejection_reason = "INVALID_CAMERA_SETUP: Unable to validate two-stump DRS calibration."
                if not setup_details and last_calib_res is not None:
                    setup_details = {
                        "is_valid": False,
                        "stumps_calibration_status": getattr(last_calib_res, "stumps_calibration_status", "INVALID"),
                        "drs_line_calibration_status": getattr(last_calib_res, "drs_line_calibration_status", "INVALID"),
                        "combined_calibration_status": "INVALID",
                        "stumps_calibration_report": (
                            last_calib_res.stumps_calibration_report.to_dict()
                            if last_calib_res.stumps_calibration_report
                            else None
                        ),
                        "drs_line_calibration_report": (
                            last_calib_res.drs_line_calibration_report.to_dict()
                            if last_calib_res.drs_line_calibration_report
                            else None
                        ),
                    }
                self.logger.warning(f"Two-stump DRS calibration failed: {setup_rejection_reason}")

        calibration_status_str = (
            "VALID" if camera_setup_valid
            else ("STUMP_DETECTION_FAILED" if (not near_wicket_detected or not far_wicket_detected) else "INVALID_CAMERA_SETUP")
        )
        stumps_calibration_status = setup_details.get(
            "stumps_calibration_status", "VALID" if camera_setup_valid else "INVALID"
        )
        drs_line_calibration_status = setup_details.get(
            "drs_line_calibration_status", "VALID" if camera_setup_valid else "INVALID"
        )
        combined_calibration_status = setup_details.get(
            "combined_calibration_status",
            "VALID" if (camera_setup_valid and stumps_calibration_status == "VALID" and drs_line_calibration_status == "VALID") else "INVALID",
        )
        stumps_calibration_report = setup_details.get("stumps_calibration_report")
        drs_line_calibration_report = setup_details.get("drs_line_calibration_report")

        if calibrate_only:
            loader.close()
            return {
                "status": "CALIBRATION_COMPLETED" if camera_setup_valid else "NOT_MEASURED",
                "calibration_status": calibration_status_str,
                "stumps_calibration_status": stumps_calibration_status,
                "drs_line_calibration_status": drs_line_calibration_status,
                "combined_calibration_status": combined_calibration_status,
                "stumps_calibration_report": stumps_calibration_report,
                "drs_line_calibration_report": drs_line_calibration_report,
                "calibration_path": locked_calib_path if camera_setup_valid else None,
                "rejection_reason": setup_rejection_reason,
                "near_wicket_detected": near_wicket_detected,
                "far_wicket_detected": far_wicket_detected,
                "drs_line": drs_line.to_dict() if drs_line else None,
                "camera_setup_validation": setup_details,
            }

        # 3. Ball & Stump Model Initialization (No Bowler Detection)
        models_cfg = self.model_config.get("models", {})
        inf_cfg = self.model_config.get("inference", {})
        tiled_cfg = inf_cfg.get("tiled_inference", {})

        def resolve_model_path(path_str: str) -> str:
            if os.path.isfile(path_str):
                return path_str
            cand = os.path.join(current_dir, path_str)
            if os.path.isfile(cand):
                return cand
            return path_str

        ball_path = resolve_model_path(models_cfg.get("ball", {}).get("path", "models/ball.pt"))
        stumps_path = resolve_model_path(models_cfg.get("stumps", {}).get("path", "models/stumps.pt"))
        pitch_path = resolve_model_path(models_cfg.get("pitch", {}).get("path", "models/pitch.pt"))

        val_rep = ModelValidator.validate_models({
            "ball": ball_path,
            "stumps": stumps_path
        }, requested_device=inf_cfg.get("device", "auto"))

        if not val_rep.is_valid:
            self.logger.warning(
                f"Model validation note: missing weights for {val_rep.missing_mandatory}. "
                f"Detectors will initialize in stub/injection mode."
            )

        if ball_detector is not None:
            ball_det = ball_detector
        else:
            inf_resolved = load_inference_config(self.model_config)
            ball_det = BallDetector(
                model_path=ball_path,
                confidence_threshold=models_cfg.get("ball", {}).get("confidence_threshold", 0.15),
                min_candidate_confidence=inf_resolved.tile_min_conf,
                nms_iou_threshold=models_cfg.get("ball", {}).get("nms_iou_threshold", 0.35),
                input_size=inf_resolved.input_size,
                use_tiling=inf_resolved.tiled_enabled,
                tile_size=(inf_resolved.tile_width, inf_resolved.tile_height),
                tile_overlap=inf_resolved.overlap_ratio_x,
                upscale_tiles=tiled_cfg.get("upscale_factor", 1.0) > 1.001,
                upscale_factor=tiled_cfg.get("upscale_factor", 1.0),
                device=inf_resolved.device,
                half_precision=inf_resolved.use_fp16_if_supported,
                target_classes=list(inf_resolved.ball_classes),
                class_names=models_cfg.get("ball", {}).get("class_names", ["ball"]),
                merge_method=inf_resolved.merge_method,
            )
        if drs_line is not None and drs_line.is_valid and metadata.width > 0:
            x_lo = min(drs_line.near_point[0], drs_line.far_point[0]) / metadata.width - 0.25
            x_hi = max(drs_line.near_point[0], drs_line.far_point[0]) / metadata.width + 0.25
            ball_det.set_corridor_bounds(x_lo, x_hi)

        stumps_det = StumpsDetector(
            model_path=stumps_path,
            confidence_threshold=models_cfg.get("stumps", {}).get("confidence_threshold", 0.30),
            device=inf_cfg.get("device", "auto"),
            target_classes=models_cfg.get("stumps", {}).get("classes", [0]),
            class_names=models_cfg.get("stumps", {}).get("class_names", ["stumps"]),
        )
        pitch_det = PitchDetector(
            model_path=pitch_path,
            confidence_threshold=models_cfg.get("pitch", {}).get("confidence_threshold", 0.30),
            device=inf_cfg.get("device", "auto"),
        ) if os.path.isfile(pitch_path) else None

        det_mgr = DetectionManager(
            ball_detector=ball_det,
            bowler_detector=None,
            stumps_detector=stumps_det,
            pitch_detector=pitch_det,
            stumps_interval=video_cfg.get("stumps_monitor_interval", 5),
            pitch_interval=10,
        )

        refiner = BoundingBoxRefiner()
        quality_assessor = ObservationQualityAssessor()

        res_scale = max(metadata.width, metadata.height) / 1080.0
        fps_norm = max(30.0, float(metadata.fps)) if metadata.fps > 0 else 60.0
        outlier_rejector = OutlierRejector(
            max_interframe_displacement_px=140.0 * res_scale,
            nominal_dt_sec=1.0 / fps_norm
        )
        track_mgr = TrackingManager(
            max_consecutive_predictions=self.settings.get("tracking", {}).get("max_consecutive_predictions", 3),
            max_reacquire_frames=self.settings.get("tracking", {}).get("max_reacquire_frames", 6),
            max_pixel_distance=110.0 * res_scale * (60.0 / fps_norm),
            max_stump_drift_px=12.0 * res_scale,
        )
        if drs_line is not None:
            track_mgr.stumps_tracker.set_reference_landmarks(drs_line.near_point, drs_line.far_point)
        pred_mgr = track_mgr.ball_tracker.pred_mgr

        # 4. Sequential Frame-by-Frame Detection and Tracking Pass (Every Frame, Zero Skipping)
        self.logger.info(
            f"Executing sequential frame-by-frame ball detection across all {metadata.total_frames} frames (step=1)..."
        )
        processing_stats: Dict[str, int] = {
            "total_frames": int(metadata.total_frames),
            "decoded_frames": 0,
            "analyzed_frames": 0,
            "detection_frames": 0,
            "frames_with_ball_detections": 0,
            "frames_without_ball_detections": 0,
            "processing_failures": 0,
            "skipped_frames": 0,
        }

        t_pass_start = time.perf_counter()
        inference_times_ms: List[float] = []
        tot_f = max(1, metadata.total_frames)
        try:
            for frame_idx, ts, frame_bgr in loader.iter_frames(start_frame=0, end_frame=None, step=1):
                processing_stats["decoded_frames"] += 1
                if progress_callback and (frame_idx % 4 == 0 or frame_idx >= tot_f - 1):
                    p_pct = 25.0 + 48.0 * (frame_idx / tot_f)
                    progress_callback(p_pct, f"Analyzing frame {frame_idx + 1}/{tot_f}")

                try:
                    last_acc = track_mgr.ball_tracker.last_accepted_observation
                    if last_acc is not None:
                        rx, ry = int(round(last_acc.center[0])), int(round(last_acc.center[1]))
                        ball_det.set_focus_roi((rx - 160, ry - 160, rx + 160, ry + 160))
                    else:
                        ball_det.set_focus_roi(None)

                    t_inf_start = time.perf_counter()
                    det_res = det_mgr.process_frame(frame_bgr, frame_idx, ts)
                    inference_times_ms.append((time.perf_counter() - t_inf_start) * 1000.0)
                    processing_stats["detection_frames"] += 1
                    raw_cands = det_res["ball_candidates"]
                    if raw_cands:
                        processing_stats["frames_with_ball_detections"] += 1
                    else:
                        processing_stats["frames_without_ball_detections"] += 1

                    # Assess quality, refine candidates, and record temporal consistency (without mutating raw detections)
                    prev_acc = track_mgr.ball_tracker.last_accepted_observation
                    refined_cands = []
                    for c in raw_cands:
                        quality_assessor.assess(c, metadata.width, metadata.height)
                        refined = refiner.refine(frame_bgr, c)
                        refiner.check_temporal_consistency(refined, prev_acc, max_jump_px=160.0 * res_scale)
                        refined_cands.append(refined)

                    # Filter candidates through outlier rejector with actual dt
                    last_accepted = track_mgr.ball_tracker.last_accepted_observation
                    last_ts = last_accepted.timestamp_sec if last_accepted is not None else (ts - 1.0 / fps_norm)
                    dt_step = max(1e-4, ts - last_ts)
                    accepted_cands = outlier_rejector.filter_candidates(refined_cands, last_accepted, dt_sec=dt_step)
                    rejected_outliers = [c for c in refined_cands if c not in accepted_cands]

                    # Step unified tracking (ball, stumps, pitch; predicted positions never marked real)
                    track_mgr.step_frame(
                        frame_idx=frame_idx,
                        timestamp_sec=ts,
                        raw_balls=raw_cands,
                        refined_balls=refined_cands,
                        accepted_balls=accepted_cands,
                        rejected_outliers=rejected_outliers,
                        stumps_cands=det_res.get("stumps") or None,
                        pitch_cand=det_res.get("pitch"),
                    )
                    processing_stats["analyzed_frames"] += 1
                except Exception as exc:
                    self.logger.warning(f"Frame {frame_idx} processing error: {exc}")
                    processing_stats["processing_failures"] += 1
        finally:
            stability_rep = loader.get_stability_report()
            loader.close()

        total_pass_sec = max(1e-4, time.perf_counter() - t_pass_start)
        performance_metrics: Dict[str, Any] = {
            "total_video_processing_sec": round(total_pass_sec, 3),
            "avg_inference_ms": round(float(np.mean(inference_times_ms)), 2) if inference_times_ms else 0.0,
            "avg_frame_time_ms": round((total_pass_sec * 1000.0) / max(1, processing_stats["analyzed_frames"]), 2),
            "frames_per_second_processed": round(processing_stats["analyzed_frames"] / total_pass_sec, 2),
            "detection_rate": round(processing_stats["frames_with_ball_detections"] / max(1, processing_stats["analyzed_frames"]), 4),
            "reacquired_tracks_count": track_mgr.ball_tracker.reacquired_count,
            "gpu_peak_memory_mb": (
                round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
                if torch.cuda.is_available()
                else 0.0
            ),
            "inference_config": {
                "architecture": "YOLO11m",
                "imgsz": getattr(ball_det, "imgsz", PRODUCTION_INFERENCE_SIZE),
                "use_tiling": bool(getattr(ball_det, "use_tiling", False)),
                "tile_size": [getattr(ball_det, "tile_w", PRODUCTION_INFERENCE_SIZE), getattr(ball_det, "tile_h", PRODUCTION_INFERENCE_SIZE)],
                "tile_overlap": float(getattr(ball_det, "tile_overlap", 0.20)),
                "fp16_active": bool(getattr(ball_det, "use_fp16", False)),
                "merge_method": getattr(ball_det, "merge_method", "wbf"),
            },
        }

        if metadata.total_frames > processing_stats["decoded_frames"]:
            processing_stats["processing_failures"] += (metadata.total_frames - processing_stats["decoded_frames"])
        elif processing_stats["decoded_frames"] > processing_stats["total_frames"]:
            processing_stats["total_frames"] = processing_stats["decoded_frames"]

        # Check camera stability (report captured before loader.close() in finally block)
        is_camera_stable = stability_rep.get("is_stable", True)
        if not is_camera_stable:
            self.logger.warning(f"Camera instability flagged! Max drift: {stability_rep.get('max_drift_px')}px")

        # 5. Extract Verified Real Ball Observations (Strict: NO Predicted Points, NO Bowler Dependency)
        real_tracked = pred_mgr.get_primary_real_detected_points()
        if not real_tracked:
            real_tracked = pred_mgr.get_real_detected_points()
        real_obs = [pt.observation for pt in real_tracked if pt.observation is not None]

        min_ball_dets = self.val_config.get("quality_control", {}).get("min_valid_ball_detections", 5)
        release_estimator = ReleaseDetector(min_supporting_frames=min_ball_dets, min_release_confidence=0.45)
        release_cand = release_estimator.detect_release_from_observations(real_tracked, fps=fps_norm)
        release_event: Optional[ReleaseEvent] = release_cand if release_cand.is_valid else None

        # 6. 3D Trajectory Fitting & Speed Calculation (ONLY when Two-Stump DRS Calibration is Valid)
        trajectory_result: Optional[TrajectoryFitResult] = None
        release_speed: Optional[ReleaseSpeedResult] = None
        c1_c2_result: Optional[C1C2SpeedResult] = None
        framewise_report: Optional[FramewiseSpeedReport] = None

        if progress_callback:
            progress_callback(78.0, "Reconstructing 3D trajectory & validating bowling speed")

        is_timestamp_valid = bool(metadata.fps > 0.0 and np.isfinite(metadata.fps) and loader.ts_manager.is_valid)

        if camera_setup_valid and camera_model is not None and is_timestamp_valid and len(real_obs) >= min_ball_dets:
            fitter = TrajectoryFitter(camera_model)
            t0_ref = release_event.timestamp_sec if release_event is not None else float(real_obs[0].timestamp_sec)
            try:
                trajectory_result = fitter.fit_trajectory(real_obs, t0_release=t0_ref)
                if release_event is not None:
                    speed_engine = BowlingSpeedEngine()
                    speed_output = speed_engine.compute(
                        trajectory_fit=trajectory_result,
                        fitted_3d_points=trajectory_result.fitted_3d_points,
                        release_event=release_event
                    )
                    release_speed = speed_output.release_speed_result
                    c1_c2_result = speed_output.c1_c2_result
                    framewise_report = speed_output.framewise_report
                    for log_line in speed_output.master_logs:
                        self.logger.info(log_line)
                elif trajectory_result is not None and trajectory_result.is_valid and trajectory_result.fitted_3d_points:
                    # Release could not be identified reliably; compute C1-C2 independently from observed points.
                    real_3d = [pt for pt in trajectory_result.fitted_3d_points if getattr(pt, "is_real_detection", False)]
                    if len(real_3d) >= 2:
                        c1_c2_result = C1C2SpeedCalculator().compute_c1_c2(
                            c1_pos_3d=real_3d[0].position_xyz,
                            t1_sec=float(real_3d[0].timestamp_sec),
                            fitted_points=trajectory_result.fitted_3d_points,
                        )
            except Exception as e:
                self.logger.warning(f"Trajectory fitting / speed calculation failed: {e}")

        # 7. Quality Control Audit (Strict NOT_MEASURED enforcement, independent C1-C2 check)
        self.logger.info("Running rigorous Quality Control audit...")
        qc_pipeline = QualityControlPipeline(
            min_ball_detections=min_ball_dets,
            min_fps=self.settings.get("video", {}).get("min_fps", 59.0),
        )
        max_missing_gap = self._compute_max_consecutive_misses(pred_mgr.get_all_points()) if real_tracked else 0
        if len(real_tracked) >= 2:
            # Also account for frame gaps in the primary track segment
            frame_gaps = [
                max(0, real_tracked[i + 1].frame_index - real_tracked[i].frame_index - 1)
                for i in range(len(real_tracked) - 1)
            ]
            max_missing_gap = max(max_missing_gap, max(frame_gaps, default=0))
        mean_obs_quality = float(np.mean([obs.quality_score for obs in real_obs])) if real_obs else None

        qc_result = qc_pipeline.audit(
            video_fps=metadata.fps,
            is_camera_stable=is_camera_stable,
            reprojection_report=reproj_report,
            num_ball_detections=len(real_obs),
            release_event=release_event,
            trajectory_result=trajectory_result,
            release_speed_result=release_speed,
            c1_c2_result=c1_c2_result,
            camera_model=camera_model,
            is_timestamp_valid=is_timestamp_valid,
            max_consecutive_missing_frames=max_missing_gap,
            mean_observation_quality=mean_obs_quality,
            camera_setup_valid=camera_setup_valid,
            setup_rejection_reason=setup_rejection_reason,
            stumps_drift_detected=track_mgr.stumps_tracker.drift_detected,
        )

        # Ensure C1-C2 result exists for independent evaluation if trajectory fit succeeded
        # even when release was rejected or unavailable.
        if (
            not qc_result.is_measured
            and c1_c2_result is None
            and trajectory_result is not None
            and trajectory_result.is_valid
            and trajectory_result.fitted_3d_points
        ):
            real_3d = [pt for pt in trajectory_result.fitted_3d_points if getattr(pt, "is_real_detection", False)]
            if len(real_3d) >= 2:
                c1_c2_result = C1C2SpeedCalculator().compute_c1_c2(
                    c1_pos_3d=real_3d[0].position_xyz,
                    t1_sec=float(real_3d[0].timestamp_sec),
                    fitted_points=trajectory_result.fitted_3d_points,
                )

        c1_c2_measured, c1_c2_rejection_reason = qc_pipeline.audit_c1_c2(
            video_fps=metadata.fps,
            is_camera_stable=is_camera_stable,
            reprojection_report=reproj_report,
            num_ball_detections=len(real_obs),
            trajectory_result=trajectory_result,
            c1_c2_result=c1_c2_result,
            camera_model=camera_model,
            is_timestamp_valid=is_timestamp_valid,
            max_consecutive_missing_frames=max_missing_gap,
            mean_observation_quality=mean_obs_quality,
            camera_setup_valid=camera_setup_valid,
            setup_rejection_reason=setup_rejection_reason,
            stumps_drift_detected=track_mgr.stumps_tracker.drift_detected,
        )

        # Enforce strict NOT_MEASURED independently per speed metric
        if not qc_result.is_measured:
            release_speed = None
            framewise_report = None
            self.logger.info(
                f"RELEASE SPEED NOT_MEASURED: {qc_result.rejection_reason} (QC Score = {qc_result.quality_score:.0f}/100)"
            )
        else:
            self.logger.info(
                f"MEASUREMENT SUCCESSFUL: Release Speed = {release_speed.speed_km_h:.1f} km/h "
                f"(+- {release_speed.uncertainty_km_h:.1f} km/h), QC Score = {qc_result.quality_score:.0f}/100"
            )

        if not c1_c2_measured:
            c1_c2_result = None
        elif c1_c2_result is not None and c1_c2_result.is_valid:
            self.logger.info(
                f"C1-C2 Baseline Speed = {c1_c2_result.average_speed_km_h:.1f} km/h "
                f"over {c1_c2_result.distance_3d_m:.2f} m"
            )

        release_speed_status = "MEASURED" if (qc_result.is_measured and release_speed is not None) else "NOT_MEASURED"
        release_rejection_reason = None if release_speed_status == "MEASURED" else qc_result.rejection_reason
        c1_c2_speed_status = "MEASURED" if (c1_c2_measured and c1_c2_result is not None and c1_c2_result.is_valid) else "NOT_MEASURED"
        if c1_c2_speed_status == "MEASURED":
            c1_c2_rejection_reason = None

        ball_model_status = (
            "AVAILABLE"
            if (ball_detector is not None or getattr(ball_det, "_framework", "disabled") == "ultralytics" or len(det_mgr.raw_ball_observations) > 0)
            else "UNAVAILABLE"
        )
        stumps_model_status = (
            "AVAILABLE"
            if (getattr(stumps_det, "_framework", "disabled") == "ultralytics" or (near_wicket_detected and far_wicket_detected) or camera_setup_valid)
            else "UNAVAILABLE"
        )

        model_availability: Dict[str, Any] = {
            "ball": {"status": ball_model_status, "required": True},
            "stumps": {"status": stumps_model_status, "required": True},
            "pitch": {"status": pitch_status, "required": False},
            "bowler": {"status": bowler_status, "required": False},
        }
        calibration_validity: Dict[str, Any] = {
            "status": calibration_status_str,
            "is_valid": bool(camera_setup_valid),
            "stumps_calibration_status": stumps_calibration_status,
            "drs_line_calibration_status": drs_line_calibration_status,
            "combined_calibration_status": combined_calibration_status,
            "near_wicket_detected": near_wicket_detected,
            "far_wicket_detected": far_wicket_detected,
            "pitch_status": pitch_status,
            "rejection_reason": setup_rejection_reason,
        }
        measurement_validity: Dict[str, Any] = {
            "overall_status": qc_result.status,
            "release_speed_status": release_speed_status,
            "release_rejection_reason": release_rejection_reason,
            "c1_c2_speed_status": c1_c2_speed_status,
            "c1_c2_rejection_reason": c1_c2_rejection_reason,
            "c1_c2_measured": bool(c1_c2_speed_status == "MEASURED"),
            "quality_score": round(float(qc_result.quality_score), 1),
        }

        # 8. Generate Outputs
        if progress_callback:
            progress_callback(85.0, "Generating audit reports (JSON & Excel)")
        base_name = os.path.splitext(metadata.file_name)[0]
        json_out_path = os.path.join(results_dir, f"{base_name}_report.json")
        excel_out_path = os.path.join(results_dir, f"{base_name}_summary.xlsx")
        final_vid_path = os.path.join(results_dir, f"{base_name}_final.mp4")
        diag_vid_path = os.path.join(results_dir, f"{base_name}_diagnostic.mp4")

        calibration_extra = {
            "calibration_status": calibration_status_str,
            "stumps_calibration_status": stumps_calibration_status,
            "drs_line_calibration_status": drs_line_calibration_status,
            "combined_calibration_status": combined_calibration_status,
            "stumps_calibration_report": stumps_calibration_report,
            "drs_line_calibration_report": drs_line_calibration_report,
            "pitch_status": pitch_status,
            "bowler_status": bowler_status,
            "near_wicket_detected": near_wicket_detected,
            "far_wicket_detected": far_wicket_detected,
            "drs_line": drs_line.to_dict() if drs_line else None,
            "camera_setup_validation": setup_details,
        }

        tracking_summary = {
            "ball_reacquired_count": track_mgr.ball_tracker.reacquired_count,
            "stumps_tracking": track_mgr.stumps_tracker.summary(),
            "pitch_tracking": track_mgr.pitch_tracker.summary(),
            "timestamp_summary": loader.ts_manager.summary(),
        }

        # JSON Report
        generate_json_report(
            output_path=json_out_path,
            metadata=metadata,
            camera_model=camera_model,
            reprojection_report=reproj_report,
            release_event=release_event,
            trajectory_result=trajectory_result,
            release_speed=release_speed,
            c1_c2_result=c1_c2_result,
            qc_result=qc_result,
            extra_info={
                "radar_speed": radar_speed,
                "processing_stats": processing_stats,
                "model_availability": model_availability,
                "calibration_validity": calibration_validity,
                "measurement_validity": measurement_validity,
                **calibration_extra,
            },
            framewise_report=framewise_report,
            raw_observations=det_mgr.raw_ball_observations,
            reconstructed_3d_points=trajectory_result.fitted_3d_points if trajectory_result else None,
            processing_stats=processing_stats,
            calibration_meta=calibration_extra,
            frame_audit_records=track_mgr.frame_records,
            tracking_summary=tracking_summary,
            performance_metrics=performance_metrics,
        )

        # Excel Report (Summary sheet + Frame-by-Frame sheet)
        excel_writer = ExcelReportWriter(excel_out_path)
        excel_writer.add_delivery_row({
            "filename": metadata.file_name,
            "radar_speed": radar_speed,
            "calculated_speed": release_speed.speed_km_h if (release_speed_status == "MEASURED" and release_speed) else None,
            "c1_c2_speed": c1_c2_result.average_speed_km_h if (c1_c2_speed_status == "MEASURED" and c1_c2_result and c1_c2_result.is_valid) else None,
            "c1_c2_speed_status": c1_c2_speed_status,
            "calibration_status": calibration_status_str,
            "reprojection_error_px": reproj_report.mean_error_px if reproj_report else None,
            "detected_frames": len(real_obs),
            "predicted_frames": len(pred_mgr.history) - len(pred_mgr.get_real_detected_points()),
            "release_confidence": release_event.confidence if release_event else None,
            "trajectory_rmse_px": trajectory_result.rmse_pixels if trajectory_result else None,
            "speed_uncertainty_kmh": release_speed.uncertainty_km_h if (release_speed_status == "MEASURED" and release_speed) else None,
            "final_status": qc_result.status,
            "rejection_reason": qc_result.rejection_reason,
        })
        excel_writer.add_frame_rows(track_mgr.frame_records)
        excel_writer.save()

        speed_anchor_frame = (
            self.speed_overlay_anchor_frame(release_event, None, metadata.fps, metadata.total_frames)
            if qc_result.is_measured
            else None
        )

        # Videos
        if generate_videos:
            if progress_callback:
                progress_callback(90.0, "Rendering final video with measurement overlay")
            self.logger.info("Generating broadcast final video...")
            generate_final_video(
                input_video_path=video_path,
                output_video_path=final_vid_path,
                qc_result=qc_result,
                release_speed=release_speed,
                fps=metadata.fps if metadata.fps > 0 else 30.0,
                release_frame_index=speed_anchor_frame,
                show_delay_after_release_sec=1.0
            )
            if generate_diagnostic:
                generate_diagnostic_video(
                    input_video_path=video_path,
                    output_video_path=diag_vid_path,
                    camera_model=camera_model,
                    raw_observations=det_mgr.raw_ball_observations,
                    tracked_points=pred_mgr.get_all_points(),
                    release_event=release_event,
                    c1_c2_result=c1_c2_result,
                    trajectory_result=trajectory_result,
                    release_speed=release_speed,
                    qc_result=qc_result,
                    fps=metadata.fps if metadata.fps > 0 else 30.0,
                    drs_line=drs_line,
                )

        if progress_callback:
            progress_callback(100.0, "Analysis complete")

        return {
            "status": qc_result.status,
            "is_measured": qc_result.is_measured,
            "release_speed_status": release_speed_status,
            "c1_c2_speed_status": c1_c2_speed_status,
            "pitch_status": pitch_status,
            "bowler_status": bowler_status,
            "model_availability": model_availability,
            "calibration_validity": calibration_validity,
            "measurement_validity": measurement_validity,
            "release_speed_kmh": release_speed.speed_km_h if (release_speed_status == "MEASURED" and release_speed) else None,
            "c1_c2_speed_kmh": (
                c1_c2_result.average_speed_km_h
                if (c1_c2_speed_status == "MEASURED" and c1_c2_result and c1_c2_result.is_valid)
                else None
            ),
            "uncertainty_kmh": release_speed.uncertainty_km_h if (release_speed_status == "MEASURED" and release_speed) else None,
            "release_time_sec": (
                (speed_anchor_frame / metadata.fps)
                if (qc_result.is_measured and speed_anchor_frame is not None and metadata.fps > 0)
                else None
            ),
            "qc_score": qc_result.quality_score,
            "rejection_reason": qc_result.rejection_reason,
            "calibration_status": calibration_status_str,
            "stumps_calibration_status": stumps_calibration_status,
            "drs_line_calibration_status": drs_line_calibration_status,
            "combined_calibration_status": combined_calibration_status,
            "stumps_calibration_report": stumps_calibration_report,
            "drs_line_calibration_report": drs_line_calibration_report,
            "near_wicket_detected": near_wicket_detected,
            "far_wicket_detected": far_wicket_detected,
            "drs_line": drs_line.to_dict() if drs_line else None,
            "camera_setup_validation": setup_details,
            "processing_stats": processing_stats,
            "tracking_summary": tracking_summary,
            "performance_metrics": performance_metrics,
            "frame_audit_records": track_mgr.frame_records,
            "json_report": json_out_path,
            "excel_report": excel_out_path,
            "final_video": final_vid_path if generate_videos else None,
            "diagnostic_video": diag_vid_path if (generate_videos and generate_diagnostic) else None,
        }


def main():
    parser = argparse.ArgumentParser(description="Cricket Bowling Speed Measurement System")
    parser.add_argument("--video", type=str, required=True, help="Path to cricket video file")
    parser.add_argument("--calibration", type=str, default=None, help="Path to locked calibration JSON")
    parser.add_argument("--calibrate-only", action="store_true", help="Run two-stump DRS calibration and exit")
    parser.add_argument("--config-dir", type=str, default="config", help="Path to configuration directory")
    parser.add_argument("--output-dir", type=str, default="storage/results", help="Directory for output files")
    parser.add_argument("--headless", action="store_true", default=True, help="Run without UI prompts (default: True)")
    parser.add_argument("--interactive", action="store_true", help="Unused legacy flag retained for CLI compatibility")
    parser.add_argument("--force-manual", action="store_true", help="Unused legacy flag retained for CLI compatibility")
    parser.add_argument("--radar-speed", type=float, default=None, help="Independent radar gun speed for benchmark comparison")
    parser.add_argument("--no-video-output", action="store_true", help="Skip rendering output MP4 videos")

    args = parser.parse_args()

    pipeline = CricketSpeedPipeline(config_dir=args.config_dir)
    res = pipeline.process_delivery(
        video_path=args.video,
        calibration_path=args.calibration,
        calibrate_only=args.calibrate_only,
        headless=not args.interactive,
        force_manual=args.force_manual,
        radar_speed=args.radar_speed,
        output_dir=args.output_dir,
        generate_videos=not args.no_video_output
    )

    print("\n" + "=" * 60)
    print("CRICKET BOWLING SPEED MEASUREMENT SUMMARY")
    print("=" * 60)
    print(f"Status:             {res.get('status')}")
    if res.get("status") == "MEASURED":
        spd = res.get("release_speed_kmh")
        unc = res.get("uncertainty_kmh")
        unc_str = f" (+- {unc:.1f} km/h)" if unc is not None else ""
        spd_str = f"{spd:.1f} km/h" if spd is not None else "N/A"
        print(f"Release Speed:      {spd_str}{unc_str} [{res.get('status')}]")
        if res.get("c1_c2_speed_kmh"):
            print(f"C1-C2 Avg Speed:    {res.get('c1_c2_speed_kmh'):.1f} km/h")
        if res.get("qc_score") is not None:
            print(f"Quality Score:      {res.get('qc_score'):.0f} / 100")
    if res.get("rejection_reason"):
        print(f"Notes / Reasons:    {res.get('rejection_reason')}")

    print(f"JSON Report:        {res.get('json_report')}")
    print(f"Excel Report:       {res.get('excel_report')}")
    if res.get("final_video"):
        print(f"Final Video:        {res.get('final_video')}")
    if res.get("diagnostic_video"):
        print(f"Diagnostic Video:   {res.get('diagnostic_video')}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
