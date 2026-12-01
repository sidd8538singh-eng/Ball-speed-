"""
Ball Detector: High-precision cricket ball detection.
Combines full-frame inference, overlapping tiled inference, optional upscaling for tiny balls,
coordinate restoration to original video pixels, preservation of low-confidence candidates,
and cross-tile duplicate merging.
"""

from typing import List, Optional, Dict, Any, Tuple, Callable
import os
import time
import logging
import numpy as np

from ball_processing.ball_observations import BallObservation
from .inference_config import (
    PRODUCTION_INFERENCE_SIZE,
    PRODUCTION_INPUT_SIZE,
    DEFAULT_BALL_CLASS_IDS,
    DEFAULT_BALL_MODEL_PATH,
    coerce_1280_size,
)
from .tiled_inference import (
    compute_tiles,
    restore_tile_coordinates,
    apply_nms,
    merge_candidate_observations,
    TiledInferenceEngine
)
from .model_validator import ModelValidator

logger = logging.getLogger("CricketBallSpeed.BallDetector")


def _supports_cuda_fp16(cuda_available: bool) -> bool:
    """Returns True only when CUDA is available and supports FP16 half precision."""
    if not cuda_available:
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        major, _minor = torch.cuda.get_device_capability(0)
        return major >= 7
    except Exception:
        return False


class BallDetector:
    """
    Detects cricket ball candidates in video frames.
    Preserves all raw detections, bboxes, apparent diameters, and confidence scores.
    Guarantees that low-confidence candidates are preserved for temporal trajectory verification.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_BALL_MODEL_PATH,
        confidence_threshold: float = 0.15,
        min_candidate_confidence: float = 0.10,
        nms_iou_threshold: float = 0.35,
        input_size: Tuple[int, int] = PRODUCTION_INPUT_SIZE,
        use_tiling: bool = False,
        tile_size: Tuple[int, int] = PRODUCTION_INPUT_SIZE,
        tile_overlap: float = 0.20,
        upscale_tiles: bool = False,
        upscale_factor: float = 1.0,
        device: str = "auto",
        half_precision: bool = False,
        target_classes: Optional[List[int]] = None,
        class_names: Optional[List[str]] = None,
        merge_method: str = "wbf",
        letterbox_tiles: bool = False,
        mock_predictor: Optional[Callable[[np.ndarray], List[Tuple[List[float], float, int]]]] = None
    ):
        self.model_path = model_path
        self.conf_thresh = confidence_threshold
        # Preserve low-confidence candidates for ballistic temporal verification
        self.min_candidate_conf = min(min_candidate_confidence, confidence_threshold)
        self.nms_iou = nms_iou_threshold
        self.imgsz = coerce_1280_size(input_size)
        self.input_size = (self.imgsz, self.imgsz)
        self.use_tiling = bool(use_tiling)
        self.tile_w, self.tile_h = int(tile_size[0]), int(tile_size[1])
        self.tile_overlap = float(tile_overlap)
        self.upscale_tiles = bool(upscale_tiles)
        self.upscale_factor = upscale_factor if upscale_tiles else 1.0
        self.half_precision = bool(half_precision)
        self.explicit_target_classes = target_classes
        self.explicit_class_names = class_names
        self.merge_method = merge_method
        self.letterbox_tiles = bool(letterbox_tiles)
        self.mock_predictor = mock_predictor

        # Resolved device & safe FP16 check
        self.device, self.cuda_available, self.gpu_name = ModelValidator.resolve_device(device)
        self.use_fp16 = bool(self.half_precision and _supports_cuda_fp16(self.cuda_available))
        self._active_focus_roi: Optional[Tuple[int, int, int, int]] = None

        # Internal model and class mappings (never inspect checkpoint config)
        self._model = None
        self._framework = None
        self.target_classes: List[int] = list(self.explicit_target_classes or DEFAULT_BALL_CLASS_IDS)
        self.all_classes: Dict[int, str] = {
            cid: (self.explicit_class_names[i] if self.explicit_class_names and i < len(self.explicit_class_names) else "ball")
            for i, cid in enumerate(self.target_classes)
        }
        self.last_raw_candidates: List[BallObservation] = []
        self._injected_detections: Dict[int, List[BallObservation]] = {}
        self.last_inference_time_ms: float = 0.0
        self.inference_times_ms: List[float] = []

        # 1280x1280 tiled engine (used when use_tiling=True)
        self.tiled_engine = TiledInferenceEngine(
            tile_width=self.tile_w,
            tile_height=self.tile_h,
            overlap_x=self.tile_overlap,
            overlap_y=self.tile_overlap,
            upscale_factor=self.upscale_factor,
            nms_iou_threshold=self.nms_iou,
            min_confidence=self.min_candidate_conf,
            use_pitch_corridor=True,
            model_inference_size=self.imgsz,
            pad_boundaries=True,
            letterbox_to_model=self.letterbox_tiles,
            merge_method=self.merge_method,
        )

        self._load_model()

    def _load_model(self):
        """Loads YOLO11m ball model from model_path via Ultralytics without inspecting checkpoint config."""
        if self.mock_predictor is not None:
            self._framework = "mock"
            logger.info("BallDetector initialized with mock predictor (imgsz=%d).", self.imgsz)
            return

        if not os.path.isfile(self.model_path):
            logger.warning(f"Ball model file not found at: {self.model_path}. Running in stub/injection mode.")
            self._framework = "stub"
            return

        try:
            from ultralytics import YOLO
            self._model = YOLO(self.model_path)
            self._framework = "ultralytics"
            logger.info(
                f"Loaded YOLO11m ball model from {self.model_path} "
                f"(imgsz={self.imgsz}, classes={self.target_classes}, device={self.device}, fp16={self.use_fp16})."
            )
        except Exception as e:
            logger.warning(f"Could not initialize Ultralytics YOLO for {self.model_path} ({e}). Running in stub/injection mode.")
            self._framework = "stub"

    def inject_detections(self, frame_idx: int, candidates: List[BallObservation]):
        """Allows injecting synthetic or ground-truth detections for automated tests."""
        self._injected_detections[frame_idx] = candidates

    def set_corridor_bounds(self, x_min_ratio: float, x_max_ratio: float):
        """Configures horizontal pitch corridor bounds from calibrated DRS/pitch geometry."""
        self.tiled_engine.set_corridor_ratios(x_min_ratio, x_max_ratio)

    def set_focus_roi(self, roi_xyxy: Optional[Tuple[int, int, int, int]]):
        """Sets an adaptive ROI crop around the active ball track for high-resolution re-detection."""
        self._active_focus_roi = roi_xyxy

    def _extract_ultralytics_boxes(self, preds: Any) -> List[List[Tuple[List[float], float, int]]]:
        """Extracts [(xyxy, conf, cls_id), ...] per image from Ultralytics Results."""
        batch_out: List[List[Tuple[List[float], float, int]]] = []
        for res in preds:
            img_dets: List[Tuple[List[float], float, int]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                for box in res.boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    xyxy = box.xyxy[0].cpu().numpy().tolist()
                    img_dets.append((xyxy, conf, cls_id))
            batch_out.append(img_dets)
        return batch_out

    def _predict_batch(self, imgs_bgr: List[np.ndarray]) -> List[List[Tuple[List[float], float, int]]]:
        """Runs batched YOLO inference across multiple tile crops (with optional FP16 on CUDA)."""
        if not imgs_bgr:
            return []
        if self.mock_predictor is not None:
            return [self.mock_predictor(img) for img in imgs_bgr]

        if self._framework == "ultralytics" and self._model is not None:
            preds = self._model.predict(
                imgs_bgr,
                conf=self.min_candidate_conf,
                imgsz=self.imgsz,
                classes=self.target_classes or DEFAULT_BALL_CLASS_IDS,
                device=self.device if self.device != "auto" else None,
                half=self.use_fp16,
                verbose=False
            )
            return self._extract_ultralytics_boxes(preds)
        return [[] for _ in imgs_bgr]

    def _predict_raw(self, img_bgr: np.ndarray) -> List[Tuple[List[float], float, int]]:
        """
        Runs model inference on an image (full frame or tile crop) at imgsz=1280.
        Returns list of (bbox_xyxy, confidence, class_id).
        """
        if self.mock_predictor is not None:
            return self.mock_predictor(img_bgr)

        if self._framework == "ultralytics" and self._model is not None:
            preds = self._model.predict(
                img_bgr,
                conf=self.min_candidate_conf,
                imgsz=self.imgsz,
                classes=self.target_classes or DEFAULT_BALL_CLASS_IDS,
                device=self.device if self.device != "auto" else None,
                half=self.use_fp16,
                verbose=False
            )
            batch_out = self._extract_ultralytics_boxes(preds)
            return batch_out[0] if batch_out else []

        return []

    def detect(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_sec: float
    ) -> List[BallObservation]:
        """
        Runs 1280x1280 cricket ball detection on a frame (preserving original frame coordinates):
        1. Checks for injected synthetic detections (automated testing).
        2. Runs overlapping 1280x1280 tiled inference when enabled and frame > tile dimensions.
        3. Runs full-frame 1280 inference (production baseline when tiling disabled, or fallback).
        4. Deduplicates cross-tile / full-frame detections via WBF or NMS.
        5. Records per-frame inference time and provenance metadata.
        """
        t_start = time.perf_counter()

        if frame_idx in self._injected_detections:
            injected = self._injected_detections[frame_idx]
            self.last_raw_candidates = list(injected)
            self.last_inference_time_ms = (time.perf_counter() - t_start) * 1000.0
            self.inference_times_ms.append(self.last_inference_time_ms)
            return list(injected)

        h, w = frame_bgr.shape[:2]
        raw_candidates: List[BallObservation] = []

        if self.use_tiling and (w > self.tile_w or h > self.tile_h):
            extra_rois = [self._active_focus_roi] if self._active_focus_roi is not None else None
            _, tile_raw = self.tiled_engine.process_tiled_frame(
                frame_bgr=frame_bgr,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                predict_fn=self._predict_raw,
                predict_batch_fn=self._predict_batch,
                target_classes=self.target_classes,
                extra_rois=extra_rois,
            )
            raw_candidates.extend(tile_raw)

        # Full-frame 1280 inference baseline (or fallback when tiling yields zero candidates)
        if not raw_candidates:
            full_dets = self._predict_raw(frame_bgr)
            for xyxy, conf, cls_id in full_dets:
                if self.target_classes and cls_id not in self.target_classes:
                    continue
                if conf < self.min_candidate_conf:
                    continue

                clipped = [
                    max(0.0, min(float(w), float(xyxy[0]))),
                    max(0.0, min(float(h), float(xyxy[1]))),
                    max(0.0, min(float(w), float(xyxy[2]))),
                    max(0.0, min(float(h), float(xyxy[3]))),
                ]
                obs = BallObservation.from_bbox(
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    bbox=clipped,
                    confidence=conf,
                    detection_source="full_frame"
                )
                obs.extra["tile_id"] = "full_frame"
                obs.extra["inference_size"] = self.imgsz
                obs.extra["original_bbox"] = list(obs.bbox)
                obs.extra["original_center"] = list(obs.center)
                raw_candidates.append(obs)

        self.last_inference_time_ms = (time.perf_counter() - t_start) * 1000.0
        self.inference_times_ms.append(self.last_inference_time_ms)

        # Store all raw candidates for audit trail before deduplication
        self.last_raw_candidates = list(raw_candidates)

        if len(raw_candidates) > 1:
            return merge_candidate_observations(
                raw_candidates, iou_threshold=self.nms_iou, merge_method=self.merge_method
            )
        if len(raw_candidates) == 1:
            return merge_candidate_observations(
                raw_candidates, iou_threshold=self.nms_iou, merge_method=self.merge_method
            )

        return raw_candidates
