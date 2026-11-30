"""
Bowler Detector: Detects and tracks the bowler's full-body bounding box.
Provides spatial, temporal identity, and gating for pose estimation and ball release.

IMPORTANT ARCHITECTURAL REQUIREMENT:
The bowler bounding box represents the athlete's body envelope. It must NEVER be confused
with or substituted for the precise bowling-hand landmark. Precise hand localization is
performed independently by the BowlerPoseEstimator and ReleaseDetector modules.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple, Callable
import os
import logging
import cv2
import numpy as np

from .class_mapper import ModelClassResolver, DEFAULT_BOWLER_KEYWORDS
from .model_validator import ModelValidator

logger = logging.getLogger("CricketBallSpeed.BowlerDetector")


@dataclass
class BowlerObservation:
    """
    Represents the detected bowler's body bounding box.
    Explicitly marked as is_hand_landmark=False to prevent conflation with the release point.
    """
    frame_index: int
    timestamp_sec: float
    bbox: List[float]               # [x1, y1, x2, y2] in original image coordinates
    confidence: float
    center: List[float]             # [cx, cy]
    width: float
    height: float
    detection_source: str = "full_frame"
    is_hand_landmark: bool = False  # NEVER True for a whole-body bowler bbox!
    landmark_type: str = "body_bbox" # Explicitly distinguished from "hand_landmark"
    track_id: Optional[int] = None  # Persistent bowler identity ID across frames
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 4),
            "bbox": [round(c, 2) for c in self.bbox],
            "confidence": round(self.confidence, 4),
            "center": [round(c, 2) for c in self.center],
            "width": round(self.width, 2),
            "height": round(self.height, 2),
            "track_id": self.track_id,
            "is_hand_landmark": self.is_hand_landmark,
            "landmark_type": self.landmark_type,
            "detection_source": self.detection_source
        }


def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
    """Computes Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return float(inter / (area_a + area_b - inter))


class BowlerTracker:
    """
    Maintains temporal identity consistency for the primary bowler across consecutive frames.

    Uses a combination of:
    - Fixed camera behind-bowler spatial prior (foreground lower-to-mid pitch corridor)
    - Bounding-box IoU overlap with predicted position
    - Motion consistency (smoothed center velocity)
    - Size/aspect consistency
    - Occlusion coasting (handles temporary detection failures without switching to fielders)
    - Switch hysteresis (requires sustained consecutive evidence before reassigning ID)
    """

    def __init__(
        self,
        max_occlusion_sec: float = 0.60,
        switch_confirmation_frames: int = 4,
        min_association_score: float = 0.28,
    ):
        self.max_occlusion_sec = max_occlusion_sec
        self.switch_confirmation_frames = max(2, int(switch_confirmation_frames))
        self.min_association_score = min_association_score

        self._next_track_id: int = 1
        self.active_track_id: Optional[int] = None
        self.last_obs: Optional[BowlerObservation] = None
        self.velocity_xy: Tuple[float, float] = (0.0, 0.0)  # px/sec
        self.consecutive_misses: int = 0
        self.last_seen_ts: float = -1.0

        # Anti-switching buffer: tracks an alternative candidate across frames before switching
        self._switch_candidate: Optional[BowlerObservation] = None
        self._switch_count: int = 0

    def reset(self):
        """Resets tracker state for an independent delivery session."""
        self.active_track_id = None
        self.last_obs = None
        self.velocity_xy = (0.0, 0.0)
        self.consecutive_misses = 0
        self.last_seen_ts = -1.0
        self._switch_candidate = None
        self._switch_count = 0

    @staticmethod
    def _initial_bowler_score(cand: BowlerObservation, frame_w: int, frame_h: int) -> float:
        """
        Scores initial bowler candidates for a fixed camera behind the bowler.
        Combines foreground proximity, central pitch corridor alignment, confidence, and size
        so that we do not rely solely on largest bounding box area.
        """
        w = max(1.0, float(frame_w))
        h = max(1.0, float(frame_h))

        # Foreground depth cue: bowler is closer to the behind-bowler camera (lower y_bottom)
        y_bottom_norm = min(1.0, max(0.0, cand.bbox[3] / h))

        # Horizontal pitch-corridor alignment: bowler runs near central 60% of frame
        cx_norm = cand.center[0] / w
        center_alignment = max(0.0, 1.0 - abs(cx_norm - 0.5) * 1.6)

        # Normalized area (clamped so an abnormally huge artifact doesn't dominate alone)
        area_norm = min(0.25, (cand.width * cand.height) / (w * h)) / 0.25

        # Aspect ratio prior (standing/running person is taller than wide)
        aspect = cand.height / max(1.0, cand.width)
        aspect_score = 1.0 if 1.1 <= aspect <= 4.5 else 0.5

        return (
            0.35 * y_bottom_norm
            + 0.30 * center_alignment
            + 0.20 * area_norm
            + 0.10 * cand.confidence
            + 0.05 * aspect_score
        )

    def _predict_bbox(self, timestamp_sec: float) -> List[float]:
        """Predicts the bowler's bounding box at timestamp_sec using smoothed velocity."""
        assert self.last_obs is not None
        dt = max(0.0, min(0.5, timestamp_sec - self.last_obs.timestamp_sec))
        dx = self.velocity_xy[0] * dt
        dy = self.velocity_xy[1] * dt
        x1, y1, x2, y2 = self.last_obs.bbox
        return [x1 + dx, y1 + dy, x2 + dx, y2 + dy]

    def _association_score(
        self,
        cand: BowlerObservation,
        pred_bbox: List[float],
        frame_w: int,
        frame_h: int,
    ) -> float:
        """
        Computes temporal association score [0, 1] between a candidate and the tracked bowler.
        """
        assert self.last_obs is not None
        iou_pred = _compute_iou(cand.bbox, pred_bbox)
        iou_last = _compute_iou(cand.bbox, self.last_obs.bbox)
        iou = max(iou_pred, iou_last)

        pred_cx = (pred_bbox[0] + pred_bbox[2]) / 2.0
        pred_cy = (pred_bbox[1] + pred_bbox[3]) / 2.0
        dist = float(np.hypot(cand.center[0] - pred_cx, cand.center[1] - pred_cy))

        # Scale distance tolerance by bowler's own height and time elapsed
        dt = max(1e-3, abs(cand.timestamp_sec - self.last_obs.timestamp_sec))
        max_dist = max(self.last_obs.height * 0.85, 80.0) * (1.0 + min(2.0, dt * 3.0))
        dist_score = max(0.0, 1.0 - dist / max(1.0, max_dist))

        # Area consistency
        last_area = max(1.0, self.last_obs.width * self.last_obs.height)
        cand_area = max(1.0, cand.width * cand.height)
        area_ratio = min(last_area, cand_area) / max(last_area, cand_area)

        # Position relative to camera (prevent jumping to distant batsman/fielder)
        y_diff_norm = abs(cand.bbox[3] - self.last_obs.bbox[3]) / max(1.0, float(frame_h))
        pos_score = max(0.0, 1.0 - y_diff_norm * 3.0)

        return (
            0.35 * iou
            + 0.35 * dist_score
            + 0.15 * area_ratio
            + 0.15 * pos_score
        )

    def update(
        self,
        candidates: List[BowlerObservation],
        frame_index: int,
        timestamp_sec: float,
        frame_w: int,
        frame_h: int,
    ) -> Optional[BowlerObservation]:
        """
        Selects and tracks the consistent bowler observation for the current frame.
        """
        # 1. No active track yet: select initial bowler using multi-factor scoring
        if self.active_track_id is None or self.last_obs is None:
            if not candidates:
                return None
            candidates.sort(
                key=lambda c: self._initial_bowler_score(c, frame_w, frame_h),
                reverse=True,
            )
            chosen = candidates[0]
            self.active_track_id = self._next_track_id
            self._next_track_id += 1
            chosen.track_id = self.active_track_id
            self.last_obs = chosen
            self.last_seen_ts = timestamp_sec
            self.consecutive_misses = 0
            self.velocity_xy = (0.0, 0.0)
            logger.info(
                f"[BOWLER] Bowler identity initialized: track_id={chosen.track_id} "
                f"at frame {frame_index}"
            )
            return chosen

        # 2. Active track exists: match against predicted position
        if candidates:
            pred_bbox = self._predict_bbox(timestamp_sec)
            scored = [
                (self._association_score(c, pred_bbox, frame_w, frame_h), c)
                for c in candidates
            ]
            scored.sort(key=lambda item: item[0], reverse=True)
            best_score, best_cand = scored[0]

            if best_score >= self.min_association_score:
                # Matched the same bowler! Update smoothed velocity
                dt = timestamp_sec - self.last_obs.timestamp_sec
                if dt > 1e-4:
                    inst_vx = (best_cand.center[0] - self.last_obs.center[0]) / dt
                    inst_vy = (best_cand.center[1] - self.last_obs.center[1]) / dt
                    alpha = 0.4
                    self.velocity_xy = (
                        alpha * inst_vx + (1.0 - alpha) * self.velocity_xy[0],
                        alpha * inst_vy + (1.0 - alpha) * self.velocity_xy[1],
                    )
                best_cand.track_id = self.active_track_id
                self.last_obs = best_cand
                self.last_seen_ts = timestamp_sec
                self.consecutive_misses = 0
                self._switch_candidate = None
                self._switch_count = 0
                return best_cand

        # 3. No candidate matched the active bowler (occlusion or candidate far away)
        self.consecutive_misses += 1
        time_since_seen = timestamp_sec - self.last_seen_ts

        # During occlusion window, hold identity and do NOT switch to another player
        if time_since_seen <= self.max_occlusion_sec:
            self._switch_candidate = None
            self._switch_count = 0
            logger.debug(
                f"[BOWLER] Temporary detection miss at frame {frame_index} "
                f"(dt={time_since_seen:.3f}s <= {self.max_occlusion_sec:.2f}s); "
                f"holding track_id={self.active_track_id}"
            )
            return None

        # 4. Track expired beyond max_occlusion_sec: require consistent evidence before switching
        if candidates:
            candidates.sort(
                key=lambda c: self._initial_bowler_score(c, frame_w, frame_h),
                reverse=True,
            )
            top_cand = candidates[0]
            if self._switch_candidate is not None and (
                _compute_iou(top_cand.bbox, self._switch_candidate.bbox) > 0.25
                or np.hypot(
                    top_cand.center[0] - self._switch_candidate.center[0],
                    top_cand.center[1] - self._switch_candidate.center[1],
                ) < max(60.0, top_cand.height * 0.5)
            ):
                self._switch_count += 1
            else:
                self._switch_count = 1
            self._switch_candidate = top_cand

            if self._switch_count >= self.switch_confirmation_frames:
                self.active_track_id = self._next_track_id
                self._next_track_id += 1
                top_cand.track_id = self.active_track_id
                self.last_obs = top_cand
                self.last_seen_ts = timestamp_sec
                self.consecutive_misses = 0
                self.velocity_xy = (0.0, 0.0)
                self._switch_candidate = None
                self._switch_count = 0
                logger.info(
                    f"[BOWLER] Recovered/re-acquired bowler track_id={top_cand.track_id} "
                    f"at frame {frame_index}"
                )
                return top_cand

        return None


class BowlerDetector:
    """
    Detects and tracks the primary bowler across consecutive frames.
    Separates the bowler from umpires, batsmen, and fielders using temporal identity
    consistency and fixed-camera behind-bowler spatial priors.
    """

    def __init__(
        self,
        model_path: str = "models/bowler.pt",
        confidence_threshold: float = 0.35,
        input_size: Tuple[int, int] = (640, 640),
        target_classes: Optional[List[int]] = None,
        class_names: Optional[List[str]] = None,
        device: str = "auto",
        mock_predictor: Optional[Callable[[np.ndarray], List[Tuple[List[float], float, int]]]] = None,
        max_occlusion_sec: float = 0.60,
        switch_confirmation_frames: int = 4,
    ):
        self.model_path = model_path
        self.conf_thresh = confidence_threshold
        self.input_size = input_size
        self.explicit_target_classes = target_classes
        self.explicit_class_names = class_names
        self.mock_predictor = mock_predictor

        self.device, self.cuda_available, self.gpu_name = ModelValidator.resolve_device(device)
        self._model = None
        self._framework = None
        self.target_classes: List[int] = [0]
        self.all_classes: Dict[int, str] = {}
        self.last_raw_candidates: List[BowlerObservation] = []
        self._injected_detections: Dict[int, Optional[BowlerObservation]] = {}
        self.tracker = BowlerTracker(
            max_occlusion_sec=max_occlusion_sec,
            switch_confirmation_frames=switch_confirmation_frames,
        )

        self._load_model()

    def reset_tracker(self):
        """Resets the internal bowler identity tracker for a new delivery session."""
        self.tracker.reset()

    def _load_model(self):
        if self.mock_predictor is not None:
            self._framework = "mock"
            logger.info("BowlerDetector initialized with mock predictor.")
            return

        if not os.path.isfile(self.model_path):
            logger.warning(f"Bowler model not found at {self.model_path}. Running in stub/injection mode.")
            self._framework = "stub"
            return

        try:
            from ultralytics import YOLO
            self._model = YOLO(self.model_path)
            self._framework = "ultralytics"
            logger.info(f"Loaded bowler YOLO model from {self.model_path}.")
        except ImportError:
            try:
                import torch
                checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=False)
                self._model = checkpoint
                self._framework = "torch_checkpoint"
            except Exception as e:
                logger.warning(f"Could not load bowler model weights ({e}). Initialized in fallback mode.")
                self._framework = "stub"

        resolution = ModelClassResolver.resolve_classes(
            model=self._model,
            target_keywords=DEFAULT_BOWLER_KEYWORDS,
            explicit_class_ids=self.explicit_target_classes,
            explicit_class_names=self.explicit_class_names,
            fallback_class_ids=[0],
            entity_name="bowler"
        )
        self.target_classes = resolution.target_class_ids
        self.all_classes = resolution.all_model_classes
        logger.info(f"BowlerDetector configured with target class IDs: {self.target_classes}")

    def inject_detection(self, frame_idx: int, obs: Optional[BowlerObservation]):
        """Injects synthetic or ground-truth bowler observation for automated testing."""
        self._injected_detections[frame_idx] = obs

    def detect(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_sec: float
    ) -> Optional[BowlerObservation]:
        """
        Detects and tracks the primary bowler in the frame.
        Maintains a persistent track_id and guards against switching to other players.
        """
        if frame_idx in self._injected_detections:
            injected = self._injected_detections[frame_idx]
            if injected is not None and injected.track_id is None:
                injected.track_id = self.tracker.active_track_id or 1
            self.last_raw_candidates = [injected] if injected else []
            return injected

        candidates: List[BowlerObservation] = []
        h, w = frame_bgr.shape[:2]

        if self.mock_predictor is not None:
            dets = self.mock_predictor(frame_bgr)
            for xyxy, conf, cls_id in dets:
                if self.target_classes and cls_id not in self.target_classes:
                    continue
                if conf < self.conf_thresh:
                    continue
                x1, y1, x2, y2 = xyxy
                obs = BowlerObservation(
                    frame_index=frame_idx,
                    timestamp_sec=timestamp_sec,
                    bbox=[float(x1), float(y1), float(x2), float(y2)],
                    confidence=float(conf),
                    center=[float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)],
                    width=float(x2 - x1),
                    height=float(y2 - y1),
                    detection_source="mock",
                    is_hand_landmark=False,
                    landmark_type="body_bbox"
                )
                candidates.append(obs)

        elif self._framework == "ultralytics" and self._model is not None:
            scale = 1.0
            inf_img = frame_bgr
            if max(h, w) > 640:
                scale = 640.0 / max(h, w)
                inf_w = int(round(w * scale))
                inf_h = int(round(h * scale))
                inf_img = cv2.resize(frame_bgr, (inf_w, inf_h), interpolation=cv2.INTER_AREA)

            results = self._model.predict(
                inf_img,
                conf=self.conf_thresh,
                imgsz=self.input_size,
                device=self.device if self.device != "auto" else None,
                verbose=False
            )
            for res in results:
                if res.boxes is not None and len(res.boxes) > 0:
                    for box in res.boxes:
                        cls_id = int(box.cls[0].item())
                        if self.target_classes and cls_id not in self.target_classes:
                            continue
                        conf = float(box.conf[0].item())
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                        if scale != 1.0:
                            x1 /= scale
                            y1 /= scale
                            x2 /= scale
                            y2 /= scale
                        obs = BowlerObservation(
                            frame_index=frame_idx,
                            timestamp_sec=timestamp_sec,
                            bbox=[float(x1), float(y1), float(x2), float(y2)],
                            confidence=float(conf),
                            center=[float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)],
                            width=float(x2 - x1),
                            height=float(y2 - y1),
                            detection_source="full_frame",
                            is_hand_landmark=False,
                            landmark_type="body_bbox"
                        )
                        candidates.append(obs)

        self.last_raw_candidates = list(candidates)

        return self.tracker.update(
            candidates=candidates,
            frame_index=frame_idx,
            timestamp_sec=timestamp_sec,
            frame_w=w,
            frame_h=h,
        )
