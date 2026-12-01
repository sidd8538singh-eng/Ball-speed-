"""
Bowler Pose Estimator: Extracts COCO body keypoints for the detected bowler.

Uses a pretrained YOLO-Pose model to estimate shoulder, elbow, wrist, hip,
and head landmarks. Restricts keypoint extraction to the confirmed bowler
bounding box. Validates keypoint confidence and applies low-latency,
FPS-independent exponential temporal smoothing before passing data downstream.

COCO Keypoint Indices Used:
  0: Nose (plus 1-4 eyes/ears fallback for head landmark)
  5: Left Shoulder
  6: Right Shoulder
  7: Left Elbow
  8: Right Elbow
  9: Left Wrist
  10: Right Wrist
  11: Left Hip
  12: Right Hip
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Callable

import cv2
import numpy as np

logger = logging.getLogger("CricketBallSpeed.BowlerPose")

# COCO keypoint index constants
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12

# Human-readable labels
KEYPOINT_NAMES: Dict[int, str] = {
    NOSE: "nose",
    LEFT_EYE: "left_eye",
    RIGHT_EYE: "right_eye",
    LEFT_EAR: "left_ear",
    RIGHT_EAR: "right_ear",
    LEFT_SHOULDER: "left_shoulder",
    RIGHT_SHOULDER: "right_shoulder",
    LEFT_ELBOW: "left_elbow",
    RIGHT_ELBOW: "right_elbow",
    LEFT_WRIST: "left_wrist",
    RIGHT_WRIST: "right_wrist",
    LEFT_HIP: "left_hip",
    RIGHT_HIP: "right_hip",
}

# Default YOLO-Pose model for COCO 17-keypoint pose estimation
DEFAULT_POSE_MODEL = "yolov8n-pose.pt"

# Minimum keypoint visibility confidence
DEFAULT_POSE_CONFIDENCE_THRESHOLD = 0.60


@dataclass
class Keypoint:
    """Single body landmark with 2D coordinates and confidence."""
    name: str
    index: int
    x: float
    y: float
    confidence: float
    is_valid: bool = False  # True when confidence >= threshold
    raw_x: Optional[float] = None
    raw_y: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "index": self.index,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "confidence": round(self.confidence, 4),
            "is_valid": self.is_valid,
        }


@dataclass
class PoseObservation:
    """
    Full pose observation for the bowler in a single video frame.
    Contains validated and smoothed keypoints plus frame metadata.
    """
    frame_index: int
    timestamp_sec: float
    keypoints: Dict[int, Keypoint] = field(default_factory=dict)
    pose_confidence: float = 0.0             # Overall pose detection confidence
    person_bbox: Optional[List[float]] = None  # [x1, y1, x2, y2] of detected person
    is_valid: bool = False                   # True when sufficient keypoints are reliable

    @property
    def valid_keypoints(self) -> Dict[int, Keypoint]:
        return {k: v for k, v in self.keypoints.items() if v.is_valid}

    def get_kp(self, index: int) -> Optional[Keypoint]:
        kp = self.keypoints.get(index)
        return kp if (kp is not None and kp.is_valid) else None

    def get_xy(self, index: int) -> Optional[Tuple[float, float]]:
        kp = self.get_kp(index)
        return (kp.x, kp.y) if kp else None

    def get_head_xy(self) -> Optional[Tuple[float, float]]:
        """
        Returns head coordinates using nose first, falling back to valid eyes/ears
        midpoint if nose is occluded (common in side-on bowling views).
        """
        nose = self.get_xy(NOSE)
        if nose is not None:
            return nose
        head_pts = [
            pt for idx in (LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR)
            if (pt := self.get_xy(idx)) is not None
        ]
        if not head_pts:
            return None
        return (
            float(np.mean([p[0] for p in head_pts])),
            float(np.mean([p[1] for p in head_pts])),
        )

    def get_shoulder_midpoint(self) -> Optional[Tuple[float, float]]:
        ls = self.get_xy(LEFT_SHOULDER)
        rs = self.get_xy(RIGHT_SHOULDER)
        if ls and rs:
            return ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)
        return ls or rs

    def get_hip_midpoint(self) -> Optional[Tuple[float, float]]:
        lh = self.get_xy(LEFT_HIP)
        rh = self.get_xy(RIGHT_HIP)
        if lh and rh:
            return ((lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0)
        return lh or rh

    def get_torso_height_px(self, fallback_frame_height: float = 720.0) -> float:
        """
        Estimates the bowler's torso height in pixels (shoulder-to-hip distance)
        for resolution- and distance-invariant elevation normalization.
        Falls back to 35% of person_bbox height, then 25% of frame_height.
        """
        sh_mid = self.get_shoulder_midpoint()
        hip_mid = self.get_hip_midpoint()
        if sh_mid is not None and hip_mid is not None:
            dist = float(np.hypot(hip_mid[0] - sh_mid[0], hip_mid[1] - sh_mid[1]))
            if dist > 10.0:
                return dist
        if self.person_bbox is not None and len(self.person_bbox) == 4:
            bh = float(self.person_bbox[3] - self.person_bbox[1])
            if bh > 20.0:
                return bh * 0.35
        return max(40.0, float(fallback_frame_height) * 0.25)

    def has_arm_keypoints(self, side: str) -> bool:
        """Returns True if shoulder, elbow and wrist are all valid for the given side."""
        if side == "left":
            indices = [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST]
        else:
            indices = [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST]
        return all(self.get_kp(i) is not None for i in indices)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 4),
            "pose_confidence": round(self.pose_confidence, 4),
            "is_valid": self.is_valid,
            "person_bbox": [round(c, 2) for c in (self.person_bbox or [])],
            "keypoints": {str(k): v.to_dict() for k, v in self.keypoints.items()},
        }


class BowlerPoseEstimator:
    """
    Estimates the bowler's body pose using a pretrained YOLO-Pose model.

    Key design decisions:
    - Restricts keypoint extraction to the bowler bounding box region.
    - Validates keypoint confidence before returning landmarks.
    - Applies FPS-independent low-latency exponential smoothing (time constant tau).
    - Preserves original frame indices and timestamps.
    - Never conflates low-confidence landmarks with reliable ones.
    - Supports both real-model and mock/stub modes for testing.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_POSE_MODEL,
        confidence_threshold: float = DEFAULT_POSE_CONFIDENCE_THRESHOLD,
        device: str = "auto",
        smoothing_tau_sec: float = 0.025,
        mock_predictor: Optional[Callable] = None,
    ):
        self.model_path = model_path
        self.conf_threshold = confidence_threshold
        self.smoothing_tau_sec = max(0.0, float(smoothing_tau_sec))
        self.mock_predictor = mock_predictor
        self.device = self._resolve_device(device)
        self._model = None
        self._framework: str = "stub"

        # Temporal smoothing state: kp_idx -> (smoothed_x, smoothed_y, last_ts)
        self._smoothed_state: Dict[int, Tuple[float, float, float]] = {}

        self._load_model()

    def reset(self):
        """Resets temporal keypoint smoothing state for a new delivery session."""
        self._smoothed_state.clear()

    def _resolve_device(self, device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _load_model(self):
        """Loads the YOLO-Pose model. Falls back to stub mode if unavailable."""
        if self.mock_predictor is not None:
            self._framework = "mock"
            logger.info("BowlerPoseEstimator initialized with mock predictor.")
            return

        if not os.path.isfile(self.model_path):
            try:
                from ultralytics import YOLO
                logger.info(
                    f"Pose model not found at '{self.model_path}'. "
                    f"Attempting auto-download via ultralytics..."
                )
                self._model = YOLO(self.model_path)
                self._framework = "ultralytics"
                logger.info(f"[POSE] YOLO-Pose model loaded: {self.model_path}")
            except Exception as e:
                logger.warning(
                    f"Could not load pose model '{self.model_path}' ({e}). "
                    f"Running in stub mode — pose estimation disabled."
                )
                self._framework = "stub"
            return

        try:
            from ultralytics import YOLO
            self._model = YOLO(self.model_path)
            self._framework = "ultralytics"
            logger.info(f"[POSE] YOLO-Pose model loaded: {self.model_path}")
        except ImportError:
            logger.warning("ultralytics not installed. BowlerPoseEstimator in stub mode.")
            self._framework = "stub"
        except Exception as e:
            logger.warning(f"Failed to load pose model: {e}. Stub mode active.")
            self._framework = "stub"

    @property
    def is_available(self) -> bool:
        return self._framework in ("ultralytics", "mock")

    def estimate(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
        bowler_bbox: Optional[List[float]] = None,
    ) -> Optional[PoseObservation]:
        """
        Runs pose estimation on the frame, restricted to the bowler bounding box.
        """
        if self._framework == "stub":
            return None

        if self.mock_predictor is not None:
            obs = self._run_mock(frame_bgr, frame_index, timestamp_sec, bowler_bbox)
        else:
            obs = self._run_ultralytics(frame_bgr, frame_index, timestamp_sec, bowler_bbox)

        if obs is not None and self.smoothing_tau_sec > 0.0:
            self._apply_temporal_smoothing(obs)

        return obs

    def _apply_temporal_smoothing(self, obs: PoseObservation):
        """
        Applies FPS-independent exponential moving average smoothing to valid keypoints.
        alpha = 1 - exp(-dt / tau) preserves responsiveness at low FPS and suppresses
        high-frequency jitter at high FPS (120/240 FPS) without excessive lag.
        """
        ts = obs.timestamp_sec
        for idx, kp in obs.keypoints.items():
            if not kp.is_valid:
                continue
            kp.raw_x = kp.x
            kp.raw_y = kp.y
            prev = self._smoothed_state.get(idx)
            if prev is not None:
                px, py, prev_ts = prev
                dt = ts - prev_ts
                if 0.0 < dt <= 0.25:
                    alpha = 1.0 - math.exp(-dt / self.smoothing_tau_sec)
                    kp.x = alpha * kp.x + (1.0 - alpha) * px
                    kp.y = alpha * kp.y + (1.0 - alpha) * py
            self._smoothed_state[idx] = (kp.x, kp.y, ts)

    def _run_ultralytics(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
        bowler_bbox: Optional[List[float]],
    ) -> Optional[PoseObservation]:
        try:
            crop_img, crop_x, crop_y = self._extract_bowler_crop(
                frame_bgr, bowler_bbox, pad_ratio=0.15
            )

            results = self._model.predict(
                crop_img,
                conf=max(0.30, self.conf_threshold - 0.10),
                imgsz=1280,
                device=self.device if self.device != "auto" else None,
                verbose=False,
            )

            if not results or len(results) == 0:
                return None

            best_result = self._select_best_person(results[0], bowler_bbox, crop_x, crop_y)
            if best_result is None:
                return None

            kp_array, person_conf, person_box_crop = best_result
            keypoints = self._parse_keypoints(kp_array, crop_x, crop_y)
            if keypoints is None:
                return None

            if person_box_crop is not None:
                person_box_full = [
                    person_box_crop[0] + crop_x,
                    person_box_crop[1] + crop_y,
                    person_box_crop[2] + crop_x,
                    person_box_crop[3] + crop_y,
                ]
            else:
                person_box_full = bowler_bbox

            valid_count = sum(1 for kp in keypoints.values() if kp.is_valid)
            is_valid = valid_count >= 4

            return PoseObservation(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                keypoints=keypoints,
                pose_confidence=float(person_conf),
                person_bbox=person_box_full,
                is_valid=is_valid,
            )

        except Exception as e:
            if "out of memory" in str(e).lower():
                logger.warning(f"[POSE] GPU memory warning at frame {frame_index}: {e}")
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            else:
                logger.debug(f"[POSE] Pose estimation error at frame {frame_index}: {e}")
            return None

    def _extract_bowler_crop(
        self,
        frame_bgr: np.ndarray,
        bowler_bbox: Optional[List[float]],
        pad_ratio: float = 0.15,
    ) -> Tuple[np.ndarray, float, float]:
        """Crops the frame around the bowler bounding box with padding."""
        h, w = frame_bgr.shape[:2]
        if bowler_bbox is None:
            return frame_bgr, 0.0, 0.0

        x1, y1, x2, y2 = bowler_bbox
        bw = x2 - x1
        bh = y2 - y1
        pad_x = bw * pad_ratio
        pad_y = bh * pad_ratio

        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(w, int(x2 + pad_x))
        cy2 = min(h, int(y2 + pad_y))

        if cx2 <= cx1 or cy2 <= cy1:
            return frame_bgr, 0.0, 0.0

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        return crop, float(cx1), float(cy1)

    def _select_best_person(
        self,
        result: Any,
        bowler_bbox: Optional[List[float]],
        crop_x: float,
        crop_y: float,
    ) -> Optional[Tuple[np.ndarray, float, Optional[List[float]]]]:
        """Selects the person detection most consistent with the bowler bounding box."""
        if result.keypoints is None or result.boxes is None:
            return None

        kp_data = result.keypoints.data.cpu().numpy()
        boxes = result.boxes
        num_persons = kp_data.shape[0]

        if num_persons == 0:
            return None

        if num_persons == 1:
            conf = float(boxes.conf[0].item()) if boxes.conf is not None else 0.5
            box = boxes.xyxy[0].cpu().numpy().tolist() if boxes.xyxy is not None else None
            return kp_data[0], conf, box

        if bowler_bbox is not None:
            bx1, by1, bx2, by2 = bowler_bbox
            bcx = (bx1 + bx2) / 2.0 - crop_x
            bcy = (by1 + by2) / 2.0 - crop_y

            best_idx = 0
            best_dist = float("inf")
            for i in range(num_persons):
                if boxes.xyxy is not None:
                    bx = boxes.xyxy[i].cpu().numpy()
                    px_cx = (bx[0] + bx[2]) / 2.0
                    py_cx = (bx[1] + bx[3]) / 2.0
                    dist = (px_cx - bcx) ** 2 + (py_cx - bcy) ** 2
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = i
        else:
            confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.zeros(num_persons)
            best_idx = int(np.argmax(confs))

        conf = float(boxes.conf[best_idx].item()) if boxes.conf is not None else 0.5
        box = boxes.xyxy[best_idx].cpu().numpy().tolist() if boxes.xyxy is not None else None
        return kp_data[best_idx], conf, box

    def _parse_keypoints(
        self,
        kp_array: np.ndarray,
        crop_x: float,
        crop_y: float,
    ) -> Optional[Dict[int, Keypoint]]:
        """Parses raw COCO keypoint array [N, 3] into validated Keypoint objects."""
        if kp_array is None or kp_array.ndim < 2:
            return None

        num_kp = kp_array.shape[0]
        required_indices = [
            NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR,
            LEFT_SHOULDER, RIGHT_SHOULDER,
            LEFT_ELBOW, RIGHT_ELBOW,
            LEFT_WRIST, RIGHT_WRIST,
            LEFT_HIP, RIGHT_HIP,
        ]

        keypoints: Dict[int, Keypoint] = {}
        for idx in required_indices:
            if idx >= num_kp:
                continue
            x_crop, y_crop, conf = float(kp_array[idx, 0]), float(kp_array[idx, 1]), float(kp_array[idx, 2])
            x_full = x_crop + crop_x
            y_full = y_crop + crop_y
            is_valid = conf >= self.conf_threshold and x_full > 0 and y_full > 0
            keypoints[idx] = Keypoint(
                name=KEYPOINT_NAMES.get(idx, f"kp_{idx}"),
                index=idx,
                x=x_full,
                y=y_full,
                confidence=conf,
                is_valid=is_valid,
            )

        return keypoints if keypoints else None

    def _run_mock(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
        bowler_bbox: Optional[List[float]],
    ) -> Optional[PoseObservation]:
        """Mock predictor path for unit testing."""
        try:
            kp_data = self.mock_predictor(frame_bgr, frame_index)
            if kp_data is None:
                return None
            keypoints = {}
            for idx, (x, y, conf) in kp_data.items():
                keypoints[idx] = Keypoint(
                    name=KEYPOINT_NAMES.get(idx, f"kp_{idx}"),
                    index=idx,
                    x=float(x),
                    y=float(y),
                    confidence=float(conf),
                    is_valid=conf >= self.conf_threshold,
                )
            valid_count = sum(1 for kp in keypoints.values() if kp.is_valid)
            return PoseObservation(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                keypoints=keypoints,
                pose_confidence=0.9,
                person_bbox=bowler_bbox,
                is_valid=valid_count >= 4,
            )
        except Exception as e:
            logger.debug(f"[POSE] Mock predictor error at frame {frame_index}: {e}")
            return None


def compute_elbow_angle(
    shoulder_xy: Tuple[float, float],
    elbow_xy: Tuple[float, float],
    wrist_xy: Tuple[float, float],
) -> float:
    """
    Computes the elbow angle (in degrees) using the shoulder -> elbow -> wrist chain.
    Returns the angle at the elbow vertex. Range: 0-180 degrees.
    Returns -1.0 if computation fails.
    """
    try:
        s = np.array(shoulder_xy, dtype=float)
        e = np.array(elbow_xy, dtype=float)
        w = np.array(wrist_xy, dtype=float)

        v1 = s - e   # shoulder -> elbow
        v2 = w - e   # wrist -> elbow

        len1 = np.linalg.norm(v1)
        len2 = np.linalg.norm(v2)
        if len1 < 1e-6 or len2 < 1e-6:
            return -1.0

        cos_angle = np.clip(np.dot(v1, v2) / (len1 * len2), -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_angle)))
    except Exception:
        return -1.0
