"""
Stumps Tracker: Continuously monitors near and far wickets across video frames.
Tracks wicket identity, landmark stability, confidence, occlusion, and camera drift.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from detection.stumps_detector import StumpsObservation


class StumpsTracker:
    """
    Tracks detected near and far wickets across frames to verify fixed-camera
    stability and continuous wicket visibility. Never alters calibrated coordinates.
    """

    def __init__(self, max_drift_threshold_px: float = 10.0):
        self.max_drift_px = float(max_drift_threshold_px)
        self.history: Dict[int, List[StumpsObservation]] = {}
        self.near_bases: List[Tuple[float, float]] = []
        self.far_bases: List[Tuple[float, float]] = []
        self.near_confs: List[float] = []
        self.far_confs: List[float] = []
        self.occluded_frames: int = 0
        self.max_frame_drift_px: float = 0.0
        self.drift_detected: bool = False
        self._ref_near_base: Optional[Tuple[float, float]] = None
        self._ref_far_base: Optional[Tuple[float, float]] = None

    def set_reference_landmarks(
        self,
        near_base: Optional[Tuple[float, float]],
        far_base: Optional[Tuple[float, float]],
    ):
        if near_base is not None:
            self._ref_near_base = tuple(near_base)
        if far_base is not None:
            self._ref_far_base = tuple(far_base)

    def update(self, frame_idx: int, stumps_cands: List[StumpsObservation]) -> Dict[str, Any]:
        if not stumps_cands:
            self.occluded_frames += 1
            return {"near_visible": False, "far_visible": False, "drift_px": 0.0}

        self.history[frame_idx] = list(stumps_cands)
        near_dets = [s for s in stumps_cands if s.stump_type == "near"]
        far_dets = [s for s in stumps_cands if s.stump_type == "far"]

        frame_drift = 0.0
        if near_dets:
            best_n = max(near_dets, key=lambda s: s.confidence)
            nb = ((best_n.bbox[0] + best_n.bbox[2]) / 2.0, best_n.bbox[3])
            self.near_bases.append(nb)
            self.near_confs.append(best_n.confidence)
            if self._ref_near_base is None:
                self._ref_near_base = nb
            else:
                d = float(np.hypot(nb[0] - self._ref_near_base[0], nb[1] - self._ref_near_base[1]))
                frame_drift = max(frame_drift, d)

        if far_dets:
            best_f = max(far_dets, key=lambda s: s.confidence)
            fb = ((best_f.bbox[0] + best_f.bbox[2]) / 2.0, best_f.bbox[3])
            self.far_bases.append(fb)
            self.far_confs.append(best_f.confidence)
            if self._ref_far_base is None:
                self._ref_far_base = fb
            else:
                d = float(np.hypot(fb[0] - self._ref_far_base[0], fb[1] - self._ref_far_base[1]))
                frame_drift = max(frame_drift, d)

        self.max_frame_drift_px = max(self.max_frame_drift_px, frame_drift)
        if frame_drift > self.max_drift_px:
            self.drift_detected = True

        return {
            "near_visible": len(near_dets) > 0,
            "far_visible": len(far_dets) > 0,
            "drift_px": round(frame_drift, 2),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "frames_checked": len(self.history) + self.occluded_frames,
            "frames_with_stumps": len(self.history),
            "occluded_or_missing_frames": self.occluded_frames,
            "near_detections": len(self.near_bases),
            "far_detections": len(self.far_bases),
            "near_mean_confidence": round(float(np.mean(self.near_confs)), 3) if self.near_confs else 0.0,
            "far_mean_confidence": round(float(np.mean(self.far_confs)), 3) if self.far_confs else 0.0,
            "max_stump_drift_px": round(self.max_frame_drift_px, 2),
            "drift_detected": self.drift_detected,
        }
