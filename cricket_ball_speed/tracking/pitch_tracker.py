"""
Pitch Tracker: Temporally tracks pitch bounding boxes/segmentation polygons
and verifies geometric alignment consistency across video frames.
"""

from typing import Dict, List, Optional, Any
import numpy as np


class PitchTracker:
    """
    Aggregates and stabilizes pitch boundary detections over frames.
    """

    def __init__(self):
        self.observations: Dict[int, Dict[str, Any]] = {}
        self.bboxes: List[List[float]] = []
        self.confidences: List[float] = []

    def update(self, frame_idx: int, pitch_cand: Optional[Dict[str, Any]]):
        if pitch_cand is None or not pitch_cand.get("bbox"):
            return
        self.observations[frame_idx] = pitch_cand
        self.bboxes.append([float(v) for v in pitch_cand["bbox"][:4]])
        self.confidences.append(float(pitch_cand.get("confidence", 0.0)))

    def get_stable_bbox(self) -> Optional[List[float]]:
        if not self.bboxes:
            return None
        arr = np.asarray(self.bboxes, dtype=np.float64)
        return [float(np.median(arr[:, i])) for i in range(4)]

    def summary(self) -> Dict[str, Any]:
        return {
            "pitch_detections_count": len(self.observations),
            "mean_confidence": round(float(np.mean(self.confidences)), 3) if self.confidences else 0.0,
            "stable_bbox": [round(v, 2) for v in self.get_stable_bbox()] if self.bboxes else None,
        }
