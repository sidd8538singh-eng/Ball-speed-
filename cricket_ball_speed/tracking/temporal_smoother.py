"""
Temporal Smoother: Post-hoc trajectory diagnostic smoother.
Strictly preserves raw detections and prediction flags; never overwrites
raw measurements or promotes predicted points into real observations.
"""

from typing import List, Dict, Any
import numpy as np

from filtering.prediction_manager import TrackStatePoint


class TemporalSmoother:
    """
    Computes diagnostic smoothed 2D positions over real track points without mutating raw evidence.
    """

    @staticmethod
    def smooth_track(points: List[TrackStatePoint], window_size: int = 3) -> List[Dict[str, Any]]:
        if not points:
            return []
        w = max(1, int(window_size))
        if w % 2 == 0:
            w += 1
        half = w // 2
        n = len(points)
        smoothed: List[Dict[str, Any]] = []

        for i, pt in enumerate(points):
            lo = max(0, i - half)
            hi = min(n, i + half + 1)
            real_win = [p for p in points[lo:hi] if p.is_real_detection]
            if real_win and pt.is_real_detection:
                weights = np.array([max(0.1, p.confidence) for p in real_win], dtype=np.float64)
                us = np.array([p.u for p in real_win], dtype=np.float64)
                vs = np.array([p.v for p in real_win], dtype=np.float64)
                su = float(np.sum(us * weights) / np.sum(weights))
                sv = float(np.sum(vs * weights) / np.sum(weights))
            else:
                su, sv = float(pt.u), float(pt.v)

            smoothed.append({
                "frame_index": pt.frame_index,
                "timestamp_sec": pt.timestamp_sec,
                "u_smoothed": round(su, 2),
                "v_smoothed": round(sv, 2),
                "is_real_detection": pt.is_real_detection,
            })
        return smoothed
