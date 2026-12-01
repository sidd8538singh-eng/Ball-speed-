"""
Track Association: Associates ball candidates to active tracks via Euclidean pre-gating
and adaptive Mahalanobis gating, plus short-occlusion track reacquisition scoring.
"""

from typing import List, Optional, Tuple
import numpy as np

from ball_processing.ball_observations import BallObservation
from filtering.data_association import DataAssociator
from .kalman_tracker import KalmanTracker


class TrackAssociator(DataAssociator):
    """
    Wraps DataAssociator with motion-consistency scoring and reacquisition support
    after brief occlusions (e.g., ball passing behind bowler/batsman/stumps).
    """

    def __init__(
        self,
        mahalanobis_gate_threshold: float = 3.5,
        max_pixel_distance: float = 95.0,
        reacquire_distance_multiplier: float = 1.75,
    ):
        super().__init__(
            mahalanobis_gate_threshold=mahalanobis_gate_threshold,
            max_pixel_distance=max_pixel_distance,
        )
        self.reacquire_mult = float(reacquire_distance_multiplier)

    def try_reacquire(
        self,
        lost_u: float,
        lost_v: float,
        lost_vu: float,
        lost_vv: float,
        dt_lost: float,
        candidates: List[BallObservation],
    ) -> Optional[BallObservation]:
        """
        Attempts to reacquire a recently lost track using linear ballistic extrapolation
        over elapsed occlusion time dt_lost.
        """
        if not candidates or dt_lost <= 0.0:
            return None

        extrap_u = lost_u + lost_vu * dt_lost
        extrap_v = lost_v + lost_vv * dt_lost
        gate_px = self.max_dist_px * self.reacquire_mult * max(1.0, dt_lost * 60.0 * 0.35)

        best_cand: Optional[BallObservation] = None
        best_score = float("inf")
        vel_mag = float(np.hypot(lost_vu, lost_vv))

        for cand in candidates:
            dist = float(np.hypot(cand.center[0] - extrap_u, cand.center[1] - extrap_v))
            if dist > gate_px:
                continue
            # Require consistent forward direction when prior track had established velocity
            if vel_mag > 40.0:
                disp_u = cand.center[0] - lost_u
                disp_v = cand.center[1] - lost_v
                disp_mag = float(np.hypot(disp_u, disp_v))
                if disp_mag > 1.0:
                    cos_sim = (disp_u * lost_vu + disp_v * lost_vv) / (disp_mag * vel_mag)
                    if cos_sim < 0.25:
                        continue
            score = dist / max(0.2, cand.confidence)
            if score < best_score:
                best_score = score
                best_cand = cand

        return best_cand
