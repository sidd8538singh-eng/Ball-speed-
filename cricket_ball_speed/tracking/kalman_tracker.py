"""
Kalman Tracker: Production 2D Kalman tracker wrapper exposing velocity,
acceleration estimation, and covariance uncertainties for sports ball tracking.
"""

from typing import Tuple, Optional, Dict, Any
import numpy as np

from filtering.kalman_2d import Kalman2D


class KalmanTracker(Kalman2D):
    """
    Extends Kalman2D with tracked ID, acceleration tracking, and compact state snapshots.
    """

    def __init__(
        self,
        track_id: int,
        initial_u: float,
        initial_v: float,
        process_noise_std: float = 80.0,
        measurement_noise_std: float = 2.0,
        initial_velocity_std: float = 1000.0,
        initial_pos_std: float = 5.0,
    ):
        super().__init__(
            initial_u=initial_u,
            initial_v=initial_v,
            process_noise_std=process_noise_std,
            measurement_noise_std=measurement_noise_std,
            initial_velocity_std=initial_velocity_std,
            initial_pos_std=initial_pos_std,
        )
        self.track_id = int(track_id)
        self.prev_velocity: Tuple[float, float] = (0.0, 0.0)
        self.accel_u: float = 0.0
        self.accel_v: float = 0.0

    def update(self, u: float, v: float, confidence: float = 1.0) -> Tuple[np.ndarray, float]:
        prev_vu, prev_vv = float(self.x[2]), float(self.x[3])
        state, d_m = super().update(u, v, confidence=confidence)
        dt = max(1e-4, float(self.last_dt)) if self.last_dt > 0 else 1.0 / 60.0
        self.prev_velocity = (prev_vu, prev_vv)
        self.accel_u = float((state[2] - prev_vu) / dt)
        self.accel_v = float((state[3] - prev_vv) / dt)
        return state, d_m

    def snapshot(self) -> Dict[str, Any]:
        sig_p = self.get_position_uncertainty()
        sig_v = self.get_velocity_uncertainty()
        return {
            "track_id": self.track_id,
            "position": [round(float(self.x[0]), 2), round(float(self.x[1]), 2)],
            "velocity_px_s": [round(float(self.x[2]), 2), round(float(self.x[3]), 2)],
            "accel_px_s2": [round(self.accel_u, 2), round(self.accel_v, 2)],
            "pos_uncertainty_px": [round(float(sig_p[0]), 3), round(float(sig_p[1]), 3)],
            "vel_uncertainty_px_s": [round(float(sig_v[0]), 2), round(float(sig_v[1]), 2)],
        }
