"""
Bowler Analysis: Legacy helper retained for release unit test compatibility.
Note: End-to-end delivery speed pipeline does not depend on bowler detection.
"""

from typing import List, Tuple
from detection.bowler_detector import BowlerObservation


class BowlerAnalyzer:
    """
    Tracks bowler progression down the pitch.
    """

    def __init__(self):
        self.history: List[BowlerObservation] = []

    def add_observation(self, obs: BowlerObservation):
        """Adds a bowler observation to history."""
        self.history.append(obs)

    def find_delivery_window(self) -> Tuple[int, int]:
        """
        Returns (start_frame_idx, end_frame_idx) where bowling release occurs.
        """
        if not self.history:
            return 0, 999999

        sorted_obs = sorted(self.history, key=lambda o: o.frame_index)
        areas = [(obs.width * obs.height, obs.frame_index) for obs in sorted_obs]
        max_area_obs = max(areas, key=lambda a: a[0])
        max_area_frame = max_area_obs[1]

        start_frame = max(0, max_area_frame - 15)
        end_frame = max_area_frame + 25
        return start_frame, end_frame

    def get_runup_velocity_px_s(self) -> float:
        """Estimates forward run-up velocity of the bowler in pixels per second."""
        if len(self.history) < 3:
            return 0.0

        sorted_obs = sorted(self.history, key=lambda o: o.frame_index)
        first_obs = sorted_obs[0]
        last_obs = sorted_obs[-1]
        dt = last_obs.timestamp_sec - first_obs.timestamp_sec
        if dt < 1e-4:
            return 0.0

        dy = last_obs.center[1] - first_obs.center[1]
        return float(abs(dy) / dt)
