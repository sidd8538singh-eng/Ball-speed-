"""
Ball Tracker: High-priority single-ball track manager with occlusion handling,
short-gap reacquisition, status provenance, and strict real-vs-predicted separation.
"""

from typing import List, Optional, Dict, Any, Tuple
import logging
import numpy as np

from ball_processing.ball_observations import BallObservation
from filtering.prediction_manager import PredictionManager, TrackStatePoint
from .kalman_tracker import KalmanTracker
from .track_association import TrackAssociator
from .temporal_smoother import TemporalSmoother

logger = logging.getLogger("CricketBallSpeed.BallTracker")

OBS_STATUS_DETECTED = "DETECTED"
OBS_STATUS_REFINED = "REFINED"
OBS_STATUS_FILTERED = "FILTERED"
OBS_STATUS_PREDICTED = "PREDICTED"
OBS_STATUS_REJECTED = "REJECTED"
OBS_STATUS_LOST = "LOST"
OBS_STATUS_REACQUIRED = "REACQUIRED"


class BallTracker:
    """
    Maintains a consistent cricket ball track using PredictionManager + reacquisition
    across brief occlusions while preserving separate stores for every lifecycle stage.
    """

    def __init__(
        self,
        max_consecutive_predictions: int = 3,
        max_reacquire_frames: int = 6,
        min_hits_to_confirm: int = 3,
        process_noise_std: float = 80.0,
        measurement_noise_std: float = 2.0,
        mahalanobis_gate_threshold: float = 3.5,
        max_pixel_distance: float = 95.0,
    ):
        self.pred_mgr = PredictionManager(
            max_consecutive_predictions=max_consecutive_predictions,
            min_hits_to_confirm=min_hits_to_confirm,
            process_noise_std=process_noise_std,
            measurement_noise_std=measurement_noise_std,
            mahalanobis_gate_threshold=mahalanobis_gate_threshold,
            max_pixel_distance=max_pixel_distance,
        )
        self.associator = TrackAssociator(
            mahalanobis_gate_threshold=mahalanobis_gate_threshold,
            max_pixel_distance=max_pixel_distance,
        )
        self.max_reacquire_frames = max(1, int(max_reacquire_frames))

        self.track_id: int = 1
        self.reacquired_count: int = 0
        self._last_lost_state: Optional[Dict[str, Any]] = None

        # Explicit separated stores
        self.raw_detections: Dict[int, List[BallObservation]] = {}
        self.refined_detections: Dict[int, List[BallObservation]] = {}
        self.accepted_observations: Dict[int, BallObservation] = {}
        self.filtered_states: Dict[int, TrackStatePoint] = {}
        self.predicted_states: Dict[int, TrackStatePoint] = {}
        self.rejected_observations: Dict[int, List[BallObservation]] = {}
        self.frame_observation_statuses: Dict[int, str] = {}

    @property
    def last_accepted_observation(self) -> Optional[BallObservation]:
        return self.pred_mgr.last_accepted_observation

    def record_raw_and_refined(
        self,
        frame_idx: int,
        raw_cands: List[BallObservation],
        refined_cands: List[BallObservation],
    ):
        self.raw_detections[frame_idx] = list(raw_cands)
        self.refined_detections[frame_idx] = list(refined_cands)

    def update_frame(
        self,
        frame_idx: int,
        timestamp_sec: float,
        accepted_cands: List[BallObservation],
        rejected_outlier_cands: Optional[List[BallObservation]] = None,
    ) -> Tuple[Optional[TrackStatePoint], str]:
        """
        Steps ball tracking for one frame and returns (track_state, frame_status).
        Handles occlusion coasting and post-occlusion reacquisition without merging
        predicted positions into real detections.
        """
        was_inactive = not self.pred_mgr.is_active
        was_missing = self.pred_mgr.consecutive_misses > 0

        # If track recently terminated due to occlusion, attempt kinematic reacquisition
        if was_inactive and self._last_lost_state is not None and accepted_cands:
            gap_frames = frame_idx - int(self._last_lost_state["frame_index"])
            dt_lost = timestamp_sec - float(self._last_lost_state["timestamp_sec"])
            if 1 <= gap_frames <= self.max_reacquire_frames and dt_lost > 0.0:
                reacq = self.associator.try_reacquire(
                    lost_u=self._last_lost_state["u"],
                    lost_v=self._last_lost_state["v"],
                    lost_vu=self._last_lost_state["vu"],
                    lost_vv=self._last_lost_state["vv"],
                    dt_lost=dt_lost,
                    candidates=accepted_cands,
                )
                if reacq is not None:
                    # Re-seed active Kalman tracker carrying prior velocity before update
                    self.pred_mgr.kalman = KalmanTracker(
                        track_id=self.track_id,
                        initial_u=self._last_lost_state["u"],
                        initial_v=self._last_lost_state["v"],
                        process_noise_std=self.pred_mgr.q_std,
                        measurement_noise_std=self.pred_mgr.r_std,
                    )
                    self.pred_mgr.kalman.x[2] = self._last_lost_state["vu"]
                    self.pred_mgr.kalman.x[3] = self._last_lost_state["vv"]
                    self.pred_mgr.kalman.predict(dt_lost)
                    self.pred_mgr.is_active = True
                    self.pred_mgr.consecutive_misses = 0
                    self.pred_mgr._last_timestamp = float(self._last_lost_state["timestamp_sec"])
                    self.reacquired_count += 1
                    self._last_lost_state = None
                    was_missing = True

        pt = self.pred_mgr.step(frame_idx, timestamp_sec, accepted_cands)

        rej_all = list(rejected_outlier_cands or [])
        rej_all.extend(self.pred_mgr.rejected_observations_history.get(frame_idx, []))
        if rej_all:
            self.rejected_observations[frame_idx] = rej_all

        # Update state caches and emit unambiguous per-frame observation status
        if pt is not None and pt.is_real_detection:
            self.filtered_states[frame_idx] = pt
            if pt.observation is not None:
                self.accepted_observations[frame_idx] = pt.observation
            self._last_lost_state = {
                "frame_index": frame_idx,
                "timestamp_sec": timestamp_sec,
                "u": pt.u,
                "v": pt.v,
                "vu": pt.velocity_u,
                "vv": pt.velocity_v,
            }
            if was_missing:
                status = OBS_STATUS_REACQUIRED
                frame_cls = "BALL_REACQUIRED"
            else:
                status = OBS_STATUS_FILTERED
                frame_cls = "BALL_TRACKED" if len(self.accepted_observations) > 1 else "BALL_DETECTED"
            pt.extra["obs_status"] = status
            pt.extra["track_id"] = self.track_id
            self.frame_observation_statuses[frame_idx] = status
            return pt, frame_cls

        if pt is not None and not pt.is_real_detection:
            self.predicted_states[frame_idx] = pt
            pt.extra["obs_status"] = OBS_STATUS_PREDICTED
            pt.extra["track_id"] = self.track_id
            self.frame_observation_statuses[frame_idx] = OBS_STATUS_PREDICTED
            return pt, "BALL_PREDICTED"

        # No active point this frame
        if not self.pred_mgr.is_active and self._last_lost_state is not None:
            gap = frame_idx - int(self._last_lost_state["frame_index"])
            if gap == self.pred_mgr.max_pred_gap + 1:
                self.frame_observation_statuses[frame_idx] = OBS_STATUS_LOST
                return None, "BALL_OCCLUDED"

        if rej_all:
            self.frame_observation_statuses[frame_idx] = OBS_STATUS_REJECTED
            return None, "INVALID_OBSERVATION"

        self.frame_observation_statuses[frame_idx] = "NO_DETECTION"
        return None, "NO_BALL_DETECTION"

    def get_primary_real_detected_points(self) -> List[TrackStatePoint]:
        return self.pred_mgr.get_primary_real_detected_points()

    def get_real_detected_points(self) -> List[TrackStatePoint]:
        return self.pred_mgr.get_real_detected_points()

    def get_all_points(self) -> List[TrackStatePoint]:
        return self.pred_mgr.get_all_points()

    def get_smoothed_diagnostic_points(self) -> List[Dict[str, Any]]:
        return TemporalSmoother.smooth_track(self.pred_mgr.get_all_points())
