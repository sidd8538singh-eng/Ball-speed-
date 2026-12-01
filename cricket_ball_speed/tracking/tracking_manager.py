"""
Tracking Manager: Unified frame-by-frame coordinator for BallTracker,
StumpsTracker, and PitchTracker with full per-frame audit classifications.
"""

from typing import Dict, List, Optional, Tuple, Any

from ball_processing.ball_observations import BallObservation
from detection.stumps_detector import StumpsObservation
from .ball_tracker import BallTracker
from .stumps_tracker import StumpsTracker
from .pitch_tracker import PitchTracker


class TrackingManager:
    """
    Coordinates ball, stump, and pitch temporal tracking across every video frame.
    """

    def __init__(
        self,
        max_consecutive_predictions: int = 3,
        max_reacquire_frames: int = 6,
        max_pixel_distance: float = 95.0,
        max_stump_drift_px: float = 10.0,
    ):
        self.ball_tracker = BallTracker(
            max_consecutive_predictions=max_consecutive_predictions,
            max_reacquire_frames=max_reacquire_frames,
            max_pixel_distance=max_pixel_distance,
        )
        self.stumps_tracker = StumpsTracker(max_drift_threshold_px=max_stump_drift_px)
        self.pitch_tracker = PitchTracker()
        self.frame_records: List[Dict[str, Any]] = []

    def step_frame(
        self,
        frame_idx: int,
        timestamp_sec: float,
        raw_balls: List[BallObservation],
        refined_balls: List[BallObservation],
        accepted_balls: List[BallObservation],
        rejected_outliers: List[BallObservation],
        stumps_cands: Optional[List[StumpsObservation]] = None,
        pitch_cand: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.ball_tracker.record_raw_and_refined(frame_idx, raw_balls, refined_balls)
        track_pt, frame_status = self.ball_tracker.update_frame(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            accepted_cands=accepted_balls,
            rejected_outlier_cands=rejected_outliers,
        )

        stumps_info = (
            self.stumps_tracker.update(frame_idx, stumps_cands)
            if stumps_cands is not None
            else {"near_visible": False, "far_visible": False, "drift_px": 0.0}
        )
        if pitch_cand is not None:
            self.pitch_tracker.update(frame_idx, pitch_cand)

        rec = {
            "frame_index": frame_idx,
            "timestamp_sec": round(float(timestamp_sec), 5),
            "frame_status": frame_status,
            "observation_status": self.ball_tracker.frame_observation_statuses.get(frame_idx, "NO_DETECTION"),
            "track_id": self.ball_tracker.track_id if track_pt is not None else None,
            "is_real_detection": bool(track_pt.is_real_detection) if track_pt is not None else False,
            "raw_candidates_count": len(raw_balls),
            "refined_center": (
                [round(float(track_pt.observation.center[0]), 2), round(float(track_pt.observation.center[1]), 2)]
                if (track_pt is not None and track_pt.observation is not None)
                else None
            ),
            "tracked_center": (
                [round(float(track_pt.u), 2), round(float(track_pt.v), 2)]
                if track_pt is not None
                else None
            ),
            "confidence": round(float(track_pt.confidence), 4) if track_pt is not None else None,
            "rejection_reason": (
                rejected_outliers[0].rejection_reason
                if (track_pt is None and rejected_outliers)
                else None
            ),
            "stumps_status": stumps_info,
        }
        self.frame_records.append(rec)
        return rec
