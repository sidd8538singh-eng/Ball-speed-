"""
Bowling Trigger: FPS-independent event-triggered ball detection pipeline.

Orchestrates the full sequence:
  WAITING -> BOWLER_DETECTED -> ARM_RISING -> ARM_COCKING_CONFIRMED
  -> BALL_DETECTION_ACTIVE -> DETECTION_COMPLETED

Key design decisions:
- Pre-trigger rolling frame buffer sized dynamically from actual video FPS (0.2 seconds).
- Post-trigger window sized dynamically from actual video FPS (2.0 seconds).
- All frame indices and presentation timestamps preserved from source video.
- No hardcoded 60-FPS assumptions.
- For VFR video, uses actual presentation timestamps for both pre-trigger buffer and
  post-trigger window boundaries.
- Duplicate frame inference prevention via processed-frame-index set.
- Never silently drops frames during the active detection window.
- Stops bowler detection, pose estimation, arm-cocking detection, and ball detection
  immediately when the 2-second detection window finishes.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Any

import numpy as np

from .arm_cocking import ArmCockingDetector, ArmCockingEvent, ArmCockingState
from .bowler_pose import BowlerPoseEstimator, PoseObservation
from .bowler_detector import BowlerDetector, BowlerObservation
from .ball_detector import BallDetector
from ball_processing.ball_observations import BallObservation

logger = logging.getLogger("CricketBallSpeed.BowlingTrigger")


# ---------------------------------------------------------------------------
# Window Configuration
# ---------------------------------------------------------------------------

BALL_DETECTION_DURATION_SEC = 2.0
PRE_TRIGGER_DURATION_SEC = 0.2
BALL_DETECTION_STRIDE = 1


def compute_window_frames(actual_fps: float, duration_sec: float) -> int:
    """
    Computes the number of frames for a time window at the given FPS.
    For constant-frame-rate videos.
    """
    if actual_fps <= 0 or actual_fps != actual_fps:
        raise ValueError(f"Invalid FPS: {actual_fps}")
    return max(1, round(actual_fps * duration_sec))


# ---------------------------------------------------------------------------
# Buffered Frame
# ---------------------------------------------------------------------------

@dataclass
class BufferedFrame:
    """A single frame held in the pre-trigger rolling buffer."""
    frame_index: int
    timestamp_sec: float
    frame_bgr: np.ndarray


# ---------------------------------------------------------------------------
# Trigger Session
# ---------------------------------------------------------------------------

@dataclass
class TriggerSession:
    """
    Records the full state and diagnostics of one bowl delivery detection session.
    Each delivery has an independent detection session.
    """
    session_id: int
    bowling_arm: str
    trigger_frame_index: int
    trigger_timestamp_sec: float
    arm_cocking_event: Optional[ArmCockingEvent]
    actual_fps: float
    is_vfr: bool

    # Window frame counts (dynamic, based on actual_fps)
    pre_trigger_frames_target: int = 0
    post_trigger_frames_target: int = 0

    # Actual frames processed
    pre_trigger_frames_processed: int = 0
    post_trigger_frames_processed: int = 0

    # Detection results
    successful_detections: int = 0
    missed_detections: int = 0
    duplicate_detections_prevented: int = 0

    # Window timing
    detection_start_timestamp: float = -1.0
    detection_end_timestamp: float = -1.0
    is_complete: bool = False
    is_video_ended_early: bool = False

    # Processing performance metrics
    processing_start_wall_time: float = field(default_factory=time.perf_counter)
    processing_duration_sec: float = 0.0
    effective_inference_fps: float = 0.0

    # Ball observations collected during the window (ordered by frame_index)
    ball_observations: Dict[int, List[BallObservation]] = field(default_factory=dict)
    # Timestamps for EVERY processed frame in the window (including missed detections)
    frame_timestamps: Dict[int, float] = field(default_factory=dict)

    def total_frames_processed(self) -> int:
        return self.pre_trigger_frames_processed + self.post_trigger_frames_processed

    @property
    def arm_cocking_confirmed(self) -> bool:
        return self.arm_cocking_event is not None

    @property
    def bowling_arm_identified(self) -> bool:
        return self.bowling_arm in ("left", "right")

    @property
    def ball_detection_started(self) -> bool:
        return self.detection_start_timestamp >= 0.0 and self.post_trigger_frames_processed > 0

    @property
    def ball_detection_completed(self) -> bool:
        if not self.is_complete or self.is_video_ended_early:
            return False
        if not self.is_vfr:
            return self.post_trigger_frames_processed >= self.post_trigger_frames_target
        return self.post_trigger_frames_processed > 0

    def finalize_timing(self):
        elapsed = max(1e-6, time.perf_counter() - self.processing_start_wall_time)
        self.processing_duration_sec = elapsed
        self.effective_inference_fps = self.total_frames_processed() / elapsed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "bowling_arm": self.bowling_arm,
            "trigger_frame_index": self.trigger_frame_index,
            "trigger_timestamp_sec": round(self.trigger_timestamp_sec, 4),
            "actual_fps": round(self.actual_fps, 3),
            "is_vfr": self.is_vfr,
            "pre_trigger_frames_target": self.pre_trigger_frames_target,
            "post_trigger_frames_target": self.post_trigger_frames_target,
            "pre_trigger_frames_processed": self.pre_trigger_frames_processed,
            "post_trigger_frames_processed": self.post_trigger_frames_processed,
            "total_frames_processed": self.total_frames_processed(),
            "successful_detections": self.successful_detections,
            "missed_detections": self.missed_detections,
            "duplicate_detections_prevented": self.duplicate_detections_prevented,
            "is_complete": self.is_complete,
            "is_video_ended_early": self.is_video_ended_early,
            "arm_cocking_confirmed": self.arm_cocking_confirmed,
            "bowling_arm_identified": self.bowling_arm_identified,
            "ball_detection_started": self.ball_detection_started,
            "ball_detection_completed": self.ball_detection_completed,
            "detection_start_timestamp": round(self.detection_start_timestamp, 4),
            "detection_end_timestamp": round(self.detection_end_timestamp, 4),
            "processing_duration_sec": round(self.processing_duration_sec, 4),
            "effective_inference_fps": round(self.effective_inference_fps, 2),
            "ball_frames_with_detections": len([
                f for f, obs in self.ball_observations.items() if obs
            ]),
        }


# ---------------------------------------------------------------------------
# Main Trigger Controller
# ---------------------------------------------------------------------------

class BowlingTrigger:
    """
    FPS-independent event-triggered cricket ball detection controller.
    """

    def __init__(
        self,
        bowler_detector: BowlerDetector,
        pose_estimator: BowlerPoseEstimator,
        arm_cocking_detector: ArmCockingDetector,
        ball_detector: BallDetector,
        actual_fps: float,
        is_vfr: bool = False,
    ):
        if actual_fps <= 0 or actual_fps != actual_fps:
            raise ValueError(f"[TRIGGER] Invalid actual_fps={actual_fps}. Must be > 0.")

        self.bowler_detector = bowler_detector
        self.pose_estimator = pose_estimator
        self.arm_cocking_detector = arm_cocking_detector
        self.ball_detector = ball_detector
        self.actual_fps = float(actual_fps)
        self.is_vfr = bool(is_vfr)

        # Compute dynamic window sizes from source FPS
        self._pre_trigger_frames = compute_window_frames(self.actual_fps, PRE_TRIGGER_DURATION_SEC)
        self._post_trigger_frames = compute_window_frames(self.actual_fps, BALL_DETECTION_DURATION_SEC)

        logger.info(
            f"[TRIGGER] BowlingTrigger initialized: "
            f"FPS={self.actual_fps:.2f}, VFR={self.is_vfr}, "
            f"PreTriggerFrames={self._pre_trigger_frames} ({PRE_TRIGGER_DURATION_SEC}s), "
            f"PostTriggerFrames={self._post_trigger_frames} ({BALL_DETECTION_DURATION_SEC}s)"
        )

        # Rolling pre-trigger buffer (allow extra capacity in VFR mode; pruned by timestamp)
        buf_maxlen = max(self._pre_trigger_frames * 2, 120) if self.is_vfr else self._pre_trigger_frames
        self._pre_trigger_buffer: Deque[BufferedFrame] = deque(maxlen=buf_maxlen)

        # State
        self._state: ArmCockingState = ArmCockingState.WAITING
        self._active_session: Optional[TriggerSession] = None
        self._session_counter: int = 0
        self._processed_frame_indices: Set[int] = set()

        # Post-trigger counters
        self._post_trigger_frames_remaining: int = 0
        self._post_trigger_end_timestamp: float = -1.0

        # Last known bowler bbox for pose restriction
        self._last_bowler_bbox: Optional[List[float]] = None
        self._last_bowler_obs: Optional[BowlerObservation] = None

        # Collected observations across the session
        self.all_ball_observations: Dict[int, List[BallObservation]] = {}
        self.all_bowler_observations: Dict[int, BowlerObservation] = {}
        self.processed_frame_timestamps: Dict[int, float] = {}
        self.cached_ball_frames: Dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Properties & Reset
    # ------------------------------------------------------------------

    @property
    def state(self) -> ArmCockingState:
        return self._state

    @property
    def is_ball_detection_active(self) -> bool:
        return self._state == ArmCockingState.BALL_DETECTION_ACTIVE

    @property
    def is_detection_complete(self) -> bool:
        return self._state == ArmCockingState.DETECTION_COMPLETED

    @property
    def active_session(self) -> Optional[TriggerSession]:
        return self._active_session

    @property
    def pre_trigger_frames_target(self) -> int:
        return self._pre_trigger_frames

    @property
    def post_trigger_frames_target(self) -> int:
        return self._post_trigger_frames

    def reset_for_new_delivery(self):
        """Resets all state for an independent delivery detection session."""
        self._pre_trigger_buffer.clear()
        self._state = ArmCockingState.WAITING
        self._active_session = None
        self._processed_frame_indices.clear()
        self._post_trigger_frames_remaining = 0
        self._post_trigger_end_timestamp = -1.0
        self._last_bowler_bbox = None
        self._last_bowler_obs = None
        self.all_ball_observations.clear()
        self.all_bowler_observations.clear()
        self.processed_frame_timestamps.clear()
        self.cached_ball_frames.clear()
        if hasattr(self.bowler_detector, "reset_tracker"):
            self.bowler_detector.reset_tracker()
        if hasattr(self.pose_estimator, "reset"):
            self.pose_estimator.reset()
        self.arm_cocking_detector.reset()

    # ------------------------------------------------------------------
    # Main Frame Processing Entry Point
    # ------------------------------------------------------------------

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
        run_monitoring_inference: bool = True,
    ) -> Dict[str, Any]:
        """
        Processes a single source video frame through the event-triggered pipeline.

        Args:
            frame_bgr: Original BGR image at source resolution.
            frame_index: Original source video frame index (0-based).
            timestamp_sec: Original presentation timestamp in seconds.
            run_monitoring_inference: During pre-trigger monitoring, set False on
                throttled frames to buffer the frame without running redundant YOLO
                inference. Ignored once BALL_DETECTION_ACTIVE begins (every frame
                runs ball.pt).
        """
        result: Dict[str, Any] = {
            "state": self._state.name,
            "frame_index": frame_index,
            "timestamp_sec": timestamp_sec,
            "bowler_obs": None,
            "pose_obs": None,
            "arm_cocking_event": None,
            "ball_observations": [],
            "detection_active": False,
            "detection_complete": False,
        }

        if self._state in (
            ArmCockingState.WAITING,
            ArmCockingState.BOWLER_DETECTED,
            ArmCockingState.ARM_RISING,
        ):
            result = self._process_monitoring_frame(
                frame_bgr, frame_index, timestamp_sec, result,
                run_monitoring_inference=run_monitoring_inference,
            )

        elif self._state == ArmCockingState.BALL_DETECTION_ACTIVE:
            result = self._process_ball_detection_frame(frame_bgr, frame_index, timestamp_sec, result)

        elif self._state == ArmCockingState.DETECTION_COMPLETED:
            result["detection_complete"] = True

        elif self._state == ArmCockingState.ARM_COCKING_CONFIRMED:
            self._start_ball_detection_window(frame_index, timestamp_sec)
            result["arm_cocking_event"] = self.arm_cocking_detector.confirmed_event
            result = self._process_ball_detection_frame(frame_bgr, frame_index, timestamp_sec, result)

        result["state"] = self._state.name
        result["detection_active"] = self.is_ball_detection_active
        result["detection_complete"] = self.is_detection_complete
        return result

    # ------------------------------------------------------------------
    # Monitoring Phase (pre-trigger)
    # ------------------------------------------------------------------

    def _process_monitoring_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
        result: Dict[str, Any],
        run_monitoring_inference: bool = True,
    ) -> Dict[str, Any]:
        """Runs bowler detection, pose estimation, and arm-cocking monitoring."""
        h, w = frame_bgr.shape[:2]

        if not run_monitoring_inference:
            self._append_to_pre_trigger_buffer(frame_index, timestamp_sec, frame_bgr)
            return result

        # 1. Bowler detection & identity tracking
        bowler_obs: Optional[BowlerObservation] = None
        try:
            bowler_obs = self.bowler_detector.detect(frame_bgr, frame_index, timestamp_sec)
            if bowler_obs is not None:
                self._last_bowler_obs = bowler_obs
                self._last_bowler_bbox = bowler_obs.bbox
                self.all_bowler_observations[frame_index] = bowler_obs
                self.arm_cocking_detector.mark_bowler_detected(frame_index)
        except Exception as e:
            logger.debug(f"[BOWLER] Detection error at frame {frame_index}: {e}")

        result["bowler_obs"] = bowler_obs

        # 2. Pose estimation — restricted to confirmed/last bowler bbox
        pose_obs: Optional[PoseObservation] = None
        if self._last_bowler_bbox is not None and self.pose_estimator.is_available:
            try:
                pose_obs = self.pose_estimator.estimate(
                    frame_bgr=frame_bgr,
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    bowler_bbox=self._last_bowler_bbox,
                )
            except Exception as e:
                logger.debug(f"[POSE] Estimation error at frame {frame_index}: {e}")

        result["pose_obs"] = pose_obs

        # 3. Arm-cocking detection
        try:
            cocking_event = self.arm_cocking_detector.update(
                pose_obs=pose_obs,
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                frame_height=h,
            )
            if cocking_event is not None:
                # Confirmed on this frame: pre-trigger buffer holds strictly PRECEDING frames!
                result["arm_cocking_event"] = cocking_event
                self._state = ArmCockingState.ARM_COCKING_CONFIRMED
                self._start_ball_detection_window(frame_index, timestamp_sec)
                result = self._process_ball_detection_frame(frame_bgr, frame_index, timestamp_sec, result)
                return result
            else:
                det_state = self.arm_cocking_detector.current_state
                if det_state.value > self._state.value:
                    self._state = det_state
        except Exception as e:
            logger.warning(f"[ARM] Arm-cocking detector error at frame {frame_index}: {e}")

        # Not triggered on this frame -> buffer it as a pre-trigger candidate frame
        self._append_to_pre_trigger_buffer(frame_index, timestamp_sec, frame_bgr)
        return result

    def _append_to_pre_trigger_buffer(
        self, frame_index: int, timestamp_sec: float, frame_bgr: np.ndarray
    ):
        """Appends a frame to the rolling pre-trigger buffer, pruning stale VFR entries."""
        self._pre_trigger_buffer.append(
            BufferedFrame(frame_index=frame_index, timestamp_sec=timestamp_sec, frame_bgr=frame_bgr.copy())
        )
        if self.is_vfr:
            cutoff_ts = timestamp_sec - PRE_TRIGGER_DURATION_SEC - 1e-6
            while len(self._pre_trigger_buffer) > 1 and self._pre_trigger_buffer[0].timestamp_sec < cutoff_ts:
                self._pre_trigger_buffer.popleft()

    # ------------------------------------------------------------------
    # Ball Detection Window
    # ------------------------------------------------------------------

    def _start_ball_detection_window(self, trigger_frame_index: int, trigger_timestamp_sec: float):
        """Initializes the ball detection session and retrospectively processes pre-trigger buffer."""
        self._session_counter += 1
        cocking_event = self.arm_cocking_detector.confirmed_event

        session = TriggerSession(
            session_id=self._session_counter,
            bowling_arm=cocking_event.bowling_arm if cocking_event else "unknown",
            trigger_frame_index=trigger_frame_index,
            trigger_timestamp_sec=trigger_timestamp_sec,
            arm_cocking_event=cocking_event,
            actual_fps=self.actual_fps,
            is_vfr=self.is_vfr,
            pre_trigger_frames_target=self._pre_trigger_frames,
            post_trigger_frames_target=self._post_trigger_frames,
            detection_start_timestamp=trigger_timestamp_sec,
        )

        self._active_session = session
        self._state = ArmCockingState.BALL_DETECTION_ACTIVE
        self._post_trigger_frames_remaining = self._post_trigger_frames
        self._post_trigger_end_timestamp = trigger_timestamp_sec + BALL_DETECTION_DURATION_SEC

        logger.info(
            f"[TRIGGER] Ball detection activated: "
            f"trigger_frame={trigger_frame_index}, ts={trigger_timestamp_sec:.3f}s, "
            f"post_trigger_target={self._post_trigger_frames} frames, "
            f"pre_trigger_buffer={len(self._pre_trigger_buffer)} frames"
        )

        self._process_pre_trigger_buffer(session, trigger_timestamp_sec)
        self._pre_trigger_buffer.clear()

        logger.info(
            f"[BUFFER] Pre-trigger frames retained: {session.pre_trigger_frames_processed}"
        )

    def _run_ball_inference_safe(
        self, frame_bgr: np.ndarray, frame_index: int, timestamp_sec: float
    ) -> List[BallObservation]:
        """Runs ball.pt inference with GPU OOM protection."""
        try:
            return self.ball_detector.detect(frame_bgr, frame_index, timestamp_sec)
        except Exception as e:
            if "out of memory" in str(e).lower():
                logger.warning(f"[BALL] GPU memory error at frame {frame_index}; clearing CUDA cache and retrying.")
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    return self.ball_detector.detect(frame_bgr, frame_index, timestamp_sec)
                except Exception as retry_e:
                    logger.error(f"[BALL] Retry failed at frame {frame_index}: {retry_e}")
                    return []
            logger.warning(f"[BALL] Ball detection error at frame {frame_index}: {e}")
            return []

    def _process_pre_trigger_buffer(self, session: TriggerSession, trigger_timestamp_sec: float):
        """Retrospectively runs ball detection on buffered frames from the preceding 0.2 seconds."""
        cutoff_ts = trigger_timestamp_sec - PRE_TRIGGER_DURATION_SEC - 1e-6
        buffer_frames = list(self._pre_trigger_buffer)

        for buf_frame in buffer_frames:
            if self.is_vfr and buf_frame.timestamp_sec < cutoff_ts:
                continue

            if buf_frame.frame_index in self._processed_frame_indices:
                session.duplicate_detections_prevented += 1
                continue

            ball_obs_list = self._run_ball_inference_safe(
                buf_frame.frame_bgr, buf_frame.frame_index, buf_frame.timestamp_sec
            )
            self._processed_frame_indices.add(buf_frame.frame_index)
            session.pre_trigger_frames_processed += 1
            session.frame_timestamps[buf_frame.frame_index] = buf_frame.timestamp_sec
            self.processed_frame_timestamps[buf_frame.frame_index] = buf_frame.timestamp_sec

            if ball_obs_list:
                session.ball_observations[buf_frame.frame_index] = ball_obs_list
                self.all_ball_observations[buf_frame.frame_index] = ball_obs_list
                self.cached_ball_frames[buf_frame.frame_index] = buf_frame.frame_bgr
                session.successful_detections += len(ball_obs_list)
            else:
                session.ball_observations[buf_frame.frame_index] = []
                self.all_ball_observations[buf_frame.frame_index] = []
                session.missed_detections += 1

    def _process_ball_detection_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
        result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Runs ball detection on a single post-trigger frame."""
        if self._active_session is None:
            return result

        session = self._active_session

        if frame_index in self._processed_frame_indices:
            session.duplicate_detections_prevented += 1
            return result

        if self.is_vfr:
            within_window = timestamp_sec < (self._post_trigger_end_timestamp - 1e-6)
        else:
            within_window = self._post_trigger_frames_remaining > 0

        if not within_window:
            self._complete_detection_session(session, frame_index, timestamp_sec)
            return result

        logger.info(f"[BALL] Processing frame {frame_index}")
        ball_obs_list = self._run_ball_inference_safe(frame_bgr, frame_index, timestamp_sec)
        self._processed_frame_indices.add(frame_index)
        session.post_trigger_frames_processed += 1
        session.frame_timestamps[frame_index] = timestamp_sec
        self.processed_frame_timestamps[frame_index] = timestamp_sec

        if not self.is_vfr:
            self._post_trigger_frames_remaining -= 1

        if ball_obs_list:
            session.ball_observations[frame_index] = ball_obs_list
            self.all_ball_observations[frame_index] = ball_obs_list
            self.cached_ball_frames[frame_index] = frame_bgr
            session.successful_detections += len(ball_obs_list)
            result["ball_observations"] = ball_obs_list
        else:
            session.ball_observations[frame_index] = []
            self.all_ball_observations[frame_index] = []
            session.missed_detections += 1

        # Complete window if target reached (CFR)
        if not self.is_vfr and self._post_trigger_frames_remaining <= 0:
            self._complete_detection_session(session, frame_index, timestamp_sec)

        return result

    def _complete_detection_session(
        self, session: TriggerSession, frame_index: int, timestamp_sec: float
    ):
        """Finalizes the detection session and transitions to DETECTION_COMPLETED."""
        if session.is_complete:
            return
        session.is_complete = True
        session.detection_end_timestamp = timestamp_sec
        session.finalize_timing()
        self._state = ArmCockingState.DETECTION_COMPLETED

        logger.info(f"[TRIGGER] 2-second detection window completed at frame {frame_index}")
        logger.info("[DETECTION] Bowler detection stopped")
        logger.info("[DETECTION] Pose estimation stopped")
        logger.info("[DETECTION] Ball detection stopped")
        logger.info(
            f"[TRIGGER] Session {session.session_id} diagnostics: "
            f"arm={session.bowling_arm}, pre={session.pre_trigger_frames_processed}, "
            f"post={session.post_trigger_frames_processed}, "
            f"total={session.total_frames_processed()}, "
            f"detections={session.successful_detections}, "
            f"missed={session.missed_detections}, "
            f"duplicates_prevented={session.duplicate_detections_prevented}, "
            f"eff_fps={session.effective_inference_fps:.1f}"
        )
        logger.info("[PIPELINE] Starting ball tracking")
        logger.info("[PIPELINE] Starting trajectory reconstruction")
        logger.info("[PIPELINE] Starting speed estimation")

    def signal_video_ended(self, last_frame_index: int, last_timestamp_sec: float):
        """Called when source video ends before the 2-second detection window finishes."""
        if self._state == ArmCockingState.BALL_DETECTION_ACTIVE and self._active_session is not None:
            session = self._active_session
            session.is_video_ended_early = True
            session.is_complete = True
            session.detection_end_timestamp = last_timestamp_sec
            session.finalize_timing()
            self._state = ArmCockingState.DETECTION_COMPLETED
            logger.warning(
                f"[TRIGGER] Video ended before detection window completed. "
                f"Processed {session.post_trigger_frames_processed}/{session.post_trigger_frames_target} "
                f"post-trigger frames (+{session.pre_trigger_frames_processed} pre-trigger)."
            )

    # ------------------------------------------------------------------
    # Results and Diagnostics
    # ------------------------------------------------------------------

    def get_all_ball_observations_flat(self) -> List[BallObservation]:
        """Returns all collected ball observations as a flat list sorted by frame index."""
        all_obs: List[BallObservation] = []
        for frame_idx in sorted(self.all_ball_observations.keys()):
            all_obs.extend(self.all_ball_observations[frame_idx])
        return all_obs

    def get_diagnostics(self) -> Dict[str, Any]:
        """Returns complete diagnostic information about the trigger session."""
        diag: Dict[str, Any] = {
            "state": self._state.name,
            "actual_fps": round(self.actual_fps, 3),
            "is_vfr": self.is_vfr,
            "pre_trigger_frames_target": self._pre_trigger_frames,
            "post_trigger_frames_target": self._post_trigger_frames,
            "pre_trigger_duration_sec": PRE_TRIGGER_DURATION_SEC,
            "post_trigger_duration_sec": BALL_DETECTION_DURATION_SEC,
            "arm_cocking": self.arm_cocking_detector.get_diagnostics(),
            "total_ball_observations": sum(
                len(obs) for obs in self.all_ball_observations.values()
            ),
        }
        if self._active_session is not None:
            diag["session"] = self._active_session.to_dict()
        return diag
