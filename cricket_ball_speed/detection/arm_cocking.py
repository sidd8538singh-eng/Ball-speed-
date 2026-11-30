"""
Arm Cocking Detector: FPS-independent temporal state machine for detecting the bowling arm-cocking phase.

Arm cocking is the dynamic phase where the bowler raises and flexes the bowling arm
in preparation for release. It is NOT a simple static elbow angle threshold.

The detector:
1. Evaluates both left and right arms independently over consecutive frames.
2. Uses temporal evidence (timestamps, relative elevation, trajectory, flexion) to identify
   the bowling arm without hardcoding left or right.
3. Normalizes arm elevation relative to the bowler's shoulder, head, and torso height
   (preventing false triggers from walking, running, jumping, fielding, or static poses).
4. Confirms arm cocking only after consecutive reliable observations over an FPS-aware window.
5. Generates ARM_COCKING_CONFIRMED event when confirmed, or records a clear failure reason.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Deque, Dict, List, Optional, Tuple, Any

import numpy as np

from .bowler_pose import (
    PoseObservation,
    compute_elbow_angle,
    LEFT_SHOULDER, RIGHT_SHOULDER,
    LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST, RIGHT_WRIST,
)

logger = logging.getLogger("CricketBallSpeed.ArmCocking")


# ---------------------------------------------------------------------------
# State Machine States
# ---------------------------------------------------------------------------

class ArmCockingState(Enum):
    WAITING = auto()
    BOWLER_DETECTED = auto()
    ARM_RISING = auto()
    ARM_COCKING_CONFIRMED = auto()
    BALL_DETECTION_ACTIVE = auto()
    DETECTION_COMPLETED = auto()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ArmCockingConfig:
    """
    Configurable thresholds for FPS-independent arm-cocking detection.

    Initial values can be tuned against real cricket video datasets.
    """
    # Keypoint confidence threshold
    pose_confidence_threshold: float = 0.60

    # Initial configurable elbow angle range (shoulder -> elbow -> wrist) in degrees
    min_elbow_angle: float = 60.0
    max_elbow_angle: float = 120.0

    # Wrist elevation relative to shoulder, normalized by torso height:
    # (shoulder_y - wrist_y) / torso_height >= ratio.
    # Positive means wrist is above shoulder; -0.05 allows slightly below shoulder on entry.
    min_wrist_above_shoulder_ratio: float = -0.05

    # Minimum elbow elevation relative to shoulder (normalized by torso height)
    min_elbow_above_shoulder_ratio: float = -0.45

    # Minimum wrist position above bottom of frame (fraction of frame height)
    min_wrist_elevation_norm: float = 0.10

    # Arm rising speed threshold relative to shoulder (torso_heights per second & px/sec)
    min_arm_rise_rate_torso_per_sec: float = 0.12
    min_arm_rise_rate_px_per_sec: float = 18.0

    # Minimum relative wrist rise over the cocking window (pixels & torso ratio)
    min_relative_rise_px: float = 4.0
    min_relative_rise_torso: float = 0.03

    # Minimum elbow angle change (degrees) across the window to distinguish dynamic cocking
    min_elbow_angle_change: float = 2.0

    # Temporal confirmation requirements (both frame count AND time duration checked)
    arm_cocking_confirmation_frames: int = 3
    min_confirmation_duration_sec: float = 0.025

    # Bowling arm identification temporal requirements
    bowling_arm_identification_frames: int = 3
    min_arm_identification_duration_sec: float = 0.025
    min_bowling_arm_confidence: float = 0.60

    # Maximum time gap between consecutive valid arm-cocking observations (seconds)
    max_gap_between_valid_frames_sec: float = 0.35

    # Suppress re-triggering for this duration after a confirmed trigger (seconds)
    re_trigger_suppress_sec: float = 5.0


# ---------------------------------------------------------------------------
# Per-arm State
# ---------------------------------------------------------------------------

@dataclass
class ArmState:
    """Tracks temporal pose and kinematic observations for one arm (left or right)."""
    side: str
    # (x, y, timestamp_sec)
    wrist_positions: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=60)
    )
    # (angle_deg, timestamp_sec)
    elbow_angles: Deque[Tuple[float, float]] = field(
        default_factory=lambda: deque(maxlen=60)
    )
    shoulder_positions: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=60)
    )
    # (rel_y_px, rel_y_torso, timestamp_sec) where rel_y = shoulder_y - wrist_y (upward positive)
    wrist_rel_shoulder_hist: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=60)
    )
    # (head_y - wrist_y) / torso_h when head visible
    wrist_rel_head_hist: Deque[Tuple[float, float]] = field(
        default_factory=lambda: deque(maxlen=60)
    )
    # Shoulder-to-wrist distance normalized by torso height
    shoulder_wrist_dist_hist: Deque[Tuple[float, float]] = field(
        default_factory=lambda: deque(maxlen=60)
    )

    consecutive_valid_frames: int = 0
    total_candidate_frames: int = 0
    bowling_arm_score: float = 0.0
    last_valid_timestamp: float = -1.0
    cocking_start_ts: float = -1.0
    first_observation_ts: float = -1.0
    candidate_logged: bool = False

    def reset_consecutive(self):
        self.consecutive_valid_frames = 0
        self.cocking_start_ts = -1.0


@dataclass
class ArmCockingEvent:
    """Encapsulates the confirmed arm-cocking trigger event."""
    bowling_arm: str                # "left" or "right"
    trigger_frame_index: int
    trigger_timestamp_sec: float
    elbow_angle_deg: float
    wrist_xy: Tuple[float, float]
    shoulder_xy: Tuple[float, float]
    pose_confidence: float
    arm_confidence: float
    confirmation_frames: int
    wrist_above_shoulder_px: float = 0.0
    wrist_above_head_px: Optional[float] = None
    shoulder_wrist_dist_px: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bowling_arm": self.bowling_arm,
            "trigger_frame_index": self.trigger_frame_index,
            "trigger_timestamp_sec": round(self.trigger_timestamp_sec, 4),
            "elbow_angle_deg": round(self.elbow_angle_deg, 2),
            "wrist_xy": [round(c, 2) for c in self.wrist_xy],
            "shoulder_xy": [round(c, 2) for c in self.shoulder_xy],
            "pose_confidence": round(self.pose_confidence, 4),
            "arm_confidence": round(self.arm_confidence, 4),
            "confirmation_frames": self.confirmation_frames,
            "wrist_above_shoulder_px": round(self.wrist_above_shoulder_px, 2),
            "wrist_above_head_px": round(self.wrist_above_head_px, 2) if self.wrist_above_head_px is not None else None,
            "shoulder_wrist_dist_px": round(self.shoulder_wrist_dist_px, 2),
        }


# ---------------------------------------------------------------------------
# Main Detector
# ---------------------------------------------------------------------------

class ArmCockingDetector:
    """
    FPS-independent temporal state machine that detects the bowling arm-cocking phase.
    """

    def __init__(self, config: Optional[ArmCockingConfig] = None):
        self.config = config or ArmCockingConfig()
        self.state: ArmCockingState = ArmCockingState.WAITING
        self._left_arm = ArmState(side="left")
        self._right_arm = ArmState(side="right")
        self._bowling_arm: Optional[str] = None
        self._confirmed_event: Optional[ArmCockingEvent] = None
        self._last_trigger_ts: float = -999.0
        self._frame_count: int = 0
        self._bowler_seen_ever: bool = False
        self._ambiguous_arm_detected: bool = False

    @property
    def current_state(self) -> ArmCockingState:
        return self.state

    @property
    def bowling_arm(self) -> Optional[str]:
        return self._bowling_arm

    @property
    def confirmed_event(self) -> Optional[ArmCockingEvent]:
        return self._confirmed_event

    def get_failure_reason(self) -> str:
        """Returns a specific human-readable failure reason when not confirmed."""
        if not self._bowler_seen_ever and self.state == ArmCockingState.WAITING:
            return "Arm cocking not detected or confirmed."
        if self._ambiguous_arm_detected and self._bowling_arm is None:
            return "Bowling arm could not be identified."
        return "Arm cocking not detected or confirmed."

    def reset(self):
        """Resets the state machine for a new independent delivery session."""
        self.state = ArmCockingState.WAITING
        self._left_arm = ArmState(side="left")
        self._right_arm = ArmState(side="right")
        self._bowling_arm = None
        self._confirmed_event = None
        self._last_trigger_ts = -999.0
        self._frame_count = 0
        self._bowler_seen_ever = False
        self._ambiguous_arm_detected = False
        logger.debug("[ARM] ArmCockingDetector reset.")

    def mark_bowler_detected(self, frame_index: int):
        """Allows external bowler detector to advance WAITING -> BOWLER_DETECTED."""
        self._bowler_seen_ever = True
        if self.state == ArmCockingState.WAITING:
            self.state = ArmCockingState.BOWLER_DETECTED
            logger.info(f"[BOWLER] Bowler detected at frame {frame_index}")

    def update(
        self,
        pose_obs: Optional[PoseObservation],
        frame_index: int,
        timestamp_sec: float,
        frame_height: int = 720,
    ) -> Optional[ArmCockingEvent]:
        """
        Processes one pose observation and advances the temporal state machine.
        """
        self._frame_count += 1

        if self.state in (
            ArmCockingState.ARM_COCKING_CONFIRMED,
            ArmCockingState.BALL_DETECTION_ACTIVE,
            ArmCockingState.DETECTION_COMPLETED,
        ):
            return self._confirmed_event

        if (timestamp_sec - self._last_trigger_ts) < self.config.re_trigger_suppress_sec:
            return None

        if pose_obs is None or not pose_obs.is_valid:
            self._handle_pose_failure(frame_index, timestamp_sec)
            return None

        self._bowler_seen_ever = True
        if self.state == ArmCockingState.WAITING:
            self.state = ArmCockingState.BOWLER_DETECTED
            logger.info(f"[BOWLER] Bowler detected at frame {frame_index}")

        logger.debug(f"[POSE] Pose landmarks extracted at frame {frame_index}")

        torso_h = pose_obs.get_torso_height_px(fallback_frame_height=float(frame_height))

        # Evaluate both arms independently
        self._evaluate_arm("left", pose_obs, frame_index, timestamp_sec, frame_height, torso_h)
        self._evaluate_arm("right", pose_obs, frame_index, timestamp_sec, frame_height, torso_h)

        # Identify the bowling arm from accumulated temporal evidence
        if self._bowling_arm is None:
            self._identify_bowling_arm(frame_index, timestamp_sec)

        # Check for arm rising state
        if self.state == ArmCockingState.BOWLER_DETECTED:
            sides_to_check = [self._bowling_arm] if self._bowling_arm else ["right", "left"]
            if any(self._is_arm_rising(s) for s in sides_to_check):
                self.state = ArmCockingState.ARM_RISING
                logger.info(f"[ARM] Arm rising detected at frame {frame_index}")

        # Check for arm-cocking confirmation
        if self.state in (ArmCockingState.BOWLER_DETECTED, ArmCockingState.ARM_RISING):
            event = self._check_arm_cocking_confirmed(pose_obs, frame_index, timestamp_sec, torso_h)
            if event is not None:
                self.state = ArmCockingState.ARM_COCKING_CONFIRMED
                self._confirmed_event = event
                self._last_trigger_ts = timestamp_sec
                logger.info(
                    f"[ARM] Arm cocking confirmed! Bowling arm: {event.bowling_arm}, "
                    f"Frame: {frame_index}, Elbow angle: {event.elbow_angle_deg:.1f} deg"
                )
                logger.info(f"[TRIGGER] Ball detection activated at frame {frame_index}")
                return event

        return None

    # ------------------------------------------------------------------
    # Internal Evaluation
    # ------------------------------------------------------------------

    def _evaluate_arm(
        self,
        side: str,
        pose_obs: PoseObservation,
        frame_index: int,
        timestamp_sec: float,
        frame_height: int,
        torso_h: float,
    ):
        """Evaluates one arm and updates its temporal ArmState."""
        arm_state = self._left_arm if side == "left" else self._right_arm

        if not pose_obs.has_arm_keypoints(side):
            self._decay_on_miss(arm_state, timestamp_sec)
            return

        sh_idx = LEFT_SHOULDER if side == "left" else RIGHT_SHOULDER
        el_idx = LEFT_ELBOW if side == "left" else RIGHT_ELBOW
        wr_idx = LEFT_WRIST if side == "left" else RIGHT_WRIST

        sh_xy = pose_obs.get_xy(sh_idx)
        el_xy = pose_obs.get_xy(el_idx)
        wr_xy = pose_obs.get_xy(wr_idx)

        if sh_xy is None or el_xy is None or wr_xy is None:
            self._decay_on_miss(arm_state, timestamp_sec)
            return

        elbow_angle = compute_elbow_angle(sh_xy, el_xy, wr_xy)
        if elbow_angle < 0:
            self._decay_on_miss(arm_state, timestamp_sec)
            return

        if arm_state.first_observation_ts < 0:
            arm_state.first_observation_ts = timestamp_sec

        # Compute shoulder-relative and head-relative geometry (invariant to jumping/translation)
        wrist_above_sh_px = sh_xy[1] - wr_xy[1]
        wrist_above_sh_norm = wrist_above_sh_px / max(1.0, torso_h)
        elbow_above_sh_norm = (sh_xy[1] - el_xy[1]) / max(1.0, torso_h)
        sh_wr_dist_px = float(np.hypot(wr_xy[0] - sh_xy[0], wr_xy[1] - sh_xy[1]))
        sh_wr_dist_norm = sh_wr_dist_px / max(1.0, torso_h)

        # Record full trajectory history for this arm
        arm_state.wrist_positions.append((wr_xy[0], wr_xy[1], timestamp_sec))
        arm_state.elbow_angles.append((elbow_angle, timestamp_sec))
        arm_state.shoulder_positions.append((sh_xy[0], sh_xy[1], timestamp_sec))
        arm_state.wrist_rel_shoulder_hist.append((wrist_above_sh_px, wrist_above_sh_norm, timestamp_sec))
        arm_state.shoulder_wrist_dist_hist.append((sh_wr_dist_norm, timestamp_sec))

        head_xy = pose_obs.get_head_xy()
        if head_xy is not None:
            wrist_above_head_norm = (head_xy[1] - wr_xy[1]) / max(1.0, torso_h)
            arm_state.wrist_rel_head_hist.append((wrist_above_head_norm, timestamp_sec))

        # Check cocking pose criteria
        is_elbow_in_range = self.config.min_elbow_angle <= elbow_angle <= self.config.max_elbow_angle
        is_wrist_elevated = wrist_above_sh_norm >= self.config.min_wrist_above_shoulder_ratio
        is_elbow_elevated = elbow_above_sh_norm >= self.config.min_elbow_above_shoulder_ratio
        is_wrist_high_in_frame = wr_xy[1] < frame_height * (1.0 - self.config.min_wrist_elevation_norm)

        # Temporal gap check
        gap_ok = True
        if arm_state.last_valid_timestamp >= 0:
            gap = timestamp_sec - arm_state.last_valid_timestamp
            gap_ok = gap <= self.config.max_gap_between_valid_frames_sec

        # Accumulate bowling-arm candidate evidence when arm is elevated or flexing upward
        upward_rel_vel = self._compute_relative_rise_rate(arm_state)
        is_actively_rising = upward_rel_vel > (self.config.min_arm_rise_rate_torso_per_sec * 0.5)

        if is_wrist_elevated or (is_elbow_in_range and elbow_above_sh_norm > -0.35 and is_actively_rising):
            score_delta = 0.0
            if is_elbow_in_range:
                score_delta += 1.0
            if is_wrist_elevated:
                score_delta += 0.6 + max(0.0, min(0.6, wrist_above_sh_norm))
            if is_actively_rising:
                score_delta += 0.4
            if head_xy is not None and (head_xy[1] - wr_xy[1]) > -0.15 * torso_h:
                score_delta += 0.3
            arm_state.bowling_arm_score += score_delta
            if not arm_state.candidate_logged and arm_state.bowling_arm_score >= 1.5:
                arm_state.candidate_logged = True
                logger.info(f"[ARM] {side.capitalize()} arm candidate")

        frame_valid = (
            is_elbow_in_range
            and is_wrist_elevated
            and is_elbow_elevated
            and is_wrist_high_in_frame
        )

        if frame_valid and gap_ok:
            arm_state.consecutive_valid_frames += 1
            arm_state.last_valid_timestamp = timestamp_sec
            arm_state.total_candidate_frames += 1
            if arm_state.cocking_start_ts < 0:
                arm_state.cocking_start_ts = timestamp_sec
        else:
            arm_state.consecutive_valid_frames = max(0, arm_state.consecutive_valid_frames - 1)
            if not gap_ok:
                arm_state.reset_consecutive()

    @staticmethod
    def _decay_on_miss(arm_state: ArmState, timestamp_sec: float):
        if arm_state.last_valid_timestamp >= 0:
            gap = timestamp_sec - arm_state.last_valid_timestamp
            if gap > 0.35:
                arm_state.reset_consecutive()
                return
        arm_state.consecutive_valid_frames = max(0, arm_state.consecutive_valid_frames - 1)

    @staticmethod
    def _compute_relative_rise_rate(arm_state: ArmState) -> float:
        """
        Computes wrist vertical velocity relative to shoulder (in torso_heights/sec)
        using actual timestamps. Positive = wrist moving upward relative to shoulder.
        """
        hist = list(arm_state.wrist_rel_shoulder_hist)
        if len(hist) < 2:
            return 0.0
        recent = hist[-min(6, len(hist)):]
        dt = recent[-1][2] - recent[0][2]
        if dt <= 1e-4:
            return 0.0
        # Fit linear slope of normalized relative elevation vs actual time
        ts = np.array([h[2] - recent[0][2] for h in recent], dtype=float)
        ys = np.array([h[1] for h in recent], dtype=float)
        if np.ptp(ts) <= 1e-4:
            return 0.0
        slope = float(np.polyfit(ts, ys, 1)[0])
        return slope

    def _identify_bowling_arm(self, frame_index: int, timestamp_sec: float):
        """
        Uses accumulated temporal evidence (both frame count and elapsed time) to identify
        which arm is exhibiting the bowling action.
        """
        if self._frame_count < self.config.bowling_arm_identification_frames:
            return

        # Ensure sufficient elapsed time for temporal consistency
        first_ts = min(
            t for t in (self._left_arm.first_observation_ts, self._right_arm.first_observation_ts)
            if t >= 0
        ) if (self._left_arm.first_observation_ts >= 0 or self._right_arm.first_observation_ts >= 0) else timestamp_sec

        if (timestamp_sec - first_ts) < self.config.min_arm_identification_duration_sec:
            return

        l_score = self._left_arm.bowling_arm_score
        r_score = self._right_arm.bowling_arm_score
        total = l_score + r_score

        if total < 2.0:
            return

        l_ratio = l_score / total
        r_ratio = r_score / total
        thresh = self.config.min_bowling_arm_confidence

        if l_ratio >= thresh and l_ratio > r_ratio:
            self._bowling_arm = "left"
            self._ambiguous_arm_detected = False
            logger.info(
                f"[ARM] Left bowling arm identified at frame {frame_index} "
                f"(confidence: {l_ratio:.2f})"
            )
        elif r_ratio >= thresh and r_ratio > l_ratio:
            self._bowling_arm = "right"
            self._ambiguous_arm_detected = False
            logger.info(
                f"[ARM] Right bowling arm identified at frame {frame_index} "
                f"(confidence: {r_ratio:.2f})"
            )
        else:
            self._ambiguous_arm_detected = True

    def _is_arm_rising(self, side: str) -> bool:
        """
        Returns True if the arm wrist is genuinely rising relative to the shoulder
        based on timestamped velocity (FPS-independent).
        """
        arm_state = self._left_arm if side == "left" else self._right_arm
        hist = list(arm_state.wrist_rel_shoulder_hist)
        if len(hist) < 2:
            return False

        recent = hist[-min(8, len(hist)):]
        dt = recent[-1][2] - recent[0][2]
        if dt <= 1e-4:
            return False

        rel_rise_px = recent[-1][0] - min(h[0] for h in recent)
        rel_rise_torso = recent[-1][1] - min(h[1] for h in recent)
        rate_torso_per_sec = self._compute_relative_rise_rate(arm_state)
        rate_px_per_sec = rel_rise_px / dt

        return (
            (rate_torso_per_sec >= self.config.min_arm_rise_rate_torso_per_sec
             or rate_px_per_sec >= self.config.min_arm_rise_rate_px_per_sec)
            and (rel_rise_px >= self.config.min_relative_rise_px
                 or rel_rise_torso >= self.config.min_relative_rise_torso)
        )

    def _check_arm_cocking_confirmed(
        self,
        pose_obs: PoseObservation,
        frame_index: int,
        timestamp_sec: float,
        torso_h: float,
    ) -> Optional[ArmCockingEvent]:
        """
        Checks whether arm cocking has been confirmed for the identified bowling arm.
        Requires temporal evidence (do not confirm if bowling arm is ambiguous).
        """
        if self._bowling_arm is not None:
            candidates = [self._bowling_arm]
        else:
            # Never trigger if both arms have nearly equal candidate evidence
            l_score = self._left_arm.bowling_arm_score
            r_score = self._right_arm.bowling_arm_score
            total = l_score + r_score
            if total < 2.0:
                return None
            if max(l_score, r_score) / total < self.config.min_bowling_arm_confidence:
                self._ambiguous_arm_detected = True
                return None
            candidates = ["left"] if l_score > r_score else ["right"]

        for side in candidates:
            arm_state = self._left_arm if side == "left" else self._right_arm

            if arm_state.consecutive_valid_frames < self.config.arm_cocking_confirmation_frames:
                continue

            # FPS-aware minimum confirmation duration check
            if arm_state.cocking_start_ts < 0:
                continue
            cocking_elapsed = timestamp_sec - arm_state.cocking_start_ts
            if cocking_elapsed < self.config.min_confirmation_duration_sec:
                continue

            # Verify dynamic bowling transition (reject static/casual/jumping/walking)
            if not self._verify_dynamic_movement(arm_state, timestamp_sec):
                continue

            sh_idx = LEFT_SHOULDER if side == "left" else RIGHT_SHOULDER
            el_idx = LEFT_ELBOW if side == "left" else RIGHT_ELBOW
            wr_idx = LEFT_WRIST if side == "left" else RIGHT_WRIST

            sh_xy = pose_obs.get_xy(sh_idx)
            el_xy = pose_obs.get_xy(el_idx)
            wr_xy = pose_obs.get_xy(wr_idx)
            if sh_xy is None or el_xy is None or wr_xy is None:
                continue

            elbow_angle = compute_elbow_angle(sh_xy, el_xy, wr_xy)
            if elbow_angle < 0:
                continue

            total = self._left_arm.bowling_arm_score + self._right_arm.bowling_arm_score + 1e-6
            arm_conf = (
                self._left_arm.bowling_arm_score / total
                if side == "left"
                else self._right_arm.bowling_arm_score / total
            )
            if arm_conf < self.config.min_bowling_arm_confidence:
                self._ambiguous_arm_detected = True
                continue

            self._bowling_arm = side
            head_xy = pose_obs.get_head_xy()
            wrist_above_head_px = (head_xy[1] - wr_xy[1]) if head_xy is not None else None
            sh_wr_dist_px = float(np.hypot(wr_xy[0] - sh_xy[0], wr_xy[1] - sh_xy[1]))

            return ArmCockingEvent(
                bowling_arm=side,
                trigger_frame_index=frame_index,
                trigger_timestamp_sec=timestamp_sec,
                elbow_angle_deg=elbow_angle,
                wrist_xy=wr_xy,
                shoulder_xy=sh_xy,
                pose_confidence=pose_obs.pose_confidence,
                arm_confidence=arm_conf,
                confirmation_frames=arm_state.consecutive_valid_frames,
                wrist_above_shoulder_px=float(sh_xy[1] - wr_xy[1]),
                wrist_above_head_px=wrist_above_head_px,
                shoulder_wrist_dist_px=sh_wr_dist_px,
            )

        return None

    def _verify_dynamic_movement(self, arm_state: ArmState, current_timestamp: float) -> bool:
        """
        Verifies that the arm entered the cocked position dynamically rather than
        being static, walking, running, or jumping.
        """
        rel_hist = list(arm_state.wrist_rel_shoulder_hist)
        angle_hist = list(arm_state.elbow_angles)

        if len(rel_hist) < 3 or len(angle_hist) < 3:
            return False

        dt = rel_hist[-1][2] - rel_hist[0][2]
        if dt <= 1e-4:
            return False

        # 1. Shoulder-relative wrist elevation gain (automatically rejects jumping!)
        rel_ys_px = [r[0] for r in rel_hist]
        rel_ys_torso = [r[1] for r in rel_hist]
        net_rise_px = rel_ys_px[-1] - min(rel_ys_px)
        net_rise_torso = rel_ys_torso[-1] - min(rel_ys_torso)
        rise_rate_px_s = net_rise_px / dt
        rise_rate_torso_s = net_rise_torso / dt

        has_relative_rise = (
            (net_rise_px >= self.config.min_relative_rise_px
             or net_rise_torso >= self.config.min_relative_rise_torso)
            and (rise_rate_px_s >= self.config.min_arm_rise_rate_px_per_sec
                 or rise_rate_torso_s >= self.config.min_arm_rise_rate_torso_per_sec)
        )

        # 2. Elbow angle transition over the window
        angles = [a[0] for a in angle_hist[-min(10, len(angle_hist)):]]
        angle_range = max(angles) - min(angles)
        has_angle_change = angle_range >= self.config.min_elbow_angle_change

        # Require actual dynamic change: either clear relative arm rise OR meaningful rise + angle transition
        if not has_relative_rise and not (has_angle_change and net_rise_px >= self.config.min_relative_rise_px):
            logger.debug(
                f"[ARM] Static/non-bowling motion rejected for {arm_state.side}: "
                f"rel_rise={net_rise_px:.1f}px ({rise_rate_px_s:.1f}px/s), "
                f"angle_range={angle_range:.1f}deg"
            )
            return False

        return True

    def _handle_pose_failure(self, frame_index: int, timestamp_sec: float):
        """Handles frames where pose estimation fails (occlusion or low confidence)."""
        for arm_state in (self._left_arm, self._right_arm):
            if arm_state.last_valid_timestamp >= 0:
                gap = timestamp_sec - arm_state.last_valid_timestamp
                if gap > self.config.max_gap_between_valid_frames_sec:
                    arm_state.reset_consecutive()

    def get_diagnostics(self) -> Dict[str, Any]:
        """Returns diagnostic information about the current detector state."""
        return {
            "state": self.state.name,
            "bowling_arm": self._bowling_arm,
            "ambiguous_arm_detected": self._ambiguous_arm_detected,
            "failure_reason": None if self._confirmed_event else self.get_failure_reason(),
            "left_arm": {
                "consecutive_valid_frames": self._left_arm.consecutive_valid_frames,
                "total_candidate_frames": self._left_arm.total_candidate_frames,
                "score": round(self._left_arm.bowling_arm_score, 3),
                "last_valid_ts": round(self._left_arm.last_valid_timestamp, 4),
            },
            "right_arm": {
                "consecutive_valid_frames": self._right_arm.consecutive_valid_frames,
                "total_candidate_frames": self._right_arm.total_candidate_frames,
                "score": round(self._right_arm.bowling_arm_score, 3),
                "last_valid_ts": round(self._right_arm.last_valid_timestamp, 4),
            },
            "confirmed_event": self._confirmed_event.to_dict() if self._confirmed_event else None,
        }
