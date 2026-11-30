"""
Speed Measurement Validation Gate: Centralized mandatory prerequisite verification.

Enforces the strict rule:
    NO CONFIRMED ARM COCKING = NO BALL SPEED.

No numerical ball speed may be calculated, returned, stored in JSON, or rendered
onto an output video unless every mandatory check in DeliveryValidationSession passes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger("CricketBallSpeed.ValidationGate")


# Canonical gate reason codes
REASON_ARM_COCKING_NOT_DETECTED = "ARM_COCKING_NOT_DETECTED"
REASON_BOWLING_ARM_NOT_IDENTIFIED = "BOWLING_ARM_NOT_IDENTIFIED"
REASON_BALL_DETECTION_INCOMPLETE = "BALL_DETECTION_INCOMPLETE"
REASON_INVALID_TRAJECTORY = "INVALID_TRAJECTORY"
REASON_INVALID_CALIBRATION = "INVALID_CALIBRATION"
REASON_INVALID_TIMESTAMPS = "INVALID_TIMESTAMPS"


@dataclass
class DeliveryValidationSession:
    """
    Independent per-delivery validation state passed into the centralized
    speed-measurement gate before any speed calculation is permitted.
    """
    session_id: str = "delivery_0"
    bowler_detected: bool = False
    pose_valid: bool = False
    bowling_arm_identified: bool = False
    bowling_arm: Optional[str] = None
    arm_ambiguity_detected: bool = False
    arm_rising_detected: bool = False
    arm_cocking_confirmed: bool = False
    trigger_timestamp_valid: bool = False
    ball_detection_started: bool = False
    ball_detection_completed: bool = False
    trajectory_valid: bool = False
    calibration_valid: bool = False
    timestamps_valid: bool = False
    failure_detail: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "bowler_detected": self.bowler_detected,
            "pose_valid": self.pose_valid,
            "bowling_arm_identified": self.bowling_arm_identified,
            "bowling_arm": self.bowling_arm,
            "arm_ambiguity_detected": self.arm_ambiguity_detected,
            "arm_rising_detected": self.arm_rising_detected,
            "arm_cocking_confirmed": self.arm_cocking_confirmed,
            "trigger_timestamp_valid": self.trigger_timestamp_valid,
            "ball_detection_started": self.ball_detection_started,
            "ball_detection_completed": self.ball_detection_completed,
            "trajectory_valid": self.trajectory_valid,
            "calibration_valid": self.calibration_valid,
            "timestamps_valid": self.timestamps_valid,
            "failure_detail": self.failure_detail,
        }


def validate_speed_measurement(session: Optional[DeliveryValidationSession]) -> Dict[str, Any]:
    """
    Centralized mandatory gate executed BEFORE any speed calculation or reporting.

    Returns:
        When blocked:
            {"status": "NOT_MEASURED", "speed_kmh": None, "reason": "<REASON_CODE>"}
        When all mandatory checks pass:
            {"status": "VALID", "reason": None}
    """
    if session is None:
        logger.warning("[ARM] Arm cocking not detected")
        logger.warning("[VALIDATION] Speed calculation blocked (session=None)")
        logger.warning("[RESULT] NOT_MEASURED")
        logger.warning(f"[REASON] {REASON_ARM_COCKING_NOT_DETECTED}")
        return {
            "status": "NOT_MEASURED",
            "speed_kmh": None,
            "reason": REASON_ARM_COCKING_NOT_DETECTED,
        }

    sid = session.session_id

    if not session.arm_cocking_confirmed:
        # Distinguish explicit ambiguous arm identification when requested/recorded
        reason = (
            REASON_BOWLING_ARM_NOT_IDENTIFIED
            if (session.arm_ambiguity_detected and not session.bowling_arm_identified)
            else REASON_ARM_COCKING_NOT_DETECTED
        )
        if reason == REASON_BOWLING_ARM_NOT_IDENTIFIED:
            logger.warning(f"[ARM] Bowling arm could not be identified (session={sid})")
        else:
            logger.warning(f"[ARM] Arm cocking not detected (session={sid})")
        logger.warning(f"[VALIDATION] Speed calculation blocked (session={sid})")
        logger.warning("[RESULT] NOT_MEASURED")
        logger.warning(f"[REASON] {reason}")
        return {
            "status": "NOT_MEASURED",
            "speed_kmh": None,
            "reason": reason,
        }

    if not session.bowling_arm_identified or session.bowling_arm not in ("left", "right"):
        logger.warning(f"[ARM] Bowling arm not identified (session={sid})")
        logger.warning(f"[VALIDATION] Speed calculation blocked (session={sid})")
        logger.warning("[RESULT] NOT_MEASURED")
        logger.warning(f"[REASON] {REASON_BOWLING_ARM_NOT_IDENTIFIED}")
        return {
            "status": "NOT_MEASURED",
            "speed_kmh": None,
            "reason": REASON_BOWLING_ARM_NOT_IDENTIFIED,
        }

    if not session.ball_detection_started or not session.ball_detection_completed:
        logger.warning(f"[VALIDATION] Speed calculation blocked: ball detection incomplete (session={sid})")
        logger.warning("[RESULT] NOT_MEASURED")
        logger.warning(f"[REASON] {REASON_BALL_DETECTION_INCOMPLETE}")
        return {
            "status": "NOT_MEASURED",
            "speed_kmh": None,
            "reason": REASON_BALL_DETECTION_INCOMPLETE,
        }

    if not session.timestamps_valid or not session.trigger_timestamp_valid:
        logger.warning(f"[VALIDATION] Speed calculation blocked: invalid timestamps (session={sid})")
        logger.warning("[RESULT] NOT_MEASURED")
        logger.warning(f"[REASON] {REASON_INVALID_TIMESTAMPS}")
        return {
            "status": "NOT_MEASURED",
            "speed_kmh": None,
            "reason": REASON_INVALID_TIMESTAMPS,
        }

    if not session.calibration_valid:
        logger.warning(f"[VALIDATION] Speed calculation blocked: invalid calibration (session={sid})")
        logger.warning("[RESULT] NOT_MEASURED")
        logger.warning(f"[REASON] {REASON_INVALID_CALIBRATION}")
        return {
            "status": "NOT_MEASURED",
            "speed_kmh": None,
            "reason": REASON_INVALID_CALIBRATION,
        }

    if not session.trajectory_valid:
        logger.warning(f"[VALIDATION] Speed calculation blocked: invalid trajectory (session={sid})")
        logger.warning("[RESULT] NOT_MEASURED")
        logger.warning(f"[REASON] {REASON_INVALID_TRAJECTORY}")
        return {
            "status": "NOT_MEASURED",
            "speed_kmh": None,
            "reason": REASON_INVALID_TRAJECTORY,
        }

    logger.info(f"[VALIDATION] Mandatory checks passed (session={sid})")
    return {
        "status": "VALID",
        "reason": None,
    }
