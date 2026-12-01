"""
Speed Measurement Validation Gate: Centralized prerequisite verification.

Enforces strict physics-only measurement prerequisites without bowler or arm-cocking dependency:
1. Validated two-stump DRS camera calibration and setup.
2. Validated camera stability.
3. Validated video FPS and frame timestamps.
4. Sufficient verified real ball detections (predictions never counted).
5. Validated 3D trajectory fit, depth observability, and uncertainty bounds.

No numerical ball speed may be returned unless every mandatory check passes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger("CricketBallSpeed.ValidationGate")


REASON_CALIBRATION_FAILED = "CALIBRATION_FAILED"
REASON_CAMERA_MOVEMENT_DETECTED = "CAMERA_MOVEMENT_DETECTED"
REASON_INVALID_TIMESTAMPS = "INVALID_TIMESTAMPS"
REASON_INSUFFICIENT_REAL_BALL_DETECTIONS = "INSUFFICIENT_REAL_BALL_DETECTIONS"
REASON_INVALID_TRAJECTORY = "TRAJECTORY_FIT_FAILED"
REASON_DEPTH_NOT_OBSERVABLE = "DEPTH_NOT_OBSERVABLE"
REASON_SPEED_UNCERTAINTY_TOO_HIGH = "SPEED_UNCERTAINTY_TOO_HIGH"


@dataclass
class DeliveryValidationSession:
    """
    Independent per-delivery validation state passed into the centralized
    speed-measurement gate before any speed calculation is permitted.
    """
    session_id: str = "delivery_0"
    calibration_valid: bool = False
    both_wickets_visible: bool = False
    camera_stable: bool = True
    timestamps_valid: bool = False
    ball_detection_started: bool = False
    ball_detection_completed: bool = False
    real_detections_sufficient: bool = False
    trajectory_valid: bool = False
    depth_observable: bool = False
    uncertainty_acceptable: bool = False
    failure_detail: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "calibration_valid": self.calibration_valid,
            "both_wickets_visible": self.both_wickets_visible,
            "camera_stable": self.camera_stable,
            "timestamps_valid": self.timestamps_valid,
            "ball_detection_started": self.ball_detection_started,
            "ball_detection_completed": self.ball_detection_completed,
            "real_detections_sufficient": self.real_detections_sufficient,
            "trajectory_valid": self.trajectory_valid,
            "depth_observable": self.depth_observable,
            "uncertainty_acceptable": self.uncertainty_acceptable,
            "failure_detail": self.failure_detail,
        }


def validate_speed_measurement(session: Optional[DeliveryValidationSession]) -> Dict[str, Any]:
    """
    Centralized mandatory gate executed BEFORE any final speed reporting.
    Returns {"status": "VALID", "reason": None} or {"status": "NOT_MEASURED", "speed_kmh": None, "reason": ...}.
    """
    if session is None:
        return {
            "status": "NOT_MEASURED",
            "speed_kmh": None,
            "reason": REASON_CALIBRATION_FAILED,
        }

    checks = [
        (session.camera_stable, REASON_CAMERA_MOVEMENT_DETECTED),
        (session.calibration_valid and session.both_wickets_visible, REASON_CALIBRATION_FAILED),
        (session.timestamps_valid, REASON_INVALID_TIMESTAMPS),
        (
            session.ball_detection_started and session.ball_detection_completed and session.real_detections_sufficient,
            REASON_INSUFFICIENT_REAL_BALL_DETECTIONS,
        ),
        (session.trajectory_valid, REASON_INVALID_TRAJECTORY),
        (session.depth_observable, REASON_DEPTH_NOT_OBSERVABLE),
        (session.uncertainty_acceptable, REASON_SPEED_UNCERTAINTY_TOO_HIGH),
    ]

    for ok, reason_code in checks:
        if not ok:
            logger.warning(f"[VALIDATION] Speed calculation blocked (session={session.session_id}, reason={reason_code})")
            return {
                "status": "NOT_MEASURED",
                "speed_kmh": None,
                "reason": session.failure_detail or reason_code,
            }

    return {"status": "VALID", "reason": None}
