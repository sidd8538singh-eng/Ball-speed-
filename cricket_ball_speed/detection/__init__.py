"""
Detection Subsystem: Multi-model AI detection for cricket ball, bowler, and stumps.
"""

from .class_mapper import ModelClassResolver, ClassResolutionResult
from .model_validator import ModelValidator, ValidationReport, ModelInfo
from .tiled_inference import (
    compute_tiles,
    restore_tile_coordinates,
    apply_nms,
    merge_candidate_observations,
    TiledInferenceEngine
)
from .ball_detector import BallDetector
from .bowler_detector import BowlerDetector, BowlerObservation
from .stumps_detector import StumpsDetector, StumpsObservation, CalibrationSecurityError
from .pitch_detector import PitchDetector
from .detection_manager import DetectionManager
from .detection_visualizer import DetectionVisualizer
from .bowler_pose import (
    BowlerPoseEstimator,
    PoseObservation,
    Keypoint,
    compute_elbow_angle,
    LEFT_SHOULDER, RIGHT_SHOULDER,
    LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP,
    NOSE,
)
from .arm_cocking import (
    ArmCockingDetector,
    ArmCockingState,
    ArmCockingConfig,
    ArmCockingEvent,
)
from .bowling_trigger import (
    BowlingTrigger,
    TriggerSession,
    BufferedFrame,
    BALL_DETECTION_DURATION_SEC,
    PRE_TRIGGER_DURATION_SEC,
    BALL_DETECTION_STRIDE,
    compute_window_frames,
)

__all__ = [
    # Existing exports
    "ModelClassResolver",
    "ClassResolutionResult",
    "ModelValidator",
    "ValidationReport",
    "ModelInfo",
    "compute_tiles",
    "restore_tile_coordinates",
    "apply_nms",
    "merge_candidate_observations",
    "TiledInferenceEngine",
    "BallDetector",
    "BowlerDetector",
    "BowlerObservation",
    "StumpsDetector",
    "StumpsObservation",
    "CalibrationSecurityError",
    "PitchDetector",
    "DetectionManager",
    "DetectionVisualizer",
    # New pose and arm-cocking exports
    "BowlerPoseEstimator",
    "PoseObservation",
    "Keypoint",
    "compute_elbow_angle",
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST",
    "LEFT_HIP", "RIGHT_HIP",
    "NOSE",
    "ArmCockingDetector",
    "ArmCockingState",
    "ArmCockingConfig",
    "ArmCockingEvent",
    "BowlingTrigger",
    "TriggerSession",
    "BufferedFrame",
    "BALL_DETECTION_DURATION_SEC",
    "PRE_TRIGGER_DURATION_SEC",
    "BALL_DETECTION_STRIDE",
    "compute_window_frames",
]
