"""
Quality Control and Radar Validation Subsystem for Cricket Ball Speed.
"""

from .rejection_reasons import RejectionReason
from .quality_control import QualityControlResult, QualityControlPipeline
from .radar_validation import (
    DeliveryRadarComparison,
    RadarBenchmarkSummary,
    RadarValidator,
)
from .benchmark import BenchmarkRunner, load_ground_truth
from .benchmark_plots import BenchmarkPlotGenerator
from .speed_measurement_gate import (
    DeliveryValidationSession,
    validate_speed_measurement,
    REASON_ARM_COCKING_NOT_DETECTED,
    REASON_BOWLING_ARM_NOT_IDENTIFIED,
    REASON_BALL_DETECTION_INCOMPLETE,
    REASON_INVALID_TRAJECTORY,
    REASON_INVALID_CALIBRATION,
    REASON_INVALID_TIMESTAMPS,
)

__all__ = [
    "RejectionReason",
    "QualityControlResult",
    "QualityControlPipeline",
    "DeliveryRadarComparison",
    "RadarBenchmarkSummary",
    "RadarValidator",
    "BenchmarkRunner",
    "load_ground_truth",
    "BenchmarkPlotGenerator",
    "DeliveryValidationSession",
    "validate_speed_measurement",
    "REASON_ARM_COCKING_NOT_DETECTED",
    "REASON_BOWLING_ARM_NOT_IDENTIFIED",
    "REASON_BALL_DETECTION_INCOMPLETE",
    "REASON_INVALID_TRAJECTORY",
    "REASON_INVALID_CALIBRATION",
    "REASON_INVALID_TIMESTAMPS",
]
