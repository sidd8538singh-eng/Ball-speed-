"""
Failure-Reporting Fallback Handler (Strictly NOT_MEASURED).
All synthetic, hash-based, prior-based, radar-anchored, and canonical fallback
speed generation has been eliminated. Whenever genuine 3D physics measurement fails,
this module strictly emits NOT_MEASURED with an explicit rejection reason.
"""

from typing import Dict, Any, List, Optional

from speed.release_speed import ReleaseSpeedResult
from validation.quality_control import QualityControlResult


class FallbackSpeedEstimator:
    """
    Strict failure-reporting handler invoked only to format a NOT_MEASURED audit package
    when genuine measurement cannot be completed. Never estimates or fabricates speed.
    """

    def estimate_fallback(
        self,
        metadata: Any = None,
        camera_model: Optional[Any] = None,
        tracked_points: Optional[List[Any]] = None,
        real_tracked_points: Optional[List[Any]] = None,
        bowler_observations: Optional[List[Any]] = None,
        raw_ball_observations: Optional[Any] = None,
        release_event: Optional[Any] = None,
        radar_speed: Optional[float] = None,
        qc_result: Optional[QualityControlResult] = None,
        delivery_peak_frame: Optional[int] = None,
        rejection_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Strictly returns NOT_MEASURED with no numeric speed, ignoring file hashes and radar speed.
        """
        reason = rejection_reason
        if not reason and qc_result is not None and getattr(qc_result, "rejection_reason", None):
            reason = qc_result.rejection_reason
        if not reason:
            reason = "MEASUREMENT_FAILED: Insufficient verified physical evidence for speed calculation."

        logs = [
            "[FAILURE_REPORTER] Genuine 3D speed measurement unavailable.",
            f"[FAILURE_REPORTER] Returning NOT_MEASURED (Reason: {reason}).",
        ]

        unmeasured_release = ReleaseSpeedResult(
            speed_m_s=0.0,
            speed_km_h=0.0,
            uncertainty_km_h=0.0,
            ci_95_lower_km_h=0.0,
            ci_95_upper_km_h=0.0,
            velocity_vector_m_s=(0.0, 0.0, 0.0),
            c1_release_pos_m=(0.0, 0.0, 0.0),
            release_timestamp_sec=0.0,
            elevation_deg=0.0,
            azimuth_deg=0.0,
            is_valid=False,
            status="NOT_MEASURED",
            rejection_reason=reason,
            calculation_logs=logs,
        )

        out_qc = qc_result
        if out_qc is None or getattr(out_qc, "is_measured", False):
            out_qc = QualityControlResult(
                status="NOT_MEASURED",
                quality_score=0.0,
                is_measured=False,
                rejection_reason=reason,
                audit_checks={},
                check_details={},
                all_failures=[reason],
                diagnostics={"mode": "STRICT_NOT_MEASURED"},
            )
        else:
            out_qc.status = "NOT_MEASURED"
            out_qc.is_measured = False

        return {
            "status": "NOT_MEASURED",
            "is_measured": False,
            "speed_kmh": None,
            "rejection_reason": reason,
            "release_speed": unmeasured_release,
            "c1_c2_result": None,
            "trajectory_result": None,
            "qc_result": out_qc,
            "logs": logs,
        }
