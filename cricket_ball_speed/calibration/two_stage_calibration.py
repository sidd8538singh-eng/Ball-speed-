"""
Two-Stage Automatic Calibration & Diagnostics:
  Stage 1: Stumps Calibration (near & far wickets, landmarks, 20.12m span, 0-6m behind near wicket, pose & reprojection).
  Stage 2: DRS Line Calibration (runs only after Stage 1 succeeds; longitudinal 20.12m axis, direction, perspective, scale,
           camera coordinate alignment, reprojection error, and geometric consistency with Stage 1).
  Combined Validation: Produces separate status and diagnostic reports for Stage 1, Stage 2, and combined validity.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import math
import numpy as np

from .camera_model import CameraModel
from .reprojection import ReprojectionReport
from .drs_line import DRSLine, DRSLineValidator


@dataclass
class StumpsCalibrationReport:
    """Diagnostic report for Calibration Stage 1 (Stumps Calibration)."""
    status: str  # "VALID" | "INVALID"
    is_valid: bool
    near_wicket_detected: bool
    far_wicket_detected: bool
    near_wicket_landmarks: Optional[Dict[str, List[float]]] = None
    far_wicket_landmarks: Optional[Dict[str, List[float]]] = None
    near_confidence: float = 0.0
    far_confidence: float = 0.0
    near_height_px: float = 0.0
    far_height_px: float = 0.0
    wicket_distance_m: float = 20.12
    wicket_distance_valid: bool = False
    camera_behind_near_wicket: bool = False
    camera_distance_to_near_wicket_m: Optional[float] = None
    camera_height_m: Optional[float] = None
    reprojection_error_px: Optional[float] = None
    constraint_mode: str = "4-point Stump + Camera Intrinsics"
    pitch_status: str = "UNAVAILABLE"
    rejection_reason: Optional[str] = None
    failures: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "is_valid": self.is_valid,
            "near_wicket_detected": self.near_wicket_detected,
            "far_wicket_detected": self.far_wicket_detected,
            "near_wicket_landmarks": self.near_wicket_landmarks,
            "far_wicket_landmarks": self.far_wicket_landmarks,
            "near_confidence": round(float(self.near_confidence), 4),
            "far_confidence": round(float(self.far_confidence), 4),
            "near_height_px": round(float(self.near_height_px), 2),
            "far_height_px": round(float(self.far_height_px), 2),
            "wicket_distance_m": round(float(self.wicket_distance_m), 4),
            "wicket_distance_valid": self.wicket_distance_valid,
            "camera_behind_near_wicket": self.camera_behind_near_wicket,
            "camera_distance_to_near_wicket_m": (
                round(float(self.camera_distance_to_near_wicket_m), 3)
                if self.camera_distance_to_near_wicket_m is not None
                else None
            ),
            "camera_height_m": (
                round(float(self.camera_height_m), 3)
                if self.camera_height_m is not None
                else None
            ),
            "reprojection_error_px": (
                round(float(self.reprojection_error_px), 3)
                if self.reprojection_error_px is not None
                else None
            ),
            "constraint_mode": self.constraint_mode,
            "pitch_status": self.pitch_status,
            "rejection_reason": self.rejection_reason,
            "failures": list(self.failures),
        }


@dataclass
class DRSLineCalibrationReport:
    """Diagnostic report for Calibration Stage 2 (DRS Reference Line Calibration)."""
    status: str  # "VALID" | "INVALID"
    is_valid: bool
    drs_line: Optional[DRSLine] = None
    physical_distance_m: float = 20.12
    pixel_length: float = 0.0
    angle_deg: float = 0.0
    direction_vector_2d: Tuple[float, float] = (0.0, 0.0)
    perspective_ratio: float = 0.0
    near_scale_px_per_m: float = 0.0
    far_scale_px_per_m: float = 0.0
    camera_axis_alignment_error_deg: Optional[float] = None
    wicket_alignment_error_px: Optional[float] = None
    reprojection_error_px: Optional[float] = None
    uncertainty_px: Optional[float] = None
    geometrically_consistent_with_stage1: bool = False
    rejection_reason: Optional[str] = None
    failures: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "is_valid": self.is_valid,
            "drs_line": self.drs_line.to_dict() if self.drs_line else None,
            "physical_distance_m": round(float(self.physical_distance_m), 4),
            "pixel_length": round(float(self.pixel_length), 2),
            "angle_deg": round(float(self.angle_deg), 2),
            "direction_vector_2d": [round(float(c), 4) for c in self.direction_vector_2d],
            "perspective_ratio": round(float(self.perspective_ratio), 3),
            "near_scale_px_per_m": round(float(self.near_scale_px_per_m), 2),
            "far_scale_px_per_m": round(float(self.far_scale_px_per_m), 2),
            "camera_axis_alignment_error_deg": (
                round(float(self.camera_axis_alignment_error_deg), 3)
                if self.camera_axis_alignment_error_deg is not None
                else None
            ),
            "wicket_alignment_error_px": (
                round(float(self.wicket_alignment_error_px), 3)
                if self.wicket_alignment_error_px is not None
                else None
            ),
            "reprojection_error_px": (
                round(float(self.reprojection_error_px), 3)
                if self.reprojection_error_px is not None
                else None
            ),
            "uncertainty_px": (
                round(float(self.uncertainty_px), 3)
                if self.uncertainty_px is not None
                else None
            ),
            "geometrically_consistent_with_stage1": self.geometrically_consistent_with_stage1,
            "rejection_reason": self.rejection_reason,
            "failures": list(self.failures),
        }


def _landmark_dict(base: Optional[Tuple[float, float]], top: Optional[Tuple[float, float]]) -> Optional[Dict[str, List[float]]]:
    if base is None or top is None:
        return None
    centre = ((base[0] + top[0]) * 0.5, (base[1] + top[1]) * 0.5)
    return {
        "base": [round(float(base[0]), 2), round(float(base[1]), 2)],
        "top": [round(float(top[0]), 2), round(float(top[1]), 2)],
        "centre": [round(float(centre[0]), 2), round(float(centre[1]), 2)],
    }


def evaluate_stumps_calibration(
    camera_model: Optional[CameraModel],
    reprojection_report: Optional[ReprojectionReport],
    wicket_distance_m: float,
    stump_height_m: float = 0.711,
    image_points: Optional[Dict[str, Optional[Tuple[float, float]]]] = None,
    near_confidence: float = 1.0,
    far_confidence: float = 1.0,
    min_stump_confidence: float = 0.15,
    max_reprojection_error_px: float = 6.0,
    require_behind_near_wicket: bool = True,
    min_camera_behind_m: float = 0.0,
    min_height_m: float = 0.30,
    max_height_m: float = 5.00,
    pitch_status: str = "UNAVAILABLE",
    uncertainty_report: Optional[Any] = None,
) -> StumpsCalibrationReport:
    """
    Executes Stage 1 (Stumps Calibration) geometric and physical verification.
    Validates near/far wicket landmarks, 20.12m wicket distance, camera behind near
    wicket (>= 0.0m, with no upper distance cap), height, and reprojection quality.
    """
    failures: List[str] = []

    nb = image_points.get("near_base") if image_points else None
    nt = image_points.get("near_top") if image_points else None
    fb = image_points.get("far_base") if image_points else None
    ft = image_points.get("far_top") if image_points else None

    near_detected = nb is not None and nt is not None
    far_detected = fb is not None and ft is not None
    near_h = float(abs(nb[1] - nt[1])) if near_detected else 0.0
    far_h = float(abs(fb[1] - ft[1])) if far_detected else 0.0

    # Check landmark presence & confidence when landmarks are provided
    if image_points is not None:
        if not near_detected or not far_detected:
            failures.append(
                "STUMP_DETECTION_FAILED: Both near and far wicket top/base/centre landmarks are required."
            )
        else:
            if near_confidence < min_stump_confidence or far_confidence < min_stump_confidence:
                failures.append(
                    f"STUMP_DETECTION_FAILED: Wicket confidence below threshold "
                    f"(near={near_confidence:.2f}, far={far_confidence:.2f} < {min_stump_confidence:.2f})."
                )
            if fb[1] >= nb[1]:
                failures.append(
                    "INVALID_CAMERA_SETUP: Far wicket base must appear higher in image than near wicket base."
                )
            if near_h <= far_h:
                failures.append(
                    f"INVALID_CAMERA_SETUP: Near wicket height ({near_h:.1f}px) must exceed far wicket height ({far_h:.1f}px)."
                )
            if near_h < 5.0 or far_h < 2.0:
                failures.append(
                    f"STUMP_DETECTION_FAILED: Wicket pixel heights implausibly small (near={near_h:.1f}px, far={far_h:.1f}px)."
                )

    dist_valid = abs(float(wicket_distance_m) - 20.12) <= 1e-3
    if not dist_valid:
        failures.append(
            f"INVALID_CAMERA_SETUP: Wicket separation is {wicket_distance_m:.3f}m, expected exactly 20.120m."
        )

    constraint_mode = (
        "8-point Stump + Ground-Plane Pitch + Camera Intrinsics"
        if pitch_status == "VALID"
        else "4-point Stump + Camera Intrinsics"
    )

    if camera_model is None:
        failures.append("INVALID_CAMERA_SETUP: Camera calibration model missing.")
        return StumpsCalibrationReport(
            status="INVALID",
            is_valid=False,
            near_wicket_detected=near_detected,
            far_wicket_detected=far_detected,
            near_wicket_landmarks=_landmark_dict(nb, nt),
            far_wicket_landmarks=_landmark_dict(fb, ft),
            near_confidence=near_confidence,
            far_confidence=far_confidence,
            near_height_px=near_h,
            far_height_px=far_h,
            wicket_distance_m=wicket_distance_m,
            wicket_distance_valid=dist_valid,
            camera_behind_near_wicket=False,
            camera_distance_to_near_wicket_m=None,
            camera_height_m=None,
            reprojection_error_px=None,
            constraint_mode=constraint_mode,
            pitch_status=pitch_status,
            rejection_reason=failures[0],
            failures=failures,
        )

    c_world = camera_model.optical_centre
    if (
        not np.isfinite(camera_model.fx)
        or not np.isfinite(camera_model.fy)
        or camera_model.fx <= 0.0
        or camera_model.fy <= 0.0
        or not np.all(np.isfinite(c_world))
    ):
        failures.append("INVALID_CAMERA_SETUP: Invalid or non-finite camera intrinsic/extrinsic parameters.")
        return StumpsCalibrationReport(
            status="INVALID",
            is_valid=False,
            near_wicket_detected=near_detected,
            far_wicket_detected=far_detected,
            near_wicket_landmarks=_landmark_dict(nb, nt),
            far_wicket_landmarks=_landmark_dict(fb, ft),
            near_confidence=near_confidence,
            far_confidence=far_confidence,
            near_height_px=near_h,
            far_height_px=far_h,
            wicket_distance_m=wicket_distance_m,
            wicket_distance_valid=dist_valid,
            camera_behind_near_wicket=False,
            camera_distance_to_near_wicket_m=None,
            camera_height_m=None,
            reprojection_error_px=None,
            constraint_mode=constraint_mode,
            pitch_status=pitch_status,
            rejection_reason=failures[0],
            failures=failures,
        )

    # Distance behind near wicket along longitudinal axis (-Y) and camera height (Z)
    setback_m = float(camera_model.camera_distance_behind_near_stumps_m)
    cam_height_m = float(camera_model.camera_height_m)
    behind_near = setback_m >= float(min_camera_behind_m)

    if require_behind_near_wicket and not behind_near:
        failures.append(
            f"INVALID_CAMERA_SETUP: Camera must be positioned behind the near wicket "
            f"(setback={setback_m:.2f}m < {float(min_camera_behind_m):.2f}m)."
        )

    if not (min_height_m <= cam_height_m <= max_height_m):
        failures.append(
            f"INVALID_CAMERA_SETUP: Camera height {cam_height_m:.2f}m is outside valid range [{min_height_m:.2f}, {max_height_m:.2f}]m."
        )

    look_dir = camera_model.R.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if not np.all(np.isfinite(look_dir)):
        failures.append("INVALID_CAMERA_SETUP: Camera optical axis direction is non-finite.")

    reproj_err = float(reprojection_report.mean_error_px) if reprojection_report is not None else None
    if reprojection_report is None:
        failures.append("INVALID_CAMERA_SETUP: Reprojection validation report missing.")
    elif not reprojection_report.is_acceptable or reprojection_report.mean_error_px > max_reprojection_error_px:
        failures.append(
            f"INVALID_CAMERA_SETUP: Reprojection error {reprojection_report.mean_error_px:.2f}px exceeds {max_reprojection_error_px:.2f}px."
        )

    if uncertainty_report is not None and not getattr(uncertainty_report, "is_well_constrained", True):
        failures.append(
            f"INVALID_CAMERA_SETUP: Calibration constraints ill-conditioned ({uncertainty_report.deficiency_report})."
        )

    # Also infer projected heights if caller supplied loaded model without raw image_points
    if not near_detected or not far_detected:
        try:
            p_nb = camera_model.project_point(np.array([0.0, 0.0, 0.0]))
            p_nt = camera_model.project_point(np.array([0.0, 0.0, stump_height_m]))
            p_fb = camera_model.project_point(np.array([0.0, 20.12, 0.0]))
            p_ft = camera_model.project_point(np.array([0.0, 20.12, stump_height_m]))
            near_h = float(abs(p_nb[1] - p_nt[1]))
            far_h = float(abs(p_fb[1] - p_ft[1]))
        except Exception:
            pass

    is_valid = len(failures) == 0
    return StumpsCalibrationReport(
        status="VALID" if is_valid else "INVALID",
        is_valid=is_valid,
        near_wicket_detected=near_detected or (image_points is None),
        far_wicket_detected=far_detected or (image_points is None),
        near_wicket_landmarks=_landmark_dict(nb, nt),
        far_wicket_landmarks=_landmark_dict(fb, ft),
        near_confidence=near_confidence,
        far_confidence=far_confidence,
        near_height_px=near_h,
        far_height_px=far_h,
        wicket_distance_m=wicket_distance_m,
        wicket_distance_valid=dist_valid,
        camera_behind_near_wicket=behind_near,
        camera_distance_to_near_wicket_m=setback_m,
        camera_height_m=cam_height_m,
        reprojection_error_px=reproj_err,
        constraint_mode=constraint_mode,
        pitch_status=pitch_status,
        rejection_reason=failures[0] if failures else None,
        failures=failures,
    )


def evaluate_drs_line_calibration(
    stumps_report: StumpsCalibrationReport,
    camera_model: Optional[CameraModel],
    drs_line: Optional[DRSLine] = None,
    image_points: Optional[Dict[str, Optional[Tuple[float, float]]]] = None,
    stump_height_m: float = 0.711,
    max_reprojection_error_px: float = 6.0,
    require_in_bounds: bool = False,
) -> DRSLineCalibrationReport:
    """
    Executes Stage 2 (DRS Line Calibration) ONLY after Stage 1 Stumps Calibration succeeds.
    Generates/validates the 20.12m longitudinal line, direction, perspective, scale,
    reprojection error, uncertainty, and alignment with the camera coordinate frame & Stage 1 wickets.
    """
    if not stumps_report.is_valid or camera_model is None:
        reason = (
            f"INVALID_CAMERA_SETUP: Stage 2 DRS Line calibration blocked because Stage 1 Stumps calibration is INVALID "
            f"({stumps_report.rejection_reason or 'Stage 1 failed'})."
        )
        return DRSLineCalibrationReport(
            status="INVALID",
            is_valid=False,
            drs_line=drs_line,
            physical_distance_m=stumps_report.wicket_distance_m,
            geometrically_consistent_with_stage1=False,
            rejection_reason=reason,
            failures=[reason],
        )

    failures: List[str] = []
    nb = image_points.get("near_base") if image_points else None
    fb = image_points.get("far_base") if image_points else None

    if drs_line is None:
        if nb is None or fb is None:
            reason = "INVALID_CAMERA_SETUP: Cannot construct DRS line without near/far wicket base references."
            return DRSLineCalibrationReport(
                status="INVALID",
                is_valid=False,
                drs_line=None,
                physical_distance_m=stumps_report.wicket_distance_m,
                geometrically_consistent_with_stage1=False,
                rejection_reason=reason,
                failures=[reason],
            )
        drs_line = DRSLineValidator.validate(
            near_base=nb,
            far_base=fb,
            image_width=camera_model.width,
            image_height=camera_model.height,
            near_confidence=stumps_report.near_confidence,
            far_confidence=stumps_report.far_confidence,
        )

    # Basic physical & perspective checks on DRS line
    if abs(float(drs_line.real_distance_m) - 20.12) > 1e-3:
        failures.append(
            f"INVALID_CAMERA_SETUP: DRS line real_distance_m={drs_line.real_distance_m:.3f}m != 20.120m."
        )

    if drs_line.far_point[1] >= drs_line.near_point[1] or drs_line.pixel_length < 50.0:
        failures.append(
            f"INVALID_CAMERA_SETUP: DRS line perspective or pixel length invalid (len={drs_line.pixel_length:.1f}px)."
        )

    if not drs_line.is_valid:
        non_bounds_notes = [n for n in (drs_line.validation_notes or []) if "outside image bounds" not in n]
        if require_in_bounds or non_bounds_notes or not drs_line.validation_notes:
            notes = "; ".join(drs_line.validation_notes) if drs_line.validation_notes else "DRS line invalid"
            failures.append(f"INVALID_CAMERA_SETUP: {notes}")

    # Wicket base center alignment against Stage 1 landmarks
    wicket_align_err = None
    if nb is not None and fb is not None:
        d_near = math.hypot(drs_line.near_point[0] - nb[0], drs_line.near_point[1] - nb[1])
        d_far = math.hypot(drs_line.far_point[0] - fb[0], drs_line.far_point[1] - fb[1])
        wicket_align_err = max(d_near, d_far)
        if wicket_align_err > 8.0:
            failures.append(
                f"INVALID_CAMERA_SETUP: DRS line endpoints diverge from Stage 1 wicket centres by {wicket_align_err:.1f}px."
            )

    # Camera coordinate relationship & reprojection consistency along world Y-axis [0, 20.12, 0]
    p_a = np.asarray(camera_model.project_point(np.array([0.0, 0.0, 0.0])), dtype=np.float64)
    p_b = np.asarray(camera_model.project_point(np.array([0.0, 20.12, 0.0])), dtype=np.float64)
    e_a = float(np.linalg.norm(p_a - np.asarray(drs_line.near_point, dtype=np.float64)))
    e_b = float(np.linalg.norm(p_b - np.asarray(drs_line.far_point, dtype=np.float64)))
    line_reproj_err = 0.5 * (e_a + e_b)
    uncertainty_px = float(max(e_a, e_b))

    if line_reproj_err > max_reprojection_error_px:
        failures.append(
            f"INVALID_CAMERA_SETUP: DRS line camera reprojection error {line_reproj_err:.2f}px exceeds {max_reprojection_error_px:.2f}px."
        )

    proj_vec = p_b - p_a
    obs_vec = np.asarray([
        drs_line.far_point[0] - drs_line.near_point[0],
        drs_line.far_point[1] - drs_line.near_point[1],
    ], dtype=np.float64)
    proj_norm = float(np.linalg.norm(proj_vec))
    obs_norm = float(np.linalg.norm(obs_vec))
    axis_angle_err_deg = None
    if proj_norm > 1e-6 and obs_norm > 1e-6:
        cos_a = float(np.clip(np.dot(proj_vec, obs_vec) / (proj_norm * obs_norm), -1.0, 1.0))
        axis_angle_err_deg = float(math.degrees(math.acos(cos_a)))
        if axis_angle_err_deg > 8.0:
            failures.append(
                f"INVALID_CAMERA_SETUP: DRS line direction deviates {axis_angle_err_deg:.1f} deg from camera world axis."
            )

    near_scale = float(stumps_report.near_height_px / max(stump_height_m, 1e-6))
    far_scale = float(stumps_report.far_height_px / max(stump_height_m, 1e-6))
    persp_ratio = float(stumps_report.near_height_px / max(stumps_report.far_height_px, 1e-6))

    is_valid = len(failures) == 0
    return DRSLineCalibrationReport(
        status="VALID" if is_valid else "INVALID",
        is_valid=is_valid,
        drs_line=drs_line,
        physical_distance_m=float(drs_line.real_distance_m),
        pixel_length=float(drs_line.pixel_length),
        angle_deg=float(drs_line.angle_deg),
        direction_vector_2d=drs_line.direction_vector_2d,
        perspective_ratio=persp_ratio,
        near_scale_px_per_m=near_scale,
        far_scale_px_per_m=far_scale,
        camera_axis_alignment_error_deg=axis_angle_err_deg,
        wicket_alignment_error_px=wicket_align_err,
        reprojection_error_px=line_reproj_err,
        uncertainty_px=uncertainty_px,
        geometrically_consistent_with_stage1=is_valid,
        rejection_reason=failures[0] if failures else None,
        failures=failures,
    )
