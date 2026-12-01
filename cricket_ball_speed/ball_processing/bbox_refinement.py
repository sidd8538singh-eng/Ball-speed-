"""
Bounding Box Refinement: Sub-pixel center refinement and contour analysis.
Extracts localized image patch around ball candidate to compute precise sub-pixel centroid.
Preserves raw observations intact without modification.
"""

from typing import Optional, Tuple
import cv2
import numpy as np

from .ball_observations import BallObservation


class BoundingBoxRefiner:
    """
    Refines crude YOLO ball bounding boxes into sub-pixel accurate centroids
    using image moments, Otsu/adaptive thresholding, and contour circularity.
    """

    def __init__(self, padding_px: int = 4):
        self.padding = padding_px

    def refine(self, frame_bgr: np.ndarray, raw_obs: BallObservation) -> BallObservation:
        """
        Produces a new refined BallObservation while leaving raw_obs untouched.
        """
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = raw_obs.bbox

        # Expand patch with padding
        px1 = max(0, int(round(x1 - self.padding)))
        py1 = max(0, int(round(y1 - self.padding)))
        px2 = min(w, int(round(x2 + self.padding)))
        py2 = min(h, int(round(y2 + self.padding)))

        patch = frame_bgr[py1:py2, px1:px2]
        if patch.size == 0 or patch.shape[0] < 3 or patch.shape[1] < 3:
            return raw_obs

        # Convert to grayscale
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)

        # High-contrast threshold (ball is typically bright red, white, or pink against pitch/grass)
        # Using Otsu or inverted Otsu depending on contrast
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Invert if ball is darker than background
        if np.mean(thresh) > 127:
            thresh = cv2.bitwise_not(thresh)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        refined_cx = raw_obs.center[0]
        refined_cy = raw_obs.center[1]
        refined_diam = raw_obs.apparent_diameter_px
        refinement_applied = False
        circularity = 0.0
        contrast_ratio = float(np.std(blurred) / max(1.0, np.mean(blurred)))

        if contours and contrast_ratio >= 0.04:
            # Find contour closest to original center with plausible ball area & circularity
            local_cx_target = raw_obs.center[0] - px1
            local_cy_target = raw_obs.center[1] - py1
            raw_area = max(1.0, raw_obs.width * raw_obs.height)

            best_contour = None
            min_dist = float("inf")
            for c in contours:
                area = float(cv2.contourArea(c))
                if area < 2.0 or area > raw_area * 2.5:
                    continue
                perim = float(cv2.arcLength(c, True))
                circ = float((4.0 * np.pi * area) / max(1e-5, perim * perim))
                M = cv2.moments(c)
                if M["m00"] > 1e-4:
                    mcx = M["m10"] / M["m00"]
                    mcy = M["m01"] / M["m00"]
                    dist = np.hypot(mcx - local_cx_target, mcy - local_cy_target)
                    if dist < min_dist:
                        min_dist = dist
                        best_contour = (mcx, mcy, c, circ)

            if best_contour is not None and min_dist < max(raw_obs.width, raw_obs.height) * 0.75:
                mcx, mcy, c, circ = best_contour
                refined_cx = float(mcx + px1)
                refined_cy = float(mcy + py1)
                circularity = circ
                refinement_applied = True

                # Fit minimum enclosing circle for refined diameter when reasonably compact
                _, radius = cv2.minEnclosingCircle(c)
                if radius > 1.0 and circ >= 0.25:
                    refined_diam = float(radius * 2.0)

        # Centre uncertainty estimation (never claim subpixel precision without contour & contrast validation)
        subpixel_validated = bool(refinement_applied and circularity >= 0.45 and contrast_ratio >= 0.08)
        if subpixel_validated:
            precision_mode = "VALIDATED_SUBPIXEL_CONTOUR"
            center_uncertainty_px = float(max(0.25, 0.85 * (1.0 - min(1.0, circularity)) + 0.15))
        else:
            precision_mode = "BBOX_CENTROID_UNVALIDATED"
            center_uncertainty_px = float(max(0.75, 0.15 * max(raw_obs.width, raw_obs.height)))

        # Build refined observation
        half_w = (raw_obs.width / 2.0)
        half_h = (raw_obs.height / 2.0)
        refined_bbox = [
            refined_cx - half_w,
            refined_cy - half_h,
            refined_cx + half_w,
            refined_cy + half_h
        ]

        tile_id = raw_obs.extra.get("tile_id", raw_obs.detection_source)
        orig_bbox = list(raw_obs.extra.get("original_bbox", raw_obs.bbox))
        orig_center = list(raw_obs.extra.get("original_center", raw_obs.center))

        refined_obs = BallObservation(
            frame_index=raw_obs.frame_index,
            timestamp_sec=raw_obs.timestamp_sec,
            bbox=refined_bbox,
            confidence=raw_obs.confidence,
            center=[refined_cx, refined_cy],
            width=raw_obs.width,
            height=raw_obs.height,
            apparent_diameter_px=refined_diam,
            detection_source="refined" if refinement_applied else raw_obs.detection_source,
            acceptance_status="PENDING",
            quality_score=raw_obs.quality_score,
            extra={
                **raw_obs.extra,
                "tile_id": tile_id,
                "original_bbox": orig_bbox,
                "refined_bbox": list(refined_bbox),
                "original_center": orig_center,
                "refined_center": [refined_cx, refined_cy],
                "raw_center": raw_obs.center,
                "raw_bbox": raw_obs.bbox,
                "raw_apparent_diameter_px": raw_obs.apparent_diameter_px,
                "refinement_applied": refinement_applied,
                "subpixel_precision_validated": subpixel_validated,
                "precision_mode": precision_mode,
                "center_uncertainty_px": round(center_uncertainty_px, 3),
                "circularity": round(circularity, 3),
                "contrast_ratio": round(contrast_ratio, 3),
            }
        )
        return refined_obs

    @staticmethod
    def check_temporal_consistency(
        curr_obs: BallObservation,
        prev_obs: Optional[BallObservation],
        max_jump_px: float = 160.0,
        max_size_ratio: float = 3.0,
    ) -> bool:
        """Checks short-term spatial & scale consistency without fabricating positions."""
        if prev_obs is None:
            curr_obs.extra["temporal_consistent"] = True
            return True
        du = float(curr_obs.center[0] - prev_obs.center[0])
        dv = float(curr_obs.center[1] - prev_obs.center[1])
        dist = float(np.hypot(du, dv))
        d_prev = max(1.0, float(prev_obs.apparent_diameter_px))
        d_curr = max(1.0, float(curr_obs.apparent_diameter_px))
        size_ratio = max(d_curr / d_prev, d_prev / d_curr)
        is_ok = (dist <= max_jump_px) and (size_ratio <= max_size_ratio)
        curr_obs.extra["temporal_consistent"] = bool(is_ok)
        curr_obs.extra["interframe_delta_px"] = round(dist, 3)
        return bool(is_ok)
