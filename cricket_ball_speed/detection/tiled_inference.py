"""
Tiled Inference: Overlapping image slicing, optional upscaling, coordinate restoration,
and cross-tile Non-Maximum Suppression (NMS) for small cricket ball detection.
Enables accurate detection of distant tiny balls (4-20 pixels) in high-resolution frames (1080p, 4K).
"""

from typing import List, Tuple, Dict, Any, Callable, Optional
import numpy as np
import cv2
import logging

from ball_processing.ball_observations import BallObservation
from .inference_config import PRODUCTION_INFERENCE_SIZE, PRODUCTION_INPUT_SIZE, coerce_1280_size

logger = logging.getLogger("CricketBallSpeed.TiledInference")


def compute_tiles(
    img_w: int,
    img_h: int,
    tile_w: int = PRODUCTION_INFERENCE_SIZE,
    tile_h: int = PRODUCTION_INFERENCE_SIZE,
    overlap_x: float = 0.20,
    overlap_y: float = 0.20
) -> List[Tuple[int, int, int, int]]:
    """
    Computes overlapping tile bounding boxes [x1, y1, x2, y2] covering the entire frame.
    Guarantees full coverage of frame boundaries without clipping.
    """
    tile_w = min(tile_w, img_w)
    tile_h = min(tile_h, img_h)

    stride_x = max(1, int(round(tile_w * (1.0 - overlap_x))))
    stride_y = max(1, int(round(tile_h * (1.0 - overlap_y))))

    tiles: List[Tuple[int, int, int, int]] = []
    y1 = 0
    while y1 < img_h:
        y2 = min(y1 + tile_h, img_h)
        if y2 - y1 < tile_h and y1 > 0:
            y1 = max(0, img_h - tile_h)
            y2 = img_h

        x1 = 0
        while x1 < img_w:
            x2 = min(x1 + tile_w, img_w)
            if x2 - x1 < tile_w and x1 > 0:
                x1 = max(0, img_w - tile_w)
                x2 = img_w

            tiles.append((int(x1), int(y1), int(x2), int(y2)))
            if x2 >= img_w:
                break
            x1 += stride_x

        if y2 >= img_h:
            break
        y1 += stride_y

    return tiles


def compute_pitch_corridor_tiles(
    img_w: int,
    img_h: int,
    corridor_x_min_ratio: float = 0.15,
    corridor_x_max_ratio: float = 0.85,
    tile_w: int = PRODUCTION_INFERENCE_SIZE,
    tile_h: int = PRODUCTION_INFERENCE_SIZE,
    overlap_x: float = 0.20,
    overlap_y: float = 0.25,
) -> List[Tuple[int, int, int, int]]:
    """
    Computes overlapping high-resolution tiles restricted to the pitch corridor
    [corridor_x_min_ratio * W, corridor_x_max_ratio * W] x [0, H].
    Tiles are sliced to <= tile_w x tile_h so small balls (2-5 px) are NEVER
    downscaled before YOLO inference.
    """
    cx1 = max(0, int(round(img_w * max(0.0, corridor_x_min_ratio))))
    cx2 = min(img_w, int(round(img_w * min(1.0, corridor_x_max_ratio))))
    roi_w = cx2 - cx1
    if roi_w <= 64:
        cx1, cx2 = 0, img_w
        roi_w = img_w

    local_tiles = compute_tiles(
        roi_w,
        img_h,
        tile_w=min(tile_w, roi_w),
        tile_h=min(tile_h, img_h),
        overlap_x=overlap_x,
        overlap_y=overlap_y,
    )
    return [(cx1 + tx1, ty1, cx1 + tx2, ty2) for (tx1, ty1, tx2, ty2) in local_tiles]


def letterbox_tile(
    crop_bgr: np.ndarray,
    target_size: Tuple[int, int] = PRODUCTION_INPUT_SIZE,
    pad_color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, float, float]:
    """
    Resizes and letterboxes a square or rectangular tile crop into target_size (1280x1280)
    without distorting aspect ratio.
    Returns (letterboxed_img, scale, pad_left, pad_top).
    """
    th, tw = int(target_size[1]), int(target_size[0])
    ch, cw = crop_bgr.shape[:2]
    if ch <= 0 or cw <= 0:
        return np.full((th, tw, 3), pad_color, dtype=np.uint8), 1.0, 0.0, 0.0

    scale = min(tw / float(cw), th / float(ch))
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))

    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_LINEAR
    resized = crop_bgr if (new_w == cw and new_h == ch) else cv2.resize(crop_bgr, (new_w, new_h), interpolation=interp)

    dw = tw - new_w
    dh = th - new_h
    pad_left = int(dw // 2)
    pad_right = int(dw - pad_left)
    pad_top = int(dh // 2)
    pad_bottom = int(dh - pad_top)

    if dw != 0 or dh != 0:
        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=pad_color
        )
    else:
        padded = resized

    return padded, float(scale), float(pad_left), float(pad_top)


def restore_tile_coordinates(
    crop_bbox: List[float],
    tile_x1: float,
    tile_y1: float,
    upscale_factor: float = 1.0,
    pad_left: float = 0.0,
    pad_top: float = 0.0,
    frame_w: Optional[int] = None,
    frame_h: Optional[int] = None,
) -> List[float]:
    """
    Restores bounding box [x1, y1, x2, y2] from a tile / letterboxed 1280x1280 crop
    back into original video frame pixel coordinates.

    Mathematical mapping:
        x_orig = tile_x1 + ((x_crop - pad_left) / scale)
        y_orig = tile_y1 + ((y_crop - pad_top) / scale)
    """
    s = max(1e-6, float(upscale_factor))
    x1, y1, x2, y2 = crop_bbox
    orig_x1 = float(tile_x1) + ((float(x1) - float(pad_left)) / s)
    orig_y1 = float(tile_y1) + ((float(y1) - float(pad_top)) / s)
    orig_x2 = float(tile_x1) + ((float(x2) - float(pad_left)) / s)
    orig_y2 = float(tile_y1) + ((float(y2) - float(pad_top)) / s)
    if frame_w is not None and frame_h is not None:
        orig_x1 = max(0.0, min(float(frame_w), orig_x1))
        orig_x2 = max(orig_x1 + 0.1, min(float(frame_w), orig_x2))
        orig_y1 = max(0.0, min(float(frame_h), orig_y1))
        orig_y2 = max(orig_y1 + 0.1, min(float(frame_h), orig_y2))
    return [orig_x1, orig_y1, orig_x2, orig_y2]


def apply_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.40
) -> List[int]:
    """
    Standard Non-Maximum Suppression (NMS) over bounding boxes [x1, y1, x2, y2].
    Returns indices of kept boxes in descending score order.
    """
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        union = areas[i] + areas[order[1:]] - inter
        iou = inter / np.maximum(union, 1e-6)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    """Computes Intersection over Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / max(union, 1e-6)


def merge_candidate_observations(
    candidates: List[BallObservation],
    iou_threshold: float = 0.35,
    merge_method: str = "wbf",
) -> List[BallObservation]:
    """
    Removes duplicate detections resulting from overlapping tiles and full-frame inference.
    Supports weighted box fusion ("wbf") or strict score-ranked NMS ("nms").
    Preserves full auditability: original bbox, merged_sources, corroboration_count, and tile IDs.
    """
    if not candidates:
        return []
    if len(candidates) == 1:
        c = candidates[0]
        if "merged_sources" not in c.extra:
            c.extra["merged_sources"] = [c.detection_source]
        c.extra.setdefault("original_bbox", list(c.bbox))
        c.extra.setdefault("original_center", list(c.center))
        c.extra.setdefault("tile_id", c.detection_source)
        c.extra.setdefault("corroboration_count", 1)
        return [c]

    boxes = np.array([c.bbox for c in candidates], dtype=np.float32)
    scores = np.array([c.confidence for c in candidates], dtype=np.float32)

    keep_indices = apply_nms(boxes, scores, iou_threshold=iou_threshold)
    kept_observations: List[BallObservation] = []

    for idx in keep_indices:
        primary = candidates[idx]
        cluster = [primary]
        merged_sources = [primary.detection_source]
        tile_ids = [primary.extra.get("tile_id", primary.detection_source)]

        for other_idx, other in enumerate(candidates):
            if other_idx != idx and compute_iou(primary.bbox, other.bbox) > iou_threshold:
                cluster.append(other)
                merged_sources.append(other.detection_source)
                tile_ids.append(other.extra.get("tile_id", other.detection_source))

        orig_bbox = list(primary.extra.get("original_bbox", primary.bbox))
        orig_center = list(primary.extra.get("original_center", primary.center))

        if merge_method == "wbf" and len(cluster) > 1:
            weights = np.array([max(1e-4, float(c.confidence)) for c in cluster], dtype=np.float64)
            w_sum = float(np.sum(weights))
            cls_boxes = np.array([c.bbox for c in cluster], dtype=np.float64)
            fused_xyxy = (cls_boxes * weights[:, None]).sum(axis=0) / w_sum
            fused_obs = BallObservation.from_bbox(
                frame_idx=primary.frame_index,
                timestamp_sec=primary.timestamp_sec,
                bbox=fused_xyxy.tolist(),
                confidence=float(primary.confidence),
                detection_source=primary.detection_source,
            )
            fused_obs.extra = {
                **primary.extra,
                "original_bbox": orig_bbox,
                "original_center": orig_center,
                "tile_id": primary.extra.get("tile_id", primary.detection_source),
                "merged_sources": list(dict.fromkeys(merged_sources)),
                "merged_tile_ids": list(dict.fromkeys(tile_ids)),
                "corroboration_count": len(set(merged_sources)),
                "merge_method": "wbf",
            }
            kept_observations.append(fused_obs)
        else:
            primary.extra["original_bbox"] = orig_bbox
            primary.extra["original_center"] = orig_center
            primary.extra.setdefault("tile_id", primary.detection_source)
            primary.extra["merged_sources"] = list(set(merged_sources))
            primary.extra["merged_tile_ids"] = list(dict.fromkeys(tile_ids))
            primary.extra["corroboration_count"] = len(primary.extra["merged_sources"])
            primary.extra["merge_method"] = "nms"
            kept_observations.append(primary)

    return kept_observations


class TiledInferenceEngine:
    """
    Orchestrates 1280x1280 tiled inference over high-resolution video frames.
    Supports square and rectangular tiles, boundary padding, optional letterboxing
    to 1280x1280 model input, exact coordinate restoration, and WBF/NMS merging.
    """

    def __init__(
        self,
        tile_width: int = PRODUCTION_INFERENCE_SIZE,
        tile_height: int = PRODUCTION_INFERENCE_SIZE,
        overlap_x: float = 0.20,
        overlap_y: float = 0.20,
        upscale_factor: float = 1.0,
        nms_iou_threshold: float = 0.35,
        min_confidence: float = 0.12,
        use_pitch_corridor: bool = False,
        model_inference_size: int = PRODUCTION_INFERENCE_SIZE,
        pad_boundaries: bool = True,
        letterbox_to_model: bool = False,
        merge_method: str = "wbf",
    ):
        self.tile_w = int(tile_width)
        self.tile_h = int(tile_height)
        self.overlap_x = float(overlap_x)
        self.overlap_y = float(overlap_y)
        self.upscale_factor = max(1.0, float(upscale_factor))
        self.nms_iou = float(nms_iou_threshold)
        self.min_conf = float(min_confidence)
        self.use_pitch_corridor = bool(use_pitch_corridor)
        self.model_inference_size = coerce_1280_size(model_inference_size)
        self.pad_boundaries = bool(pad_boundaries)
        self.letterbox_to_model = bool(letterbox_to_model)
        self.merge_method = merge_method
        self.corridor_x_min_ratio = 0.15
        self.corridor_x_max_ratio = 0.85

    def set_corridor_ratios(self, x_min_ratio: float, x_max_ratio: float):
        """Updates horizontal pitch corridor bounds from calibrated DRS/pitch geometry."""
        lo = float(max(0.0, min(0.85, x_min_ratio)))
        hi = float(min(1.0, max(lo + 0.15, x_max_ratio)))
        self.corridor_x_min_ratio = lo
        self.corridor_x_max_ratio = hi

    def get_tiles(self, img_w: int, img_h: int) -> List[Tuple[int, int, int, int]]:
        """Returns tile bounding boxes for the given image dimensions."""
        if self.use_pitch_corridor:
            return compute_pitch_corridor_tiles(
                img_w,
                img_h,
                corridor_x_min_ratio=self.corridor_x_min_ratio,
                corridor_x_max_ratio=self.corridor_x_max_ratio,
                tile_w=self.tile_w,
                tile_h=self.tile_h,
                overlap_x=self.overlap_x,
                overlap_y=self.overlap_y,
            )
        return compute_tiles(img_w, img_h, self.tile_w, self.tile_h, self.overlap_x, self.overlap_y)

    def _prepare_tile_with_meta(
        self,
        frame_bgr: np.ndarray,
        tile_coords: Tuple[int, int, int, int]
    ) -> Tuple[np.ndarray, float, float, float]:
        """
        Extracts tile crop from original frame, applies boundary padding if smaller than
        target tile size, optional upscaling, and optional letterboxing to 1280x1280.
        Returns: (prepared_crop, total_scale, pad_left, pad_top)
        """
        tx1, ty1, tx2, ty2 = tile_coords
        crop = frame_bgr[ty1:ty2, tx1:tx2]
        h, w = crop.shape[:2]
        if crop.size == 0:
            return crop, 1.0, 0.0, 0.0

        # Boundary padding on right/bottom keeps (tx1, ty1) anchor exact
        if self.pad_boundaries and (w < self.tile_w or h < self.tile_h):
            pad_r = max(0, self.tile_w - w)
            pad_b = max(0, self.tile_h - h)
            crop = cv2.copyMakeBorder(
                crop, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(114, 114, 114)
            )
            h, w = crop.shape[:2]

        scale = 1.0
        if self.upscale_factor > 1.001:
            new_w = int(round(w * self.upscale_factor))
            new_h = int(round(h * self.upscale_factor))
            crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            scale = self.upscale_factor

        pad_left, pad_top = 0.0, 0.0
        if self.letterbox_to_model:
            crop, lb_scale, pad_left, pad_top = letterbox_tile(
                crop, target_size=(self.model_inference_size, self.model_inference_size)
            )
            scale = scale * lb_scale

        return crop, float(scale), float(pad_left), float(pad_top)

    def extract_and_prepare_tile(
        self,
        frame_bgr: np.ndarray,
        tile_coords: Tuple[int, int, int, int]
    ) -> Tuple[np.ndarray, float]:
        """Backward-compatible helper returning (processed_tile_crop, active_scale)."""
        crop, scale, _, _ = self._prepare_tile_with_meta(frame_bgr, tile_coords)
        return crop, scale

    def process_tiled_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_sec: float,
        predict_fn: Callable[[np.ndarray], List[Tuple[List[float], float, int]]],
        target_classes: Optional[List[int]] = None,
        predict_batch_fn: Optional[Callable[[List[np.ndarray]], List[List[Tuple[List[float], float, int]]]]] = None,
        extra_rois: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> Tuple[List[BallObservation], List[BallObservation]]:
        """
        Executes 1280x1280 tiled inference across overlapping tiles (supporting batch prediction).
        Maps all detections back into original video frame pixel coordinates.
        """
        h, w = frame_bgr.shape[:2]
        tiles = list(self.get_tiles(w, h))
        if extra_rois:
            for rx1, ry1, rx2, ry2 in extra_rois:
                cx1, cy1 = max(0, int(rx1)), max(0, int(ry1))
                cx2, cy2 = min(w, int(rx2)), min(h, int(ry2))
                if (cx2 - cx1) >= 64 and (cy2 - cy1) >= 64:
                    tiles.append((cx1, cy1, cx2, cy2))

        prepared: List[Tuple[int, Tuple[int, int, int, int], np.ndarray, float, float, float]] = []
        for t_idx, tile_coords in enumerate(tiles):
            crop, scale, pad_left, pad_top = self._prepare_tile_with_meta(frame_bgr, tile_coords)
            if crop.size > 0:
                prepared.append((t_idx, tile_coords, crop, scale, pad_left, pad_top))

        if not prepared:
            return [], []

        if predict_batch_fn is not None:
            batch_preds = predict_batch_fn([item[2] for item in prepared])
        else:
            batch_preds = [predict_fn(item[2]) for item in prepared]

        raw_candidates: List[BallObservation] = []
        for (t_idx, tile_coords, _, scale, pad_left, pad_top), detections in zip(prepared, batch_preds):
            tx1, ty1, tx2, ty2 = tile_coords
            tile_id = f"tile_{t_idx}_x{tx1}_y{ty1}"
            for xyxy_crop, conf, cls_id in detections:
                if target_classes and cls_id not in target_classes:
                    continue
                if conf < self.min_conf:
                    continue

                global_xyxy = restore_tile_coordinates(
                    xyxy_crop,
                    tx1,
                    ty1,
                    upscale_factor=scale,
                    pad_left=pad_left,
                    pad_top=pad_top,
                    frame_w=w,
                    frame_h=h,
                )
                source_tag = f"tile_x{tx1}_y{ty1}" if self.upscale_factor <= 1.001 else f"tile_x{tx1}_y{ty1}_up{self.upscale_factor:.1f}x"

                obs = BallObservation.from_bbox(
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    bbox=global_xyxy,
                    confidence=conf,
                    detection_source=source_tag
                )
                obs.extra["tile_id"] = tile_id
                obs.extra["source_tile_bbox"] = [int(tx1), int(ty1), int(tx2), int(ty2)]
                obs.extra["inference_size"] = self.model_inference_size
                obs.extra["original_bbox"] = list(obs.bbox)
                obs.extra["original_center"] = list(obs.center)
                raw_candidates.append(obs)

        merged_candidates = merge_candidate_observations(
            raw_candidates, iou_threshold=self.nms_iou, merge_method=self.merge_method
        )
        return merged_candidates, raw_candidates
