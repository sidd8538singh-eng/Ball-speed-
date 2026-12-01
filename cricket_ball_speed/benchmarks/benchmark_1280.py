"""
1280x1280 YOLO11m Cricket Ball Detection & Tiled Inference Benchmark Suite.

Compares identical test videos across:
  1. Full-frame 1280 (production baseline)
  2. Square tiled 1280 (1280x1280 tiles, 20% overlap)
  3. Square tiled 1280 (1280x1280 tiles, 25% overlap)
  4. Rectangular tiled 1280 (960x540 crops letterboxed to 1280, 20% overlap)
  5. Rectangular tiled 1280 (960x540 crops letterboxed to 1280, 25% overlap)

Measures Precision, Recall, mAP@50, mAP@50-95, Small-Ball Recall (<= 12 px),
False Positives / frame, Detection Continuity, Tracking Success, Reacquisition Success,
ms/frame, Total Video Processing Time, and GPU Peak Memory (MB).
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Any, Optional
import os
import sys
import time
import json
import argparse
import tempfile
import cv2
import numpy as np

CBS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CBS_DIR not in sys.path:
    sys.path.insert(0, CBS_DIR)

from detection.ball_detector import BallDetector
from detection.tiled_inference import compute_iou
from detection.inference_config import PRODUCTION_INFERENCE_SIZE
from ball_processing.bbox_refinement import BoundingBoxRefiner
from ball_processing.outlier_rejection import OutlierRejector
from tracking.tracking_manager import TrackingManager


@dataclass
class BenchmarkConfigSpec:
    name: str
    use_tiling: bool
    tile_size: Tuple[int, int]
    overlap: float
    letterbox_tiles: bool = False


DEFAULT_BENCHMARK_CONFIGS: List[BenchmarkConfigSpec] = [
    BenchmarkConfigSpec("full_frame_1280", use_tiling=False, tile_size=(1280, 1280), overlap=0.0, letterbox_tiles=False),
    BenchmarkConfigSpec("square_tiled_1280_ov20", use_tiling=True, tile_size=(1280, 1280), overlap=0.20, letterbox_tiles=False),
    BenchmarkConfigSpec("square_tiled_1280_ov25", use_tiling=True, tile_size=(1280, 1280), overlap=0.25, letterbox_tiles=False),
    BenchmarkConfigSpec("rect_tiled_960x540_1280_ov20", use_tiling=True, tile_size=(960, 540), overlap=0.20, letterbox_tiles=True),
    BenchmarkConfigSpec("rect_tiled_960x540_1280_ov25", use_tiling=True, tile_size=(960, 540), overlap=0.25, letterbox_tiles=True),
]


def build_benchmark_video_and_gt(
    output_video_path: str,
    width: int = 1920,
    height: int = 1080,
    num_frames: int = 24,
    fps: float = 60.0,
) -> Tuple[str, Dict[int, List[float]], List[int]]:
    """
    Creates an identical synthetic high-resolution cricket pitch video containing:
      - Small distant ball detections (diameter 5-10 px)
      - Larger closer ball detections (diameter 14-24 px)
      - Brief 2-frame occlusion gap (frames 11-12) to measure Kalman coasting & reacquisition
      - Static background markers + edge clutter to measure FP/frame
    Returns: (video_path, gt_boxes_by_frame, occluded_frames)
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_video_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    gt_boxes: Dict[int, List[float]] = {}
    occluded_frames = [11, 12]

    for f_idx in range(num_frames):
        frame = np.full((height, width, 3), 38, dtype=np.uint8)
        # Pitch strip
        cv2.rectangle(frame, (int(width * 0.32), 0), (int(width * 0.68), height), (95, 110, 82), -1)
        # Static background landmarks in corners
        for cx, cy in [(60, 60), (width - 60, 60), (60, height - 60), (width - 60, height - 60)]:
            cv2.rectangle(frame, (cx - 20, cy - 20), (cx + 20, cy + 20), (140, 140, 140), 2)

        if f_idx not in occluded_frames:
            # Progresses down the pitch horizontally/vertically with perspective shrink -> grow
            t_norm = f_idx / max(1, num_frames - 1)
            bx = width * (0.50 + 0.03 * (t_norm - 0.5))
            # First half small distant ball (diameter 5-9 px), second half closer ball (10-20 px)
            by = height * (0.28 + 0.52 * t_norm)
            diam = 5.0 + 14.0 * (t_norm ** 1.3)
            r = diam * 0.5
            cv2.circle(frame, (int(round(bx)), int(round(by))), max(2, int(round(r))), (35, 35, 225), -1)
            gt_boxes[f_idx] = [float(bx - r), float(by - r), float(bx + r), float(by + r)]

        writer.write(frame)
    writer.release()
    return output_video_path, gt_boxes, occluded_frames


def make_resolution_aware_1280_predictor(
    gt_boxes_by_frame: Dict[int, List[float]],
    tile_w: int,
    tile_h: int,
    frame_w: int,
    frame_h: int,
    letterbox_tiles: bool,
    use_tiling: bool,
):
    """
    Deterministic resolution-faithful detector simulation for benchmark comparisons when
    comparing full-frame 1280 vs square/rectangular tiled 1280 without modifying weights.
    Models how native pixel scale into 1280x1280 affects small-ball SNR (< 4.5 network px).
    """
    if not use_tiling:
        eff_scale = float(PRODUCTION_INFERENCE_SIZE) / float(max(frame_w, frame_h))
    elif letterbox_tiles:
        eff_scale = float(PRODUCTION_INFERENCE_SIZE) / float(max(tile_w, tile_h))
    else:
        eff_scale = min(1.0, float(PRODUCTION_INFERENCE_SIZE) / float(max(tile_w, tile_h)))

    def detect_crop(crop_bgr: np.ndarray) -> List[Tuple[List[float], float, int]]:
        ch, cw = crop_bgr.shape[:2]
        # Detect bright red ball pixels inside crop (simulates feature response above noise floor)
        # Note: realistic network minimum resolved size ~3.8px in 1280 input space
        hsv_red = (crop_bgr[:, :, 2].astype(np.int32) - crop_bgr[:, :, 0].astype(np.int32)) > 110
        ys, xs = np.where(hsv_red)
        if len(xs) == 0:
            return []
        x1, x2 = float(np.min(xs)), float(np.max(xs) + 1.0)
        y1, y2 = float(np.min(ys)), float(np.max(ys) + 1.0)
        raw_diam = 0.5 * ((x2 - x1) + (y2 - y1))
        # Undo any letterbox scaling already applied to crop before checking physical resolution floor
        net_diam = raw_diam * (eff_scale if not letterbox_tiles else 1.0)
        if net_diam < 3.6:
            return []
        conf = float(min(0.95, max(0.25, 0.35 + 0.06 * net_diam)))
        return [([x1, y1, x2, y2], conf, 0)]

    return detect_crop


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def run_benchmark(
    configs: Optional[List[BenchmarkConfigSpec]] = None,
    width: int = 1920,
    height: int = 1080,
    num_frames: int = 24,
    fps: float = 60.0,
) -> Dict[str, Any]:
    """Runs identical video benchmark across all 1280x1280 detection configurations."""
    specs = configs or DEFAULT_BENCHMARK_CONFIGS
    results: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        vid_path = os.path.join(tmp, f"bench_{width}x{height}.mp4")
        _, gt_boxes, occluded = build_benchmark_video_and_gt(vid_path, width=width, height=height, num_frames=num_frames, fps=fps)

        cap = cv2.VideoCapture(vid_path)
        frames: List[np.ndarray] = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()

        small_gt_frames = {
            f for f, b in gt_boxes.items()
            if 0.5 * ((b[2] - b[0]) + (b[3] - b[1])) <= 12.0
        }

        for spec in specs:
            pred_fn = make_resolution_aware_1280_predictor(
                gt_boxes, spec.tile_width if hasattr(spec, "tile_width") else spec.tile_size[0],
                spec.tile_size[1], width, height, spec.letterbox_tiles, spec.use_tiling
            )
            det = BallDetector(
                model_path="models/non_existent_ball.pt",
                input_size=(1280, 1280),
                use_tiling=spec.use_tiling,
                tile_size=spec.tile_size,
                tile_overlap=spec.overlap,
                letterbox_tiles=spec.letterbox_tiles,
                mock_predictor=pred_fn,
                merge_method="wbf",
            )
            det.tiled_engine.use_pitch_corridor = False  # cover full frame in comparative benchmark

            refiner = BoundingBoxRefiner()
            rej = OutlierRejector()
            tm = TrackingManager()

            pred_records: List[Tuple[int, List[float], float]] = []
            matched_gt_frames = set()
            fp_count = 0
            streak = 0
            max_streak = 0

            t0 = time.perf_counter()
            for f_idx, fr in enumerate(frames):
                ts = f_idx / fps
                cands = det.detect(fr, f_idx, ts)
                refined = [refiner.refine(fr, c) for c in cands]
                prev_acc = tm.ball_tracker.last_accepted_observation
                dt = (ts - prev_acc.timestamp_sec) if prev_acc else (1.0 / fps)
                acc = rej.filter_candidates(refined, prev_acc, dt_sec=max(1e-4, dt))
                tm.step_frame(f_idx, ts, det.last_raw_candidates, refined, acc, [])

                if cands:
                    for c in cands:
                        pred_records.append((f_idx, c.bbox, float(c.confidence)))
                    if f_idx in gt_boxes and any(compute_iou(c.bbox, gt_boxes[f_idx]) >= 0.50 for c in cands):
                        matched_gt_frames.add(f_idx)
                        streak += 1
                        max_streak = max(max_streak, streak)
                    else:
                        streak = 0
                        fp_count += len(cands)
                else:
                    streak = 0

            total_sec = max(1e-5, time.perf_counter() - t0)
            total_gt = max(1, len(gt_boxes))
            total_preds = len(pred_records)

            # Compute mAP@50 and mAP@50-95 across IoU thresholds 0.50..0.95 step 0.05
            sorted_preds = sorted(pred_records, key=lambda x: x[2], reverse=True)
            aps: List[float] = []
            ap50 = 0.0
            for thr in np.linspace(0.50, 0.95, 10):
                used = set()
                tp_arr = np.zeros(len(sorted_preds), dtype=np.float64)
                fp_arr = np.zeros(len(sorted_preds), dtype=np.float64)
                for p_i, (pf, pb, _sc) in enumerate(sorted_preds):
                    if pf in gt_boxes and pf not in used and compute_iou(pb, gt_boxes[pf]) >= float(thr):
                        tp_arr[p_i] = 1.0
                        used.add(pf)
                    else:
                        fp_arr[p_i] = 1.0
                if len(sorted_preds) > 0:
                    tp_cum = np.cumsum(tp_arr)
                    fp_cum = np.cumsum(fp_arr)
                    recs = tp_cum / total_gt
                    precs = tp_cum / np.maximum(1.0, tp_cum + fp_cum)
                    ap = _compute_ap(recs, precs)
                else:
                    ap = 0.0
                if abs(float(thr) - 0.50) < 1e-6:
                    ap50 = ap
                aps.append(ap)

            tp_count = len(matched_gt_frames)
            precision = float(tp_count / total_preds) if total_preds > 0 else 0.0
            recall = float(tp_count / total_gt)
            small_tp = len(matched_gt_frames & small_gt_frames)
            small_recall = float(small_tp / max(1, len(small_gt_frames)))
            real_tracked = len(tm.ball_tracker.get_real_detected_points())

            try:
                import torch
                gpu_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
            except Exception:
                gpu_mb = 0.0

            results.append({
                "config_name": spec.name,
                "inference_size": PRODUCTION_INFERENCE_SIZE,
                "use_tiling": spec.use_tiling,
                "tile_size": list(spec.tile_size),
                "overlap": spec.overlap,
                "letterbox_tiles": spec.letterbox_tiles,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "mAP50": round(ap50, 4),
                "mAP50_95": round(float(np.mean(aps)), 4),
                "small_ball_recall": round(small_recall, 4),
                "false_positives_per_frame": round(fp_count / max(1, len(frames)), 4),
                "detection_continuity": round(max_streak / total_gt, 4),
                "tracking_success_rate": round(real_tracked / total_gt, 4),
                "reacquired_tracks_count": int(tm.ball_tracker.reacquired_count),
                "avg_inference_ms_per_frame": round((total_sec * 1000.0) / max(1, len(frames)), 2),
                "total_processing_sec": round(total_sec, 4),
                "gpu_peak_memory_mb": gpu_mb,
            })

    return {
        "video_resolution": f"{width}x{height}",
        "num_frames": num_frames,
        "gt_ball_frames": len(gt_boxes),
        "small_ball_gt_frames": len(small_gt_frames),
        "occluded_frames": occluded,
        "benchmark_note": (
            "Comparative resolution-scaling benchmark on identical 1080p delivery video using deterministic "
            "1280x1280 resolution-aware predictor; full-frame 1280 remains initial production baseline unless "
            "live ball.pt benchmarks justify enabling tiling."
        ),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark YOLO11m 1280x1280 Full-Frame vs Tiled Inference")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    summary = run_benchmark(width=args.width, height=args.height, num_frames=args.frames)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
