"""
Video metadata extraction and encapsulation.
Handles resolution, frame rate, duration, codec, timestamps, and integrity hashing.
"""

from dataclasses import dataclass, field
import hashlib
import os
from typing import Dict, Any, Optional
import cv2


@dataclass
class VideoMetadata:
    """Represents all critical metadata extracted from a video source."""
    file_path: str
    file_name: str
    file_hash: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    codec: str
    is_vfr: bool = False
    rotation: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(self.height, 1)

    def is_valid_framerate(self, min_fps: float = 1.0) -> bool:
        """Verifies if the video meets the minimum frame rate requirement."""
        return self.fps >= min_fps and self.fps <= 500.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "file_name": self.file_name,
            "file_hash": self.file_hash,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "total_frames": self.total_frames,
            "duration_seconds": round(self.duration_seconds, 4),
            "codec": self.codec,
            "is_vfr": self.is_vfr,
            "rotation": self.rotation,
            "extra": self.extra,
        }


def compute_file_hash(path: str, chunk_size: int = 1048576) -> str:
    """Computes a fast, collision-resistant hash of video file header, tail, and size."""
    try:
        file_size = os.path.getsize(path)
        sha256 = hashlib.sha256()
        sha256.update(str(file_size).encode("utf-8"))
        with open(path, "rb") as f:
            # First 1MB
            sha256.update(f.read(chunk_size))
            if file_size > chunk_size * 2:
                f.seek(max(0, file_size - chunk_size))
                sha256.update(f.read(chunk_size))
        return sha256.hexdigest()
    except Exception:
        # Fallback to standard hash if seeking fails
        sha256 = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                sha256.update(chunk)
        return sha256.hexdigest()


def extract_video_metadata(video_path: str) -> VideoMetadata:
    """
    Extracts video metadata using OpenCV with robust fallbacks.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found at: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video file: {video_path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        
        # Decode FOURCC
        codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip()
        if not codec or codec == "\x00\x00\x00\x00":
            codec = "UNKNOWN"

        # Check for 0 or corrupt fps — do NOT substitute a hardcoded value.
        # Probe container presentation timestamps (PTS) to detect VFR and/or establish
        # a timestamp-based FPS fallback when CAP_PROP_FPS is missing/invalid.
        fps_reliable = True
        fps_source = "header"
        if fps <= 0.0 or fps != fps or fps < 1.0 or fps > 500.0:  # NaN check included
            fps = 0.0
            fps_reliable = False
            fps_source = "unavailable"

        is_vfr = False
        sampled_pts: list = []
        probe_limit = min(max(total_frames, 15), 15)
        for _ in range(probe_limit):
            ret, _ = cap.read()
            if not ret:
                break
            pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if pts_ms == pts_ms and pts_ms >= 0.0:
                sampled_pts.append(pts_ms / 1000.0)

        # Compute inter-frame PTS deltas if valid monotonic timestamps were obtained
        valid_dts = [
            sampled_pts[i] - sampled_pts[i - 1]
            for i in range(1, len(sampled_pts))
            if sampled_pts[i] > sampled_pts[i - 1]
        ]
        if len(valid_dts) >= 3:
            import numpy as _np
            dt_arr = _np.array(valid_dts, dtype=float)
            mean_dt = float(_np.mean(dt_arr))
            med_dt = float(_np.median(dt_arr))
            std_dt = float(_np.std(dt_arr))
            if mean_dt > 1e-6 and (std_dt / mean_dt) > 0.10:
                is_vfr = True
            if not fps_reliable and med_dt > 0.0:
                est_fps = 1.0 / med_dt
                if 1.0 <= est_fps <= 500.0:
                    fps = est_fps
                    fps_reliable = True
                    fps_source = "pts_fallback"

        duration = total_frames / fps if fps > 0 and total_frames > 0 else 0.0
        file_hash = compute_file_hash(video_path)

        # Store fps_reliable and timing diagnostics in extra for downstream consumers
        extra_meta = {
            "fps_reliable": fps_reliable,
            "fps_source": fps_source,
            "sampled_pts_count": len(sampled_pts),
        }

        metadata = VideoMetadata(
            file_path=os.path.abspath(video_path),
            file_name=os.path.basename(video_path),
            file_hash=file_hash,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_seconds=duration,
            codec=codec,
            is_vfr=is_vfr,
            rotation=0,
            extra=extra_meta,
        )
        return metadata
    finally:
        cap.release()
