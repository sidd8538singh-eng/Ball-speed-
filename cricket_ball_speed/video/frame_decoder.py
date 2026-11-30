"""
Frame Decoder: Robust sequential and random-access video frame decoding.
Preserves original resolution, extracts timestamps, and maintains frame integrity.

FPS-Independent Design:
- Actual FPS is extracted from video metadata without hardcoding.
- Timestamps use OpenCV PTS (presentation timestamps) where available.
- For CFR video: timestamp = frame_index / actual_fps (fallback).
- For VFR video: actual PTS from container is used.
- The active ball-detection window always uses step=1 (BALL_DETECTION_STRIDE).
- Frames are NEVER silently skipped during the active detection window.
"""

from typing import Generator, Iterator, List, Optional, Tuple
import logging
import os
import cv2
import numpy as np
from .timestamp_manager import TimestampManager

logger = logging.getLogger("CricketBallSpeed.FrameDecoder")

# Sentinel: used when FPS metadata is completely missing
_FPS_METADATA_MISSING_SENTINEL = -1.0

# Minimum plausible FPS for a video file
_MIN_VALID_FPS = 1.0

# Maximum plausible FPS for a cricket camera
_MAX_VALID_FPS = 500.0


class FrameDecoder:
    """
    Decodes frames from a video file sequentially or by seeking.
    Ensures accurate frame indices and FPS-independent timestamp tracking.

    FPS handling:
    - Reads actual FPS from CAP_PROP_FPS.
    - Validates the value against plausible bounds (1–500 FPS).
    - If metadata FPS is invalid, sets fps_is_reliable=False.
    - Never substitutes 60 FPS silently for a missing or invalid FPS.
    - Callers must check fps_is_reliable before using FPS-based calculations.

    Timestamps:
    - Uses OpenCV CAP_PROP_POS_MSEC (PTS) as primary timestamp source.
    - Falls back to frame_index / actual_fps only for CFR video when PTS is 0.
    - For the active ball-detection window, step=1 must always be used (enforced
      externally by BowlingTrigger).
    """

    def __init__(self, video_path: str, timestamp_manager: Optional[TimestampManager] = None):
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video file does not exist: {video_path}")
        self.video_path = video_path
        self._cap = cv2.VideoCapture(video_path)
        if not self._cap.isOpened():
            raise IOError(f"Could not open video file: {video_path}")

        # --- FPS extraction (no hardcoded fallback) ---
        raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        if (
            raw_fps is None
            or raw_fps != raw_fps  # NaN check
            or raw_fps <= 0.0
            or raw_fps < _MIN_VALID_FPS
            or raw_fps > _MAX_VALID_FPS
        ):
            logger.warning(
                f"[VIDEO] FPS metadata invalid or missing (raw={raw_fps}). "
                f"fps_is_reliable=False. Timestamps will use PTS only."
            )
            self.fps = _FPS_METADATA_MISSING_SENTINEL
            self.fps_is_reliable = False
        else:
            self.fps = raw_fps
            self.fps_is_reliable = True
            logger.info(f"[VIDEO] Original FPS: {self.fps:.3f}")

        self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Codec
        fourcc_int = int(self._cap.get(cv2.CAP_PROP_FOURCC))
        self.codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip()

        # Duration
        if self.fps_is_reliable and self.total_frames > 0:
            self.duration_seconds = self.total_frames / self.fps
        else:
            self.duration_seconds = 0.0

        logger.info(
            f"[VIDEO] Resolution: {self.width}x{self.height}, "
            f"Total frames: {self.total_frames}, "
            f"Duration: {self.duration_seconds:.3f}s, "
            f"Codec: {self.codec}"
        )

        # Timestamp manager (uses actual FPS if reliable, else PTS-only mode with 0.0 nominal)
        nominal_fps = self.fps if self.fps_is_reliable else 0.0
        self.ts_manager = timestamp_manager or TimestampManager(nominal_fps)

    def read_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        """Reads a specific frame by index (0-indexed). Returns None if unavailable."""
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None
        return frame

    def iter_frames(
        self,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        step: int = 1,
    ) -> Generator[Tuple[int, float, np.ndarray], None, None]:
        """
        Yields (frame_idx, timestamp_seconds, frame_bgr) sequentially.

        IMPORTANT: During the active ball-detection window, callers MUST use step=1
        (BALL_DETECTION_STRIDE=1) to ensure no source frame is skipped.

        Step>1 uses cap.grab() for skipped frames — this is ONLY valid for
        pre-trigger monitoring phases where frame decimation is acceptable.

        Timestamps:
        - Primary: OpenCV CAP_PROP_POS_MSEC (PTS from container).
        - Secondary: frame_index / actual_fps (CFR only, when PTS=0).
        - The TimestampManager handles monotonicity and VFR detection.
        """
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        current_idx = start_frame
        max_idx = end_frame if end_frame is not None else self.total_frames
        stride = max(1, int(step))

        while current_idx < max_idx:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                break
            # Read PTS AFTER cap.read() so OpenCV reports the timestamp of the decoded frame
            pts_msec = self._cap.get(cv2.CAP_PROP_POS_MSEC)

            # Compute timestamp: PTS primary, CFR formula secondary
            if pts_msec > 0.0 or (current_idx == 0 and pts_msec >= 0.0):
                ts_sec = self.ts_manager.add_timestamp(current_idx, pts_msec)
            elif self.fps_is_reliable:
                # CFR fallback: timestamp = frame_index / actual_fps
                ts_sec = self.ts_manager.add_timestamp(current_idx, None)
            else:
                # Cannot compute reliable timestamp
                ts_sec = self.ts_manager.add_timestamp(current_idx, None)

            yield current_idx, ts_sec, frame
            current_idx += 1

            if stride > 1:
                for _ in range(stride - 1):
                    if current_idx >= max_idx:
                        break
                    # NOTE: cap.grab() is ONLY used for pre-trigger monitoring.
                    # During ball detection (step=1), this branch is never reached.
                    self._cap.grab()
                    current_idx += 1

    def iter_frames_sequential(
        self,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
    ) -> Generator[Tuple[int, float, np.ndarray], None, None]:
        """
        Yields every frame with step=1 (no grabbing, no skipping).
        REQUIRED for the active ball-detection window.
        Equivalent to iter_frames(..., step=1).
        """
        yield from self.iter_frames(start_frame=start_frame, end_frame=end_frame, step=1)

    def release(self):
        """Releases the video capture resource."""
        if self._cap is not None and self._cap.isOpened():
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

