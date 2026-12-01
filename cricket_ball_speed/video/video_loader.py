"""
Video Loader: High-level orchestrator for loading, validating, and streaming video.
Integrates metadata extraction, presentation timestamps, and frame-by-frame decoding.
"""

import os
from typing import Optional, Generator, Tuple
import numpy as np

from .metadata import VideoMetadata, extract_video_metadata
from .timestamp_manager import TimestampManager
from .frame_decoder import FrameDecoder


class VideoLoader:
    """
    Manages complete lifecycle of a video input for cricket speed measurement.
    Validates minimum frame rate standards.
    """

    def __init__(
        self,
        video_path: str,
        min_fps: float = 59.0,
        target_fps: float = 120.0,
    ):
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video file not found at: {video_path}")

        self.video_path = video_path
        self.metadata = extract_video_metadata(video_path)
        self.min_fps = min_fps
        self.target_fps = target_fps

        self.ts_manager = TimestampManager(self.metadata.fps)
        self.decoder = FrameDecoder(video_path, self.ts_manager)

        self._fps_warning: Optional[str] = None
        self._validate_framerate()

    def _validate_framerate(self):
        """Enforces frame rate requirements."""
        if self.metadata.fps < self.min_fps:
            self._fps_warning = (
                f"Video FPS ({self.metadata.fps:.1f}) is below minimum target ({self.min_fps:.1f} FPS). "
                f"Ball tracking and speed precision may be degraded."
            )

    @property
    def fps_warning(self) -> Optional[str]:
        return self._fps_warning

    def get_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        """Fetches a specific video frame by index."""
        return self.decoder.read_frame(frame_idx)

    def iter_frames(
        self, start_frame: int = 0, end_frame: Optional[int] = None, step: int = 1
    ) -> Generator[Tuple[int, float, np.ndarray], None, None]:
        """Yields (frame_idx, timestamp_seconds, frame_bgr) for every decoded frame."""
        for frame_idx, ts, frame in self.decoder.iter_frames(start_frame, end_frame, step=step):
            yield frame_idx, ts, frame

    def close(self):
        """Releases all open video resources."""
        self.decoder.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
