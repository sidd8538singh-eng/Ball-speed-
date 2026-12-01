"""
Timestamp Manager: Tracks and validates actual frame presentation timestamps (PTS).
Detects variable frame rate (VFR), dropped frames, and timestamp jitter.
"""

from typing import List, Optional, Dict, Any
import numpy as np


class TimestampManager:
    """
    Manages presentation timestamps for all decoded video frames.
    Speed calculations require accurate, verified delta-time measurements.
    """

    def __init__(self, nominal_fps: float):
        if nominal_fps is None or nominal_fps <= 0.0 or np.isnan(nominal_fps):
            self.nominal_fps = 0.0
            self.nominal_dt = 0.0
            self._is_fps_valid = False
        else:
            self.nominal_fps = float(nominal_fps)
            self.nominal_dt = 1.0 / self.nominal_fps
            self._is_fps_valid = True
        self._timestamps: List[float] = []  # timestamps in seconds
        self._frame_indices: List[int] = []
        self._frame_to_ts: Dict[int, float] = {}
        self._is_vfr: bool = False
        self._has_invalid_timestamps: bool = False
        self._duplicate_count: int = 0
        self._non_monotonic_count: int = 0
        self._dropped_frame_gaps: int = 0
        self._jitter_std: float = 0.0

    def add_timestamp(self, frame_idx: int, pts_msec: Optional[float] = None) -> float:
        """
        Records the timestamp for a given frame index.
        Flags invalid FPS, duplicated timestamps, dropped frames, or non-monotonic timestamps.
        """
        if not self._is_fps_valid:
            self._has_invalid_timestamps = True
            self._frame_indices.append(frame_idx)
            self._timestamps.append(0.0)
            self._frame_to_ts[frame_idx] = 0.0
            return 0.0

        if self._frame_indices and frame_idx != self._frame_indices[-1] + 1:
            if frame_idx == self._frame_indices[-1]:
                self._duplicate_count += 1
            elif frame_idx > self._frame_indices[-1] + 1:
                self._dropped_frame_gaps += (frame_idx - self._frame_indices[-1] - 1)

        if pts_msec is not None and pts_msec > 0:
            ts_sec = pts_msec / 1000.0
            # Guard against corrupt or non-monotonic hardware timestamps
            if self._timestamps and ts_sec <= self._timestamps[-1]:
                if abs(ts_sec - self._timestamps[-1]) <= 1e-6:
                    self._duplicate_count += 1
                else:
                    self._non_monotonic_count += 1
                self._has_invalid_timestamps = True
                ts_sec = self._timestamps[-1] + self.nominal_dt
        else:
            if pts_msec is not None and pts_msec < 0:
                self._has_invalid_timestamps = True
                self._non_monotonic_count += 1
            ts_sec = frame_idx * self.nominal_dt
            if self._timestamps and ts_sec <= self._timestamps[-1]:
                if abs(ts_sec - self._timestamps[-1]) <= 1e-6:
                    self._duplicate_count += 1
                else:
                    self._non_monotonic_count += 1
                self._has_invalid_timestamps = True
                ts_sec = self._timestamps[-1] + self.nominal_dt

        self._frame_indices.append(frame_idx)
        self._timestamps.append(ts_sec)
        self._frame_to_ts[frame_idx] = ts_sec
        self._analyze_stability()
        return ts_sec

    @property
    def is_valid(self) -> bool:
        return self._is_fps_valid and (not self._has_invalid_timestamps)

    def has_reliable_timestamps(self) -> bool:
        return self.is_valid

    def set_all_timestamps(self, timestamps: List[float]):
        """Sets timestamps directly (e.g. from container demuxer or pre-scanned PTS)."""
        self._timestamps = list(timestamps)
        self._frame_indices = list(range(len(timestamps)))
        self._frame_to_ts = {i: float(t) for i, t in enumerate(self._timestamps)}
        self._has_invalid_timestamps = any(
            self._timestamps[i] <= self._timestamps[i - 1]
            for i in range(1, len(self._timestamps))
        )
        self._analyze_stability()

    def get_timestamp(self, frame_idx: int) -> float:
        """Retrieves the timestamp in seconds for a specific frame index."""
        if frame_idx in self._frame_to_ts:
            return self._frame_to_ts[frame_idx]
        if 0 <= frame_idx < len(self._timestamps):
            return self._timestamps[frame_idx]
        return frame_idx * self.nominal_dt

    def get_delta_time(self, frame_start: int, frame_end: int) -> float:
        """
        Computes accurate elapsed time between two frames.
        Returns positive duration in seconds.
        """
        t_start = self.get_timestamp(frame_start)
        t_end = self.get_timestamp(frame_end)
        dt = abs(t_end - t_start)
        if dt <= 1e-6:
            # Fallback to nominal delta if timestamps coincide
            dt = abs(frame_end - frame_start) * self.nominal_dt
        return dt

    def _analyze_stability(self):
        """Analyzes timestamp intervals for variable frame rate or dropped frames."""
        if len(self._timestamps) < 3:
            return
        diffs = np.diff(self._timestamps)
        mean_dt = float(np.mean(diffs))
        std_dt = float(np.std(diffs))
        self._jitter_std = std_dt
        # If standard deviation of inter-frame spacing is > 10% of mean, flag as VFR
        self._is_vfr = (std_dt / max(mean_dt, 1e-6)) > 0.10

    @property
    def is_vfr(self) -> bool:
        return self._is_vfr

    @property
    def jitter_std(self) -> float:
        return self._jitter_std

    def summary(self) -> Dict[str, Any]:
        return {
            "total_timestamps": len(self._timestamps),
            "nominal_fps": round(self.nominal_fps, 2),
            "nominal_dt_sec": round(self.nominal_dt, 5),
            "is_valid": self.is_valid,
            "is_vfr": self._is_vfr,
            "jitter_std_sec": round(self._jitter_std, 6),
            "duplicate_timestamps": self._duplicate_count,
            "non_monotonic_timestamps": self._non_monotonic_count,
            "dropped_frame_gaps": self._dropped_frame_gaps,
        }
