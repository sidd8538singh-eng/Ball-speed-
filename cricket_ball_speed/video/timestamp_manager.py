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
        self.has_reliable_fps: bool = bool(nominal_fps is not None and nominal_fps > 0 and nominal_fps == nominal_fps)
        self.nominal_fps: float = float(nominal_fps) if self.has_reliable_fps else 0.0
        self.nominal_dt: float = (1.0 / self.nominal_fps) if self.has_reliable_fps else 0.0
        self._timestamps: List[float] = []  # timestamps in seconds
        self._frame_indices: List[int] = []
        self._frame_to_ts: Dict[int, float] = {}
        self._is_vfr: bool = False
        self._jitter_std: float = 0.0
        self._has_unreliable_timing: bool = False

    def add_timestamp(self, frame_idx: int, pts_msec: Optional[float] = None) -> float:
        """
        Records the timestamp for a given frame index.
        Uses PTS when valid; falls back to nominal CFR spacing when FPS is reliable.
        """
        pts_valid = (
            pts_msec is not None
            and pts_msec == pts_msec  # NaN check
            and (pts_msec > 0.0 or (frame_idx == 0 and pts_msec >= 0.0))
        )

        if pts_valid:
            ts_sec = float(pts_msec) / 1000.0
            # Guard against corrupt or non-monotonic hardware timestamps
            if self._timestamps and ts_sec <= self._timestamps[-1]:
                if self.has_reliable_fps:
                    prev_idx = self._frame_indices[-1]
                    idx_diff = max(1, frame_idx - prev_idx)
                    ts_sec = self._timestamps[-1] + idx_diff * self.nominal_dt
                else:
                    self._has_unreliable_timing = True
                    ts_sec = self._timestamps[-1] + 1e-6
        elif self.has_reliable_fps:
            ts_sec = frame_idx * self.nominal_dt
        else:
            # Neither PTS nor FPS is reliable
            self._has_unreliable_timing = True
            ts_sec = (self._timestamps[-1] + 1e-6) if self._timestamps else 0.0

        self._frame_indices.append(frame_idx)
        self._timestamps.append(ts_sec)
        self._frame_to_ts[frame_idx] = ts_sec

        if len(self._timestamps) >= 5:
            self._analyze_stability()

        return ts_sec

    def set_all_timestamps(self, timestamps: List[float]):
        """Sets timestamps directly (e.g. from container demuxer or pre-scanned PTS)."""
        self._timestamps = list(timestamps)
        self._frame_indices = list(range(len(timestamps)))
        self._frame_to_ts = {i: float(t) for i, t in enumerate(timestamps)}
        self._analyze_stability()

    def get_timestamp(self, frame_idx: int) -> float:
        """Retrieves the timestamp in seconds for a specific frame index."""
        if frame_idx in self._frame_to_ts:
            return self._frame_to_ts[frame_idx]
        if self.has_reliable_fps:
            return frame_idx * self.nominal_dt
        return 0.0

    def get_delta_time(self, frame_start: int, frame_end: int) -> float:
        """
        Computes accurate elapsed time between two frames.
        Returns positive duration in seconds.
        """
        t_start = self.get_timestamp(frame_start)
        t_end = self.get_timestamp(frame_end)
        dt = abs(t_end - t_start)
        if dt <= 1e-6 and self.has_reliable_fps:
            dt = abs(frame_end - frame_start) * self.nominal_dt
        return dt

    def has_reliable_timestamps(self) -> bool:
        """Returns True if timing can be established reliably via FPS or valid monotonic PTS."""
        if self._has_unreliable_timing and not self.has_reliable_fps:
            return False
        if len(self._timestamps) >= 2:
            return self._timestamps[-1] > self._timestamps[0]
        return self.has_reliable_fps

    def _analyze_stability(self):
        """Analyzes timestamp intervals for variable frame rate or dropped frames."""
        if len(self._timestamps) < 3:
            return
        # Normalize diffs by frame_index step in case frames were decimated during monitoring
        norm_dts = []
        for i in range(1, len(self._timestamps)):
            df = max(1, self._frame_indices[i] - self._frame_indices[i - 1])
            norm_dts.append((self._timestamps[i] - self._timestamps[i - 1]) / float(df))
        diffs = np.array(norm_dts, dtype=float)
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
            "is_vfr": self._is_vfr,
            "jitter_std_sec": round(self._jitter_std, 6),
            "has_reliable_fps": self.has_reliable_fps,
            "has_reliable_timestamps": self.has_reliable_timestamps(),
        }
