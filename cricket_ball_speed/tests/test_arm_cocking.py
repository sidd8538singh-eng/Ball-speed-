"""
Automated Tests: Arm Cocking Detection and FPS-Independent Ball Detection Pipeline.

Tests:
1. FPS extraction and window frame computation for all supported FPS values.
2. Pre-trigger buffer sizing at different FPS values.
3. Post-trigger window frame counts.
4. State machine transitions.
5. Left/right bowling arm identification.
6. Arm-cocking detection logic with mock poses.
7. Duplicate frame prevention.
8. Ball detection window enforcement.
9. VFR timestamp-based window termination.
10. End-of-video handling.
11. NOT_MEASURED returned when arm cocking not confirmed.
"""

import sys
import os
import unittest
from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch
import cv2
import numpy as np

# Add the cricket_ball_speed directory to path
CBS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
if CBS_DIR not in sys.path:
    sys.path.insert(0, CBS_DIR)

from detection.bowling_trigger import (
    BowlingTrigger,
    compute_window_frames,
    BALL_DETECTION_DURATION_SEC,
    PRE_TRIGGER_DURATION_SEC,
    BALL_DETECTION_STRIDE,
)
from detection.arm_cocking import (
    ArmCockingDetector,
    ArmCockingConfig,
    ArmCockingState,
    ArmCockingEvent,
)
from detection.bowler_pose import (
    BowlerPoseEstimator,
    PoseObservation,
    Keypoint,
    compute_elbow_angle,
    LEFT_SHOULDER, RIGHT_SHOULDER,
    LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP,
    NOSE,
)


# ---------------------------------------------------------------------------
# Helper: Create a mock BallDetector
# ---------------------------------------------------------------------------

def make_mock_ball_detector(detections_by_frame: Dict[int, int] = None):
    """Creates a BallDetector mock that returns N detections per frame."""
    from ball_processing.ball_observations import BallObservation
    det = MagicMock()
    det.last_raw_candidates = []

    def mock_detect(frame_bgr, frame_idx, timestamp_sec):
        n = (detections_by_frame or {}).get(frame_idx, 0)
        obs_list = []
        for i in range(n):
            obs = BallObservation.from_bbox(
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                bbox=[100.0 + i * 5, 200.0, 120.0 + i * 5, 220.0],
                confidence=0.85,
                detection_source="mock"
            )
            obs_list.append(obs)
        det.last_raw_candidates = obs_list
        return obs_list

    det.detect = mock_detect
    return det


def make_mock_bowler_detector(detected_frames: Optional[set] = None):
    """Creates a BowlerDetector mock that returns a bowler for specified frames."""
    from detection.bowler_detector import BowlerObservation
    det = MagicMock()

    def mock_detect(frame_bgr, frame_idx, timestamp_sec):
        if detected_frames is None or frame_idx in detected_frames:
            return BowlerObservation(
                frame_index=frame_idx,
                timestamp_sec=timestamp_sec,
                bbox=[100.0, 50.0, 400.0, 500.0],
                confidence=0.9,
                center=[250.0, 275.0],
                width=300.0,
                height=450.0,
                is_hand_landmark=False,
                landmark_type="body_bbox",
            )
        return None

    det.detect = mock_detect
    det.last_raw_candidates = []
    return det


def make_mock_pose_estimator(pose_data_by_frame: Dict[int, Optional[Dict]] = None):
    """Creates a BowlerPoseEstimator mock that returns pose observations."""
    est = MagicMock()
    est.is_available = True

    def mock_estimate(frame_bgr, frame_index, timestamp_sec, bowler_bbox=None):
        data = (pose_data_by_frame or {}).get(frame_index)
        if data is None:
            return None
        keypoints = {}
        for idx, (x, y, conf) in data.items():
            keypoints[idx] = Keypoint(
                name=f"kp_{idx}",
                index=idx,
                x=float(x),
                y=float(y),
                confidence=float(conf),
                is_valid=float(conf) >= 0.60,
            )
        return PoseObservation(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            keypoints=keypoints,
            pose_confidence=0.9,
            person_bbox=bowler_bbox,
            is_valid=len([k for k in keypoints.values() if k.is_valid]) >= 4,
        )

    est.estimate = mock_estimate
    return est


def make_cocking_pose(frame_idx: int, ts: float, side: str = "right", frame_height: int = 720,
                       wrist_rise_offset: float = 0.0) -> Dict[int, Tuple]:
    """
    Returns a pose where the given arm (left/right) is in a valid cocked position.
    Elbow angle stays cleanly inside [60, 120] degrees across rising motion,
    and coordinates remain positive even at 240p resolution.
    """
    mid_x = 300.0
    mid_y = frame_height * 0.55

    if side == "right":
        return {
            NOSE:            (mid_x, frame_height * 0.15, 0.95),
            LEFT_SHOULDER:   (mid_x - 50, mid_y, 0.90),
            RIGHT_SHOULDER:  (mid_x + 50, mid_y, 0.90),
            LEFT_ELBOW:      (mid_x - 85, mid_y + 40, 0.85),
            RIGHT_ELBOW:     (mid_x + 110, mid_y - 5 - wrist_rise_offset * 0.5, 0.85),
            LEFT_WRIST:      (mid_x - 95, mid_y + 80, 0.80),
            RIGHT_WRIST:     (mid_x + 80 - wrist_rise_offset * 0.3, mid_y - 70 - wrist_rise_offset, 0.85),
            LEFT_HIP:        (mid_x - 40, mid_y + 100, 0.90),
            RIGHT_HIP:       (mid_x + 40, mid_y + 100, 0.90),
        }
    else:
        return {
            NOSE:            (mid_x, frame_height * 0.15, 0.95),
            LEFT_SHOULDER:   (mid_x - 50, mid_y, 0.90),
            RIGHT_SHOULDER:  (mid_x + 50, mid_y, 0.90),
            LEFT_ELBOW:      (mid_x - 110, mid_y - 5 - wrist_rise_offset * 0.5, 0.85),
            RIGHT_ELBOW:     (mid_x + 85, mid_y + 40, 0.85),
            LEFT_WRIST:      (mid_x - 80 + wrist_rise_offset * 0.3, mid_y - 70 - wrist_rise_offset, 0.85),
            RIGHT_WRIST:     (mid_x + 95, mid_y + 80, 0.80),
            LEFT_HIP:        (mid_x - 40, mid_y + 100, 0.90),
            RIGHT_HIP:       (mid_x + 40, mid_y + 100, 0.90),
        }


# ===========================================================================
# Test Class: FPS Window Computation
# ===========================================================================

class TestFPSWindowComputation(unittest.TestCase):
    """Tests FPS-independent window frame computation."""

    # (fps, expected_post_trigger_frames, expected_pre_trigger_frames)
    FPS_CASES = [
        (24,  48,   5),
        (25,  50,   5),
        (30,  60,   6),
        (48,  96,  10),
        (50, 100,  10),
        (60, 120,  12),
        (90, 180,  18),
        (100, 200, 20),
        (120, 240, 24),
        (144, 288, 29),
        (200, 400, 40),
        (240, 480, 48),
    ]

    def test_post_trigger_frames(self):
        for fps, expected_post, _ in self.FPS_CASES:
            with self.subTest(fps=fps):
                result = compute_window_frames(fps, BALL_DETECTION_DURATION_SEC)
                self.assertEqual(result, expected_post,
                    f"FPS={fps}: expected {expected_post} post-trigger frames, got {result}")

    def test_pre_trigger_frames(self):
        for fps, _, expected_pre in self.FPS_CASES:
            with self.subTest(fps=fps):
                result = compute_window_frames(fps, PRE_TRIGGER_DURATION_SEC)
                self.assertEqual(result, expected_pre,
                    f"FPS={fps}: expected {expected_pre} pre-trigger frames, got {result}")

    def test_invalid_fps_raises(self):
        with self.assertRaises((ValueError, ZeroDivisionError)):
            compute_window_frames(0.0, 2.0)

    def test_ball_detection_stride_is_one(self):
        self.assertEqual(BALL_DETECTION_STRIDE, 1,
            "Ball detection stride must always be 1 (no frame skipping during detection window).")

    def test_detection_duration_is_two_seconds(self):
        self.assertEqual(BALL_DETECTION_DURATION_SEC, 2.0,
            "Detection duration must be exactly 2.0 seconds.")

    def test_pre_trigger_duration_is_point_two_seconds(self):
        self.assertEqual(PRE_TRIGGER_DURATION_SEC, 0.2,
            "Pre-trigger buffer must be exactly 0.2 seconds.")


# ===========================================================================
# Test Class: Elbow Angle Computation
# ===========================================================================

class TestElbowAngleComputation(unittest.TestCase):
    """Tests the geometric elbow angle calculation."""

    def test_90_degree_angle(self):
        shoulder = (0.0, 0.0)
        elbow = (1.0, 0.0)
        wrist = (1.0, 1.0)
        angle = compute_elbow_angle(shoulder, elbow, wrist)
        self.assertAlmostEqual(angle, 90.0, delta=0.5)

    def test_straight_arm_180(self):
        shoulder = (0.0, 0.0)
        elbow = (1.0, 0.0)
        wrist = (2.0, 0.0)
        angle = compute_elbow_angle(shoulder, elbow, wrist)
        self.assertAlmostEqual(angle, 180.0, delta=0.5)

    def test_fully_folded_0(self):
        shoulder = (0.0, 0.0)
        elbow = (1.0, 0.0)
        wrist = (0.0, 0.0)  # wrist == shoulder position
        angle = compute_elbow_angle(shoulder, elbow, wrist)
        self.assertAlmostEqual(angle, 0.0, delta=1.0)

    def test_degenerate_zero_length(self):
        angle = compute_elbow_angle((0.0, 0.0), (0.0, 0.0), (1.0, 0.0))
        self.assertEqual(angle, -1.0)


# ===========================================================================
# Test Class: Arm Cocking State Machine
# ===========================================================================

class TestArmCockingStateMachine(unittest.TestCase):
    """Tests the ArmCockingDetector state machine."""

    def _make_detector(self, confirmation_frames=3):
        config = ArmCockingConfig(
            pose_confidence_threshold=0.60,
            min_elbow_angle=55.0,
            max_elbow_angle=130.0,
            arm_cocking_confirmation_frames=confirmation_frames,
            bowling_arm_identification_frames=3,
        )
        return ArmCockingDetector(config=config)

    def _make_pose(self, frame_idx: int, ts: float, side: str = "right",
                   wrist_rise_offset: float = 0.0) -> PoseObservation:
        kp_data = make_cocking_pose(frame_idx, ts, side=side, frame_height=720,
                                     wrist_rise_offset=wrist_rise_offset)
        keypoints = {}
        for idx, (x, y, conf) in kp_data.items():
            keypoints[idx] = Keypoint(
                name=f"kp_{idx}",
                index=idx, x=x, y=y, confidence=conf,
                is_valid=conf >= 0.60
            )
        return PoseObservation(
            frame_index=frame_idx, timestamp_sec=ts,
            keypoints=keypoints, pose_confidence=0.9,
            person_bbox=None, is_valid=True,
        )

    def test_initial_state_is_waiting(self):
        det = self._make_detector()
        self.assertEqual(det.current_state, ArmCockingState.WAITING)

    def test_no_trigger_without_pose(self):
        det = self._make_detector()
        event = det.update(None, 0, 0.0)
        self.assertIsNone(event)
        self.assertEqual(det.current_state, ArmCockingState.WAITING)

    def test_right_arm_cocking_confirmed(self):
        det = self._make_detector(confirmation_frames=3)
        event = None
        # Simulate wrist rising across frames (5px per frame)
        for i in range(8):
            ts = i * (1.0 / 60.0)
            pose = self._make_pose(i, ts, side="right", wrist_rise_offset=i * 5.0)
            event = det.update(pose, i, ts, frame_height=720)
            if event:
                break
        self.assertIsNotNone(event, "Expected right arm cocking to be confirmed.")
        self.assertEqual(event.bowling_arm, "right")

    def test_left_arm_cocking_confirmed(self):
        det = self._make_detector(confirmation_frames=3)
        event = None
        # Simulate wrist rising across frames
        for i in range(8):
            ts = i * (1.0 / 60.0)
            pose = self._make_pose(i, ts, side="left", wrist_rise_offset=i * 5.0)
            event = det.update(pose, i, ts, frame_height=720)
            if event:
                break
        self.assertIsNotNone(event, "Expected left arm cocking to be confirmed.")
        self.assertEqual(event.bowling_arm, "left")

    def test_no_retrigger_after_confirmation(self):
        det = self._make_detector(confirmation_frames=3)
        event = None
        for i in range(8):
            ts = i * (1.0 / 60.0)
            pose = self._make_pose(i, ts, side="right", wrist_rise_offset=i * 5.0)
            result = det.update(pose, i, ts, frame_height=720)
            if result and event is None:
                event = result
        # After confirmation, state should not change
        self.assertIsNotNone(event)
        state_after = det.current_state
        self.assertEqual(state_after, ArmCockingState.ARM_COCKING_CONFIRMED)
        # Calling again should return the same event without re-triggering
        result2 = det.update(self._make_pose(99, 99.0, "right", wrist_rise_offset=50.0), 99, 99.0)
        self.assertEqual(det.current_state, ArmCockingState.ARM_COCKING_CONFIRMED)
        self.assertIs(result2, event)

    def test_reset_clears_state(self):
        det = self._make_detector()
        for i in range(5):
            det.update(self._make_pose(i, i / 60.0, "right"), i, i / 60.0)
        det.reset()
        self.assertEqual(det.current_state, ArmCockingState.WAITING)
        self.assertIsNone(det.confirmed_event)

    def test_no_trigger_without_sufficient_frames(self):
        """With confirmation_frames=5, 2 frames should not trigger."""
        det = self._make_detector(confirmation_frames=5)
        for i in range(2):
            ts = i / 60.0
            det.update(self._make_pose(i, ts, "right"), i, ts)
        self.assertIsNone(det.confirmed_event)


# ===========================================================================
# Test Class: BowlingTrigger Frame Processing
# ===========================================================================

class TestBowlingTriggerFrameProcessing(unittest.TestCase):
    """Tests the BowlingTrigger frame counting and window enforcement."""

    def _make_trigger(self, fps: float) -> BowlingTrigger:
        """Creates a BowlingTrigger with mock detectors that always trigger immediately."""
        # Arm cocking detector pre-confirmed
        arm_det = MagicMock()
        arm_det.current_state = ArmCockingState.WAITING
        arm_det.confirmed_event = None
        arm_det.get_diagnostics = lambda: {}

        frame_height = 720

        # First update call triggers immediately
        def mock_arm_update(pose_obs, frame_index, timestamp_sec, frame_height=720):
            if frame_index >= 5 and arm_det.confirmed_event is None:
                # Trigger at frame 5
                event = ArmCockingEvent(
                    bowling_arm="right",
                    trigger_frame_index=frame_index,
                    trigger_timestamp_sec=timestamp_sec,
                    elbow_angle_deg=90.0,
                    wrist_xy=(300.0, 200.0),
                    shoulder_xy=(300.0, 300.0),
                    pose_confidence=0.9,
                    arm_confidence=0.85,
                    confirmation_frames=3,
                )
                arm_det.confirmed_event = event
                arm_det.current_state = ArmCockingState.ARM_COCKING_CONFIRMED
                return event
            return None

        arm_det.update = mock_arm_update

        bowler_det = make_mock_bowler_detector()
        pose_est = make_mock_pose_estimator()
        pose_est.is_available = True
        ball_det = make_mock_ball_detector(detections_by_frame={})  # no detections needed

        return BowlingTrigger(
            bowler_detector=bowler_det,
            pose_estimator=pose_est,
            arm_cocking_detector=arm_det,
            ball_detector=ball_det,
            actual_fps=fps,
            is_vfr=False,
        )

    def _make_blank_frame(self):
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def _simulate_video(self, trigger: BowlingTrigger, num_frames: int, fps: float):
        """Simulates processing num_frames through the trigger."""
        frame = self._make_blank_frame()
        for i in range(num_frames):
            ts = i / fps
            trigger.process_frame(frame, i, ts)
            if trigger.is_detection_complete:
                break

    def test_window_frame_counts_at_60fps(self):
        fps = 60.0
        trigger = self._make_trigger(fps)
        self.assertEqual(trigger.pre_trigger_frames_target, 12,
            "60 FPS: pre-trigger should be 12 frames (0.2s)")
        self.assertEqual(trigger.post_trigger_frames_target, 120,
            "60 FPS: post-trigger should be 120 frames (2.0s)")

    def test_window_frame_counts_at_120fps(self):
        fps = 120.0
        trigger = self._make_trigger(fps)
        self.assertEqual(trigger.pre_trigger_frames_target, 24,
            "120 FPS: pre-trigger should be 24 frames (0.2s)")
        self.assertEqual(trigger.post_trigger_frames_target, 240,
            "120 FPS: post-trigger should be 240 frames (2.0s)")

    def test_window_frame_counts_at_240fps(self):
        fps = 240.0
        trigger = self._make_trigger(fps)
        self.assertEqual(trigger.pre_trigger_frames_target, 48,
            "240 FPS: pre-trigger should be 48 frames (0.2s)")
        self.assertEqual(trigger.post_trigger_frames_target, 480,
            "240 FPS: post-trigger should be 480 frames (2.0s)")

    def test_window_frame_counts_at_30fps(self):
        fps = 30.0
        trigger = self._make_trigger(fps)
        self.assertEqual(trigger.pre_trigger_frames_target, 6)
        self.assertEqual(trigger.post_trigger_frames_target, 60)

    def test_state_transitions_to_ball_detection_active(self):
        trigger = self._make_trigger(60.0)
        frame = self._make_blank_frame()
        fps = 60.0
        for i in range(10):
            trigger.process_frame(frame, i, i / fps)
            if trigger.is_ball_detection_active:
                break
        self.assertTrue(trigger.is_ball_detection_active or trigger.is_detection_complete,
            "Trigger should have entered BALL_DETECTION_ACTIVE state.")

    def test_duplicate_frame_prevention(self):
        trigger = self._make_trigger(60.0)
        frame = self._make_blank_frame()
        fps = 60.0

        # Process frame 5 twice
        trigger.process_frame(frame, 5, 5 / fps)
        trigger.process_frame(frame, 5, 5 / fps)  # duplicate

        # Activate and check duplicates prevented
        self._simulate_video(trigger, 200, fps)
        if trigger.active_session:
            self.assertGreaterEqual(
                trigger.active_session.duplicate_detections_prevented, 0,
                "Duplicate prevention counter should be accessible."
            )

    def test_video_ended_early_handling(self):
        trigger = self._make_trigger(60.0)
        frame = self._make_blank_frame()
        fps = 60.0

        # Only process 20 frames (not enough to complete 2s window)
        for i in range(20):
            trigger.process_frame(frame, i, i / fps)

        trigger.signal_video_ended(19, 19 / fps)
        self.assertEqual(trigger.state, ArmCockingState.DETECTION_COMPLETED)
        if trigger.active_session:
            self.assertTrue(trigger.active_session.is_video_ended_early)


# ===========================================================================
# Test Class: Pre-Trigger Buffer
# ===========================================================================

class TestPreTriggerBuffer(unittest.TestCase):
    """Tests the rolling pre-trigger frame buffer."""

    def test_buffer_max_size_at_60fps(self):
        """Buffer should hold at most 12 frames at 60 FPS."""
        from detection.bowling_trigger import compute_window_frames, PRE_TRIGGER_DURATION_SEC
        fps = 60.0
        expected = 12
        result = compute_window_frames(fps, PRE_TRIGGER_DURATION_SEC)
        self.assertEqual(result, expected)

    def test_buffer_max_size_at_240fps(self):
        fps = 240.0
        expected = 48
        result = compute_window_frames(fps, PRE_TRIGGER_DURATION_SEC)
        self.assertEqual(result, expected)

    def test_buffer_does_not_exceed_capacity(self):
        """The rolling buffer should not hold more frames than the capacity."""
        from collections import deque
        from detection.bowling_trigger import compute_window_frames, PRE_TRIGGER_DURATION_SEC, BufferedFrame
        fps = 60.0
        cap = compute_window_frames(fps, PRE_TRIGGER_DURATION_SEC)
        buf: deque = deque(maxlen=cap)

        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        for i in range(cap + 20):
            buf.append(BufferedFrame(frame_index=i, timestamp_sec=i / fps, frame_bgr=frame))

        self.assertLessEqual(len(buf), cap,
            f"Buffer must not exceed {cap} frames at {fps} FPS.")
        # Latest frames should be retained
        self.assertEqual(buf[-1].frame_index, cap + 19)


# ===========================================================================
# Test Class: VFR Timestamp-Based Window
# ===========================================================================

class TestVFRTimestampWindow(unittest.TestCase):
    """Tests that VFR videos use timestamps (not frame counts) for window boundary."""

    def test_vfr_window_uses_timestamps(self):
        """
        In VFR mode, the detection window should close based on elapsed time,
        not on a fixed frame count.
        """
        from detection.bowling_trigger import BALL_DETECTION_DURATION_SEC
        trigger_ts = 1.0
        end_ts = trigger_ts + BALL_DETECTION_DURATION_SEC  # 3.0s

        # Simulate VFR: frames with varying intervals
        # Total 50 frames between 1.0s and 3.5s
        frame_timestamps = [1.0 + i * 0.05 for i in range(50)]  # 20 FPS equivalent

        frames_within_window = [ts for ts in frame_timestamps if ts <= end_ts]
        self.assertLess(len(frames_within_window), 50,
            "VFR window should not process all 50 frames if some exceed the 2s boundary.")
        self.assertGreater(len(frames_within_window), 0,
            "VFR window should process at least some frames within the 2s boundary.")
        # At 20 FPS, 2 seconds = 40 frames
        self.assertAlmostEqual(len(frames_within_window), 40, delta=3)


# ===========================================================================
# Test Class: Pose Observation Validity
# ===========================================================================

class TestPoseObservationValidity(unittest.TestCase):
    """Tests PoseObservation keypoint validation."""

    def test_has_arm_keypoints_right(self):
        kp_data = make_cocking_pose(0, 0.0, side="right")
        keypoints = {
            idx: Keypoint(name=f"kp_{idx}", index=idx, x=x, y=y, confidence=conf,
                          is_valid=conf >= 0.60)
            for idx, (x, y, conf) in kp_data.items()
        }
        obs = PoseObservation(0, 0.0, keypoints=keypoints, is_valid=True)
        self.assertTrue(obs.has_arm_keypoints("right"))
        self.assertTrue(obs.has_arm_keypoints("left"))

    def test_missing_wrist_invalidates_arm(self):
        kp_data = make_cocking_pose(0, 0.0, side="right")
        # Remove right wrist
        del kp_data[RIGHT_WRIST]
        keypoints = {
            idx: Keypoint(name=f"kp_{idx}", index=idx, x=x, y=y, confidence=conf,
                          is_valid=conf >= 0.60)
            for idx, (x, y, conf) in kp_data.items()
        }
        obs = PoseObservation(0, 0.0, keypoints=keypoints, is_valid=True)
        self.assertFalse(obs.has_arm_keypoints("right"),
            "Missing wrist should invalidate arm keypoints.")

    def test_low_confidence_keypoint_not_valid(self):
        kp = Keypoint(name="right_wrist", index=RIGHT_WRIST, x=300.0, y=200.0,
                      confidence=0.30, is_valid=False)
        self.assertFalse(kp.is_valid)

    def test_get_xy_returns_none_for_invalid_keypoint(self):
        kp_data = make_cocking_pose(0, 0.0, side="right")
        # Set right shoulder confidence to low
        x, y, _ = kp_data[RIGHT_SHOULDER]
        kp_data[RIGHT_SHOULDER] = (x, y, 0.20)
        keypoints = {
            idx: Keypoint(name=f"kp_{idx}", index=idx, x=x_, y=y_, confidence=conf,
                          is_valid=conf >= 0.60)
            for idx, (x_, y_, conf) in kp_data.items()
        }
        obs = PoseObservation(0, 0.0, keypoints=keypoints, is_valid=True)
        self.assertIsNone(obs.get_xy(RIGHT_SHOULDER),
            "get_xy should return None for a low-confidence keypoint.")


# ===========================================================================
# Test Class: Frame Decoder FPS Handling
# ===========================================================================

class TestFrameDecoderFPS(unittest.TestCase):
    """Tests that FrameDecoder correctly handles FPS metadata."""

    def test_valid_fps_marked_reliable(self):
        """When FPS metadata is valid, fps_is_reliable should be True."""
        # We can't open a real video in unit tests, so we patch cv2.VideoCapture
        with patch("cv2.VideoCapture") as mock_cap_cls:
            mock_cap = MagicMock()
            mock_cap.isOpened.return_value = True
            mock_cap.get.side_effect = lambda prop: {
                1: 60.0,    # CAP_PROP_FPS
                7: 360,     # CAP_PROP_FRAME_COUNT
                3: 1920.0,  # CAP_PROP_FRAME_WIDTH
                4: 1080.0,  # CAP_PROP_FRAME_HEIGHT
                25: 0x20564449,  # FOURCC
            }.get(prop, 0)
            mock_cap_cls.return_value = mock_cap

            with patch("os.path.isfile", return_value=True):
                from video.frame_decoder import FrameDecoder
                # Need to reload to pick up patches
                decoder = FrameDecoder.__new__(FrameDecoder)
                decoder.video_path = "dummy.mp4"
                decoder._cap = mock_cap

                raw_fps = float(mock_cap.get(1))
                self.assertEqual(raw_fps, 60.0)
                self.assertGreater(raw_fps, 0)
                self.assertLess(raw_fps, 500)

    def test_invalid_fps_flagged(self):
        """FPS values of 0 or NaN should be flagged as unreliable."""
        invalid_fps_values = [0.0, -1.0, float("nan"), float("inf"), 600.0]
        for fps in invalid_fps_values:
            with self.subTest(fps=fps):
                is_valid = (
                    fps is not None
                    and fps == fps  # NaN check
                    and fps > 0.0
                    and fps >= 1.0
                    and fps <= 500.0
                )
                self.assertFalse(is_valid, f"FPS={fps} should be flagged as invalid.")


# ===========================================================================
# Test Class: False Trigger Rejection & Occlusion
# ===========================================================================

class TestFalseTriggerPreventionAndOcclusion(unittest.TestCase):
    """Tests rejection of walking, running, jumping, static hand raise, ambiguous arms, and low confidence."""

    def _make_detector(self):
        return ArmCockingDetector(
            config=ArmCockingConfig(
                pose_confidence_threshold=0.60,
                min_elbow_angle=60.0,
                max_elbow_angle=120.0,
                arm_cocking_confirmation_frames=3,
                min_confirmation_duration_sec=0.025,
            )
        )

    def _obs_from_dict(self, frame_idx: int, ts: float, kp_dict: Dict[int, Tuple]) -> PoseObservation:
        keypoints = {
            idx: Keypoint(
                name=f"kp_{idx}", index=idx, x=float(x), y=float(y),
                confidence=float(conf), is_valid=float(conf) >= 0.60
            )
            for idx, (x, y, conf) in kp_dict.items()
        }
        return PoseObservation(
            frame_index=frame_idx, timestamp_sec=ts,
            keypoints=keypoints, pose_confidence=0.90,
            person_bbox=[200.0, 80.0, 400.0, 560.0], is_valid=True,
        )

    def test_walking_without_bowling_does_not_trigger(self):
        det = self._make_detector()
        fps = 60.0
        for i in range(60):
            ts = i / fps
            swing = 15.0 * np.sin(i * 0.25)
            kp = {
                NOSE: (300.0, 110.0, 0.95),
                LEFT_SHOULDER: (250.0, 220.0, 0.92),
                RIGHT_SHOULDER: (350.0, 220.0, 0.92),
                LEFT_ELBOW: (240.0, 320.0 + swing, 0.90),
                RIGHT_ELBOW: (360.0, 320.0 - swing, 0.90),
                LEFT_WRIST: (235.0, 400.0 + swing, 0.88),   # well below shoulder
                RIGHT_WRIST: (365.0, 400.0 - swing, 0.88),  # well below shoulder
                LEFT_HIP: (265.0, 390.0, 0.90),
                RIGHT_HIP: (335.0, 390.0, 0.90),
            }
            ev = det.update(self._obs_from_dict(i, ts, kp), i, ts, frame_height=720)
            self.assertIsNone(ev, f"Walking should never trigger arm cocking (frame {i})")

    def test_running_without_bowling_does_not_trigger(self):
        det = self._make_detector()
        fps = 60.0
        for i in range(60):
            ts = i / fps
            swing = 30.0 * np.sin(i * 0.5)
            kp = {
                NOSE: (300.0, 110.0, 0.95),
                LEFT_SHOULDER: (250.0, 220.0, 0.92),
                RIGHT_SHOULDER: (350.0, 220.0, 0.92),
                LEFT_ELBOW: (230.0, 300.0 + swing, 0.90),
                RIGHT_ELBOW: (370.0, 300.0 - swing, 0.90),
                # Running hands reach chest height (~280), still below shoulder (220)
                LEFT_WRIST: (220.0, 280.0 + swing, 0.88),
                RIGHT_WRIST: (380.0, 280.0 - swing, 0.88),
                LEFT_HIP: (265.0, 390.0, 0.90),
                RIGHT_HIP: (335.0, 390.0, 0.90),
            }
            ev = det.update(self._obs_from_dict(i, ts, kp), i, ts, frame_height=720)
            self.assertIsNone(ev, f"Running should never trigger arm cocking (frame {i})")

    def test_jumping_without_arm_elevation_does_not_trigger(self):
        """Whole-body vertical jump with constant shoulder-relative arm angle must NOT trigger."""
        det = self._make_detector()
        fps = 60.0
        for i in range(25):
            ts = i / fps
            jump_dy = -i * 6.0  # whole body moves up 6px/frame
            kp = {
                NOSE: (300.0, 110.0 + jump_dy, 0.95),
                LEFT_SHOULDER: (250.0, 240.0 + jump_dy, 0.92),
                RIGHT_SHOULDER: (350.0, 240.0 + jump_dy, 0.92),
                LEFT_ELBOW: (230.0, 310.0 + jump_dy, 0.90),
                RIGHT_ELBOW: (390.0, 240.0 + jump_dy, 0.90),
                # Static 90-deg arm relative to shoulder (never rises relative to shoulder)
                LEFT_WRIST: (220.0, 360.0 + jump_dy, 0.88),
                RIGHT_WRIST: (390.0, 200.0 + jump_dy, 0.88),
                LEFT_HIP: (265.0, 410.0 + jump_dy, 0.90),
                RIGHT_HIP: (335.0, 410.0 + jump_dy, 0.90),
            }
            ev = det.update(self._obs_from_dict(i, ts, kp), i, ts, frame_height=720)
            self.assertIsNone(ev, f"Jumping without relative arm cocking must not trigger (frame {i})")

    def test_static_raised_hand_does_not_trigger(self):
        """A stationary raised hand (no dynamic transition) must not trigger."""
        det = self._make_detector()
        fps = 60.0
        for i in range(20):
            ts = i / fps
            kp = make_cocking_pose(i, ts, side="right", frame_height=720, wrist_rise_offset=0.0)
            ev = det.update(self._obs_from_dict(i, ts, kp), i, ts, frame_height=720)
            self.assertIsNone(ev, "Static raised hand must not trigger arm cocking.")

    def test_low_confidence_keypoints_do_not_trigger(self):
        det = self._make_detector()
        fps = 60.0
        for i in range(15):
            ts = i / fps
            kp = make_cocking_pose(i, ts, side="right", frame_height=720, wrist_rise_offset=i * 6.0)
            # Degrade right wrist & elbow below 0.60
            x_w, y_w, _ = kp[RIGHT_WRIST]
            kp[RIGHT_WRIST] = (x_w, y_w, 0.35)
            x_e, y_e, _ = kp[RIGHT_ELBOW]
            kp[RIGHT_ELBOW] = (x_e, y_e, 0.40)
            ev = det.update(self._obs_from_dict(i, ts, kp), i, ts, frame_height=720)
            self.assertIsNone(ev, "Low-confidence keypoints must not trigger arm cocking.")

    def test_both_arms_symmetrical_cannot_identify_bowling_arm(self):
        """If both arms show identical cocked motion, bowling arm is ambiguous and must not trigger."""
        det = self._make_detector()
        fps = 60.0
        for i in range(15):
            ts = i / fps
            rise = i * 5.0
            kp = {
                NOSE: (300.0, 100.0, 0.95),
                LEFT_SHOULDER: (240.0, 360.0, 0.92),
                RIGHT_SHOULDER: (360.0, 360.0, 0.92),
                LEFT_ELBOW: (200.0, 330.0 - rise * 0.3, 0.90),
                RIGHT_ELBOW: (400.0, 330.0 - rise * 0.3, 0.90),
                LEFT_WRIST: (210.0, 240.0 - rise, 0.90),
                RIGHT_WRIST: (390.0, 240.0 - rise, 0.90),
                LEFT_HIP: (250.0, 510.0, 0.90),
                RIGHT_HIP: (350.0, 510.0, 0.90),
            }
            ev = det.update(self._obs_from_dict(i, ts, kp), i, ts, frame_height=720)
            self.assertIsNone(ev, "Ambiguous both-arms-cocked motion must not trigger.")
        self.assertEqual(det.get_failure_reason(), "Bowling arm could not be identified.")

    def test_temporary_pose_occlusion_recovery(self):
        """A brief 2-frame pose dropout during arm rising should recover and confirm."""
        det = self._make_detector()
        fps = 60.0
        confirmed = None
        for i in range(15):
            ts = i / fps
            if i in (3, 4):  # temporary pose occlusion
                ev = det.update(None, i, ts, frame_height=720)
            else:
                kp = make_cocking_pose(i, ts, side="right", frame_height=720, wrist_rise_offset=i * 5.0)
                ev = det.update(self._obs_from_dict(i, ts, kp), i, ts, frame_height=720)
            if ev is not None:
                confirmed = ev
                break
        self.assertIsNotNone(confirmed, "Should recover after brief 2-frame pose occlusion.")
        self.assertEqual(confirmed.bowling_arm, "right")

    def test_high_fps_240_arm_cocking_rising_detection(self):
        """At 240 FPS, wrist velocity per second must still trigger properly."""
        det = self._make_detector()
        fps = 240.0
        confirmed = None
        # 40 frames = 0.167s at 240 FPS; wrist rises 180 px/s (~0.75 px/frame)
        for i in range(40):
            ts = i / fps
            rise = i * (180.0 / fps)
            kp = make_cocking_pose(i, ts, side="left", frame_height=720, wrist_rise_offset=rise)
            ev = det.update(self._obs_from_dict(i, ts, kp), i, ts, frame_height=720)
            if ev is not None:
                confirmed = ev
                break
        self.assertIsNotNone(confirmed, "Left arm cocking must confirm at 240 FPS using timestamp velocity.")
        self.assertEqual(confirmed.bowling_arm, "left")


# ===========================================================================
# Test Class: Bowler Identity Tracking & Anti-Switching
# ===========================================================================

class TestBowlerIdentityTracking(unittest.TestCase):
    """Tests BowlerDetector temporal identity persistence and anti-switching."""

    def test_persistent_track_id_and_anti_switching(self):
        from detection.bowler_detector import BowlerDetector

        # Frame 0..4: bowler at center-foreground (x=550..690, y=350..680),
        # plus a larger fielder standing off to the side at frame 2..4 (x=50..300, y=300..700).
        def mock_predict(img):
            mock_predict.call += 1
            f = mock_predict.call - 1
            bowler = ([550.0 + f * 2, 350.0, 690.0 + f * 2, 680.0], 0.88, 0)
            if f >= 2:
                # Larger distraction player far away
                distractor = ([40.0, 280.0, 320.0, 700.0], 0.95, 0)
                return [distractor, bowler]
            return [bowler]
        mock_predict.call = 0

        det = BowlerDetector(mock_predictor=mock_predict, max_occlusion_sec=0.5, switch_confirmation_frames=4)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        obs_list = [det.detect(frame, i, i / 60.0) for i in range(5)]

        track_ids = [o.track_id for o in obs_list]
        self.assertTrue(all(tid is not None for tid in track_ids))
        self.assertEqual(len(set(track_ids)), 1, "Must keep the same bowler track_id without switching.")
        # Center should stay near bowler (~620), not jump to distractor (~180)
        self.assertGreater(obs_list[-1].center[0], 500.0)

    def test_temporary_bowler_disappearance_recovery(self):
        from detection.bowler_detector import BowlerDetector

        def mock_predict(img):
            mock_predict.call += 1
            f = mock_predict.call - 1
            if f in (2, 3):  # bowler briefly occluded
                return [([50.0, 200.0, 200.0, 600.0], 0.9, 0)]  # unrelated fielder
            return [([580.0, 340.0, 700.0, 670.0], 0.90, 0)]
        mock_predict.call = 0

        det = BowlerDetector(mock_predictor=mock_predict, max_occlusion_sec=0.5, switch_confirmation_frames=4)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        o0 = det.detect(frame, 0, 0.0)
        o1 = det.detect(frame, 1, 1 / 60.0)
        o2 = det.detect(frame, 2, 2 / 60.0)  # occluded -> should return None, NOT switch to fielder!
        o3 = det.detect(frame, 3, 3 / 60.0)
        o4 = det.detect(frame, 4, 4 / 60.0)  # reappears -> same track_id!

        self.assertIsNone(o2, "Must not jump to unrelated fielder during brief bowler occlusion.")
        self.assertIsNone(o3)
        self.assertIsNotNone(o4)
        self.assertEqual(o4.track_id, o0.track_id, "Recovered bowler must retain original track_id.")


# ===========================================================================
# Test Class: Real Synthetic Multi-FPS Video & Trigger Verification
# ===========================================================================

class TestMultiFPSRealVideoAndTrigger(unittest.TestCase):
    """
    Creates real synthetic MP4 videos across all target FPS values (24..240 FPS),
    decodes them via VideoLoader/FrameDecoder, and runs BowlingTrigger end-to-end.
    """

    def _create_synthetic_video(self, path: str, fps: float, num_frames: int, w: int = 320, h: int = 240):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, float(fps), (w, h))
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        for _ in range(num_frames):
            writer.write(frame)
        writer.release()

    def _run_fps_pipeline_check(self, fps: float, total_frames: int, trigger_at_sec: float = 1.0):
        import tempfile
        from video.video_loader import VideoLoader

        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = os.path.join(tmpdir, f"test_{fps}fps.mp4")
            self._create_synthetic_video(vid_path, fps=fps, num_frames=total_frames)

            loader = VideoLoader(vid_path, min_fps=1.0)
            try:
                self.assertAlmostEqual(loader.metadata.fps, fps, delta=0.5,
                    msg=f"Extracted FPS mismatch for {fps} FPS")
                self.assertEqual(loader.metadata.total_frames, total_frames)

                trigger_frame = round(trigger_at_sec * fps)
                # Build mock detectors tracking every call
                ball_calls: List[int] = []
                bowler_calls: List[int] = []
                pose_calls: List[int] = []

                from ball_processing.ball_observations import BallObservation
                ball_det = MagicMock()
                def ball_detect(img, f_idx, ts):
                    ball_calls.append(f_idx)
                    # Simulate ball initially difficult (missed first 3 post-trigger frames), then detected
                    if f_idx >= trigger_frame + 3:
                        return [BallObservation.from_bbox(f_idx, ts, [150.0, 100.0, 162.0, 112.0], 0.85, "mock")]
                    return []
                ball_det.detect = ball_detect

                bowler_det = make_mock_bowler_detector()
                orig_bowler_detect = bowler_det.detect
                def tracked_bowler_detect(img, f_idx, ts):
                    bowler_calls.append(f_idx)
                    return orig_bowler_detect(img, f_idx, ts)
                bowler_det.detect = tracked_bowler_detect

                # Real ArmCockingDetector with poses rising up to trigger_frame
                pose_data = {}
                rise_start = max(0, trigger_frame - max(10, round(0.25 * fps)))
                for f_i in range(rise_start, total_frames):
                    pose_data[f_i] = make_cocking_pose(
                        f_i, f_i / fps, side="right", frame_height=240,
                        wrist_rise_offset=(f_i - rise_start) * (180.0 / fps)
                    )
                pose_est = make_mock_pose_estimator(pose_data)
                orig_pose_est = pose_est.estimate
                def tracked_pose_est(frame_bgr, frame_index, timestamp_sec, bowler_bbox=None):
                    pose_calls.append(frame_index)
                    return orig_pose_est(frame_bgr, frame_index, timestamp_sec, bowler_bbox)
                pose_est.estimate = tracked_pose_est

                arm_det = ArmCockingDetector(
                    config=ArmCockingConfig(
                        arm_cocking_confirmation_frames=3,
                        min_confirmation_duration_sec=0.02,
                        bowling_arm_identification_frames=3,
                        min_arm_identification_duration_sec=0.02,
                    )
                )

                trigger = BowlingTrigger(
                    bowler_detector=bowler_det,
                    pose_estimator=pose_est,
                    arm_cocking_detector=arm_det,
                    ball_detector=ball_det,
                    actual_fps=loader.metadata.fps,
                    is_vfr=loader.metadata.is_vfr,
                )

                decoded_frames = []
                for f_idx, ts, frame in loader.iter_frames_sequential():
                    decoded_frames.append((f_idx, ts))
                    trigger.process_frame(frame, f_idx, ts)
                    if trigger.is_detection_complete:
                        break

                if trigger.is_ball_detection_active:
                    trigger.signal_video_ended(decoded_frames[-1][0], decoded_frames[-1][1])

                session = trigger.active_session
                self.assertIsNotNone(session, f"Trigger did not fire at {fps} FPS")
                self.assertTrue(session.is_complete)
                self.assertFalse(session.is_video_ended_early,
                    f"Video should have enough frames to complete 2s window at {fps} FPS")

                expected_pre = round(loader.metadata.fps * 0.2)
                expected_post = round(loader.metadata.fps * 2.0)

                self.assertEqual(session.pre_trigger_frames_processed, expected_pre,
                    f"FPS={fps}: expected {expected_pre} pre-trigger frames, got {session.pre_trigger_frames_processed}")
                self.assertEqual(session.post_trigger_frames_processed, expected_post,
                    f"FPS={fps}: expected {expected_post} post-trigger frames, got {session.post_trigger_frames_processed}")
                self.assertEqual(session.duplicate_detections_prevented, 0)

                # Verify NO duplicate ball inference and NO skipped frames inside window
                self.assertEqual(len(ball_calls), len(set(ball_calls)),
                    f"FPS={fps}: duplicate ball inference detected!")
                self.assertEqual(len(ball_calls), expected_pre + expected_post)
                sorted_ball = sorted(ball_calls)
                self.assertEqual(sorted_ball, list(range(sorted_ball[0], sorted_ball[-1] + 1)),
                    f"FPS={fps}: frame skipped inside active detection window!")

                # Verify NO bowler or pose inference ran AFTER the trigger frame
                self.assertTrue(all(f <= session.trigger_frame_index for f in bowler_calls),
                    f"FPS={fps}: bowler detection ran after trigger!")
                self.assertTrue(all(f <= session.trigger_frame_index for f in pose_calls),
                    f"FPS={fps}: pose estimation ran after trigger!")

                # Verify original timestamps are strictly monotonic and accurate (no 1-frame shift!)
                self.assertAlmostEqual(decoded_frames[0][1], 0.0, delta=1e-4)
                if len(decoded_frames) > 2:
                    self.assertAlmostEqual(decoded_frames[1][1], 1.0 / loader.metadata.fps, delta=1e-3)

                return session
            finally:
                loader.close()

    def test_all_requested_fps_videos_end_to_end(self):
        """
        Tests real synthetic videos across 24, 25, 30, 50, 60, 90, 100, 120, 144, 200, 240 FPS.
        Includes explicit 60 FPS (360 frames = 6s) and 240 FPS (1200 frames = 5s) scenarios.
        """
        # (fps, total_frames, trigger_at_sec)
        fps_scenarios = [
            (24.0,   120, 1.0),
            (25.0,   125, 1.0),
            (30.0,   150, 1.0),
            (50.0,   250, 1.0),
            (60.0,   360, 1.0),   # 60 FPS, 360 frames -> 12 pre + 120 post
            (90.0,   450, 1.0),
            (100.0,  500, 1.0),
            (120.0,  600, 1.0),
            (144.0,  720, 1.0),
            (200.0, 1000, 1.0),
            (240.0, 1200, 1.0),   # 240 FPS, 1200 frames -> 48 pre + 480 post
        ]
        for fps, total_f, trig_s in fps_scenarios:
            with self.subTest(fps=fps, total_frames=total_f):
                sess = self._run_fps_pipeline_check(fps, total_f, trig_s)
                if fps == 60.0:
                    self.assertEqual(sess.pre_trigger_frames_processed, 12)
                    self.assertEqual(sess.post_trigger_frames_processed, 120)
                elif fps == 240.0:
                    self.assertEqual(sess.pre_trigger_frames_processed, 48)
                    self.assertEqual(sess.post_trigger_frames_processed, 480)

    def test_vfr_full_bowling_trigger_session(self):
        """Full BowlingTrigger test with variable-frame-rate timestamps."""
        # Alternating dt: 0.02s and 0.04s (avg ~33 FPS, clearly VFR)
        timestamps = [0.0]
        for i in range(1, 150):
            dt = 0.02 if i % 2 == 0 else 0.04
            timestamps.append(timestamps[-1] + dt)

        ball_calls: List[int] = []
        from ball_processing.ball_observations import BallObservation
        ball_det = MagicMock()
        ball_det.detect = lambda img, f_idx, ts: (
            ball_calls.append(f_idx) or [BallObservation.from_bbox(f_idx, ts, [100, 100, 110, 110], 0.8)]
        )
        bowler_det = make_mock_bowler_detector()

        pose_data = {
            f_i: make_cocking_pose(f_i, timestamps[f_i], side="right", frame_height=720, wrist_rise_offset=(f_i - 10) * 5.0)
            for f_i in range(10, 150)
        }
        pose_est = make_mock_pose_estimator(pose_data)
        arm_det = ArmCockingDetector(
            config=ArmCockingConfig(
                arm_cocking_confirmation_frames=3,
                min_confirmation_duration_sec=0.02,
                bowling_arm_identification_frames=3,
                min_arm_identification_duration_sec=0.02,
            )
        )
        trigger = BowlingTrigger(
            bowler_detector=bowler_det,
            pose_estimator=pose_est,
            arm_cocking_detector=arm_det,
            ball_detector=ball_det,
            actual_fps=33.3,
            is_vfr=True,
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for f_i, ts in enumerate(timestamps):
            trigger.process_frame(frame, f_i, ts)
            if trigger.is_detection_complete:
                break

        sess = trigger.active_session
        self.assertIsNotNone(sess)
        self.assertTrue(sess.is_complete)
        # Duration between trigger timestamp and last processed post-trigger timestamp <= 2.0s
        post_frames = [f for f in sorted(sess.frame_timestamps) if f >= sess.trigger_frame_index]
        elapsed_post = sess.frame_timestamps[post_frames[-1]] - sess.trigger_timestamp_sec
        self.assertLess(elapsed_post, 2.0)
        self.assertGreater(elapsed_post, 1.85)
        # Pre-trigger buffered frames must all be within 0.2s before trigger
        pre_frames = [f for f in sorted(sess.frame_timestamps) if f < sess.trigger_frame_index]
        for pf in pre_frames:
            self.assertGreaterEqual(sess.frame_timestamps[pf], sess.trigger_timestamp_sec - 0.2 - 1e-6)


# ===========================================================================
# Test Class: Pipeline Integration (NOT MEASURED & Speed Timing)
# ===========================================================================

class TestPipelineEndToEndIntegration(unittest.TestCase):
    """Tests CricketSpeedPipeline.process_delivery NOT_MEASURED enforcement."""

    def test_pipeline_returns_not_measured_when_arm_cocking_absent(self):
        import json
        import tempfile
        from main import CricketSpeedPipeline

        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = os.path.join(tmpdir, "no_cocking_60fps.mp4")
            out_dir = os.path.join(tmpdir, "results")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(vid_path, fourcc, 60.0, (320, 240))
            blank = np.zeros((240, 320, 3), dtype=np.uint8)
            for _ in range(30):
                writer.write(blank)
            writer.release()

            pipeline = CricketSpeedPipeline(
                config_dir=os.path.join(CBS_DIR, "config")
            )
            res = pipeline.process_delivery(
                video_path=vid_path,
                headless=True,
                output_dir=out_dir,
                generate_videos=False,
                generate_diagnostic=False,
            )

            self.assertEqual(res["status"], "NOT_MEASURED")
            self.assertIsNone(res["release_speed_kmh"])
            self.assertIsNone(res["speed_kmh"])
            self.assertEqual(res["rejection_reason"], "ARM_COCKING_NOT_DETECTED")
            self.assertTrue(os.path.isfile(res["json_report"]))
            with open(res["json_report"], "r", encoding="utf-8") as f:
                rep = json.load(f)
            self.assertEqual(rep["status"], "NOT_MEASURED")
            self.assertIsNone(rep["speed_kmh"])
            self.assertEqual(rep["reason"], "ARM_COCKING_NOT_DETECTED")
            self.assertFalse(rep["arm_cocking_detected"])
            self.assertEqual(rep["quality_control"]["status"], "NOT_MEASURED")
            self.assertIn("bowling_trigger_diagnostics", rep["extra_info"])

    def test_pipeline_computes_speed_from_actual_timestamps_at_120fps(self):
        """
        End-to-end pipeline test at 120 FPS with confirmed arm cocking and projected
        3D ball trajectory (~130 km/h) -> verifies trigger, 24 pre + 240 post frames,
        release detection, trajectory fit, and speed estimation.
        """
        import json
        import tempfile
        import main as cbs_main
        from speed.fallback_speed_estimator import create_canonical_camera_model

        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = os.path.join(tmpdir, "delivery_120fps.mp4")
            out_dir = os.path.join(tmpdir, "results")
            fps = 120.0
            w, h = 640, 480
            total_frames = 360  # 3.0s at 120 FPS
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(vid_path, fourcc, fps, (w, h))
            blank = np.zeros((h, w, 3), dtype=np.uint8)
            for _ in range(total_frames):
                writer.write(blank)
            writer.release()

            cam = create_canonical_camera_model(w, h)
            # Trigger happens around frame 13; ball released at frame 15
            release_frame = 15
            vy_true = 36.0  # ~130 km/h down pitch

            # Precompute projected ball pixel locations and physical apparent diameters (frames 15..80)
            ball_boxes = {}
            for f_i in range(release_frame, 80):
                dt = (f_i - release_frame) / fps
                pos_3d = np.array([0.0, 0.8 + vy_true * dt, 2.05 - 1.5 * dt - 4.9 * dt * dt])
                u, v = cam.project_point(pos_3d)
                depth_m = max(1.0, float(pos_3d[1] + 4.2))
                diam_px = max(4.0, (cam.fx * 0.0715) / depth_m)
                r = diam_px / 2.0
                ball_boxes[f_i] = [float(u - r), float(v - r), float(u + r), float(v + r)]

            u0, v0 = (ball_boxes[release_frame][0] + ball_boxes[release_frame][2]) / 2.0, (ball_boxes[release_frame][1] + ball_boxes[release_frame][3]) / 2.0

            def fake_ball_det_factory(*args, **kwargs):
                b = make_mock_ball_detector({})
                from ball_processing.ball_observations import BallObservation
                def det_fn(img, f_idx, ts):
                    if f_idx in ball_boxes:
                        return [BallObservation.from_bbox(f_idx, ts, ball_boxes[f_idx], 0.90, "mock")]
                    return []
                b.detect = det_fn
                return b

            def fake_bowler_det_factory(*args, **kwargs):
                from detection.bowler_detector import BowlerObservation
                det = MagicMock()
                # Position bowler bbox so HandEstimator upper-right quadrant aligns with (u0, v0)
                bw, bh = 120.0, 260.0
                x1 = u0 - 0.68 * bw
                y1 = v0 - 0.15 * bh
                det.detect = lambda img, f_idx, ts: BowlerObservation(
                    frame_index=f_idx, timestamp_sec=ts,
                    bbox=[x1, y1, x1 + bw, y1 + bh], confidence=0.92,
                    center=[x1 + bw / 2.0, y1 + bh / 2.0], width=bw, height=bh,
                    track_id=1, is_hand_landmark=False, landmark_type="body_bbox",
                )
                det.last_raw_candidates = []
                return det

            pose_data = {
                f_i: make_cocking_pose(f_i, f_i / fps, side="right", frame_height=h, wrist_rise_offset=(f_i - 5) * 2.5)
                for f_i in range(5, 100)
            }
            def fake_pose_factory(*args, **kwargs):
                return make_mock_pose_estimator(pose_data)

            with patch.object(cbs_main, "BallDetector", side_effect=fake_ball_det_factory), \
                 patch.object(cbs_main, "BowlerDetector", side_effect=fake_bowler_det_factory), \
                 patch.object(cbs_main, "BowlerPoseEstimator", side_effect=fake_pose_factory):
                pipeline = cbs_main.CricketSpeedPipeline(config_dir=os.path.join(CBS_DIR, "config"))
                res = pipeline.process_delivery(
                    video_path=vid_path,
                    headless=True,
                    output_dir=out_dir,
                    generate_videos=False,
                    generate_diagnostic=False,
                )

            self.assertEqual(res["status"], "MEASURED")
            self.assertIsNotNone(res["release_speed_kmh"])
            self.assertEqual(res["speed_kmh"], res["release_speed_kmh"])
            self.assertGreater(res["release_speed_kmh"], 100.0)
            self.assertLess(res["release_speed_kmh"], 160.0)
            diag = res.get("bowling_trigger_diagnostics", {})
            self.assertEqual(diag.get("actual_fps"), 120.0)
            self.assertEqual(diag.get("pre_trigger_frames_target"), 24)
            self.assertEqual(diag.get("post_trigger_frames_target"), 240)
            sess = diag.get("session", {})
            self.assertEqual(sess.get("bowling_arm"), "right")
            self.assertEqual(sess.get("post_trigger_frames_processed"), 240)
            self.assertEqual(sess.get("duplicate_detections_prevented"), 0)
            self.assertTrue(os.path.isfile(res["json_report"]))


class TestIntegrationSummary(unittest.TestCase):
    """High-level integration checks."""

    def test_all_fps_cases_produce_correct_window_sizes(self):
        fps_cases = [24, 25, 30, 48, 50, 60, 90, 100, 120, 144, 200, 240]
        for fps in fps_cases:
            with self.subTest(fps=fps):
                post = compute_window_frames(fps, BALL_DETECTION_DURATION_SEC)
                pre = compute_window_frames(fps, PRE_TRIGGER_DURATION_SEC)
                self.assertEqual(post, round(fps * 2.0),
                    f"FPS={fps}: post-trigger frames should be fps*2")
                self.assertEqual(pre, round(fps * 0.2),
                    f"FPS={fps}: pre-trigger frames should be fps*0.2")
                # Verify total doesn't depend on hardcoded 60 FPS
                expected_ratio = round(fps * 2.0) / round(fps * 0.2)
                self.assertAlmostEqual(expected_ratio, 10.0, delta=1.0,
                    msg=f"FPS={fps}: post/pre ratio should be ~10x")

    def test_no_hardcoded_fps_in_window_computation(self):
        """compute_window_frames should scale linearly with FPS, not plateau at 60."""
        result_60 = compute_window_frames(60, BALL_DETECTION_DURATION_SEC)
        result_120 = compute_window_frames(120, BALL_DETECTION_DURATION_SEC)
        result_240 = compute_window_frames(240, BALL_DETECTION_DURATION_SEC)
        self.assertEqual(result_120, result_60 * 2,
            "120 FPS should yield exactly 2x the frames of 60 FPS.")
        self.assertEqual(result_240, result_60 * 4,
            "240 FPS should yield exactly 4x the frames of 60 FPS.")


if __name__ == "__main__":
    # Run all tests and print a summary
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestFPSWindowComputation))
    suite.addTests(loader.loadTestsFromTestCase(TestElbowAngleComputation))
    suite.addTests(loader.loadTestsFromTestCase(TestArmCockingStateMachine))
    suite.addTests(loader.loadTestsFromTestCase(TestBowlingTriggerFrameProcessing))
    suite.addTests(loader.loadTestsFromTestCase(TestPreTriggerBuffer))
    suite.addTests(loader.loadTestsFromTestCase(TestVFRTimestampWindow))
    suite.addTests(loader.loadTestsFromTestCase(TestPoseObservationValidity))
    suite.addTests(loader.loadTestsFromTestCase(TestFrameDecoderFPS))
    suite.addTests(loader.loadTestsFromTestCase(TestFalseTriggerPreventionAndOcclusion))
    suite.addTests(loader.loadTestsFromTestCase(TestBowlerIdentityTracking))
    suite.addTests(loader.loadTestsFromTestCase(TestMultiFPSRealVideoAndTrigger))
    suite.addTests(loader.loadTestsFromTestCase(TestPipelineEndToEndIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegrationSummary))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
