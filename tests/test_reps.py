"""Camera-free tests for reps.py.

Run with:  python -m pytest tests/
No camera, MediaPipe or OpenCV needed - reps.py is stdlib only.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reps import (
    JumpingJackCounter,
    PushupCounter,
    RepCounter,
    SquatCounter,
    calculate_angle,
    jumping_jack_state,
)

def feed(counter, angles, start=0.0, step=0.2):
    """Feed angles at increasing timestamps, return list of update() results."""
    return [counter.update(a, timestamp=start + i * step)
            for i, a in enumerate(angles)]


# --------------------------------------------------------------------------
# Angle math
# --------------------------------------------------------------------------

def test_straight_line_is_180_degrees():
    angle = calculate_angle((0, 0), (1, 0), (2, 0))
    assert math.isclose(angle, 180.0, abs_tol=1e-6)


def test_right_angle_is_90_degrees():
    angle = calculate_angle((1, 0), (0, 0), (0, 1))
    assert math.isclose(angle, 90.0, abs_tol=1e-6)


def test_degenerate_point_is_zero():
    assert calculate_angle((1, 1), (1, 1), (2, 2)) == 0.0


# --------------------------------------------------------------------------
# Squats
# --------------------------------------------------------------------------

def test_squat_full_cycle_counts_one():
    counter = SquatCounter()
    results = feed(counter, [175, 150, 120, 95, 120, 150, 175])
    assert results[-1] is True
    assert counter.count == 1
    assert counter.phase == "up"


def test_squat_partial_rep_counts_zero():
    counter = SquatCounter()
    # Down to 120 degrees only - never reaches the 100 degree bottom.
    feed(counter, [175, 150, 120, 150, 175])
    assert counter.count == 0


def test_squat_holding_bottom_does_not_double_count():
    counter = SquatCounter()
    # Reach the bottom and hold it for many frames, then come up once.
    feed(counter, [175, 95, 90, 92, 88, 95, 90, 175])
    assert counter.count == 1


def test_squat_two_full_cycles_count_two():
    counter = SquatCounter()
    feed(counter, [175, 95, 175], start=0.0)
    feed(counter, [175, 95, 175], start=2.0)
    assert counter.count == 2


def test_squat_reset():
    counter = SquatCounter()
    feed(counter, [175, 95, 175])
    counter.reset()
    assert counter.count == 0
    assert counter.phase == "up"


# --------------------------------------------------------------------------
# Push-ups
# --------------------------------------------------------------------------

def test_pushup_full_cycle_counts_one():
    counter = PushupCounter()
    results = feed(counter, [175, 140, 110, 80, 110, 140, 175])
    assert results[-1] is True
    assert counter.count == 1


def test_pushup_partial_rep_counts_zero():
    counter = PushupCounter()
    # Elbow only bends to 110 - never reaches the 90 degree bottom.
    feed(counter, [175, 140, 110, 140, 175])
    assert counter.count == 0


def test_pushup_holding_bottom_does_not_double_count():
    counter = PushupCounter()
    feed(counter, [175, 80, 75, 82, 78, 175])
    assert counter.count == 1


# --------------------------------------------------------------------------
# Jumping jacks
# --------------------------------------------------------------------------

def test_jumping_jack_full_cycle_counts_one():
    counter = JumpingJackCounter()
    assert counter.update(False, False, timestamp=0.0) is False   # closed
    assert counter.update(True, True, timestamp=0.2) is False     # open
    assert counter.update(False, False, timestamp=0.4) is True    # closed again
    assert counter.count == 1


def test_jumping_jack_arms_only_counts_zero():
    counter = JumpingJackCounter()
    counter.update(True, False, timestamp=0.0)   # arms up, legs together
    counter.update(False, False, timestamp=0.2)
    assert counter.count == 0


def test_jumping_jack_holding_open_does_not_double_count():
    counter = JumpingJackCounter()
    for i in range(5):
        counter.update(True, True, timestamp=i * 0.2)
    counter.update(False, False, timestamp=1.2)
    assert counter.count == 1


def _jack_landmarks(arms_up, legs_apart):
    """Synthetic landmarks for jumping_jack_state()."""
    shoulder_y, wrist_y = (100, 40) if arms_up else (100, 180)
    ankle_gap = 120 if legs_apart else 30
    return {
        "left_shoulder": (100, shoulder_y), "right_shoulder": (160, shoulder_y),
        "left_wrist": (90, wrist_y), "right_wrist": (170, wrist_y),
        "left_hip": (110, 200), "right_hip": (150, 200),
        "left_ankle": (130 - ankle_gap / 2, 320),
        "right_ankle": (130 + ankle_gap / 2, 320),
    }


def test_jumping_jack_state_detection():
    assert jumping_jack_state(_jack_landmarks(True, True)) == (True, True)
    assert jumping_jack_state(_jack_landmarks(False, False)) == (False, False)
    assert jumping_jack_state({}) == (False, False)


# --------------------------------------------------------------------------
# Unified RepCounter fed with landmarks (the way the app uses it)
# --------------------------------------------------------------------------

def _leg_landmarks(knee_angle_degrees):
    """Build hip/knee/ankle points giving the requested knee angle."""
    # Knee at origin-ish, hip straight up, ankle rotated by the angle.
    theta = math.radians(knee_angle_degrees)
    ankle = (200 + 100 * math.sin(theta), 200 - 100 * math.cos(theta))
    leg = {"hip": (200, 100), "knee": (200, 200), "ankle": ankle}
    landmarks = {}
    for side in ("left", "right"):
        for joint, point in leg.items():
            landmarks[f"{side}_{joint}"] = point
        landmarks[f"{side}_shoulder"] = (200, 60)
        landmarks[f"{side}_elbow"] = (200, 120)
        landmarks[f"{side}_wrist"] = (200, 180)
    return landmarks


def test_rep_counter_squat_from_landmarks():
    counter = RepCounter(mode="squat")
    t = 0.0
    for angle in (175, 130, 95, 130, 175):
        counter.update(_leg_landmarks(angle), timestamp=t)
        t += 0.2
    assert counter.count == 1


def test_rep_counter_rejects_unknown_mode():
    counter = RepCounter(mode="squat")
    try:
        counter.set_mode("cartwheel")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown mode")
