"""Pure rep-counting logic for the Pose Rep Counter.

No camera, no MediaPipe, no OpenCV - only the standard library (math, time).
That is deliberate: everything in this module can be unit-tested with plain
pytest on any machine, and the camera app in rep_counter.py is just a thin
shell that feeds landmark positions in here.

Landmarks are plain ``(x, y)`` tuples in image coordinates
(x grows right, y grows down), exactly as pose estimators report them.
"""

import math
import time

__all__ = [
    "calculate_angle",
    "distance",
    "PhaseCounter",
    "SquatCounter",
    "PushupCounter",
    "JumpingJackCounter",
    "RepCounter",
    "jumping_jack_state",
    "MODES",
]

MODES = ("squat", "pushup", "jumping_jack")


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def calculate_angle(a, b, c):
    """Angle in degrees at point ``b`` formed by points ``a - b - c``.

    A perfectly straight joint is ~180 degrees, a right-angle joint ~90.
    Returns 0.0 for degenerate (zero-length) segments.
    """
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    len_ba = math.hypot(bax, bay)
    len_bc = math.hypot(bcx, bcy)
    if len_ba == 0.0 or len_bc == 0.0:
        return 0.0
    cos_angle = (bax * bcx + bay * bcy) / (len_ba * len_bc)
    cos_angle = max(-1.0, min(1.0, cos_angle))  # clamp float noise
    return math.degrees(math.acos(cos_angle))


def distance(a, b):
    """Euclidean distance between two (x, y) points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _average_angle(triples):
    """Average calculate_angle() over a list of (a, b, c) triples."""
    if not triples:
        return None
    return sum(calculate_angle(a, b, c) for a, b, c in triples) / len(triples)


# --------------------------------------------------------------------------
# Angle-based state machine (squats, push-ups)
# --------------------------------------------------------------------------

class PhaseCounter:
    """Counts reps from a single joint angle over time.

    A rep is a *full cycle*:

        phase "up"   -- angle drops to/below ``down_threshold`` --> phase "down"
        phase "down" -- angle rises to/above ``up_threshold``   --> count + 1,
                                                                     phase "up"

    Consequences, all intentional:

    * A partial rep (never reaching the down threshold) counts nothing.
    * Holding the bottom position counts nothing extra - the phase stays
      "down" until the joint is straight again.
    * ``min_rep_seconds`` debounces: a cycle that completes faster than
      that after the previous counted rep is ignored (tracking jitter).
    """

    def __init__(self, down_threshold, up_threshold, min_rep_seconds=0.4):
        if not down_threshold < up_threshold:
            raise ValueError("down_threshold must be below up_threshold")
        self.down_threshold = float(down_threshold)
        self.up_threshold = float(up_threshold)
        self.min_rep_seconds = float(min_rep_seconds)
        self.count = 0
        self.phase = "up"          # "up" | "down"
        self.last_angle = None
        self._last_rep_time = None

    def reset(self):
        self.count = 0
        self.phase = "up"
        self.last_angle = None
        self._last_rep_time = None

    def update(self, angle, timestamp=None):
        """Feed one angle sample. Returns True iff this sample counted a rep."""
        if angle is None:
            return False
        if timestamp is None:
            timestamp = time.monotonic()
        self.last_angle = float(angle)

        if self.phase == "up":
            if angle <= self.down_threshold:
                self.phase = "down"
            return False

        # phase == "down"
        if angle >= self.up_threshold:
            self.phase = "up"
            if (
                self._last_rep_time is not None
                and timestamp - self._last_rep_time < self.min_rep_seconds
            ):
                return False  # too soon after the last rep: jitter, skip
            self._last_rep_time = timestamp
            self.count += 1
            return True
        return False

    @property
    def progress(self):
        """0.0 at the up threshold, 1.0 at/below the down threshold.

        Handy for drawing a phase bar in the UI.
        """
        if self.last_angle is None:
            return 0.0
        span = self.up_threshold - self.down_threshold
        value = (self.up_threshold - self.last_angle) / span
        return max(0.0, min(1.0, value))


class SquatCounter(PhaseCounter):
    """Squats from the knee angle (hip - knee - ankle).

    Standing is ~170-180 degrees; a solid squat bottom is under ~100.
    """

    def __init__(self, min_rep_seconds=0.4):
        super().__init__(down_threshold=100.0, up_threshold=160.0,
                         min_rep_seconds=min_rep_seconds)


class PushupCounter(PhaseCounter):
    """Push-ups from the elbow angle (shoulder - elbow - wrist).

    Arms straight at the top is ~170-180 degrees; chest down is under ~90.
    """

    def __init__(self, min_rep_seconds=0.4):
        super().__init__(down_threshold=90.0, up_threshold=160.0,
                         min_rep_seconds=min_rep_seconds)


# --------------------------------------------------------------------------
# Jumping jacks (two boolean signals, not one angle)
# --------------------------------------------------------------------------

def jumping_jack_state(landmarks):
    """Return ``(arms_up, legs_apart)`` from a landmarks dict.

    Expected keys: left/right_shoulder, left/right_wrist,
    left/right_hip, left/right_ankle - each an ``(x, y)`` tuple.

    Arms are "up" when both wrists are above their shoulders (smaller y).
    Legs are "apart" when the ankle gap is wider than the shoulder gap.
    Missing landmarks -> (False, False).
    """
    try:
        ls, rs = landmarks["left_shoulder"], landmarks["right_shoulder"]
        lw, rw = landmarks["left_wrist"], landmarks["right_wrist"]
        la, ra = landmarks["left_ankle"], landmarks["right_ankle"]
    except (KeyError, TypeError):
        return False, False
    arms_up = lw[1] < ls[1] and rw[1] < rs[1]
    shoulder_width = distance(ls, rs)
    legs_apart = shoulder_width > 0 and distance(la, ra) > shoulder_width * 1.2
    return arms_up, legs_apart


class JumpingJackCounter:
    """Counts jumping jacks: closed -> open -> closed is one rep.

    "Open" means arms up AND legs apart at the same time. Returning to
    closed (arms down and legs together) completes and counts the rep.
    Holding the open position never double-counts.
    """

    def __init__(self, min_rep_seconds=0.3):
        self.min_rep_seconds = float(min_rep_seconds)
        self.count = 0
        self.phase = "closed"      # "closed" | "open"
        self._last_rep_time = None

    def reset(self):
        self.count = 0
        self.phase = "closed"
        self._last_rep_time = None

    @property
    def progress(self):
        return 1.0 if self.phase == "open" else 0.0

    def update(self, arms_up, legs_apart, timestamp=None):
        """Feed one state sample. Returns True iff this sample counted a rep."""
        if timestamp is None:
            timestamp = time.monotonic()
        is_open = bool(arms_up) and bool(legs_apart)
        is_closed = not arms_up and not legs_apart

        if self.phase == "closed":
            if is_open:
                self.phase = "open"
            return False

        # phase == "open"
        if is_closed:
            self.phase = "closed"
            if (
                self._last_rep_time is not None
                and timestamp - self._last_rep_time < self.min_rep_seconds
            ):
                return False
            self._last_rep_time = timestamp
            self.count += 1
            return True
        return False


# --------------------------------------------------------------------------
# Unified counter used by the camera app
# --------------------------------------------------------------------------

class RepCounter:
    """One counter for the current mode, fed with a landmarks dict.

    Landmark keys (all ``(x, y)`` tuples): left/right_shoulder,
    left/right_elbow, left/right_wrist, left/right_hip,
    left/right_knee, left/right_ankle.
    """

    def __init__(self, mode="squat"):
        self._counters = {
            "squat": SquatCounter(),
            "pushup": PushupCounter(),
            "jumping_jack": JumpingJackCounter(),
        }
        self.mode = None
        self.set_mode(mode)

    def set_mode(self, mode):
        if mode not in self._counters:
            raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
        self.mode = mode

    @property
    def counter(self):
        return self._counters[self.mode]

    @property
    def count(self):
        return self.counter.count

    @property
    def phase(self):
        return self.counter.phase

    @property
    def progress(self):
        return self.counter.progress

    @property
    def last_angle(self):
        """Current joint angle for angle modes, None for jumping jacks."""
        return getattr(self.counter, "last_angle", None)

    def reset(self):
        self.counter.reset()

    def reset_all(self):
        for counter in self._counters.values():
            counter.reset()

    def angle_for_mode(self, landmarks):
        """Joint angle the current mode tracks, or None if unavailable."""
        try:
            if self.mode == "squat":
                return _average_angle([
                    (landmarks["left_hip"], landmarks["left_knee"],
                     landmarks["left_ankle"]),
                    (landmarks["right_hip"], landmarks["right_knee"],
                     landmarks["right_ankle"]),
                ])
            if self.mode == "pushup":
                return _average_angle([
                    (landmarks["left_shoulder"], landmarks["left_elbow"],
                     landmarks["left_wrist"]),
                    (landmarks["right_shoulder"], landmarks["right_elbow"],
                     landmarks["right_wrist"]),
                ])
        except (KeyError, TypeError):
            return None
        return None  # jumping jacks are not angle-based

    def update(self, landmarks, timestamp=None):
        """Feed one frame of landmarks. Returns True iff a rep was counted."""
        if self.mode == "jumping_jack":
            arms_up, legs_apart = jumping_jack_state(landmarks)
            return self.counter.update(arms_up, legs_apart, timestamp)
        angle = self.angle_for_mode(landmarks)
        if angle is None:
            return False
        return self.counter.update(angle, timestamp)
