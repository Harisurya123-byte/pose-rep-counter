#!/usr/bin/env python3.12
"""Pose Rep Counter - live webcam app.

Counts squats, push-ups and jumping jacks from your webcam using
MediaPipe's Pose Landmarker. All the counting logic lives in reps.py
(stdlib only, unit-tested); this file is only camera + model + drawing.

Keys:
    1 / 2 / 3   switch mode: squat / push-up / jumping jack
    R           reset the current mode's count
    Q / Escape  quit

The pose model (~9 MB) is downloaded once into a temp cache folder -
it is never committed to the repo and needs an internet connection
on first run.
"""

import argparse
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from reps import RepCounter, MODES

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_PATH = Path(tempfile.gettempdir()) / "pose_rep_counter" / "pose_landmarker_lite.task"

# MediaPipe's 33 pose landmarks, in the order this app uses them.
LANDMARK_NAMES = {
    0: "nose",
    11: "left_shoulder", 12: "right_shoulder",
    13: "left_elbow", 14: "right_elbow",
    15: "left_wrist", 16: "right_wrist",
    23: "left_hip", 24: "right_hip",
    25: "left_knee", 26: "right_knee",
    27: "left_ankle", 28: "right_ankle",
}

# Standard pose skeleton connections (pairs of landmark indices).
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (15, 17), (15, 19), (16, 18), (16, 20),
    (27, 29), (27, 31), (28, 30), (28, 32),
    (0, 11), (0, 12),
]

MODE_KEYS = {ord("1"): "squat", ord("2"): "pushup", ord("3"): "jumping_jack"}
MODE_LABELS = {"squat": "SQUAT", "pushup": "PUSH-UP", "jumping_jack": "JUMPING JACK"}


def ensure_model():
    """Download the pose model to the temp cache if it isn't there yet."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return MODEL_PATH
    print("Downloading pose model (~9 MB, one time only)...")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def make_landmarker(model_path):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def to_landmark_dict(pose_landmarks, width, height):
    """Convert MediaPipe landmarks to {name: (x_px, y_px)} for reps.py."""
    landmarks = {}
    for idx, name in LANDMARK_NAMES.items():
        if idx < len(pose_landmarks):
            lm = pose_landmarks[idx]
            landmarks[name] = (lm.x * width, lm.y * height)
    return landmarks


def draw_skeleton(frame, pose_landmarks):
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in pose_landmarks]
    for a, b in POSE_CONNECTIONS:
        if a < len(points) and b < len(points):
            cv2.line(frame, points[a], points[b], (0, 220, 120), 2, cv2.LINE_AA)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)


def draw_overlay(frame, counter):
    """Big rep count, current angle, phase bar, controls hint."""
    h, w = frame.shape[:2]

    # Top-left panel background.
    cv2.rectangle(frame, (0, 0), (340, 170), (0, 0, 0), -1)
    cv2.putText(frame, MODE_LABELS[counter.mode], (16, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 120), 2, cv2.LINE_AA)
    cv2.putText(frame, f"REPS  {counter.count}", (16, 96),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)

    if counter.mode == "jumping_jack":
        detail = f"phase: {counter.phase.upper()}"
    else:
        angle = counter.last_angle
        angle_text = f"{angle:5.1f} deg" if angle is not None else "  --- deg"
        detail = f"angle: {angle_text}   phase: {counter.phase.upper()}"
    cv2.putText(frame, detail, (16, 132),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)

    # Phase bar: fills as you move from the top of the rep to the bottom.
    bar_x, bar_y, bar_w, bar_h = 16, 146, 300, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (90, 90, 90), 1)
    filled = int(bar_w * counter.progress)
    if filled > 0:
        colour = (0, 200, 255) if counter.phase in ("down", "open") else (0, 220, 120)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h),
                      colour, -1)

    cv2.putText(frame, "1 squat   2 push-up   3 jumping jack   R reset   Q quit",
                (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (220, 220, 220), 1, cv2.LINE_AA)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pose Rep Counter")
    parser.add_argument("--camera", type=int, default=0,
                        help="camera index (default 0)")
    parser.add_argument("--mode", choices=MODES, default="squat",
                        help="starting mode (default squat)")
    args = parser.parse_args(argv)

    try:
        model_path = ensure_model()
    except Exception as exc:  # no internet on first run, etc.
        print(f"Could not download the pose model: {exc}", file=sys.stderr)
        print("Check your internet connection and try again.", file=sys.stderr)
        return 1

    counter = RepCounter(mode=args.mode)
    landmarker = make_landmarker(model_path)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        print(f"Could not open camera {args.camera}.", file=sys.stderr)
        return 1

    print(f"Mode: {args.mode}. Keys: 1/2/3 switch mode, R reset, Q quit.")
    start = time.monotonic()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror, like looking in a mirror
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                data=np.ascontiguousarray(rgb))
            timestamp_ms = int((time.monotonic() - start) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.pose_landmarks:
                pose = result.pose_landmarks[0]
                draw_skeleton(frame, pose)
                landmarks = to_landmark_dict(pose, w, h)
                if counter.update(landmarks):
                    print(f"{MODE_LABELS[counter.mode]} rep {counter.count}")

            draw_overlay(frame, counter)
            cv2.imshow("Pose Rep Counter", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in MODE_KEYS:
                counter.set_mode(MODE_KEYS[key])
                print(f"Mode: {counter.mode}")
            elif key in (ord("r"), ord("R")):
                counter.reset()
                print("Count reset.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
