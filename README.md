# Pose Rep Counter

Count **squats, push-ups and jumping jacks** live from your webcam.
MediaPipe's Pose Landmarker tracks your joints, joint angles drive a
small state machine, and a rep only counts when you complete the full
movement - no half-rep credit, no double-counting for holding the bottom.

## Run

Use Python 3.12. From this folder:

```
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python rep_counter.py
```

Or run `./start.sh` on macOS/Linux after the first install.

The app downloads Google's pose model (about 9 MB) into a temp folder
the first time it runs, so it needs an internet connection once. The
model is never saved into the repo.

Stand back so your whole body is in frame. For push-ups, turn side-on
to the camera so your elbow angle is visible.

## Controls

| Key | Action |
| --- | ------ |
| `1` | Squat mode |
| `2` | Push-up mode |
| `3` | Jumping jack mode |
| `R` | Reset the current mode's count |
| `Q` / `Esc` | Quit |

Options: `--mode squat|pushup|jumping_jack` sets the starting mode,
`--camera 1` uses another camera.

## What you see

- The pose skeleton drawn over the video.
- A big rep count for the current mode (each mode keeps its own count).
- The live joint angle and current phase (`UP` / `DOWN`), plus a phase
  bar that fills as you move toward the bottom of the rep.

## How counting works

All logic lives in `reps.py` (standard library only) as a state machine:

- **Squat** - knee angle (hip-knee-ankle). Below 100 degrees is the
  bottom, back above 160 degrees completes the rep.
- **Push-up** - elbow angle (shoulder-elbow-wrist). Below 90 degrees
  is the bottom, back above 160 degrees completes the rep.
- **Jumping jack** - arms above shoulders *and* legs apart is "open";
  returning to arms down and legs together completes the rep.

A rep must complete the full cycle, and cycles finishing implausibly
fast after the previous rep are ignored as tracking jitter. Partial
reps count nothing, and holding a position never counts twice.

## Tests

Camera-free - `reps.py` needs no MediaPipe or OpenCV:

```
python -m pip install pytest
python -m pytest tests/
```

## Files

- `rep_counter.py` - model loading, camera loop and drawing.
- `reps.py` - angle maths and the rep-counting state machines.
  No camera or model needed.
- `tests/` - camera-free tests for the counting logic.
- `start.sh` - convenience launcher (creates a venv on first run).
