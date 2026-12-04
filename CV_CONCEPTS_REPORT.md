# Invisible Cockpit: Computer Vision Concepts Report

**Project:** a 3-D driving game you control with your hands and head, using only a webcam.
No keyboard, no controller, no gloves.

---

## 1. The big picture

```
Webcam  ->  find hands + face  ->  measure shapes and angles  ->  steady the signals  ->  car controls
```

The camera work runs in its own thread, so the game never waits for the camera.

---

## 2. Computer vision concepts used

| # | CV concept | What it does in the game | How it helps |
|---|---|---|---|
| 1 | **Image preprocessing** (resize, mirror, rotate) | Makes every camera frame small, upright and mirrored like a selfie | Faster processing. Your left hand appears on the left of the screen. A phone camera held sideways still works. |
| 2 | **Hand landmark detection** (MediaPipe Hand Landmarker) | Finds 21 points on each hand (wrist, knuckles, fingertips) in every frame | Gives the exact position of every finger. All controls are built from these points. |
| 3 | **Object tracking** (nearest-neighbour tracking) | Follows each hand from frame to frame | Your left and right hands never swap, even in a big wheel turn or when one hand leaves the view. |
| 4 | **Scale and rotation invariance** (normalising by palm size, using ratios) | Measures fingers relative to the size of your palm | Works if you sit near or far, and with your hand tilted. |
| 5 | **Geometric angle measurement** (atan2) | Measures the angle of the line between your two palms, or the tilt of one hand | This angle is the **steering wheel**. |
| 6 | **Hand shape analysis** (rule-based gesture recognition) | Checks which fingers are bent or straight, and where the thumb points | Detects thumbs up / down (gears), 2 fingers (handbrake) and 3 fingers (nitro). No training needed. |
| 7 | **Hand closure as a continuous value** | Measures how closed your hand is, from 0 (open) to 1 (fist) | **Analog gas pedal:** fist = full gas, half open = half gas. |
| 8 | **Surface orientation** (2-D cross product, signed area) | Checks if your palm faces the camera flat | Tells **brake** (palm flat, like a STOP sign) from **coast** (open hand turned to the side). |
| 9 | **Temporal filtering** (smoothing, dead zone, hold-for-N-frames, cooldown) | Steadies the signals over time | The steering does not shake. A gesture must be held for 3 frames to count, and a gear change fires only once. |
| 10 | **Face landmarks and head pose** (MediaPipe Face Landmarker, 3-D rotation matrix) | Finds your face and how your head is turned (yaw, pitch, roll) | Turn your head and the game camera looks into the corner. Looking at the corner point gives bonus points. The face is also used to turn the camera image upright. |
| 11 | **Deep learning on landmark sequences** (GestureNet: 1-D CNN + GRU, PyTorch) | A trained network that classifies gestures from 12 frames in a row | An optional second method. It is switched off for now because the simple rules worked better on the recorded data. It can be retrained on new practice data. |
| 12 | **Data collection and evaluation** | The practice program records your hand points with labels and scores each step | Every threshold was checked against real recordings of the user's hands, not guessed. |

---

## 3. The controls

| Action | Hand | Concept used |
|---|---|---|
| Steer | 2 hands like a wheel, or 1 hand tilted | Angle measurement (5), tracking (3), smoothing (9) |
| Gas | Close your hands (fist = full) | Hand closure (7) |
| Brake | Palms flat to the camera | Palm orientation (8) |
| Coast | Open hands, not facing the camera | Palm orientation (8) |
| Drive / Reverse | Both thumbs up / both thumbs down | Hand shape (6), hold + edge detection (9) |
| Handbrake / Nitro | 2 fingers / 3 fingers | Hand shape (6) |
| Look into corners | Turn your head | Head pose (10) |

---

## 4. Results

Tested with the practice program (`practice_controls.py`) and recorded data:

- **Practice rounds 2 and 3:** 32 of 32 steps worked in each round. All quick-test rounds passed.
- **Brake (palms flat):** detected in 190 of 192 frames.
- **Thumbs down:** detected in 947 of 948 recorded frames.
- **Gas:** a tight fist reads as 100% gas, an open hand as 0%.
- **Left / right hands:** named correctly in every step of rounds 2 and 3. In round 1, before tracking was added, the left hand was often called right.
- **Speed:** the camera thread runs in real time, about 30 frames per second.

---

## 5. Problems found and how CV solved them

| Problem | Solution |
|---|---|
| A fist and "holding the wheel" look the same in 2-D | The fist is used as the gas, so the two shapes no longer need to be told apart |
| Relaxed open hands were read as "brake" | Added the palm-facing check (concept 8) |
| The left and right hands got mixed up | Added tracking over time, plus the hand's position next to the face (concept 3) |
| The trained model was not reliable yet | Used simple geometric rules that need no training (concepts 6–8) |
| The car slid and spun on small turns | Not a CV problem. Fixed in the car physics with traction control and stability control. |
