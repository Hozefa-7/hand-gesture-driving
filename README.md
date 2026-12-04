# Invisible Cockpit: Multi-Modal Vision-Driven 3D Drift & Apex Simulator

Drive a physics-based drift car with **no steering wheel, no controller and no keyboard**.
A single webcam watches your hands and head:

| Modality | CV model | What it controls | Type |
|---|---|---|---|
| Both hands (21 × 3-D landmarks each) | MediaPipe HandLandmarker | Virtual steering wheel angle | continuous |
| Closed fist (thumb tucked) | geometry on landmarks | Throttle | on/off, smoothed |
| Fully open hands | geometry on landmarks | Brake | on/off, smoothed |
| Hand pose sequence (12 frames) | **GestureNet** (own PyTorch 1D-CNN + GRU, CUDA) | handbrake, nitro | discrete |
| Head yaw / roll | MediaPipe FaceLandmarker (facial transformation matrix) | Apex camera + gaze-locked apex bonus | continuous |

The novelty is not in left/right gesture commands. The CV signals are **analog control inputs**
to a **continuous vehicle-dynamics model** (slip angles, Pacejka tyre forces, load transfer,
friction circle). Head pose also feeds a **gaze-assisted cornering** mechanic: looking at the
apex of the next corner "locks" it and multiplies the drift score.

---

## 1. Architecture

```
                       ┌──────────────────────── VisionEngine thread (vision_engine.py) ────────────────────────┐
 Webcam 640×480 ──────►│ mirror ─► MediaPipe HandLandmarker (VIDEO, tracking) ──► 2 × 21 × 3 landmarks          │
  (MJPG, DirectShow)   │              │                                                                          │
                       │              ├─► steering: atan2(palmR − palmL) ─► deadzone ─► expo ─► EMA              │
                       │              ├─► pedals:  |tip4 − tip8| / palm size ─► [0,1] ─► EMA                      │
                       │              └─► features (canonicalised, 80-D) ─► 12-frame ring buffer per hand          │
                       │                         └─► GestureNet on CUDA ─► conf ≥ 0.8 ─► 3-frame stability        │
                       │                                   └─► edge detect + cooldown ─► event counters            │
                       │           MediaPipe FaceLandmarker (every 2nd frame) ─► 4×4 transform ─► yaw/pitch/roll   │
                       │                                   └─► auto-calibrated neutral ─► EMA                      │
                       │  PiP HUD renderer (skeletons, wheel arc, pedal bars, head vector, latency breakdown)     │
                       └──────────────┬───────────────────────────────────────────────────┬─────────────────────┘
                                      │ ControlState (lock, deep copy)                     │ HUD image (BGR)
                                      ▼                                                    ▼
 ┌────────────────────────────── Game loop (main_game.py, Ursina/Panda3D, vsync) ──────────────────────────────┐
 │ read_controls()  (never blocks: just copies latest state; K toggles keyboard fallback)                      │
 │      └─► Car.update()  (car_physics.py: bicycle model, 6 sub-steps/frame)                                    │
 │             └─► track locate / off-road ─► drift scoring ─► gaze-apex logic ─► chase/cockpit camera ─► HUD   │
 │ PiP texture upload (Panda3D Texture.setRamImage)                                                             │
 └──────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

 Offline:  collect_data.py ─┐
           datasets.py  ────┼─► unified landmark CSV ─► train_gesture_model.py (CUDA, AMP) ─► gesture_net.pth / .onnx
  (HaGRID / Briareo /       │                                                     └─► confusion matrix, F1, latency
   nvGesture / DriverMHG) ──┘
```

### Project files

```
├── config.py               all tunables (camera, CV thresholds, physics, game)
├── mp_utils.py             MediaPipe Tasks helpers (model download, landmarkers, head pose, drawing)
├── gesture_model.py        landmark features, augmentation, GestureNet, rule fallback, real-time recogniser
├── datasets.py             unified CSV format + HaGRID / Briareo / video-dataset converters
├── collect_data.py         webcam recorder (guided 100-second session)
├── train_gesture_model.py  GPU training, metrics, confusion matrix, ONNX export
├── vision_engine.py        threaded CV pipeline + PiP HUD (also runs standalone)
├── car_physics.py          vehicle dynamics
├── main_game.py            Ursina 3-D game
├── data/  models/  results/
└── requirements.txt
```

---

## 2. Setup (Windows / Linux, NVIDIA GPU)

```bash
python -m venv .venv
.venv\Scripts\activate                     # Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"     # -> True
```

The MediaPipe `.task` models (hand ≈ 7.5 MB, face ≈ 3.6 MB) download automatically into
`models/mediapipe/` on first run.

### Using a phone as the camera (DroidCam)

Laptops without a webcam can use an Android or iPhone through **DroidCam**:

* **Option A, virtual webcam (recommended):** install the DroidCam app on the phone and the
  DroidCam client on Windows (<https://www.dev47apps.com/>). Connect over Wi-Fi or USB and press
  *Start*. The phone then appears as a normal webcam. All scripts default to `--camera auto`,
  which probes camera slots 0–5 and uses the first one that delivers real (non-blank) frames.
  `python mp_utils.py` lists the working indices.
* **Option B, direct Wi-Fi stream (no Windows client):** open the DroidCam app and note the
  *WiFi IP* it shows, then run
  `python main_game.py --camera droidcam:192.168.1.23`. This also works for `collect_data.py`.
  Any `http://` or `rtsp://` stream URL is accepted too.

Tips: mount the phone at about face height, 0.6–1 m away, in landscape, so that both raised
hands and your face are in the frame. Set DroidCam to 640×480 (higher resolutions add latency
without helping MediaPipe). Use USB or 5 GHz Wi-Fi for the lowest latency.

## 3. Quick start

```bash
python main_game.py --no-vision        # 1. try the car with the keyboard (WASD, Space, Shift, E/Q)
python vision_engine.py                # 2. check hand/head tracking (C = recalibrate head, H = flip yaw)
python collect_data.py                 # 3. press A: guided 100-second recording of all 6 gestures
python train_gesture_model.py          # 4. train GestureNet on the GPU (~1–2 min)
python main_game.py                    # 5. drive with your hands
```

Before a model has been trained, the game uses a built-in rule-based finger-counting classifier,
so it is playable immediately. Once `models/gesture_net.pth` exists it switches to GestureNet
automatically.

### How to drive (vision mode)

* **Two hands:** hold both hands up as if gripping a wheel at 9 and 3 o'clock, then **rotate the imaginary wheel**.
* **One hand:** hold one hand up as if gripping the top of the wheel and **tilt it** left/right
  (±50° = full lock, `steer_one_hand_max_deg` in `config.py`). Switch between one and two hands any time.
* **Gas is analog:** the more you **close your hands**, the more gas. Tight fist = full gas,
  half-open hand = half gas, open hand = no gas (average of the steering hands).
* **Brake:** open your hands with the **palms flat to the camera, like a STOP sign** (both hands, or the one
  hand you are steering with).
* **Coast:** open hands that do not face the camera flat.
* **Driving feel:** normal road car - traction control + stability control stop wheelspin and slides
  (`normal_driving = False` in `config.py` brings back the drift setup).
* **Automatic gearbox**, no manual gears: **both thumbs up** = **D** (drive), **both thumbs down** = **R** (reverse).
  Refused ("STOP FIRST") while rolling the other way faster than ~10 km/h. In R, the fist drives backwards.
* **Peace / two fingers up:** handbrake (drift). **Three fingers up:** nitro.
* Left/right hands are tracked over time, so they never swap during a big wheel turn or when one hand leaves the view.
* Pedal shapes and thumbs are detected geometrically, so they work without a trained model.
* **Turn your head** toward the corner: the camera swings to the apex. If you are looking
  at the upcoming apex marker it turns cyan (**GAZE LOCK**). Passing it then gives
  +500 points and +1.0 to the drift multiplier, against +200 and +0.5 without the lock.
* Keyboard: `E` = drive, `Q` = reverse. Keys that always work: `K` vision/keyboard, `V` chase/cockpit camera,
  `P` PiP, `C` recalibrate head, `H` flip head-yaw sign, `R` reset, `Esc` quit.

---

## 4. Datasets

All sources are converted to one long-format landmark CSV (`datasets.py`), in mirrored
(selfie) coordinates, so they can be mixed in training:

| Dataset | What it contains | How it is used here | Conversion |
|---|---|---|---|
| **Own webcam** (`collect_data.py`) | 3-D landmark sequences of the 6 driving classes, both hands | main in-domain training data | direct |
| **HaGRID / HaGRIDv2** [1] | 500k+ / 1M images, 18–33 classes, **annotation JSON includes 21-point MediaPipe hand landmarks** | large-scale pre-training without downloading images: `fist`, `two_up`/`peace`, `three`/`three2`, `dislike`→`thumb_down`, `palm`/`stop`; `ok`, `grip`, `one`, `like`, `no_gesture`, … → **neutral** (hard negatives, especially pinch-like `ok`) | `python datasets.py hagrid --ann <annotations dir>` |
| **Briareo** [2] | in-car dynamic gestures (RGB, depth, IR), 12 classes | `g00 fist` → fist; the other 11 in-car gestures (pinch, swipes, rotations…) → **neutral** hard negatives that must not shift gears | `python datasets.py briareo --root <Briareo>` (runs MediaPipe offline) |
| **nvGesture** [3] | 25 dynamic driver gestures (RGB-D video) | optional extra negatives / mapped classes via a JSON label map | `python datasets.py videos --root <dir> --map map.json` |
| **DriverMHG** [4] | driver micro hand gestures on a real steering wheel, plus a "none" class | design inspiration for the explicit **neutral** class; can be added via the video converter | same as above |

Example `map.json` for the video converter: `{"class_01": "neutral", "class_05": "palm", "none": "neutral"}`.
Path components such as folder names are matched against the keys.

**Getting HaGRID landmarks:** clone the official repository
(<https://github.com/hukenovs/hagrid>; v2 is on its own branch) and run its download script with
the `--annotations` flag. Only the annotation JSONs are needed, not the images. Point
`datasets.py hagrid --ann` at the extracted folder. HaGRID landmarks are 2-D, so when HaGRID is
mixed in, the trainer automatically drops the z coordinate (`use_z=False`) to keep all sources
consistent. Briareo, nvGesture and DriverMHG are distributed by their authors on request
(licence agreement), so they cannot be downloaded by script.

Recommended training recipe:

```bash
python datasets.py hagrid  --ann  D:/hagrid/annotations --max-per-class 6000
python datasets.py briareo --root D:/Briareo
python collect_data.py                                   # press A, ideally 2–3 sessions
python datasets.py stats data/*.csv
python train_gesture_model.py --data data/gestures.csv data/hagrid_landmarks.csv data/briareo_landmarks.csv --epochs 60
```

---

## 5. Methods

### 5.1 Continuous hand controls
* **Steering:** θ = atan2(y_R − y_L, x_R − x_L) between palm centres (mean of wrist and the four
  MCP joints), in pixel units to avoid aspect distortion. Then a deadzone of 4°, normalisation by
  90°, an exponential curve |n|^1.6 for fine control near the centre, and an EMA (α = 0.35).
  Hands are assigned left/right by screen position, which is more robust than the handedness
  classifier when hands cross.
* **Pedals:** d = ‖p₄ − p₈‖ / s, where s is the palm size (mean of four palm segments). This makes
  the pinch invariant to the distance from the camera. Then `pedal = clip((0.95 − d)/(0.95 − 0.22))`
  followed by an EMA. A hand that is currently showing a discrete gesture outputs pedal = 0, so a
  fist does not also open the throttle.

### 5.2 GestureNet (discrete actions)
* **Canonicalisation per frame:** left hands are mirrored, the wrist is moved to the origin, the
  hand is scaled by palm size, and rotated in-plane so the wrist→middle-MCP vector points up.
  Because this removes orientation, it is added back as (sin, cos), which is what separates
  *thumb down* from *thumb up*. The 80-D feature vector is 63 coordinates, 10 fingertip–fingertip
  distances, 5 fingertip–wrist distances, and 2 orientation values.
* **Model:** input + temporal deltas → linear projection → 2 residual dilated 1D-conv blocks →
  GRU → [last state ‖ mean pool] → MLP. About 350k parameters.
* **Training:** AdamW, OneCycle LR, mixed precision (CUDA), class-balanced cross-entropy with
  label smoothing 0.05, gradient clipping. The train/val split is a **StratifiedGroupKFold by
  recording**, so frames of the same take never leak across the split. Augmentation: random 3-D
  rotation, in-plane rotation drift across the window (simulates steering mid-gesture),
  anisotropic scaling, landmark jitter, and mirroring.
* **Inference:** confidence ≥ 0.80, then the same class for 3 consecutive frames, then
  rising-edge detection with a 0.6 s shift cooldown. Events are published as counters so none
  are lost. The neutral class (DriverMHG-style) absorbs everything else that happens while
  driving.

### 5.3 Head pose → apex camera
FaceLandmarker returns a 4×4 facial transformation matrix. Yaw, pitch and roll come from the
rotated forward and right axes. The first 30 face frames are averaged as the neutral pose
(`C` recalibrates). Head yaw × 1.2 (clamped to ±55°) orbits the chase camera, or rotates the
cockpit view; head roll tilts the horizon. The same gaze direction is used for the apex-lock
mechanic.

### 5.4 Vehicle dynamics (`car_physics.py`)
* Dynamic bicycle model, integrated in the world frame with 6 sub-steps per frame.
* Slip angles α_f = atan2(v_y + a·r, |v_x|) − δ and α_r = atan2(v_y − b·r, |v_x|).
* Pacejka magic-formula lateral force F_y = −μF_z·sin(C·atan(Bα − E(Bα − atan Bα))).
* Longitudinal load transfer F_z,f/r = mg·(b or a)/L ∓ m·a_x·h/L, so lift-off and trail-braking
  cause oversteer.
* Rear friction circle F_y,max = √((μF_z,r)² − F_x,r²): power oversteer, plus wheelspin when
  drive force exceeds the traction limit.
* Handbrake: rear lateral grip × 0.38 plus rear brake force, with the clutch disengaged.
* Drivetrain: interpolated torque curve, R/N/1–6 gears, final drive, launch clutch slip, rev
  limiter, short torque cut on each shift, engine braking. Nitro adds a boost force fed from a
  tank that drift points refill.
* Below about 4 m/s the model blends to the kinematic bicycle model, because slip angles are
  ill-conditioned near standstill.

### 5.5 Game
* A procedurally generated closed Catmull-Rom circuit (≈ 2.3 km) with curbs, a centre line and
  a start/finish line. **Apex markers are placed automatically** at the curvature maxima, on the
  inside of each corner (12 apexes).
* **Drift scoring:** points accrue as |β|·v·multiplier while the slip angle is above 12° and the
  speed above 8 m/s. The multiplier grows over time and with apex hits. Points are banked after
  a 0.7 s grace period and lost when the car leaves the track or spins.
* Lap timer with sector validation and a persistent best lap. Speedometer, tachometer bar, nitro
  gauge, input bars, live tyre telemetry (β, α_f, α_r, axle loads, wheelspin), and the PiP
  CV debug window.

---

## 6. Evaluation protocol (for the report)

| Metric | How to obtain |
|---|---|
| Gesture accuracy, macro-F1, per-class P/R/F1 | `results/metrics.json`, printed by the trainer |
| Confusion matrix | `results/confusion_matrix.png` |
| Learning curves | `results/training_curves.png` |
| Cross-dataset generalisation | `per_source_accuracy` in `metrics.json` (webcam vs HaGRID vs Briareo); also train on HaGRID only and test on webcam |
| Per-stage latency (hand / face / gesture ms) and CV FPS | live in the PiP and HUD; GestureNet GPU latency in `metrics.json` |
| Steering stability | record `ControlState.steer` with hands held still: standard deviation (jitter) and 10–90 % step-response time; compare EMA α values |
| False-trigger rate | gear shifts per minute while driving a lap with no intent to shift (neutral-class robustness) |
| Task performance | lap time, drift score and off-track count: vision vs keyboard, and with vs without head camera / gaze lock |
| Usability | SUS and NASA-TLX questionnaires after 3 laps per condition |

Ablations worth reporting: (a) with and without temporal deltas or the GRU (window = 1),
(b) with and without z, (c) with and without HaGRID pre-training, (d) with and without rotation
canonicalisation.

**Measured on the development machine** (RTX 3060 Laptop, Windows 11): MediaPipe hands ≈ 10 ms
and face ≈ 2 ms per frame on CPU (XNNPACK); game ≈ 65–85 FPS. Fill in your own GestureNet
numbers after training on real data.

### Notes and limitations
* MediaPipe's GPU delegate is only available on Linux, macOS and Android. On Windows the code
  falls back to the CPU XNNPACK delegate automatically, which is still real-time. The
  PyTorch gesture network runs on CUDA. Actual camera FPS is capped by the webcam, typically 30;
  `config.py` requests 60.
* If the camera turns the wrong way when you turn your head, press `H` (or set `head_yaw_sign`).
* The bicycle model has no lateral load transfer or suspension. Body roll is cosmetic.
* RTMPose (MMPose) is a drop-in alternative landmark source. Any 21-keypoint hand model can feed
  `frame_features()`.

---

## 7. References

1. A. Kapitanov, K. Kvanchiani, A. Nagaev, R. Kraynov, A. Makhliarchuk. **HaGRID – HAnd Gesture
   Recognition Image Dataset.** WACV 2024. / A. Nuzhdin et al. **HaGRIDv2: 1M Images for Static
   and Dynamic Hand Gesture Recognition.** arXiv:2412.01508, 2024.
2. F. Manganaro, S. Pini, G. Borghi, R. Vezzani, R. Cucchiara. **Hand Gestures for the
   Human-Car Interaction: the Briareo dataset.** ICIAP 2019.
3. P. Molchanov, X. Yang, S. Gupta, K. Kim, S. Tyree, J. Kautz. **Online Detection and
   Classification of Dynamic Hand Gestures with Recurrent 3D Convolutional Neural Networks
   (nvGesture).** CVPR 2016.
4. O. Köpüklü, T. Ledwon, Y. Rong, N. Kose, G. Rigoll. **DriverMHG: A Multi-Modal Dataset for
   Dynamic Recognition of Driver Micro Hand Gestures and a Real-Time Recognition Framework.**
   IEEE FG 2020.
5. F. Zhang et al. **MediaPipe Hands: On-device Real-time Hand Tracking.** CVPR Workshops 2020.
6. Y. Kartynnik et al. **Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs.**
   CVPR Workshops 2019.
7. H. B. Pacejka. **Tyre and Vehicle Dynamics.** Butterworth-Heinemann, 3rd ed., 2012.
8. T. Jiang et al. **RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose.** arXiv 2023.

---

## Acknowledgement

Some help was taken using AI tools while building this project.
