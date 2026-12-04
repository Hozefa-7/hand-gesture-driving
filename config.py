"""
config.py - Central configuration for the Invisible Cockpit project.

Every tunable constant (camera, CV thresholds, control mapping, physics, game)
lives here so experiments can be reproduced and reported precisely.
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

# When packed as a .exe (PyInstaller), use the folder that holds the .exe
if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MP_MODELS_DIR = MODELS_DIR / "mediapipe"

for _d in (DATA_DIR, MODELS_DIR, RESULTS_DIR, MP_MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Gesture vocabulary (shared by data collection, training and inference)
# ----------------------------------------------------------------------------
GESTURE_CLASSES = ["neutral", "fist", "two_up", "three", "thumb_down", "palm"]

# Discrete game action triggered by each gesture class.
GESTURE_ACTIONS = {
    "neutral": None,          # relaxed / half-open hand -> coast
    "fist": "throttle",       # hand fully closed incl. thumb -> accelerator (either hand)
    "palm": "brake",          # hand fully open to the camera -> brake (all visible hands open)
    "thumb_up": "drive",      # BOTH hands thumbs up   -> automatic gearbox D
    "thumb_down": "reverse",  # BOTH hands thumbs down -> automatic gearbox R
    "two_up": "handbrake",    # held peace / two fingers up -> handbrake (drift initiation)
    "three": "nitro",         # held three fingers up -> nitro
}
# NB: thumb_up / thumb_down are detected geometrically (gesture_model.thumb_pose) in every
# mode, so they work even though the trained GestureNet has no thumb_up class.

DEFAULT_GESTURE_MODEL = MODELS_DIR / "gesture_net.pth"
GESTURE_CSV = DATA_DIR / "gestures.csv"


@dataclass
class CameraConfig:
    # 'auto' = first camera that delivers frames (the DroidCam virtual webcam on a laptop
    # without a built-in camera), an int index, 'droidcam:<phone-ip>' or a stream URL
    index: object = "auto"
    width: int = 640
    height: int = 480
    fps: int = 60                 # requested; actual depends on the webcam
    # used by 'auto' when no local webcam gives real frames (DroidCam Wi-Fi; update if the phone IP changes)
    fallback_stream: str = "droidcam:172.26.1.63:4747"
    rotation: object = "auto"     # 'auto' (upright from face orientation) or 0 / 90 / 180 / 270
    mirror: bool = True           # selfie view (MediaPipe handedness assumes it)


@dataclass
class VisionConfig:
    max_hands: int = 2
    min_hand_detection_conf: float = 0.6
    min_hand_presence_conf: float = 0.5
    min_tracking_conf: float = 0.5
    face_every_n_frames: int = 2          # head pose at half rate saves ~8 ms
    # MediaPipe GPU delegate exists on Linux/macOS only; on Windows go straight to CPU (XNNPACK)
    try_gpu_delegate: bool = not sys.platform.startswith("win")
    pip_width: int = 400                  # Picture-in-Picture HUD size sent to the game
    pip_height: int = 300

    # --- Steering: two hands = virtual wheel, one hand = tilt that hand like gripping the wheel top ---
    steer_max_wheel_deg: float = 65.0     # two hands: wheel rotation that maps to full lock (practice: 90 was too much)
    steer_one_hand_max_deg: float = 35.0  # one hand: hand tilt that maps to full lock (wrists turn less)
    steer_deadzone_deg: float = 6.0       # small hand shakes do not steer
    steer_expo: float = 1.6               # >1 = finer control near centre
    steer_smoothing: float = 0.25         # EMA alpha (1 = no smoothing) - calmer steering
    steer_lost_decay: float = 4.0         # 1/s decay to centre when hands are lost

    # --- Pedals (hand shape): fist = throttle, all visible hands open = brake ---
    pinch_closed: float = 0.22            # (unused - old pinch pedals)
    pinch_open: float = 0.95              # (unused)
    pedal_smoothing: float = 0.30         # EMA alpha per frame: ~0.1 s ramp, no on/off jerk
    throttle_deadzone: float = 0.08       # closure below this = 0 gas, above 1-this = full gas

    # --- Left / right hand identity ---
    hand_track_max_jump: float = 0.25     # max palm-centre move between frames (fraction of width) to keep a hand's identity
    hand_track_memory_s: float = 0.3      # a hand keeps its name only while continuously tracked (short gaps ok)

    # --- Discrete gesture classifier ---
    # False = geometric rules only (recommended until GestureNet is retrained on your own data);
    # True  = GestureNet for fist / palm (thumbs up/down always use the geometric detector)
    use_gesture_model: bool = False
    gesture_window: int = 12              # frames per temporal window
    gesture_conf_threshold: float = 0.80
    gesture_stable_frames: int = 3        # consecutive agreeing predictions required
    shift_cooldown_s: float = 0.6         # min time between D / R selections

    # --- Head pose ---
    head_smoothing: float = 0.3
    head_yaw_sign: float = 1.0            # flip if camera looks the wrong way
    head_roll_sign: float = 1.0
    head_autocalib_frames: int = 30       # neutral pose averaged over first N face frames


@dataclass
class CarConfig:
    mass: float = 1250.0                  # kg
    inertia: float = 1850.0               # kg m^2 (yaw)
    cg_to_front: float = 1.20             # m
    cg_to_rear: float = 1.40              # m
    cg_height: float = 0.50               # m
    wheel_radius: float = 0.33            # m
    max_steer_deg: float = 38.0
    steer_speed_falloff: float = 16.0     # m/s at which max steer halves (40 = twitchy at speed)

    # Pacejka "magic formula" lateral tyre coefficients
    tire_B: float = 9.0
    tire_C: float = 1.75
    tire_E: float = 0.95
    mu: float = 1.05                      # asphalt friction
    mu_offroad: float = 0.62
    # Normal (road car) driving: traction control + stability control + planted rear.
    # Set normal_driving = False for the old tail-happy drift setup.
    normal_driving: bool = True
    rear_grip_factor: float = 1.12        # >1 = stable rear (drift setup was 0.96)
    traction_limit: float = 0.80         # TC: max share of rear grip used for drive (leaves grip for cornering)
    esc_gain: float = 6.0                 # stability control: 1/s, pulls yaw rate back to what the steering asks
    esc_slip_deg: float = 4.0             # stability control also brakes the slide above this body slip
    handbrake_grip_factor: float = 0.38   # rear lateral grip while handbrake held
    handbrake_force: float = 7500.0       # N on rear axle

    brake_force: float = 15000.0          # N total, split by load
    brake_bias_front: float = 0.62
    drag_coeff: float = 0.42
    rolling_resistance: float = 12.0
    offroad_resistance: float = 300.0

    # Drivetrain
    gear_ratios: tuple = (-3.30, 0.0, 3.40, 2.25, 1.65, 1.28, 1.03, 0.85)  # R, N, 1..6
    final_drive: float = 3.70
    drivetrain_eff: float = 0.86
    idle_rpm: float = 950.0
    redline_rpm: float = 7600.0
    # (rpm, torque Nm) - interpolated torque curve of a turbo 2.0L
    torque_curve: tuple = ((900, 210), (2000, 330), (3500, 420), (5200, 440),
                           (6500, 400), (7600, 330), (8000, 120))
    auto_clutch_rpm: float = 2600.0       # slip-clutch launch rpm when slow

    power_scale: float = 2.4              # engine torque multiplier (1.0 = stock 2.0L turbo)
    max_speed_kmh: float = 200.0          # soft speed limiter (0 = no limit)

    nitro_force: float = 5200.0           # N extra drive
    nitro_drain: float = 0.28             # tank fraction / s
    nitro_refill: float = 0.03            # tank fraction / s passive


@dataclass
class GameConfig:
    window_title: str = "Invisible Cockpit - Vision Drift & Apex Simulator"
    fullscreen: bool = False
    road_width: float = 16.0
    track_samples: int = 480
    drift_min_slip_deg: float = 12.0
    drift_min_speed: float = 8.0          # m/s
    drift_end_grace_s: float = 0.7
    apex_radius: float = 6.0              # m - "hit the apex" distance
    gaze_lock_deg: float = 14.0           # head/gaze within this of apex -> lock
    head_cam_yaw_gain: float = 1.2        # camera yaw per degree of head yaw
    head_cam_max_yaw: float = 55.0
    laps_best_file: Path = RESULTS_DIR / "best_lap.txt"


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    car: CarConfig = field(default_factory=CarConfig)
    game: GameConfig = field(default_factory=GameConfig)


CFG = Config()
