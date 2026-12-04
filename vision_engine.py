"""
vision_engine.py - Threaded multi-modal CV pipeline (never blocks the game loop).

Per camera frame (background thread):
  1. MediaPipe HandLandmarker (VIDEO mode, temporal tracking) -> up to 2 x 21 3-D landmarks
  2. Continuous analog controls
       steering  = angle of the vector between both palm centres (virtual wheel),
                   or with one hand: that hand's tilt; deadzone + expo + EMA
       left/right hand identity tracked over time (assign_sides)
       throttle  = how closed the hands are (fist = full, half open = half, open = none)
       brake     = all visible hands fully open
  3. GestureNet (PyTorch, CUDA) on a 12-frame temporal window per hand, with
     confidence threshold + N-frame stability + cooldowns -> discrete actions
  4. MediaPipe FaceLandmarker facial transformation matrix -> head yaw/pitch/roll
     (auto-calibrated neutral pose) -> apex camera
  5. Picture-in-Picture HUD rendered into a small BGR image for the game

The game reads a *copy* of `ControlState` under a lock (`get_state()`), and the
latest HUD image (`get_pip()`), so it never waits on the camera or the models.
Discrete edges (D / R selection) are published as monotonically increasing
counters, so no event is lost even if the game polls slower than the camera.

Standalone test:  python vision_engine.py   (shows the HUD full-size)
"""
from __future__ import annotations

import copy
import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import CFG, DEFAULT_GESTURE_MODEL, GESTURE_ACTIONS
from gesture_model import GestureRecognizer, hand_closure, palm_size, rule_based_gesture
from mp_utils import (AutoOrienter, create_face_landmarker, create_hand_landmarker, draw_hand,
                      face_up_angle, head_pose_from_matrix, letterbox, open_camera, parse_hands, to_mp_image)

PALM_IDX = [0, 5, 9, 13, 17]


@dataclass
class ControlState:
    active: bool = False              # camera + models running
    error: str = ""
    steer: float = 0.0                # -1 (left) .. +1 (right)
    wheel_deg: float = 0.0            # raw virtual wheel angle
    throttle: float = 0.0
    brake: float = 0.0
    handbrake: bool = False
    nitro: bool = False
    drive_count: int = 0              # edge counters: thumbs up -> D, thumbs down -> R
    reverse_count: int = 0
    reset_count: int = 0
    head_yaw: float = 0.0             # deg, calibrated
    head_pitch: float = 0.0
    head_roll: float = 0.0
    hands: int = 0
    face: bool = False
    gestures: dict = field(default_factory=dict)  # side -> (stable_class, conf)
    landmarks: dict = field(default_factory=dict) # side -> (21, 3) landmarks (for practice / data logging)
    fps: float = 0.0
    latency_ms: float = 0.0           # capture -> state published
    hand_ms: float = 0.0
    face_ms: float = 0.0
    gesture_ms: float = 0.0
    backend: str = ""
    frame_id: int = 0


def _ema(prev: float, new: float, alpha: float) -> float:
    return prev + alpha * (new - prev)


def assign_sides(hands: list[dict], prev: dict, t: float, mirror: bool,
                 max_jump: float, memory_s: float, nose_x: float | None = None) -> dict[str, dict]:
    """Decide which detected hand is your LEFT and which is your RIGHT, robustly over time.

    hands: parse_hands() output.  prev: {side: (palm_centre_xy, last_seen_t)} - updated in place.
    1. drop duplicate detections of the same hand
    2. both hands seen recently -> keep identities by nearest-neighbour tracking, so a big wheel
       turn (hands one above the other, or even crossing) never swaps them
    3. two new hands -> by screen position (mirrored selfie view: your left hand is on the left)
    4. one hand that was ALREADY being tracked (seen a moment ago, close by) keeps its name.
       A NEW single hand (e.g. you swap hands) is named by where it is next to your face
       (mirrored view: left of your nose = your left hand); without a face, MediaPipe's label
       if confident, else which half of the screen it is in.
    """
    cand = []
    for h in hands:
        c = h["lm"][PALM_IDX, :2].mean(0)
        if all(np.linalg.norm(c - c2) > 0.5 * palm_size(h["lm"]) for c2, _ in cand):
            cand.append((c, h))
    cand = cand[:2]
    recent = {sd: c for sd, (c, ts) in prev.items() if t - ts <= memory_s}
    flip = (lambda sd: sd) if mirror else (lambda sd: "Right" if sd == "Left" else "Left")
    out: dict[str, dict] = {}
    if len(cand) == 2:
        (ca, ha), (cb, hb) = sorted(cand, key=lambda x: x[0][0])        # ha = leftmost on screen
        keep = swap = None
        if len(recent) == 2:
            keep = np.linalg.norm(ca - recent["Left"]) + np.linalg.norm(cb - recent["Right"])
            swap = np.linalg.norm(ca - recent["Right"]) + np.linalg.norm(cb - recent["Left"])
        if keep is not None and min(keep, swap) < 2 * max_jump:
            out = {"Left": ha, "Right": hb} if keep <= swap else {"Left": hb, "Right": ha}
        else:
            out = {flip("Left"): ha, flip("Right"): hb}
    elif len(cand) == 1:
        c, h = cand[0]
        near = [(float(np.linalg.norm(c - rc)), sd) for sd, rc in recent.items()]
        near = [x for x in near if x[0] < max_jump]
        if near:
            side = min(near)[1]
        elif nose_x is not None and abs(c[0] - nose_x) > 0.06:
            side = flip("Left") if c[0] < nose_x else flip("Right")
        elif h["score"] >= 0.7:
            side = h["label"] if mirror else flip(h["label"])
        else:
            side = flip("Left") if c[0] < 0.5 else flip("Right")
        out = {side: h}
    for sd, h in out.items():
        prev[sd] = (h["lm"][PALM_IDX, :2].mean(0), t)
    return {sd: h["lm"] for sd, h in out.items()}


class _PlayerPipe:
    """Hand controls of ONE player: left/right identity, gestures, steering, pedals, gear edges.
    1-player mode uses one pipe for all hands; 2-player split screen uses one pipe per picture half."""

    def __init__(self, recog: GestureRecognizer, cfg):
        self.recog, self.vc = recog, cfg.vision
        self.st = ControlState()
        self.steer_f = self.thr_f = self.brk_f = 0.0
        self.raw_prev = {"Left": ("neutral", 0), "Right": ("neutral", 0)}   # (class, streak)
        self.stable = {"Left": "neutral", "Right": "neutral"}
        self.last_shift_t = 0.0
        self.prev_select = None            # 'drive' / 'reverse' while both thumbs are held
        self.hand_track: dict = {}         # side -> (palm centre, last seen) for left/right identity
        self.by_side: dict = {}
        self.centers: dict = {}

    def reset_wheel(self):
        self.steer_f = 0.0
        self.recog.buffers["Left"].clear()
        self.recog.buffers["Right"].clear()

    def step(self, hands: list[dict], W: int, H: int, t0: float, dt: float, mirror: bool, nose_x):
        vc, st = self.vc, self.st
        by_side = assign_sides(hands, self.hand_track, t0, mirror, vc.hand_track_max_jump,
                               vc.hand_track_memory_s, nose_x)

        # ---------------- gestures ----------------
        # shape rules were tuned on a 4:3 webcam; a wide (16:9) phone picture squeezes the hand
        # sideways in normalised coordinates -> stretch x back to 4:3 proportions
        ax = (W / H) / (4.0 / 3.0)
        geo = {}
        for side, lm in by_side.items():
            g = np.array(lm, np.float32, copy=True)
            g[:, 0] *= ax
            geo[side] = g
        preds = self.recog.predict(geo)
        # pedals (fist / open hand) and thumbs are always decided geometrically - they work
        # without a trained model; GestureNet (if enabled) only adds two_up / three
        for side, lm in geo.items():
            shape, _ = rule_based_gesture(lm, side)
            if shape in ("thumb_up", "thumb_down", "fist", "palm"):
                preds[side] = (shape, 1.0)
            elif side in preds and preds[side][0] in ("thumb_up", "thumb_down", "fist", "palm"):
                preds[side] = ("neutral", preds[side][1])
        for side in ("Left", "Right"):
            if side not in preds:
                self.raw_prev[side], self.stable[side] = ("neutral", 0), "neutral"
                continue
            cls, conf = preds[side]
            if conf < vc.gesture_conf_threshold:
                cls = "neutral"
            pc, streak = self.raw_prev[side]
            streak = streak + 1 if cls == pc else 1
            self.raw_prev[side] = (cls, streak)
            if streak >= vc.gesture_stable_frames:
                self.stable[side] = cls
        actions = [GESTURE_ACTIONS.get(self.stable[s]) for s in by_side]
        st.handbrake = "handbrake" in actions
        st.nitro = "nitro" in actions
        # automatic gearbox selector: BOTH hands thumbs up = D, BOTH thumbs down = R
        select = None
        if len(actions) == 2 and actions[0] == actions[1] and actions[0] in ("drive", "reverse"):
            select = actions[0]
        if select and select != self.prev_select and (t0 - self.last_shift_t) > vc.shift_cooldown_s:
            if select == "drive":
                st.drive_count += 1
            else:
                st.reverse_count += 1
            self.last_shift_t = t0
        self.prev_select = select

        # ---------------- steering ----------------
        centers = {s: lm[PALM_IDX, :2].mean(0) * (W, H) for s, lm in by_side.items()}
        # two hands: angle of the bar between both palms (virtual wheel)
        # one hand (either side): tilt of that hand (wrist -> middle knuckle), like gripping the wheel top
        if len(centers) == 2:
            v = centers["Right"] - centers["Left"]
            wheel = math.degrees(math.atan2(v[1], v[0]))   # right hand lower -> +ve -> steer right
            max_deg = vc.steer_max_wheel_deg
        elif len(centers) == 1:
            lm = next(iter(by_side.values()))
            d = (lm[9, :2] - lm[0, :2]) * (W, H)
            wheel = math.degrees(math.atan2(d[0], -d[1]))  # hand roll clockwise -> +ve
            max_deg = vc.steer_one_hand_max_deg
        else:
            wheel = None
        if wheel is not None:
            a = abs(wheel)
            n = 0.0 if a < vc.steer_deadzone_deg else min((a - vc.steer_deadzone_deg) /
                                                          (max_deg - vc.steer_deadzone_deg), 1.0)
            target = math.copysign(n ** vc.steer_expo, wheel)
            self.steer_f = _ema(self.steer_f, target, vc.steer_smoothing)
            st.wheel_deg = wheel
        else:
            self.steer_f *= math.exp(-vc.steer_lost_decay * dt)

        # ---------------- pedals ----------------
        # throttle = how CLOSED your hands are: tight fist = full gas, half open = half gas, open = none
        # (hands showing a sign - thumbs, 2 or 3 fingers - are left out, so changing gear does not press the gas)
        # brake = every visible hand fully open with the palm flat to the camera (STOP sign)
        brk = 1.0 if actions and all(a == "brake" for a in actions) else 0.0
        signs = ("thumb_up", "thumb_down", "two_up", "three")
        grip = [hand_closure(lm) for sd, lm in geo.items() if self.stable[sd] not in signs]
        thr = 0.0 if (brk or not grip) else float(np.mean(grip))
        thr = 0.0 if thr < vc.throttle_deadzone else (1.0 if thr > 1.0 - vc.throttle_deadzone else thr)
        self.thr_f = _ema(self.thr_f, thr, vc.pedal_smoothing)
        self.brk_f = _ema(self.brk_f, brk, vc.pedal_smoothing)

        st.active, st.steer, st.throttle, st.brake = True, self.steer_f, self.thr_f, self.brk_f
        st.hands = len(by_side)
        st.gestures = {s: (self.stable[s], preds[s][1] if s in preds else 0.0) for s in by_side}
        st.landmarks = {s: lm.copy() for s, lm in by_side.items()}
        self.by_side, self.centers = by_side, centers


class VisionEngine(threading.Thread):
    def __init__(self, camera_index=None, model_path=DEFAULT_GESTURE_MODEL, cfg=CFG):
        super().__init__(daemon=True, name="VisionEngine")
        self.cfg = cfg
        self.cam_index = cfg.camera.index if camera_index is None else camera_index
        self.model_path = model_path
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()   # NB: Thread already has a private _stop()
        self._states = [ControlState(), ControlState()]
        self._pip = None
        self._pip_id = 0
        self._calib_request = threading.Event()
        self.head_yaw_sign = cfg.vision.head_yaw_sign
        self.orienter = AutoOrienter(cfg.camera.rotation)
        self._orient_changed = threading.Event()
        # 1 = one driver uses all hands; 2 = split screen: left half of the picture = player 1,
        # right half = player 2 (the game sets this from its start menu)
        self.players = 1

    # ------------------------------------------------------------------ API
    def get_state(self, player: int = 0) -> ControlState:
        with self._lock:
            return copy.deepcopy(self._states[player])

    def get_pip(self):
        """-> (frame_id, BGR image) of the latest HUD, or (0, None)."""
        with self._lock:
            return self._pip_id, self._pip

    def recalibrate_head(self):
        self._calib_request.set()

    def flip_head_yaw(self):
        self.head_yaw_sign *= -1.0

    def cycle_rotation(self) -> str:
        """Key O: auto -> 0 -> 90 -> 180 -> 270 (for a rotated phone camera)."""
        label = self.orienter.cycle()
        self._orient_changed.set()
        return label

    def stop(self):
        self._stop_evt.set()

    # ------------------------------------------------------------- internals
    def _publish(self, states, pip):
        with self._lock:
            self._states = states
            if pip is not None:
                self._pip = pip
                self._pip_id += 1

    def run(self):
        vc, cc = self.cfg.vision, self.cfg.camera
        try:
            # models first, camera last: a network stream must not sit buffering while models load
            # up to 4 hands: 2 drivers x 2 hands in split-screen mode
            hands_lmk, hand_dev = create_hand_landmarker(True, max(vc.max_hands, 4), vc.min_hand_detection_conf,
                                                         vc.min_hand_presence_conf, vc.min_tracking_conf, vc.try_gpu_delegate)
            face_lmk, face_dev = create_face_landmarker(vc.try_gpu_delegate)
            mp_path = self.model_path if vc.use_gesture_model else None
            pipes = [_PlayerPipe(GestureRecognizer(mp_path, vc.gesture_window), self.cfg) for _ in range(2)]
            cap = open_camera(self.cam_index, cc.width, cc.height, cc.fps)
        except Exception as e:
            st = ControlState()
            st.error = f"{type(e).__name__}: {e}"
            print(f"[vision] disabled -> {st.error}")
            self._publish([st, copy.copy(st)], None)
            return
        backend = f"Hands:{hand_dev} Face:{face_dev} Gesture:{pipes[0].recog.backend}"
        print(f"[vision] running | {backend}")

        # --- persistent head-pose filter state ---
        yaw_f = pitch_f = roll_f = 0.0
        calib: list[tuple[float, float, float]] = []
        neutral = None
        last_ts, frame_no, fps = 0, 0, 0.0
        t_prev = time.perf_counter()
        face_pts = None
        face_ok = False
        prev_players = self.players

        while not self._stop_evt.is_set():
            ok, frame = cap.read()
            t0 = time.perf_counter()
            if not ok:
                time.sleep(0.005)
                continue
            if max(frame.shape[:2]) > cc.width:   # e.g. 1280x720 phone stream -> 640x360 (MediaPipe cost ~ pixels)
                s = cc.width / max(frame.shape[:2])
                frame = cv2.resize(frame, (int(frame.shape[1] * s), int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
            raw = frame                                   # unrotated copy for the auto-orienter
            frame = self.orienter.apply(frame)            # phone rotated -> make the image upright
            players = 2 if self.players == 2 else 1
            if self._orient_changed.is_set() or players != prev_players:
                self._orient_changed.clear()
                calib, neutral = [], None                 # new geometry: recalibrate head, recentre wheels
                for p in pipes:
                    p.reset_wheel()
                    p.hand_track.clear()
            prev_players = players
            if cc.mirror:
                frame = cv2.flip(frame, 1)
            H, W = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = to_mp_image(rgb)
            ts = max(int(t0 * 1000), last_ts + 1)
            last_ts = ts
            frame_no += 1
            dt = max(t0 - t_prev, 1e-3)
            t_prev = t0
            fps = _ema(fps, 1.0 / dt, 0.1)

            # ---------------- 1. hands ----------------
            th = time.perf_counter()
            hands = parse_hands(hands_lmk.detect_for_video(mp_img, ts))
            hand_ms = (time.perf_counter() - th) * 1000

            # ---------------- 2-4. per player: gestures, steering, pedals ----------------
            tg = time.perf_counter()
            if players == 1:
                nose_x = float(face_pts[1, 0] / W) if (face_ok and face_pts is not None) else None
                pipes[0].step(hands, W, H, t0, dt, cc.mirror, nose_x)
            else:
                # split screen: a hand belongs to the player on that half of the (mirrored) picture
                halves = ([], [])
                for h in hands:
                    halves[0 if h["lm"][PALM_IDX, 0].mean() < 0.5 else 1].append(h)
                for k in range(2):   # 'nose' of each player assumed at the middle of their half
                    pipes[k].step(halves[k], W, H, t0, dt, cc.mirror, 0.25 + 0.5 * k)
            gesture_ms = (time.perf_counter() - tg) * 1000

            # ---------------- 5. head pose ----------------
            face_ms = 0.0
            if frame_no % max(vc.face_every_n_frames, 1) == 0:
                tf = time.perf_counter()
                fres = face_lmk.detect_for_video(mp_img, ts)
                face_ms = (time.perf_counter() - tf) * 1000
                face_ok = bool(fres.facial_transformation_matrixes)
                if face_ok:
                    yaw, pitch, roll = head_pose_from_matrix(fres.facial_transformation_matrixes[0])
                    face_pts = np.array([[p.x * W, p.y * H] for p in fres.face_landmarks[0]], np.float32)
                    if self._calib_request.is_set():
                        calib, neutral = [], None
                        self._calib_request.clear()
                    if neutral is None:
                        calib.append((yaw, pitch, roll))
                        if len(calib) >= vc.head_autocalib_frames:
                            neutral = tuple(np.mean(calib, axis=0))
                            print(f"[vision] head neutral calibrated: yaw {neutral[0]:.1f} pitch {neutral[1]:.1f} roll {neutral[2]:.1f}")
                    if neutral is not None:
                        yaw_f = _ema(yaw_f, self.head_yaw_sign * (yaw - neutral[0]), vc.head_smoothing)
                        pitch_f = _ema(pitch_f, pitch - neutral[1], vc.head_smoothing)
                        roll_f = _ema(roll_f, vc.head_roll_sign * (roll - neutral[2]), vc.head_smoothing)
                else:
                    yaw_f, pitch_f, roll_f = yaw_f * 0.9, pitch_f * 0.9, roll_f * 0.9
                # face missing or lying sideways -> phone probably rotated -> re-orient
                up = face_up_angle(face_pts) if face_ok else None   # in-image face tilt (0 = upright)
                if self.orienter.update(raw, t0, face_ok, up):
                    self._orient_changed.set()

            # ---------------- publish ----------------
            out = []
            for k, p in enumerate(pipes):
                st = copy.copy(p.st)
                st.active = True
                st.backend = backend
                if players == 1 and k == 0:          # head camera only in single-player mode
                    st.head_yaw, st.head_pitch, st.head_roll = yaw_f, pitch_f, roll_f
                else:
                    st.head_yaw = st.head_pitch = st.head_roll = 0.0
                st.face = face_ok
                st.fps, st.hand_ms, st.face_ms, st.gesture_ms = fps, hand_ms, face_ms, gesture_ms
                st.frame_id = frame_no
                st.latency_ms = (time.perf_counter() - t0) * 1000
                out.append(st)
            pip = self._draw_hud(frame, pipes[:players], out, face_pts if (face_ok and players == 1) else None,
                                 neutral is None and players == 1)
            self._publish(out, pip)

        cap.release()
        hands_lmk.close()
        face_lmk.close()

    # ------------------------------------------------------------------ HUD
    def _draw_hud(self, frame, pipes, states, face_pts, calibrating):
        vis = frame.copy()
        H, W = vis.shape[:2]
        two = len(pipes) == 2
        cols = {"Left": (255, 160, 60), "Right": (60, 220, 255)}
        pcols = ((60, 60, 255), (255, 140, 40))            # player 1 red, player 2 blue (BGR)
        if two:
            cv2.line(vis, (W // 2, 50), (W // 2, H), (255, 255, 255), 2, cv2.LINE_AA)
        for k, (p, st) in enumerate(zip(pipes, states)):
            by_side, centers = p.by_side, p.centers
            for side, lm in by_side.items():
                draw_hand(vis, lm, pcols[k] if two else cols[side], 2)
                g, conf = st.gestures.get(side, ("neutral", 0))
                c = centers[side].astype(int)
                cv2.putText(vis, f"{side[0]}:{g}", (c[0] - 50, c[1] + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 0, 255) if g != "neutral" else (255, 255, 255), 2, cv2.LINE_AA)
            # virtual steering wheel
            if len(centers) == 2:
                a, b = centers["Left"].astype(int), centers["Right"].astype(int)
                mid = ((a + b) / 2).astype(int)
                r = int(max(np.linalg.norm(b - a) / 2, 30))
                cv2.circle(vis, tuple(mid), r, (200, 200, 200), 2, cv2.LINE_AA)
                cv2.line(vis, tuple(a), tuple(b), (0, 255, 0), 3, cv2.LINE_AA)
                cv2.ellipse(vis, tuple(mid), (r, r), 0, -90, -90 + st.steer * 90, (0, 140, 255), 6, cv2.LINE_AA)
            # pedals
            bx = 12 + (W // 2 if (two and k == 1) else 0)
            for name, val, col in (("THR", st.throttle, (0, 220, 0)), ("BRK", st.brake, (0, 0, 230))):
                cv2.rectangle(vis, (bx, H - 150), (bx + 26, H - 30), (60, 60, 60), -1)
                cv2.rectangle(vis, (bx, int(H - 30 - 120 * val)), (bx + 26, H - 30), col, -1)
                cv2.putText(vis, name, (bx - 2, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                bx += 40
            if two:
                cv2.putText(vis, f"PLAYER {k + 1}", (W // 2 * k + 12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            pcols[k], 2, cv2.LINE_AA)
        st = states[0]
        # head pose vector
        if face_pts is not None:
            nose = face_pts[1].astype(int)
            tip = (int(nose[0] + st.head_yaw * 4), int(nose[1] - st.head_pitch * 4))
            cv2.arrowedLine(vis, tuple(nose), tip, (255, 0, 255), 3, cv2.LINE_AA, tipLength=0.3)
            cv2.putText(vis, f"yaw {st.head_yaw:+.0f} roll {st.head_roll:+.0f}", (nose[0] - 70, nose[1] - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)
        # status line
        cv2.rectangle(vis, (0, 0), (W, 50), (0, 0, 0), -1)
        if two:
            line = (f"P1 steer {states[0].steer:+.2f} hands {states[0].hands}   |   "
                    f"P2 steer {states[1].steer:+.2f} hands {states[1].hands}")
        else:
            mode = {2: "2-hand wheel", 1: "1-hand"}.get(st.hands, "no hands")
            line = f"{mode} steer {st.steer:+.2f} ({st.wheel_deg:+.0f})  HB:{int(st.handbrake)} N2O:{int(st.nitro)}"
        cv2.putText(vis, f"{line}  [{self.orienter.label}]", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, f"{st.fps:4.1f} FPS | {st.latency_ms:4.1f} ms (hand {st.hand_ms:.1f} face {st.face_ms:.1f} "
                         f"gesture {st.gesture_ms:.2f})", (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        if cv2.cvtColor(frame[::8, ::8], cv2.COLOR_BGR2GRAY).std() < 6.0:   # uniform (e.g. green) = virtual cam without source
            cv2.rectangle(vis, (0, H // 2 - 70), (W, H // 2 + 50), (0, 0, 0), -1)
            cv2.putText(vis, "CAMERA SENDS A BLANK IMAGE", (W // 2 - 230, H // 2 - 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, "DroidCam: open the phone app + press Start in the PC client", (20, H // 2 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            return letterbox(vis, self.cfg.vision.pip_width, self.cfg.vision.pip_height)
        if calibrating:
            cv2.putText(vis, "LOOK STRAIGHT - calibrating head", (W // 2 - 190, H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 200, 255), 2, cv2.LINE_AA)
        return letterbox(vis, self.cfg.vision.pip_width, self.cfg.vision.pip_height)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default=CFG.camera.index, help="'auto', an index, or droidcam:<phone-ip> / URL")
    args = ap.parse_args()
    CFG.vision.pip_width, CFG.vision.pip_height = 960, 720
    eng = VisionEngine(camera_index=args.camera)
    eng.start()
    last = 0
    print("Standalone vision test: Q quit, C recalibrate head, H flip head yaw sign")
    while eng.is_alive() or last == 0:
        fid, img = eng.get_pip()
        if img is not None and fid != last:
            last = fid
            cv2.imshow("Invisible Cockpit - Vision Engine", img)
        k = cv2.waitKey(5) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("c"):
            eng.recalibrate_head()
        if k == ord("h"):
            eng.flip_head_yaw()
        if k == ord("o"):
            print("[vision]", eng.cycle_rotation())
        if not eng.is_alive():
            s = eng.get_state()
            if s.error:
                print(s.error)
                break
    eng.stop()
    cv2.destroyAllWindows()
