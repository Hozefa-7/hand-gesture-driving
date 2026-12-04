"""
mp_utils.py - MediaPipe Tasks helpers (model download, landmarker creation,
result parsing, head-pose extraction, drawing).

Uses the modern MediaPipe Tasks API (HandLandmarker / FaceLandmarker), which is
the supported API in current MediaPipe releases (the legacy `mp.solutions`
API has been removed from recent wheels).
"""
from __future__ import annotations

import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from config import MP_MODELS_DIR
from gesture_model import HAND_CONNECTIONS

HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/latest/face_landmarker.task")


def ensure_model(url: str, name: str) -> Path:
    path = MP_MODELS_DIR / name
    if not path.exists() or path.stat().st_size < 1000:
        print(f"[mp_utils] downloading {name} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


def _base_options(model_path: Path, try_gpu: bool):
    from mediapipe.tasks import python as mp_python
    if try_gpu:
        try:
            return mp_python.BaseOptions(model_asset_path=str(model_path),
                                         delegate=mp_python.BaseOptions.Delegate.GPU), "GPU"
        except Exception:
            pass
    return mp_python.BaseOptions(model_asset_path=str(model_path)), "CPU"


def create_hand_landmarker(video_mode: bool = True, max_hands: int = 2, det_conf: float = 0.6,
                           presence_conf: float = 0.5, track_conf: float = 0.5, try_gpu: bool = True):
    """Returns (landmarker, delegate_name). GPU delegate falls back to CPU automatically."""
    from mediapipe.tasks.python import vision as mp_vision
    path = ensure_model(HAND_MODEL_URL, "hand_landmarker.task")
    mode = mp_vision.RunningMode.VIDEO if video_mode else mp_vision.RunningMode.IMAGE
    for gpu in ([True, False] if try_gpu else [False]):
        base, name = _base_options(path, gpu)
        try:
            opts = mp_vision.HandLandmarkerOptions(
                base_options=base, running_mode=mode, num_hands=max_hands,
                min_hand_detection_confidence=det_conf, min_hand_presence_confidence=presence_conf,
                min_tracking_confidence=track_conf)
            return mp_vision.HandLandmarker.create_from_options(opts), name
        except Exception as e:  # GPU delegate unsupported (e.g. Windows) -> CPU
            if not gpu:
                raise
            print(f"[mp_utils] hand GPU delegate unavailable ({type(e).__name__}); using CPU (XNNPACK)")
    raise RuntimeError("could not create HandLandmarker")


def create_face_landmarker(try_gpu: bool = True):
    from mediapipe.tasks.python import vision as mp_vision
    path = ensure_model(FACE_MODEL_URL, "face_landmarker.task")
    for gpu in ([True, False] if try_gpu else [False]):
        base, name = _base_options(path, gpu)
        try:
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=base, running_mode=mp_vision.RunningMode.VIDEO, num_faces=1,
                min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5, output_facial_transformation_matrixes=True)
            return mp_vision.FaceLandmarker.create_from_options(opts), name
        except Exception as e:
            if not gpu:
                raise
            print(f"[mp_utils] face GPU delegate unavailable ({type(e).__name__}); using CPU (XNNPACK)")
    raise RuntimeError("could not create FaceLandmarker")


def to_mp_image(rgb: np.ndarray):
    import mediapipe as mp
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def parse_hands(result) -> list[dict]:
    """-> [{'lm': (21,3) float32, 'label': 'Left'|'Right', 'score': float}, ...]"""
    hands = []
    if result is None or not result.hand_landmarks:
        return hands
    for i, lms in enumerate(result.hand_landmarks):
        arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
        label, score = "Right", 0.0
        if result.handedness and i < len(result.handedness) and result.handedness[i]:
            cat = result.handedness[i][0]
            label, score = cat.category_name, float(cat.score)
        hands.append({"lm": arr, "label": label, "score": score})
    return hands


def head_pose_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    """Facial transformation matrix (4x4) -> (yaw, pitch, roll) in degrees.
    yaw > 0: head turned to the user's right (in a mirrored view), roll > 0: head tilted right."""
    R = np.asarray(m, np.float64)[:3, :3]
    fwd = R @ np.array([0.0, 0.0, 1.0])
    right = R @ np.array([1.0, 0.0, 0.0])
    yaw = math.degrees(math.atan2(fwd[0], fwd[2]))
    pitch = math.degrees(math.atan2(-fwd[1], math.hypot(fwd[0], fwd[2])))
    roll = math.degrees(math.atan2(right[1], right[0]))
    return yaw, pitch, roll


def draw_hand(img: np.ndarray, lm: np.ndarray, color=(0, 255, 180), thickness: int = 2):
    h, w = img.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], color, thickness, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(img, p, 4 if i in (4, 8) else 2, (255, 255, 255) if i in (4, 8) else color, -1, cv2.LINE_AA)
    return pts


def parse_camera_source(src):
    """Accepts:  'auto' | 0,1,2... | 'droidcam:<phone-ip>[:port]' | 'http://...' / 'rtsp://...' URL.
    DroidCam: either run the DroidCam Windows client (-> virtual webcam, found by 'auto' / an index)
    or connect straight to the phone app over Wi-Fi with 'droidcam:192.168.1.23'."""
    if isinstance(src, int):
        return src
    s = str(src).strip()
    if s.isdigit():
        return int(s)
    if s.lower().startswith("droidcam:"):
        host = s.split(":", 1)[1].strip("/")
        if ":" not in host:
            host += ":4747"                       # DroidCam app default port
        return f"http://{host}/video"
    return s  # 'auto' or a stream URL


def _frame_ok(frame) -> bool:
    """Reject missing / uniform frames (e.g. a virtual camera whose source is not connected)."""
    return frame is not None and frame.size > 0 and float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).std()) > 3.0


def _open_index(index: int, width: int, height: int, fps: int):
    import sys
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    for be in backends:
        # 1st try low-latency MJPG@fps, 2nd try plain defaults (virtual cams such as DroidCam
        # may refuse MJPG / 60 fps and then deliver no frames)
        for tuned in (True, False):
            cap = cv2.VideoCapture(index, be)
            if not cap.isOpened():
                cap.release()
                break
            if tuned:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(15):                    # some cameras need a few frames to warm up
                ok, fr = cap.read()
                if ok and _frame_ok(fr):
                    return cap
            cap.release()
    return None


def find_cameras(max_index: int = 6, width: int = 640, height: int = 480, fps: int = 30) -> list[int]:
    """Probe camera indices and return those delivering real frames."""
    found = []
    for i in range(max_index):
        cap = _open_index(i, width, height, fps)
        if cap is not None:
            found.append(i)
            cap.release()
    return found


ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def rotate(frame: np.ndarray, deg: int) -> np.ndarray:
    code = ROTATIONS.get(int(deg) % 360)
    return frame if code is None else cv2.rotate(frame, code)


def letterbox(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Fit img into (w, h) keeping aspect ratio (portrait phone frames stay undistorted)."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(int(iw * s), 1), max(int(ih * s), 1)
    out = np.zeros((h, w, 3), np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def face_up_angle(pts_xy: np.ndarray) -> float:
    """In-image angle (deg) of the face's mouth->eyes 'up' vector: 0 = upright, +-90 = sideways,
    +-180 = upside down. pts_xy: FaceLandmarker landmarks in PIXEL coordinates (N, 2).
    (More reliable for orientation than the 3-D transformation matrix, whose roll stays small
    even on rotated images.)"""
    eyes = (pts_xy[33] + pts_xy[263]) / 2.0      # outer eye corners
    mouth = (pts_xy[13] + pts_xy[14]) / 2.0      # inner lips
    u = eyes - mouth
    return math.degrees(math.atan2(u[0], -u[1]))


class AutoOrienter:
    """Keeps the camera image upright when the phone is rotated (portrait / landscape / upside-down).

    Upright is defined by the user's face: when the face is missing or its roll exceeds 50 deg for
    `patience` seconds, all 4 rotations of a small copy of the frame are tested with an IMAGE-mode
    FaceLandmarker and the rotation giving the most upright face (|roll| smallest) is chosen.
    Modes: 'auto' or a fixed 0/90/180/270 (key O cycles auto -> 0 -> 90 -> 180 -> 270)."""

    CYCLE = ["auto", 0, 90, 180, 270]

    def __init__(self, mode="auto", patience: float = 0.8, min_probe_interval: float = 1.5):
        self.mode = mode if mode == "auto" else int(mode) % 360
        self.rotation = 0 if mode == "auto" else self.mode
        self.patience, self.min_interval = patience, min_probe_interval
        self._lmk = None
        self._bad_since = None
        self._candidate = None
        self._last_probe = -1e9

    @property
    def label(self) -> str:
        return f"rot {self.rotation}" + (" auto" if self.mode == "auto" else " fixed")

    def apply(self, frame: np.ndarray) -> np.ndarray:
        return rotate(frame, self.rotation)

    def cycle(self) -> str:
        i = self.CYCLE.index(self.mode) if self.mode in self.CYCLE else 0
        self.mode = self.CYCLE[(i + 1) % len(self.CYCLE)]
        if self.mode != "auto":
            self.rotation = self.mode
        self._bad_since, self._last_probe = None, -1e9
        return self.label

    def _probe(self, frame: np.ndarray):
        if self._lmk is None:
            from mediapipe.tasks.python import vision as mp_vision
            base, _ = _base_options(ensure_model(FACE_MODEL_URL, "face_landmarker.task"), False)
            self._lmk = mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
                base_options=base, running_mode=mp_vision.RunningMode.IMAGE, num_faces=1,
                min_face_detection_confidence=0.5, output_facial_transformation_matrixes=True))
        s = 360 / max(frame.shape[:2])
        small = cv2.resize(frame, (int(frame.shape[1] * s), int(frame.shape[0] * s)))
        votes: dict[int, float] = {}
        for deg in ROTATIONS:
            img = rotate(small, deg)
            res = self._lmk.detect(to_mp_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            if not res.face_landmarks:
                continue
            h, w = img.shape[:2]
            pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float32)
            ang = face_up_angle(pts)
            # face top points ~ang deg clockwise from 'up' in this view -> undo it (snap to 90 deg);
            # every view that found real landmarks votes for the same absolute correction
            corr = -int(round(ang / 90.0)) * 90
            total = (deg + corr) % 360                   # both rotations are clockwise -> they add
            votes[total] = votes.get(total, 0.0) + (2.0 if abs(ang) < 30 else 1.0)
        if not votes:
            return None
        best = max(votes, key=votes.get)
        # need agreement of >= 2 views (or one clearly upright view + another) - one fluke is not enough
        return best if votes[best] >= 3.0 else None

    def update(self, raw_frame: np.ndarray, now: float, face_ok: bool | None = None,
               roll_raw: float | None = None) -> bool:
        """Call once per frame with the UNROTATED frame. face_ok/roll_raw: result of the face model on
        the rotated frame (None if the caller does not run one -> probe every few seconds).
        Returns True when the rotation changed."""
        if self.mode != "auto":
            return False
        if face_ok is None:                       # caller has no face model: periodic check
            bad, patience = now - self._last_probe > 3.0, 0.0
        elif face_ok:
            # a face lying sideways / upside-down is strong evidence the phone was rotated
            bad, patience = (roll_raw is not None and abs(roll_raw) > 60), 1.0
        else:
            # a missing face is weak evidence (hands in front, looking at a corner...) -> be patient
            bad, patience = True, 4.0
        if not bad:
            self._bad_since, self._candidate = None, None
            return False
        if self._bad_since is None:
            self._bad_since = now
        if now - self._bad_since < patience or now - self._last_probe < self.min_interval:
            return False
        self._last_probe = now
        best = self._probe(raw_frame)
        if best is None or best == self.rotation:
            self._candidate = None
            return False
        if face_ok is not None and self._candidate != best:   # live game: confirm with a 2nd probe
            self._candidate = best
            return False
        print(f"[orient] camera image rotated -> correcting by {best} deg")
        self.rotation, self._bad_since, self._candidate = best, None, None
        return True


class LatestFrameReader:
    """Wraps a network stream: a background thread drains it continuously and keeps only the
    newest frame, so Wi-Fi/HTTP buffering can never accumulate latency."""

    def __init__(self, cap):
        import threading
        self.cap = cap
        self._frame, self._new = None, threading.Event()
        self._lock = threading.Lock()
        self._running = True
        self._t = threading.Thread(target=self._loop, daemon=True, name="StreamReader")
        self._t.start()

    def _loop(self):
        while self._running:
            ok, fr = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = fr
            self._new.set()

    def read(self):
        if not self._new.wait(timeout=2.0):
            return False, None
        self._new.clear()
        with self._lock:
            return True, self._frame

    def isOpened(self):
        return self.cap.isOpened()

    def get(self, prop):
        return self.cap.get(prop)

    def set(self, prop, value):
        return self.cap.set(prop, value)

    def release(self):
        self._running = False
        self._t.join(timeout=1.0)
        self.cap.release()


def open_camera(source, width: int, height: int, fps: int):
    """Open a webcam index, 'auto' (first working camera, e.g. the DroidCam virtual webcam),
    or a network stream URL (DroidCam Wi-Fi). Returns an opened cv2.VideoCapture or raises."""
    src = parse_camera_source(source)
    if isinstance(src, str) and src.lower() != "auto":
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, fr = cap.read() if cap.isOpened() else (False, None)
        if not ok:
            raise RuntimeError(f"cannot read stream {src} - is the DroidCam app open and on the same Wi-Fi?")
        print(f"[camera] stream {src} ({fr.shape[1]}x{fr.shape[0]})")
        return LatestFrameReader(cap)
    from config import CFG
    fb = getattr(CFG.camera, "fallback_stream", "")
    if src == "auto" and fb:
        # phone first (DroidCam over Wi-Fi); if it is not reachable, try local webcams
        try:
            print(f"[camera] trying phone camera {fb}")
            return open_camera(fb, width, height, fps)
        except Exception as e:
            print(f"[camera] phone camera not reachable ({e}) -> trying local webcams")
            fb = ""
    indices = list(range(6)) if src == "auto" else [src]
    for i in indices:
        cap = _open_index(i, width, height, fps)
        if cap is not None:
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[camera] using camera index {i} ({w}x{h})")
            return cap
    if src == "auto" and fb:
        print(f"[camera] no local webcam delivers frames -> trying fallback stream {fb}")
        return open_camera(fb, width, height, fps)
    raise RuntimeError("no working camera found. Start the DroidCam client and connect the phone, "
                       "or pass --camera droidcam:<phone-ip>")


if __name__ == "__main__":
    # python mp_utils.py  -> list working cameras (e.g. the DroidCam virtual webcam)
    cams = find_cameras()
    print("working camera indices:", cams or "none - start the DroidCam client / connect the phone,"
          " or use --camera droidcam:<phone-ip>")
