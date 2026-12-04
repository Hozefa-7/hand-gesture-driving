"""
gesture_model.py - Shared hand-landmark features, the temporal gesture network,
augmentation, and the real-time recogniser used by the vision engine.

Feature design (per frame, per hand)
------------------------------------
1. Canonicalise: mirror left hands to right-hand frame, translate wrist to the
   origin, rotate in the image plane so wrist->middle-MCP points "up", and
   divide by palm size. -> invariant to position, distance and steering tilt.
2. Because in-plane rotation is removed, the original hand orientation is added
   back as (sin, cos) - this is what separates `thumb_down` from a thumbs-up.
3. 21 x D canonical coordinates (D = 3 with MediaPipe z, 2 for HaGRID which has
   2-D landmarks only) + 15 fingertip distances (10 tip-tip, 5 tip-wrist).

Network (GestureNet)
--------------------
Input  (B, T, F)  -> concat with temporal deltas (B, T, 2F)
       -> Linear+LayerNorm projection
       -> 2 residual dilated 1D-conv blocks (local temporal patterns)
       -> GRU (sequence summary, causal)
       -> [last GRU state || mean pooled] -> MLP -> class logits
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from config import GESTURE_CLASSES

FINGERTIPS = [4, 8, 12, 16, 20]
_TIP_PAIRS = [(i, j) for a, i in enumerate(FINGERTIPS) for j in FINGERTIPS[a + 1:]]

# MediaPipe hand skeleton (for drawing)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


# ============================================================================
# Feature extraction
# ============================================================================
def palm_size(p: np.ndarray) -> float:
    """Robust hand scale: mean of wrist->index/middle/pinky MCP + MCP span (2-D)."""
    s = (np.linalg.norm(p[5, :2] - p[0, :2]) + np.linalg.norm(p[9, :2] - p[0, :2])
         + np.linalg.norm(p[17, :2] - p[0, :2]) + np.linalg.norm(p[5, :2] - p[17, :2])) / 4.0
    return float(max(s, 1e-6))


def feature_dim(use_z: bool) -> int:
    return 21 * (3 if use_z else 2) + len(_TIP_PAIRS) + 5 + 2


def frame_features(lm: np.ndarray, handedness: str = "Right", use_z: bool = True) -> np.ndarray:
    """lm: (21, 3) landmarks (x, y image-normalised, z relative depth)."""
    p = np.asarray(lm, dtype=np.float32).copy()
    if handedness == "Left":
        p[:, 0] = -p[:, 0]
    p -= p[0]
    s = palm_size(p)
    p /= s
    # in-plane rotation so that wrist->middle MCP points to -y (image up)
    vx, vy = p[9, 0], p[9, 1]
    ang = math.atan2(vx, -vy)
    c, sn = math.cos(-ang), math.sin(-ang)
    x = p[:, 0] * c - p[:, 1] * sn
    y = p[:, 0] * sn + p[:, 1] * c
    p[:, 0], p[:, 1] = x, y
    if not use_z:
        p[:, 2] = 0.0
    tip_d = [np.linalg.norm(p[i] - p[j]) for i, j in _TIP_PAIRS]
    wrist_d = [np.linalg.norm(p[i]) for i in FINGERTIPS]
    coords = p[:, :3].reshape(-1) if use_z else p[:, :2].reshape(-1)
    return np.concatenate([coords, tip_d, wrist_d, [math.sin(ang), math.cos(ang)]]).astype(np.float32)


def sequence_features(frames: np.ndarray, handedness: str = "Right", use_z: bool = True) -> np.ndarray:
    return np.stack([frame_features(f, handedness, use_z) for f in frames], axis=0)


# ============================================================================
# Augmentation (applied to raw landmarks before feature extraction)
# ============================================================================
def _rot_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], np.float32)
    return Rz @ Ry @ Rx


def augment_sequence(frames: np.ndarray, rng: np.random.Generator, has_z: bool = True) -> np.ndarray:
    """frames: (T, 21, 3). Random 3-D rotation, anisotropic scale, temporal drift, jitter."""
    T = frames.shape[0]
    out = frames.astype(np.float32).copy()
    wrist = out[:, :1, :]
    rel = out - wrist
    s = palm_size(out[0])
    R0 = _rot_matrix(rng.uniform(-0.45, 0.45) if has_z else 0.0,
                     rng.uniform(-0.45, 0.45) if has_z else 0.0,
                     rng.uniform(-0.6, 0.6))
    scale = np.array([rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12), 1.0], np.float32)
    # slow in-plane rotation drift across the window (simulates turning the wheel mid-gesture)
    drift = rng.uniform(-0.25, 0.25)
    for t in range(T):
        frac = t / max(T - 1, 1)
        Rt = _rot_matrix(0.0, 0.0, (frac - 0.5) * drift) @ R0
        rel[t] = (rel[t] * scale) @ Rt.T
    # global translation jitter + per-landmark noise (detector jitter)
    rel += rng.normal(0, 0.025 * s, size=rel.shape).astype(np.float32)
    wrist = wrist + rng.normal(0, 0.01 * s, size=(T, 1, 3)).astype(np.float32)
    if not has_z:
        rel[..., 2] = 0.0
    out = rel + wrist
    return out


def mirror_sequence(frames: np.ndarray) -> np.ndarray:
    out = frames.copy()
    out[..., 0] = -out[..., 0]
    return out


# ============================================================================
# Network
# ============================================================================
class _ConvBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(ch), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x):  # (B, C, T)
        return self.act(x + self.net(x))


class GestureNet(nn.Module):
    """Spatio-temporal 1D-CNN + GRU gesture classifier over landmark windows."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim * 2, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.conv = nn.Sequential(_ConvBlock(hidden, 1, dropout), _ConvBlock(hidden, 2, dropout))
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):  # x: (B, T, F)
        delta = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
        h = self.proj(torch.cat([x, delta], dim=-1))
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(h)
        feat = torch.cat([out[:, -1], h.mean(dim=1)], dim=-1)
        return self.head(feat)


# ============================================================================
# Rule-based fallback (used when no trained model exists yet)
# ============================================================================
def thumb_pose(lm: np.ndarray, handedness: str = "Right") -> str | None:
    """Geometric thumbs-up / thumbs-down detector (needs no training).

    -> 'thumb_up', 'thumb_down' or None.  Conditions:
      * the four fingers are folded (tip not clearly further from the wrist than its PIP joint)
      * the thumb tip is the highest (up) / lowest (down) landmark of the whole hand
      * the thumb tip is well clear of the index knuckle vertically (> 0.3 palm sizes)
      * the thumb points mostly vertically (MCP->tip within ~50 deg of straight up/down)
      * the thumb sticks out of the fist (tip > 0.75 palm sizes from the index PIP joint)
    """
    p = np.asarray(lm, np.float32).copy()
    if handedness == "Left":
        p[:, 0] = -p[:, 0]
    rel = p - p[0]
    rel /= palm_size(rel)

    def folded(tip, pip):
        return np.linalg.norm(rel[tip, :2]) <= np.linalg.norm(rel[pip, :2]) * 1.18

    if not (folded(8, 6) and folded(12, 10) and folded(16, 14) and folded(20, 18)):
        return None
    d = rel[4, :2] - rel[2, :2]                      # thumb MCP -> tip
    vertical = abs(d[1]) > 0.65 * (np.linalg.norm(d) + 1e-6)
    # thumb clearly sticks out of the fist: tip far from the index PIP joint. A wheel grip / fist
    # seen from the side also has the thumb on top, but resting on the index (measured <= 0.5,
    # real thumb gestures >= 1.1 palm sizes on the recorded webcam data)
    sticks_out = np.linalg.norm(rel[4, :2] - rel[6, :2]) > 0.75
    if not (vertical and sticks_out):
        return None
    others = np.delete(p[:, 1], 4)
    if p[4, 1] < others.min() and (rel[5, 1] - rel[4, 1]) > 0.3:     # image y grows downward
        return "thumb_up"
    if p[4, 1] > others.max() and (rel[4, 1] - rel[5, 1]) > 0.3:
        return "thumb_down"
    return None


PALM_FACING_MIN = 0.45     # brake palms ~0.8, relaxed open hands ~0.1

# hand closure -> analog throttle. Mean finger extension (fingertip-to-wrist / PIP-to-wrist) measured on
# practice data: tight fist ~0.70, fully open hand ~1.29.
CLOSURE_CLOSED = 0.80      # at or below -> closure 1.0 (full gas)
CLOSURE_OPEN = 1.20        # at or above -> closure 0.0 (no gas)


def hand_closure(lm: np.ndarray) -> float:
    """0.0 = hand fully open ... 1.0 = tight fist. Rotation/scale invariant (ratios to the wrist)."""
    p = np.asarray(lm, np.float32)
    rel = p[:, :2] - p[0, :2]
    ext = np.mean([np.linalg.norm(rel[t]) / max(np.linalg.norm(rel[j]), 1e-6)
                   for t, j in ((8, 6), (12, 10), (16, 14), (20, 18))])
    return float(np.clip((CLOSURE_OPEN - ext) / (CLOSURE_OPEN - CLOSURE_CLOSED), 0.0, 1.0))


def palm_facing(rel: np.ndarray) -> float:
    """Signed area spanned by wrist->index knuckle and wrist->pinky knuckle (right-hand frame,
    palm-size units): ~+0.8 palm flat to the camera, ~0 sideways, negative = back of the hand."""
    a, b = rel[5, :2], rel[17, :2]
    return float(a[0] * b[1] - a[1] * b[0])


def rule_based_gesture(lm: np.ndarray, handedness: str = "Right") -> tuple[str, float]:
    """Geometric hand-shape classifier (no training needed).

    thumb_up / thumb_down : fist with the thumb sticking straight up / down  (see thumb_pose)
    fist                  : all four fingers folded AND the thumb tucked against them
    palm                  : all four fingers extended AND the palm faces the camera flat ("STOP" sign).
                            Open hands turned sideways / back to the camera are 'neutral' (= coast):
                            measured on practice data, brake palms score ~0.82, relaxed open hands ~0.1
    two_up / three        : index+middle (+ring) extended, the rest folded
    neutral               : anything else (e.g. a relaxed, half-open grip = coasting)
    """
    p = np.asarray(lm, np.float32).copy()
    if handedness == "Left":
        p[:, 0] = -p[:, 0]
    rel = p - p[0]
    rel /= palm_size(rel)

    def ext(tip, pip):
        return np.linalg.norm(rel[tip, :2]) > np.linalg.norm(rel[pip, :2]) * 1.18

    idx, mid, rng_, pnk = ext(8, 6), ext(12, 10), ext(16, 14), ext(20, 18)
    n = int(idx) + int(mid) + int(rng_) + int(pnk)
    thumb = thumb_pose(lm, handedness)
    if thumb is not None:
        return thumb, 0.95
    # thumb tucked: its tip rests on the folded index / middle finger (not sticking out)
    thumb_in = min(np.linalg.norm(rel[4, :2] - rel[j, :2]) for j in (6, 7, 10, 11)) < 0.55
    if n == 0 and thumb_in:
        return "fist", 0.9
    if n == 4:
        return ("palm", 0.9) if palm_facing(rel) > PALM_FACING_MIN else ("neutral", 0.9)
    if idx and mid and not rng_ and not pnk:
        return "two_up", 0.9
    if idx and mid and rng_ and not pnk:
        return "three", 0.9
    return "neutral", 0.9


# ============================================================================
# Real-time recogniser (one temporal buffer per hand)
# ============================================================================
class GestureRecognizer:
    def __init__(self, model_path: str | Path | None, window: int = 12, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.window = window
        self.model = None
        self.use_z = True
        self.classes = list(GESTURE_CLASSES)
        self.backend = "rules"
        path = Path(model_path) if model_path else None
        if path is not None and path.exists():
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            self.classes = ckpt["classes"]
            self.use_z = ckpt["use_z"]
            self.window = ckpt["window"]
            self.model = GestureNet(ckpt["feature_dim"], len(self.classes), ckpt.get("hidden", 128)).to(self.device)
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.eval()
            self.backend = f"GestureNet ({self.device.type.upper()})"
            # warm-up (CUDA kernel selection) so first real frame is not slow
            with torch.inference_mode():
                self.model(torch.zeros(2, self.window, ckpt["feature_dim"], device=self.device))
        self.buffers: dict[str, deque] = {"Left": deque(maxlen=self.window), "Right": deque(maxlen=self.window)}

    def predict(self, hands: dict[str, np.ndarray]) -> dict[str, tuple[str, float]]:
        """hands: {'Left'|'Right': (21,3) landmarks}. Returns {hand: (class, confidence)}."""
        for side in self.buffers:
            if side not in hands:
                self.buffers[side].clear()
        if not hands:
            return {}
        if self.model is None:
            return {side: rule_based_gesture(lm, side) for side, lm in hands.items()}

        batch, sides = [], []
        for side, lm in hands.items():
            buf = self.buffers[side]
            buf.append(frame_features(lm, side, self.use_z))
            seq = list(buf)
            if len(seq) < self.window:  # pad by repeating the oldest frame
                seq = [seq[0]] * (self.window - len(seq)) + seq
            batch.append(np.stack(seq))
            sides.append(side)
        x = torch.from_numpy(np.stack(batch)).to(self.device, non_blocking=True)
        with torch.inference_mode():
            probs = torch.softmax(self.model(x), dim=-1).float().cpu().numpy()
        out = {}
        for side, pr in zip(sides, probs):
            k = int(pr.argmax())
            out[side] = (self.classes[k], float(pr[k]))
        return out
