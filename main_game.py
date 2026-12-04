"""
main_game.py - Invisible Cockpit: Ursina 3-D drift & apex simulator.

  python main_game.py                 # webcam gesture control (falls back to keyboard if no camera)
  python main_game.py --no-vision     # keyboard only
  python main_game.py --camera 1      # choose webcam
  python main_game.py --autotest 8    # scripted drive, saves results/screenshot.png and exits
  python main_game.py --players 2     # split screen for 2 players (default: start menu asks)

Controls
  VISION  : steering = two hands (virtual wheel) OR one hand (tilt it like gripping the wheel top)
            close hands = gas (fist = full, half open = half) | palms flat to camera = brake | open = coast
            automatic gearbox: BOTH thumbs up = D (drive) | BOTH thumbs down = R (reverse)
            peace (2 fingers) = handbrake | 3 fingers = nitro | turn head = apex camera
  KEYBOARD: W/S throttle/brake  A/D steer  SPACE handbrake  SHIFT nitro  E = drive  Q = reverse
            LEFT/RIGHT arrows look (head)    R reset
  ALWAYS  : K toggle vision/keyboard  V chase/cockpit cam  P PiP on/off
            C recalibrate head  H flip head-yaw sign  ESC quit
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

# Windows: torch's DLLs (c10.dll / CUDA) must be loaded BEFORE Panda3D/Ursina, otherwise
# DLL initialisation fails with WinError 1114. Keyboard-only runs work without torch.
try:
    import torch  # noqa: F401
except Exception:
    pass
from ursina import Color, Entity, Mesh, Text, Ursina, Vec3, application, camera, destroy, held_keys, window

from car_physics import Car
from config import CFG, RESULTS_DIR

GAME = CFG.game


def rgb(r, g, b, a=1.0):
    return Color(r, g, b, a)


def angle_diff(a: float, b: float) -> float:
    """Smallest signed difference a-b in degrees."""
    return (a - b + 180.0) % 360.0 - 180.0


def fmt_time(t: float | None) -> str:
    if t is None:
        return "--:--.--"
    m, s = divmod(t, 60)
    return f"{int(m)}:{s:05.2f}"


# ============================================================================
# Track
# ============================================================================
class Track:
    CONTROL = [(0, -150), (0, 50), (15, 120), (70, 160), (140, 150), (170, 100), (150, 40), (110, 10),
               (120, -40), (190, -60), (240, -20), (260, 60), (300, 110), (360, 100), (380, 20),
               (350, -90), (280, -160), (180, -190), (80, -200), (20, -190)]
    SCALE = 1.45

    def __init__(self, width: float = GAME.road_width, samples: int = GAME.track_samples):
        self.width = width
        self.center, self.tangent, self.normal, self.curv = self._build_centerline(samples)
        self.N = len(self.center)
        seg = np.linalg.norm(np.roll(self.center, -1, 0) - self.center, axis=1)
        self.length = float(seg.sum())
        self.ds = float(seg.mean())
        self.apexes = self._find_apexes()
        self._build_meshes()

    # --- geometry -----------------------------------------------------------
    def _build_centerline(self, n):
        P = np.array(self.CONTROL, np.float64) * self.SCALE
        k = len(P)
        dense = []
        for i in range(k):  # closed Catmull-Rom spline
            p0, p1, p2, p3 = P[(i - 1) % k], P[i], P[(i + 1) % k], P[(i + 2) % k]
            for t in np.linspace(0, 1, 40, endpoint=False):
                t2, t3 = t * t, t * t * t
                dense.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
        dense = np.array(dense)
        d = np.linalg.norm(np.roll(dense, -1, 0) - dense, axis=1)
        s = np.concatenate([[0], np.cumsum(d)])
        closed = np.vstack([dense, dense[:1]])
        su = np.linspace(0, s[-1], n, endpoint=False)
        c = np.stack([np.interp(su, s, closed[:, 0]), np.interp(su, s, closed[:, 1])], 1)
        t = np.roll(c, -1, 0) - np.roll(c, 1, 0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        nrm = np.stack([t[:, 1], -t[:, 0]], 1)                  # right-hand normal
        t_next = np.roll(t, -1, 0)
        cross = t[:, 0] * t_next[:, 1] - t[:, 1] * t_next[:, 0]  # <0 = right turn
        ds = s[-1] / n
        curv = cross / ds
        kern = np.ones(9) / 9
        curv = np.convolve(np.concatenate([curv[-4:], curv, curv[:4]]), kern, "valid")
        return c, t, nrm, curv

    def _find_apexes(self):
        ac = np.abs(self.curv)
        apexes = []
        min_sep = int(35 / self.ds)
        for i in range(self.N):
            win = [(i + o) % self.N for o in range(-min_sep // 2, min_sep // 2 + 1)]
            if ac[i] > 1 / 110 and ac[i] >= ac[win].max():
                if all(min(abs(i - j), self.N - abs(i - j)) > min_sep for j, *_ in apexes):
                    inside = self.normal[i] if self.curv[i] < 0 else -self.normal[i]
                    pos = self.center[i] + inside * (self.width / 2 - 1.8)
                    apexes.append((i, pos, 1.0 / ac[i]))
        return apexes  # (index, xy position, radius m)

    def locate(self, p: np.ndarray):
        """-> (nearest index, signed lateral offset (m, +right))."""
        d = np.sum((self.center - p) ** 2, axis=1)
        i = int(np.argmin(d))
        lat = float((p - self.center[i]) @ self.normal[i])
        return i, lat

    # --- meshes ------------------------------------------------------------
    def _build_meshes(self):
        c, nrm, N, w2 = self.center, self.normal, self.N, self.width / 2
        # asphalt
        verts, cols, tris = [], [], []
        for i in range(N):
            for side in (-1, 1):
                p = c[i] + side * nrm[i] * w2
                verts.append(Vec3(p[0], 0.02, p[1]))
                g = 0.17 + 0.025 * ((i * 7 + (side > 0) * 3) % 4) / 3
                cols.append(rgb(g, g, g * 1.05))
        for i in range(N):
            j = (i + 1) % N
            a, b, cc, d = 2 * i, 2 * i + 1, 2 * j, 2 * j + 1
            tris += [a, cc, b, b, cc, d]
        self.road = Entity(model=Mesh(vertices=verts, triangles=tris, colors=cols), double_sided=True)

        # curbs (red / white blocks) and center dashes
        def strip(offset_in, offset_out, y, colour_fn, every=1):
            v, cl, tr = [], [], []
            for i in range(0, N, every):
                j = (i + 1) % N
                col = colour_fn(i)
                if col is None:
                    continue
                q = [c[i] + nrm[i] * offset_in, c[i] + nrm[i] * offset_out,
                     c[j] + nrm[j] * offset_in, c[j] + nrm[j] * offset_out]
                base = len(v)
                v += [Vec3(p[0], y, p[1]) for p in q]
                cl += [col] * 4
                tr += [base, base + 2, base + 1, base + 1, base + 2, base + 3]
            return Entity(model=Mesh(vertices=v, triangles=tr, colors=cl), double_sided=True)

        red, white = rgb(0.85, 0.1, 0.1), rgb(0.95, 0.95, 0.95)
        curb = lambda i: red if (i // 2) % 2 == 0 else white
        self.curbs = [strip(w2, w2 + 1.4, 0.04, curb), strip(-w2 - 1.4, -w2, 0.04, curb)]
        self.dashes = strip(-0.15, 0.15, 0.035, lambda i: white if (i // 3) % 2 == 0 else None)
        # start / finish checker
        chk = []
        for k in range(8):
            off = -w2 + k * self.width / 8
            chk.append((off, off + self.width / 8))
        v, cl, tr = [], [], []
        t0 = self.tangent[0]
        for row in range(2):
            for k, (a, b) in enumerate(chk):
                base = len(v)
                p0 = c[0] + t0 * row * 1.0
                p1 = c[0] + t0 * (row + 1) * 1.0
                q = [p0 + nrm[0] * a, p0 + nrm[0] * b, p1 + nrm[0] * a, p1 + nrm[0] * b]
                v += [Vec3(p[0], 0.05, p[1]) for p in q]
                cl += [white if (k + row) % 2 == 0 else rgb(0.05, 0.05, 0.05)] * 4
                tr += [base, base + 2, base + 1, base + 1, base + 2, base + 3]
        self.start_line = Entity(model=Mesh(vertices=v, triangles=tr, colors=cl), double_sided=True)

        # ground with grid texture (gives a sense of speed)
        mn, mx = c.min(0) - 300, c.max(0) + 300
        ctr, size = (mn + mx) / 2, (mx - mn).max()
        self.ground = Entity(model="plane", position=Vec3(ctr[0], 0, ctr[1]), scale=size, texture="white_cube",
                             texture_scale=(size / 8, size / 8), color=rgb(0.22, 0.42, 0.18))

        # scenery: trees, kept away from the road
        rng = np.random.default_rng(7)
        self.trees = []
        tries = 0
        while len(self.trees) < 140 and tries < 5000:
            tries += 1
            p = rng.uniform(mn + 150, mx - 150)
            if np.min(np.linalg.norm(c - p, axis=1)) < w2 + 14:
                continue
            hgt = rng.uniform(5, 11)
            trunk = Entity(model="cube", position=Vec3(p[0], hgt * 0.25, p[1]), scale=(0.7, hgt * 0.5, 0.7),
                           color=rgb(0.35, 0.22, 0.12))
            leaf = Entity(model="sphere", position=Vec3(p[0], hgt * 0.7, p[1]), scale=hgt * 0.55,
                          color=rgb(0.1 + rng.uniform(0, 0.1), 0.35 + rng.uniform(0, 0.15), 0.12))
            self.trees += [trunk, leaf]

        # apex markers (pillar + rotating diamond)
        self.apex_entities = []
        for idx, pos, rad in self.apexes:
            pillar = Entity(model="cube", position=Vec3(pos[0], 1.5, pos[1]), scale=(0.45, 3.0, 0.45), color=rgb(1, 0.8, 0.1))
            gem = Entity(model="cube", position=Vec3(pos[0], 3.6, pos[1]), scale=0.9, rotation=(45, 0, 45), color=rgb(1, 0.85, 0.1))
            self.apex_entities.append((pillar, gem))


# ============================================================================
# Car visual
# ============================================================================
class CarVisual:
    def __init__(self, body_col=None, hood_col=None):
        body_col = body_col or rgb(0.85, 0.08, 0.1)
        hood_col = hood_col or rgb(0.7, 0.05, 0.08)
        self.root = Entity()
        self.body_pivot = Entity(parent=self.root)
        self.body = Entity(parent=self.body_pivot, model="cube", position=(0, 0.6, 0), scale=(1.9, 0.5, 4.4), color=body_col)
        self.hood = Entity(parent=self.body_pivot, model="cube", position=(0, 0.88, 1.35), scale=(1.7, 0.08, 1.5), color=hood_col)
        self.cabin = Entity(parent=self.body_pivot, model="cube", position=(0, 1.1, -0.35), scale=(1.6, 0.5, 2.0), color=rgb(0.08, 0.1, 0.14))
        self.spoiler = Entity(parent=self.body_pivot, model="cube", position=(0, 1.15, -2.05), scale=(1.95, 0.08, 0.45), color=rgb(0.1, 0.1, 0.1))
        for x in (-0.6, 0.6):
            Entity(parent=self.body_pivot, model="cube", position=(x, 0.98, -2.05), scale=(0.08, 0.3, 0.2), color=rgb(0.1, 0.1, 0.1))
            Entity(parent=self.body_pivot, model="cube", position=(x * 1.2, 0.65, 2.21), scale=(0.35, 0.15, 0.05), color=rgb(1, 1, 0.85))
            Entity(parent=self.body_pivot, model="cube", position=(x * 1.2, 0.7, -2.21), scale=(0.4, 0.12, 0.05), color=rgb(1, 0.05, 0.05))
        self.wheels, self.front_pivots = [], []
        for x in (-0.98, 0.98):
            for z in (1.35, -1.35):
                piv = Entity(parent=self.root, position=(x, 0.34, z))
                w = Entity(parent=piv, model="cube", scale=(0.34, 0.68, 0.68), color=rgb(0.05, 0.05, 0.05))
                Entity(parent=w, model="cube", scale=(1.05, 0.5, 0.5), color=rgb(0.6, 0.6, 0.65))  # rim
                self.wheels.append(w)
                if z > 0:
                    self.front_pivots.append(piv)
        self.flame = Entity(parent=self.body_pivot, model="cube", position=(0, 0.45, -2.6), scale=(0.35, 0.35, 0.9),
                            color=rgb(0.2, 0.6, 1.0), enabled=False)
        self._spin = 0.0

    def sync(self, car: Car, dt: float, ay: float, cockpit: bool):
        self.root.position = Vec3(car.pos[0], 0, car.pos[1])
        self.root.rotation_y = math.degrees(car.heading)
        for p in self.front_pivots:
            p.rotation_y = math.degrees(car.steer_angle)
        self._spin += car.vx / CFG.car.wheel_radius * dt * 57.3 * (0 if car.handbrake else 1)
        for w in self.wheels:
            w.rotation_x = self._spin
        target_roll = float(np.clip(-ay * 0.55, -6, 6))
        target_pitch = float(np.clip(car.ax * 0.35, -4, 4))
        self.body_pivot.rotation_z += (target_roll - self.body_pivot.rotation_z) * min(1, 8 * dt)
        self.body_pivot.rotation_x += (target_pitch - self.body_pivot.rotation_x) * min(1, 8 * dt)
        self.flame.enabled = car.nitro_active
        if car.nitro_active:
            self.flame.scale_z = 0.7 + 0.5 * np.random.rand()
        for e in (self.body, self.cabin, self.spoiler):
            e.enabled = not cockpit


class Smoke:
    """Pooled tyre-smoke puffs."""

    def __init__(self, n: int = 48):
        self.pool = [Entity(model="sphere", scale=0.1, color=rgb(0.85, 0.85, 0.85, 0.0), enabled=False) for _ in range(n)]
        self.life = np.zeros(n)
        self.i = 0

    def emit(self, pos: Vec3):
        e = self.pool[self.i]
        e.enabled, e.position, e.scale = True, pos, 0.6
        self.life[self.i] = 1.0
        self.i = (self.i + 1) % len(self.pool)

    def update(self, dt: float):
        for k, e in enumerate(self.pool):
            if self.life[k] > 0:
                self.life[k] -= dt * 0.9
                l = max(self.life[k], 0.0)
                e.scale = 0.6 + (1 - l) * 3.0
                e.y += dt * 1.2
                e.color = rgb(0.85, 0.85, 0.85, 0.45 * l)
                if l <= 0:
                    e.enabled = False


# ============================================================================
# HUD
# ============================================================================
class Bar:
    def __init__(self, x, y, w, h, col, centered=False, label=""):
        self.x, self.w, self.centered = x, w, centered
        self.bg = Entity(parent=camera.ui, model="quad", origin=(-0.5, 0), position=(x, y, 0.01), scale=(w, h), color=rgb(0, 0, 0, 0.55))
        self.fg = Entity(parent=camera.ui, model="quad", origin=(0, 0) if centered else (-0.5, 0), position=(x, y, 0),
                         scale=(0.0001, h * 0.8), color=col)
        if label:
            Text(label, parent=camera.ui, position=(x - 0.075, y + 0.012), scale=0.8, color=rgb(0.9, 0.9, 0.9))

    def set(self, v: float, col: Color | None = None):
        if self.centered:
            v = float(np.clip(v, -1, 1))
            self.fg.x = self.x + self.w / 2 + v * self.w / 4
            self.fg.scale_x = max(abs(v) * self.w / 2, 0.0001)
        else:
            self.fg.scale_x = max(float(np.clip(v, 0, 1)) * self.w, 0.0001)
        if col is not None:
            self.fg.color = col


PLAYER_COLORS = [(rgb(0.85, 0.08, 0.1), rgb(0.7, 0.05, 0.08)),     # player 1: red car
                 (rgb(0.1, 0.4, 1.0), rgb(0.05, 0.28, 0.8))]       # player 2: blue car


class HUD:
    """HUD of one player. 1 player: the whole screen. Split screen: that player's half."""

    def __init__(self, idx: int = 0, n: int = 1):
        ar = window.aspect_ratio
        self.split = n == 2
        if not self.split:
            L, R = -ar / 2 + 0.03, ar / 2 - 0.03
        elif idx == 0:
            L, R = -ar / 2 + 0.03, -0.03
        else:
            L, R = 0.03, ar / 2 - 0.03
        C = (L + R) / 2
        self.L, self.R, self.C = L, R, C
        mk = lambda txt, pos, s=1.0, origin=(-0.5, 0.5), col=rgb(1, 1, 1): Text(txt, parent=camera.ui, position=pos, scale=s, origin=origin, color=col)
        self.title = self.place = self.tel = self.controls = None
        if not self.split:
            self.lap = mk("", (L, 0.48), 1.15)
            self.score = mk("", (0, 0.48), 1.6, (0, 0.5), rgb(1, 0.85, 0.2))
            self.drift = mk("", (0, 0.42), 1.3, (0, 0.5), rgb(0.3, 1, 0.9))
            self.popup = mk("", (0, 0.15), 2.2, (0, 0), rgb(1, 1, 0.3))
            self.speed = mk("", (R - 0.07, -0.27), 3.0, (0.5, 0.5))
            self.kmh = mk("", (R, -0.34), 1.0, (0.5, 0.5), rgb(0.8, 0.8, 0.8))
            self.gear = mk("", (R - 0.32, -0.27), 3.0, (0.5, 0.5), rgb(1, 0.6, 0.1))
            self.tel = mk("", (L, 0.40), 0.75, col=rgb(0.8, 0.9, 1))
            self.mode = mk("", (L, -0.27), 0.9, col=rgb(0.4, 1, 0.4))
            self.rpm = Bar(R - 0.42, -0.42, 0.42, 0.028, rgb(0.2, 1, 0.3), label="RPM")
            self.nitro = Bar(R - 0.42, -0.46, 0.42, 0.02, rgb(0.2, 0.6, 1), label="N2O")
            bw = 0.36
            self.hb = mk("", (L, -0.44), 0.9, col=rgb(1, 0.3, 0.3))
            self.controls = ControlsPanel(L)
        else:
            outer, org = (L, (-0.5, 0.5)) if idx == 0 else (R, (0.5, 0.5))
            self.title = mk(f"PLAYER {idx + 1}", (outer, 0.48), 1.4, org, PLAYER_COLORS[idx][0])
            self.lap = mk("", (outer, 0.43), 0.95, org)
            self.place = mk("", (outer, 0.35), 2.2, org)
            self.score = mk("", (outer, 0.25), 1.2, org, rgb(1, 0.85, 0.2))
            self.drift = mk("", (C, 0.0), 1.2, (0, 0.5), rgb(0.3, 1, 0.9))
            self.popup = mk("", (C, 0.12), 1.8, (0, 0), rgb(1, 1, 0.3))
            self.speed = mk("", (R - 0.07, -0.27), 2.6, (0.5, 0.5))
            self.kmh = mk("", (R, -0.34), 0.9, (0.5, 0.5), rgb(0.8, 0.8, 0.8))
            self.gear = mk("", (R - 0.27, -0.27), 2.6, (0.5, 0.5), rgb(1, 0.6, 0.1))
            self.mode = mk("", (L, -0.27), 0.7, col=rgb(0.4, 1, 0.4))
            self.rpm = Bar(R - 0.30, -0.42, 0.30, 0.026, rgb(0.2, 1, 0.3), label="RPM")
            self.nitro = Bar(R - 0.30, -0.46, 0.30, 0.02, rgb(0.2, 0.6, 1), label="N2O")
            bw = 0.22
            self.hb = mk("", (L, -0.44), 0.8, col=rgb(1, 0.3, 0.3))
        self.steer = Bar(L, -0.34, bw, 0.026, rgb(1, 0.6, 0.1), centered=True, label="")
        self.thr = Bar(L, -0.38, bw, 0.022, rgb(0.2, 1, 0.3))
        self.brk = Bar(L, -0.415, bw, 0.022, rgb(1, 0.2, 0.2))
        Text("STEER", parent=camera.ui, position=(L + bw + 0.01, -0.328), scale=0.7)
        Text("THROTTLE", parent=camera.ui, position=(L + bw + 0.01, -0.37), scale=0.7)
        Text("BRAKE", parent=camera.ui, position=(L + bw + 0.01, -0.405), scale=0.7)
        self._popup_t = 0.0
        self._text_timer = 0.0

    def show(self, msg: str, col=rgb(1, 1, 0.3), dur: float = 1.4):
        self.popup.text, self.popup.color, self._popup_t = msg, col, dur

    def tick(self, dt):
        if self._popup_t > 0:
            self._popup_t -= dt
            if self._popup_t <= 0:
                self.popup.text = ""
        self._text_timer -= dt
        if self._text_timer <= 0:
            self._text_timer = 1 / 15   # text meshes rebuilt at 15 Hz only
            return True
        return False


class ControlsPanel:
    """Always-visible cheat sheet of the controls (left side). The control you are using right
    now lights up yellow, so you can see that the game understood your hand. Key I hides it."""
    VISION = [("STEER", "2 hands = wheel,  1 hand = tilt"), ("GAS", "close hand: FIST = full, half = half"),
              ("BRAKE", "palms FLAT to camera (STOP)"), ("COAST", "open hands (not facing camera)"),
              ("DRIVE", "BOTH thumbs UP"), ("REVERSE", "BOTH thumbs DOWN"),
              ("HANDBRAKE", "2 fingers up"), ("NITRO", "3 fingers up"), ("RESET", "press R key")]
    KEYBOARD = [("STEER", "A / D"), ("GAS", "W"), ("BRAKE", "S"), ("COAST", "no key"),
                ("DRIVE", "E"), ("REVERSE", "Q"), ("HANDBRAKE", "SPACE"), ("NITRO", "SHIFT"), ("RESET", "R")]
    ON, NAME, HOW = rgb(1, 0.85, 0.2), rgb(0.55, 0.85, 1), rgb(0.85, 0.85, 0.85)

    def __init__(self, x: float, top: float = 0.30, dy: float = 0.034):
        n = len(self.VISION)
        self.bg = Entity(parent=camera.ui, model="quad", origin=(-0.5, 0.5), position=(x - 0.012, top + 0.012, 0.02),
                         scale=(0.58, dy * (n + 2.4)), color=rgb(0, 0, 0, 0.5))
        self.title = Text("CONTROLS", parent=camera.ui, position=(x, top), scale=1.05, color=rgb(1, 1, 1))
        self.hint = Text("(I = hide)", parent=camera.ui, position=(x + 0.43, top - 0.004), scale=0.75, color=rgb(0.6, 0.6, 0.6))
        self.rows = []
        for i in range(n):
            y = top - dy * (i + 1.2)
            self.rows.append((Text("", parent=camera.ui, position=(x, y), scale=0.82),
                              Text("", parent=camera.ui, position=(x + 0.15, y), scale=0.82)))
        self.seen = Text("", parent=camera.ui, position=(x, top - dy * (n + 1.3)), scale=0.8, color=rgb(0.4, 1, 0.4))
        self._mode = None
        self.visible = True

    def toggle(self):
        self.visible = not self.visible
        for e in [self.bg, self.title, self.hint, self.seen] + [t for r in self.rows for t in r]:
            e.enabled = self.visible

    def update(self, mode: str, active: set, seen: str):
        if not self.visible:
            return
        table = self.VISION if mode == "vision" else self.KEYBOARD
        if mode != self._mode:
            self._mode = mode
            self.title.text = "CONTROLS - " + ("HANDS" if mode == "vision" else "KEYBOARD")
            for (name_t, how_t), (name, how) in zip(self.rows, table):
                name_t.text, how_t.text = name, how
        for (name_t, how_t), (name, _) in zip(self.rows, table):
            on = name in active
            name_t.color = self.ON if on else self.NAME
            how_t.color = self.ON if on else self.HOW
        self.seen.text = seen


class PiP:
    """Picture-in-picture: CV HUD frames from the vision thread -> Panda3D texture."""

    def __init__(self, w: int, h: int, right_edge: float, sw: float = 0.52):
        from panda3d.core import Texture as PandaTexture
        self.w, self.h = w, h
        self.tex = PandaTexture("cv_pip")
        self.tex.setup2dTexture(w, h, PandaTexture.T_unsigned_byte, PandaTexture.F_rgb)
        sh = sw * h / w
        self.frame = Entity(parent=camera.ui, model="quad", scale=(sw + 0.01, sh + 0.01), color=rgb(0, 1, 0.7, 0.8),
                            position=(right_edge - sw / 2, 0.5 - sh / 2 - 0.025, 0.02))
        self.quad = Entity(parent=camera.ui, model="quad", scale=(sw, sh), position=(right_edge - sw / 2, 0.5 - sh / 2 - 0.025, 0.01))
        self.quad.setTexture(self.tex, 1)
        self.msg = Text("", parent=camera.ui, position=(right_edge - sw, 0.5 - sh - 0.045), scale=0.75, color=rgb(1, 0.5, 0.5))
        self.last_id = -1

    def update(self, frame_id, img):
        if img is None or frame_id == self.last_id:
            return
        self.last_id = frame_id
        # Panda3D stores RAM images bottom-up in BGR order -> flip rows only
        self.tex.setRamImage(np.ascontiguousarray(img[::-1]).tobytes())

    def set_visible(self, v: bool):
        self.frame.enabled = self.quad.enabled = v


# ============================================================================
# Split screen
# ============================================================================
class View:
    """One 3-D viewport. 1 player: Ursina's camera, whole window.
    2 players: left / right half of the window, each with its own lens; Ursina's camera
    drives the left half, a second Panda3D camera (on an Entity) drives the right half."""

    def __init__(self, idx: int, n: int):
        self.split = n == 2
        self.fov = 75.0
        if not self.split:
            self.ent = camera
            camera.fov = self.fov
            return
        from panda3d.core import Camera as PandaCamera, PerspectiveLens
        base = application.base
        self.lens = PerspectiveLens()
        self.lens.set_near_far(0.1, 3000)
        main_dr = base.camNode.get_display_region(0)
        if idx == 0:
            main_dr.set_dimensions(0, 0.5, 0, 1)
            base.cam.node().set_lens(self.lens)
            self.ent = camera
        else:
            dr = base.win.make_display_region(0.5, 1, 0, 1)
            dr.set_sort(main_dr.get_sort())
            node = PandaCamera("player2_cam")
            node.set_lens(self.lens)
            self.ent = Entity()
            dr.set_camera(self.ent.attach_new_node(node))
        self.set_fov(self.fov)

    def set_fov(self, fov: float):
        """fov = horizontal angle as in the full-window view; a half view keeps the same height angle."""
        self.fov = fov
        if not self.split:
            camera.fov = fov
            return
        win = application.base.win
        half = (win.get_x_size() / 2) / max(win.get_y_size(), 1)
        v = 2 * math.degrees(math.atan(math.tan(math.radians(fov / 2)) / (2 * half))) * 1.15
        h = 2 * math.degrees(math.atan(math.tan(math.radians(v / 2)) * half))
        self.lens.set_fov(h, v)


# keyboard backup per player (always works; K switches all players between hands and keyboard)
KEYMAPS = {
    "solo": dict(left=("a",), right=("d",), gas=("w",), brake=("s",), hb=("space",), nitro=("shift", "left shift")),
    "p1": dict(left=("a",), right=("d",), gas=("w",), brake=("s",), hb=("space",), nitro=("left shift", "f")),
    "p2": dict(left=("left arrow",), right=("right arrow",), gas=("up arrow",), brake=("down arrow",),
               hb=("right control", "/"), nitro=("right shift", "enter")),
}


def held(keys) -> float:
    return 1.0 if any(held_keys[k] for k in keys) else 0.0


# ============================================================================
# Player (car + camera + HUD + score of one driver)
# ============================================================================
class Player:
    def __init__(self, game: "Game", idx: int, n: int):
        self.game, self.idx, self.n = game, idx, n
        self.track = game.track
        self.car = Car()
        self.visual = CarVisual(*PLAYER_COLORS[idx])
        self.view = View(idx, n)
        self.hud = HUD(idx, n)
        self.keys = KEYMAPS["solo" if n == 1 else ("p1", "p2")[idx]]
        self.kb_steer = 0.0
        self.kb_look = 0.0
        self.counters = (0, 0, 0)
        self.cam_pos = None
        self.cam_yaw = 0.0
        self.ay = 0.0
        # scoring / laps
        self.score = 0
        self.pending = 0.0
        self.drift_time = 0.0
        self.drift_grace = 0.0
        self.apex_bonus = 0.0
        self.multiplier = 1.0
        self.lap = 0
        self.lap_start = None
        self.last_lap = None
        self.sector = [False, False]
        self.prev_idx = 0
        self.progress = 0                  # track samples driven (for race position)
        self.apex_hit = set()
        self.locked_apex = None
        self.offroad_timer = 0.0
        self.finished = False
        self.controls_now = (0.0, 0.0, 0.0, False, False, 0.0, 0.0)
        self.reset_car(start=True)

    # ---------------------------------------------------------------- misc
    def reset_car(self, start: bool = False):
        tr = self.track
        if start:
            i = tr.N - 6
        else:
            i, _ = tr.locate(self.car.pos)
        t = tr.tangent[i]
        p = tr.center[i].copy()
        if start and self.n == 2:                  # side by side on the grid
            p += tr.normal[i] * (-3.5 if self.idx == 0 else 3.5)
        self.car.reset(*p, math.atan2(t[0], t[1]))
        self.pending, self.drift_time, self.multiplier, self.apex_bonus = 0.0, 0.0, 1.0, 0.0
        self.prev_idx = i
        if not start:
            self.hud.show("RESET", rgb(0.6, 0.8, 1))

    def select_direction(self, direction: str, quiet: bool = False):
        if self.car.select(direction):
            if not quiet:
                self.hud.show("DRIVE" if direction == "D" else "REVERSE", rgb(1, 0.6, 0.1), 0.6)
        elif not quiet:
            self.hud.show("STOP FIRST", rgb(1, 0.4, 0.4), 0.6)

    def read_controls(self, dt):
        """-> steer, throttle, brake, handbrake, nitro, head_yaw, head_roll"""
        g = self.game
        vs = g.vision.get_state(self.idx) if g.vision else None
        if g.mode == "vision" and vs is not None and vs.active:
            drv, rev, rst = vs.drive_count, vs.reverse_count, vs.reset_count
            pdrv, prev, pr = self.counters
            if drv > pdrv:
                self.select_direction("D")
            if rev > prev:
                self.select_direction("R")
            if rst > pr:
                self.reset_car()
            self.counters = (drv, rev, rst)
            return vs.steer, vs.throttle, vs.brake, vs.handbrake, vs.nitro, vs.head_yaw, vs.head_roll
        if vs is not None:
            self.counters = (vs.drive_count, vs.reverse_count, vs.reset_count)
        # keyboard fallback (smoothed so it behaves like an analog input)
        km = self.keys
        target = held(km["right"]) - held(km["left"])
        rate = 3.5 if target != 0 else 6.0
        self.kb_steer += (target - self.kb_steer) * min(1.0, rate * dt)
        gas, brk = held(km["gas"]), held(km["brake"])
        # arcade gearbox: hold brake when stopped -> reverse; gas when stopped in reverse -> drive
        # (split screen only: player 2 has no E / Q keys; one player keeps the original keys)
        car = self.car
        if self.n == 2 and car.speed < 1.0:
            if car.direction == "D" and brk and not gas:
                self.select_direction("R", quiet=True)
            elif car.direction == "R" and gas and not brk:
                self.select_direction("D", quiet=True)
        if self.n == 2 and car.direction == "R":
            gas, brk = brk, gas
        if self.n == 1:
            look_t = (held_keys["right arrow"] - held_keys["left arrow"]) * 40.0
            self.kb_look += (look_t - self.kb_look) * min(1.0, 6 * dt)
        return (self.kb_steer, gas, brk, bool(held(km["hb"])), bool(held(km["nitro"])), self.kb_look, 0.0)

    # -------------------------------------------------------------- update
    def update(self, dt, controls):
        car, tr = self.car, self.track
        steer, thr, brk, hb, nitro, head_yaw, head_roll = controls
        self.controls_now = controls
        idx, lat = tr.locate(car.pos)
        offroad = abs(lat) > tr.width / 2 + 1.4
        car.update(dt, steer, thr, brk, hb, nitro, offroad)
        self.ay = 0.9 * self.ay + 0.1 * (car.vx * car.yaw_rate)

        if self.lap_start is None and car.speed > 0.5:
            self.lap_start = self.game.t
        d = (idx - self.prev_idx + tr.N // 2) % tr.N - tr.N // 2   # signed samples moved (wraps at the line)
        self.progress += d
        self._laps(idx)
        self._drift(dt, offroad)
        self._apex(idx, head_yaw)
        if abs(lat) > 70:
            self.offroad_timer += dt
            if self.offroad_timer > 1.5:
                self.offroad_timer = 0.0
                self.reset_car()
        else:
            self.offroad_timer = 0.0

        self.visual.sync(car, dt, self.ay, self.game.cockpit and self.n == 1)
        if (abs(car.slip_angle_deg) > 14 and car.speed > 6) or (car.wheelspin > 0.25 and car.speed > 2):
            if np.random.rand() < 0.6:
                back = car.pos - car.forward * 1.4
                side = car.right * (0.95 if np.random.rand() < 0.5 else -0.95)
                self.game.smoke.emit(Vec3(back[0] + side[0], 0.3, back[1] + side[1]))
        self._camera(dt, head_yaw, head_roll)
        self._hud(steer, thr, brk, hb, dt)

    # ---------------------------------------------------------- game rules
    def _laps(self, idx):
        N, g = self.track.N, self.game
        if idx > 0.3 * N and idx < 0.5 * N:
            self.sector[0] = True
        if self.sector[0] and 0.6 * N < idx < 0.8 * N:
            self.sector[1] = True
        if self.prev_idx > 0.9 * N and idx < 0.1 * N:
            if all(self.sector) and self.lap_start is not None:
                lt = g.t - self.lap_start
                self.last_lap = lt
                if g.best_lap is None or lt < g.best_lap:
                    g.best_lap = lt
                    try:
                        GAME.laps_best_file.write_text(f"{lt:.3f}")
                    except Exception:
                        pass
                    self.hud.show(f"NEW BEST LAP {fmt_time(lt)}", rgb(0.3, 1, 0.3), 2.5)
                else:
                    self.hud.show(f"LAP {fmt_time(lt)}", rgb(1, 1, 1), 2.0)
                self.lap += 1
                g.lap_done(self)
            self.lap_start = g.t
            self.sector = [False, False]
            self.apex_hit.clear()
        self.prev_idx = idx

    def _drift(self, dt, offroad):
        car = self.car
        slip = abs(car.slip_angle_deg)
        drifting = slip > GAME.drift_min_slip_deg and car.speed > GAME.drift_min_speed and car.vx > 0
        if offroad and self.pending > 0:
            self.hud.show("DRIFT LOST - off track", rgb(1, 0.3, 0.3))
            self.pending, self.drift_time, self.apex_bonus = 0.0, 0.0, 0.0
            return
        if slip > 110 and self.pending > 0:
            self.hud.show("SPIN OUT", rgb(1, 0.3, 0.3))
            self.pending, self.drift_time, self.apex_bonus = 0.0, 0.0, 0.0
            return
        if drifting:
            self.drift_time += dt
            self.drift_grace = 0.0
            self.multiplier = min(1.0 + 0.5 * int(self.drift_time / 1.5) + self.apex_bonus, 8.0)
            self.pending += min(slip, 60) * car.speed * dt * 0.25 * self.multiplier
        elif self.pending > 0:
            self.drift_grace += dt
            if self.drift_grace > GAME.drift_end_grace_s:
                pts = int(self.pending)
                self.score += pts
                car.nitro_tank = min(1.0, car.nitro_tank + min(pts / 4000.0, 0.35))
                self.hud.show(f"DRIFT +{pts:,}", rgb(0.3, 1, 0.9))
                self.pending, self.drift_time, self.apex_bonus, self.multiplier = 0.0, 0.0, 0.0, 1.0

    def _apex(self, idx, head_yaw):
        """Gaze-assisted cornering: look at the upcoming apex to 'lock' it for a bonus.
        (Marker colours follow the single player; in split screen they stay yellow.)"""
        tr, car = self.track, self.car
        paint = self.n == 1
        gaze = math.degrees(car.heading) + float(np.clip(head_yaw * GAME.head_cam_yaw_gain, -GAME.head_cam_max_yaw, GAME.head_cam_max_yaw))
        self.locked_apex = None
        for k, (ai, pos, rad) in enumerate(tr.apexes):
            pillar, gem = tr.apex_entities[k]
            ahead = (ai - idx) % tr.N
            if k in self.apex_hit:
                if paint:
                    pillar.color = gem.color = rgb(0.2, 0.9, 0.3)
                continue
            col = rgb(1, 0.8, 0.1)
            if 0 < ahead * tr.ds < 90:
                d = pos - car.pos
                bearing = math.degrees(math.atan2(d[0], d[1]))
                if abs(angle_diff(bearing, gaze)) < GAME.gaze_lock_deg:
                    self.locked_apex = k
                    col = rgb(0.1, 0.9, 1.0)
            if np.linalg.norm(pos - car.pos) < GAME.apex_radius and (ahead < 6 or ahead > tr.N - 6):
                self.apex_hit.add(k)
                locked = self.locked_apex == k
                bonus = 500 if locked else 200
                self.score += bonus
                if self.pending > 0:
                    self.apex_bonus += 1.0 if locked else 0.5
                self.hud.show(("GAZE APEX! " if locked else "APEX ") + f"+{bonus}", rgb(0.1, 0.9, 1) if locked else rgb(1, 0.85, 0.2))
                col = rgb(0.2, 0.9, 0.3)
            if paint:
                pillar.color = gem.color = col

    # -------------------------------------------------------------- camera
    def _camera(self, dt, head_yaw, head_roll):
        car, cam, view = self.car, self.view.ent, self.view
        hdg = math.degrees(car.heading)
        head = float(np.clip(head_yaw * GAME.head_cam_yaw_gain, -GAME.head_cam_max_yaw, GAME.head_cam_max_yaw))
        if self.game.cockpit and self.n == 1:
            eye = car.pos + car.forward * 0.1 - car.right * 0.38
            cam.position = Vec3(eye[0], 1.25, eye[1])
            cam.rotation = Vec3(4, hdg + head, -head_roll * 0.6 + self.visual.body_pivot.rotation_z)
            return
        # chase cam follows a blend of heading and velocity (shows the drift angle), plus head offset
        vel_hdg = math.degrees(math.atan2(car.vel[0], car.vel[1])) if car.speed > 4 and car.vx > 0 else hdg
        base = hdg + angle_diff(vel_hdg, hdg) * 0.55
        target_yaw = base + head
        self.cam_yaw += angle_diff(target_yaw, self.cam_yaw) * min(1.0, 5.0 * dt)
        yr = math.radians(self.cam_yaw)
        d = np.array([math.sin(yr), math.cos(yr)])
        dist = 8.5 + car.speed * 0.04
        want = np.array([car.pos[0] - d[0] * dist, 3.3, car.pos[1] - d[1] * dist])
        if self.cam_pos is None:
            self.cam_pos = want
        self.cam_pos += (want - self.cam_pos) * min(1.0, 9.0 * dt)
        cam.position = Vec3(*self.cam_pos)
        look = car.pos + d * 6.0
        cam.look_at(Vec3(look[0], 1.0, look[1]))
        cam.rotation_z = -head_roll * 0.5
        target_fov = 72 + car.speed * 0.25 + (8 if car.nitro_active else 0)
        view.set_fov(view.fov + (min(target_fov, 100) - view.fov) * min(1.0, 3 * dt))

    # ----------------------------------------------------------------- HUD
    def _hud(self, steer, thr, brk, hb, dt):
        h, car, g = self.hud, self.car, self.game
        h.steer.set(steer)
        h.thr.set(thr)
        h.brk.set(brk)
        rf = car.rpm / CFG.car.redline_rpm
        h.rpm.set(rf, rgb(1, 0.15, 0.1) if rf > 0.9 else (rgb(1, 0.8, 0.1) if rf > 0.75 else rgb(0.2, 1, 0.3)))
        h.nitro.set(car.nitro_tank, rgb(0.6, 0.9, 1) if car.nitro_active else rgb(0.2, 0.6, 1))
        if not h.tick(dt):
            return
        cur = (g.t - self.lap_start) if self.lap_start is not None else 0.0
        h.score.text = f"SCORE {self.score:,}"
        h.drift.text = f"DRIFT {int(self.pending):,}  x{self.multiplier:.1f}" if self.pending > 0 else ""
        h.speed.text = f"{car.speed_kmh:3.0f}"
        h.kmh.text = "km/h"
        h.gear.text = car.gear_label
        vs = g.vision.get_state(self.idx) if g.vision else None
        gear_mode = "AUTO DRIVE" if car.direction == "D" else "AUTO REVERSE"
        lock = "  GAZE LOCK" if self.locked_apex is not None else ""
        h.hb.text = ("HANDBRAKE  " if hb else "") + ("NITRO" if car.nitro_active else "") + lock
        if self.n == 2:
            lap_no = min(self.lap + 1, g.race_laps)
            h.lap.text = f"LAP {lap_no}/{g.race_laps}   {fmt_time(cur)}\nBEST {fmt_time(g.best_lap)}"
            h.place.text = g.place_text(self)
            hands = f"hands {vs.hands}" if (vs is not None and vs.active) else ""
            h.mode.text = f"{g.mode.upper()} | {gear_mode}  {hands}"
            return
        h.lap.text = f"LAP {self.lap + 1}   {fmt_time(cur)}\nLAST {fmt_time(self.last_lap)}   BEST {fmt_time(g.best_lap)}"
        tm = car.telemetry()
        h.tel.text = (f"slip {tm['slip_deg']:+5.1f} deg  a_front {tm['alpha_f']:+5.1f}  a_rear {tm['alpha_r']:+5.1f}\n"
                      f"load F/R {tm['fz_front']/1000:4.1f}/{tm['fz_rear']/1000:4.1f} kN  spin {tm['wheelspin']:.2f}\n"
                      f"{g._fps:4.0f} FPS game")
        if vs is not None:
            vtxt = (f"VISION {vs.fps:4.1f} FPS  {vs.latency_ms:4.1f} ms  hands {vs.hands}  face {'Y' if vs.face else 'N'}"
                    if vs.active else "VISION offline")
        else:
            vtxt = "vision disabled"
        h.mode.text = f"{g.mode.upper()} CONTROL | {gear_mode}\n{vtxt}"
        # controls panel: light up what you are doing right now
        active = {"DRIVE" if car.direction == "D" else "REVERSE"}
        if abs(steer) > 0.15:
            active.add("STEER")
        if brk > 0.5:
            active.add("BRAKE")
        elif thr > 0.1:
            active.add("GAS")
        else:
            active.add("COAST")
        if hb:
            active.add("HANDBRAKE")
        if car.nitro_active:
            active.add("NITRO")
        seen = ""
        if g.mode == "vision" and vs is not None:
            names = {"neutral": "relaxed", "fist": "FIST", "palm": "OPEN", "thumb_up": "THUMB UP",
                     "thumb_down": "THUMB DOWN", "two_up": "2 FINGERS", "three": "3 FINGERS"}
            hands = "   ".join(f"{sd[0]}: {names.get(gg, gg)}" for sd, (gg, _) in sorted(vs.gestures.items()))
            seen = "I see:  " + (hands if hands else "no hands - show your hands")
        h.controls.update(g.mode, active, seen)


# ============================================================================
# Game
# ============================================================================
class Game(Entity):
    def __init__(self, vision=None, autotest: float | None = None, players: int = 1):
        super().__init__()
        self.vision = vision
        self.autotest = autotest
        self.n = 2 if players == 2 else 1
        if vision is not None:
            vision.players = self.n
        self.t = 0.0
        self.track = Track()
        self.smoke = Smoke(64)
        self.mode = "vision" if vision else "keyboard"
        self.cockpit = False
        self.show_pip = True
        self.best_lap = self._load_best()
        self.race_laps = 3
        self.winner = None
        self._fps = 60.0
        window.color = rgb(0.55, 0.75, 0.95)
        camera.clip_plane_far = 3000
        self.players = [Player(self, i, self.n) for i in range(self.n)]
        if vision is None:
            self.pip = None
        elif self.n == 1:
            self.pip = PiP(CFG.vision.pip_width, CFG.vision.pip_height, self.players[0].hud.R + 0.02)
        else:   # split screen: camera picture at the top centre, between both halves
            self.pip = PiP(CFG.vision.pip_width, CFG.vision.pip_height, 0.21, sw=0.42)
        if self.n == 1:
            help_txt = "I controls  K vision/keyboard  V camera  E/Q drive/reverse  P PiP  C calib head  O rotate cam  R reset  ESC quit"
        else:
            help_txt = ("P1 keys: W A S D, SPACE handbrake, L-SHIFT nitro, R reset   |   "
                        "P2 keys: arrows, R-CTRL handbrake, R-SHIFT nitro, BACKSPACE reset   |   K hands/keys  ESC quit")
            # thin divider between both halves
            Entity(parent=camera.ui, model="quad", scale=(0.006, 1.0), color=rgb(0, 0, 0, 0.9), z=0.05)
        Text(help_txt, parent=camera.ui, position=(0, -0.475), scale=0.7 if self.n == 1 else 0.6, origin=(0, 0),
             color=rgb(0.75, 0.75, 0.75))
        if self.n == 2:
            for p in self.players:
                p.hud.show(f"RACE {self.race_laps} LAPS - GO!", rgb(1, 1, 0.3), 3.0)

    # ---------------------------------------------------------------- misc
    def _load_best(self):
        try:
            return float(GAME.laps_best_file.read_text())
        except Exception:
            return None

    def lap_done(self, player: Player):
        if self.n == 2 and self.winner is None and player.lap >= self.race_laps:
            self.winner = player
            for p in self.players:
                p.hud.show(f"PLAYER {player.idx + 1} WINS!", PLAYER_COLORS[player.idx][0], 8.0)

    def place_text(self, player: Player) -> str:
        if self.winner is not None:
            return "WINNER" if player is self.winner else "2ND"
        other = self.players[1 - player.idx]
        return "1ST" if player.progress >= other.progress else "2ND"

    # -------------------------------------------------------------- input
    def input(self, key):
        p1 = self.players[0]
        if key == "k":
            if self.vision is None:
                p1.hud.show("vision engine not running", rgb(1, 0.4, 0.4))
            else:
                self.mode = "keyboard" if self.mode == "vision" else "vision"
                for p in self.players:
                    p.hud.show(f"{self.mode.upper()} CONTROL", rgb(0.4, 1, 0.4))
        elif key == "e":
            p1.select_direction("D")
        elif key == "q":
            p1.select_direction("R")
        elif key == "r":
            p1.reset_car()
        elif key == "backspace" and self.n == 2:
            self.players[1].reset_car()
        elif key == "v" and self.n == 1:
            self.cockpit = not self.cockpit
            p1.view.set_fov(88 if self.cockpit else 75)
        elif key == "i" and p1.hud.controls:
            p1.hud.controls.toggle()
        elif key == "p" and self.pip:
            self.show_pip = not self.show_pip
            self.pip.set_visible(self.show_pip)
        elif key == "c" and self.vision:
            self.vision.recalibrate_head()
            p1.hud.show("LOOK STRAIGHT - calibrating", rgb(1, 0.6, 1))
        elif key == "o" and self.vision:
            p1.hud.show(f"CAMERA {self.vision.cycle_rotation().upper()}", rgb(1, 0.6, 1))
        elif key == "h" and self.vision:
            self.vision.flip_head_yaw()
            p1.hud.show("HEAD YAW FLIPPED", rgb(1, 0.6, 1))
        elif key == "escape":
            self.quit()

    def quit(self):
        if self.vision:
            self.vision.stop()
        application.quit()

    def _pump_pip(self):
        if not (self.pip and self.vision):
            return
        vs = self.vision.get_state(0)
        fid, img = self.vision.get_pip()
        self.pip.update(fid, img)
        self.pip.msg.text = "" if vs.active else (vs.error[:60] or "starting camera...")

    def scripted_controls(self):
        t = self.t
        steer = 0.0 if t < 5.0 else (0.8 if t < 7.0 else -0.4)
        return steer, 1.0, 0.0, 5.2 < t < 5.7, t > 8.0, 25.0 * math.sin(t), 0.0

    # -------------------------------------------------------------- update
    def update(self):
        dt = min(getattr(time, "dt", 1 / 60), 0.05)
        if dt <= 0:
            return
        self.t += dt
        self._fps = 0.95 * self._fps + 0.05 / dt
        self._pump_pip()
        if self.autotest is not None and self.t > self.autotest:
            self._autotest_finish()
            return
        for p in self.players:
            if self.autotest is not None:
                p.read_controls(dt)
                controls = self.scripted_controls()
            else:
                controls = p.read_controls(dt)
            p.update(dt, controls)
        for pillar, gem in self.track.apex_entities:
            gem.rotation_y += 90 * dt
        self.smoke.update(dt)

    def _autotest_finish(self):
        from panda3d.core import Filename
        path = RESULTS_DIR / "screenshot.png"
        application.base.win.saveScreenshot(Filename.fromOsSpecific(str(path)))
        for p in self.players:
            tm = p.car.telemetry()
            print(f"[autotest] P{p.idx + 1} t={self.t:.1f}s fps={self._fps:.0f} speed={tm['speed_kmh']:.0f} km/h "
                  f"gear={tm['gear']} slip={tm['slip_deg']:+.1f} score={p.score} pending={p.pending:.0f} "
                  f"apexes={len(self.track.apexes)} track={self.track.length:.0f} m -> {path}")
        self.autotest = None
        self.quit()


# ============================================================================
# Start menu
# ============================================================================
class Menu(Entity):
    """Choose 1 player or 2 players (split screen) with the keys 1 / 2."""

    def __init__(self, start):
        super().__init__(parent=camera.ui)
        self.start = start
        Entity(parent=self, model="quad", scale=(4, 2), color=rgb(0.05, 0.07, 0.12, 1), z=0.1)
        Text("INVISIBLE COCKPIT", parent=self, y=0.27, origin=(0, 0), scale=3.2, color=rgb(1, 0.85, 0.2))
        Text("hand gesture driving", parent=self, y=0.19, origin=(0, 0), scale=1.3, color=rgb(0.7, 0.8, 1))
        Text("Press  1   =   ONE PLAYER", parent=self, y=0.04, origin=(0, 0), scale=2.0, color=rgb(1, 1, 1))
        Text("Press  2   =   TWO PLAYERS  (split screen)", parent=self, y=-0.06, origin=(0, 0), scale=2.0, color=rgb(1, 1, 1))
        Text("Two players: stand side by side in front of the camera.\n"
             "Left half of the camera picture = PLAYER 1 (red car),  right half = PLAYER 2 (blue car).",
             parent=self, y=-0.22, origin=(0, 0), scale=1.0, color=rgb(0.8, 0.8, 0.8))
        Text("ESC = quit", parent=self, y=-0.4, origin=(0, 0), scale=0.9, color=rgb(0.6, 0.6, 0.6))

    def input(self, key):
        if key in ("1", "2", "keypad 1", "keypad 2"):
            n = 2 if key.endswith("2") else 1
            start = self.start
            destroy(self)
            start(n)
        elif key == "escape":
            application.quit()


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-vision", action="store_true", help="keyboard only")
    ap.add_argument("--camera", default=CFG.camera.index,
                    help="'auto' (default), an index, or droidcam:<phone-ip> / stream URL")
    ap.add_argument("--players", type=int, default=0, choices=(0, 1, 2),
                    help="1 or 2 (split screen); 0 = choose in the start menu")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--autotest", type=float, default=None, help="scripted run for N seconds, screenshot, exit")
    args = ap.parse_args()

    # NB (Windows): torch's DLLs must be loaded BEFORE Panda3D creates the window,
    # otherwise c10.dll fails to initialise (WinError 1114). So import + start vision first.
    vision = None
    if not args.no_vision:
        from vision_engine import VisionEngine
        vision = VisionEngine(camera_index=args.camera)
        vision.start()
    app = Ursina(title=GAME.window_title, borderless=False, fullscreen=args.fullscreen or GAME.fullscreen,
                 development_mode=False, vsync=True)
    holder = {}

    def start(n):
        holder["game"] = Game(vision=vision, autotest=args.autotest, players=n)

    if args.players or args.autotest is not None:
        start(args.players or 1)
    else:
        holder["menu"] = Menu(start)
    try:
        app.run()
    finally:
        if vision:
            vision.stop()


if __name__ == "__main__":
    main()
