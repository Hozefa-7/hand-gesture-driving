"""
practice_controls.py - Slow, step-by-step practice for the hand controls.

  python practice_controls.py                 # uses the same camera as the game
  python practice_controls.py --camera droidcam:192.168.1.38:4747

Every step shows ONE short instruction in simple English, waits 4 seconds so you can
read it, then waits until you do the gesture and HOLD it. Nothing is timed against you:
take as long as you need (after 40 s a step is skipped automatically).

Keys:  SPACE = skip this step   R = repeat this step   Q / ESC = quit

What it saves (so the controls can be tuned to YOUR hands afterwards):
  data/practice_<time>.csv           every hand frame, labelled with the gesture you were asked for
                                     (same columns as data/gestures.csv -> can be used for training)
  results/practice_report_<time>.json  which steps worked, how long each took, what was seen instead
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from config import CFG, DATA_DIR, RESULTS_DIR

READ_S = 4.0          # time to read each instruction before checking starts
SUCCESS_S = 2.5       # how long "GOOD JOB" stays on screen
TIMEOUT_S = 40.0      # a step is skipped after this long
TIP_AFTER_S = 10.0    # show the extra tip after this long
LOG_AFTER_S = 1.0     # frames logged as training data only after you had time to react

W, H = 1280, 720
GREEN, RED, YELLOW, WHITE, GREY, BLUE = (80, 220, 80), (70, 70, 240), (60, 220, 255), (255, 255, 255), (150, 150, 150), (255, 170, 60)

NAMES = {  # how gestures are shown to the user
    "neutral": "relaxed", "fist": "FIST", "palm": "OPEN", "thumb_up": "THUMB UP",
    "thumb_down": "THUMB DOWN", "two_up": "2 FINGERS", "three": "3 FINGERS",
}


@dataclass
class Step:
    title: str
    lines: list[str]                     # the instruction, short simple sentences
    check: Callable                      # (state, ctx) -> bool
    hold: float = 2.0                    # seconds the gesture must be held
    tip: str = ""                        # extra help shown when it takes long
    label: dict = field(default_factory=dict)   # side -> gesture class to log as training data ('*' = both)
    group: str = ""
    timeout: float = TIMEOUT_S


def gest(st, side):
    return st.gestures.get(side, ("none", 0.0))[0]


def all_hands(st, cls, n=2):
    return st.hands == n and all(g == cls for g, _ in st.gestures.values())


def coasting(st) -> bool:
    """Both hands visible and relaxed: no gas, no brake, no finger sign."""
    return st.hands == 2 and st.throttle < 0.2 and st.brake < 0.2 and all_hands(st, "neutral")


def build_steps() -> list[Step]:
    both = lambda c: {"Left": c, "Right": c}
    return [
        Step("Hello!", ["Sit so the camera sees your face", "and your chest.",
                        "Hold BOTH hands up in front of you."],
             lambda s, c: s.hands == 2, 2.0, "Move back a little. Both hands must be in the picture.", group="setup",
             timeout=1e9),

        # ---------------- steering, two hands ----------------
        Step("Steering wheel", ["Hold an invisible steering wheel", "with BOTH hands.",
                                "Keep the wheel STRAIGHT."],
             lambda s, c: s.hands == 2 and abs(s.steer) < 0.15, 2.0,
             "Keep both hands at the same height.", group="steer 2 hands"),
        Step("Turn LEFT", ["Turn the wheel to the LEFT.", "Your left hand goes DOWN.", "Your right hand goes UP."],
             lambda s, c: s.hands == 2 and s.steer < -0.5, 1.5,
             "Turn more. Like a big turn in a real car.", group="steer 2 hands"),
        Step("Turn RIGHT", ["Turn the wheel to the RIGHT.", "Your right hand goes DOWN.", "Your left hand goes UP."],
             lambda s, c: s.hands == 2 and s.steer > 0.5, 1.5,
             "Turn more. Like a big turn in a real car.", group="steer 2 hands"),
        Step("Straight again", ["Bring the wheel back to STRAIGHT."],
             lambda s, c: s.hands == 2 and abs(s.steer) < 0.15, 1.5, "Both hands at the same height.",
             group="steer 2 hands"),

        # ---------------- left / right hand + one-hand steering ----------------
        Step("Only RIGHT hand", ["Put your LEFT hand down.", "Keep only your RIGHT hand up."],
             lambda s, c: s.hands == 1 and "Right" in s.gestures, 2.0,
             "Hide your left hand below the camera.", group="left / right"),
        Step("Right hand: turn LEFT", ["With your RIGHT hand only:", "tilt your hand to the LEFT."],
             lambda s, c: s.hands == 1 and s.steer < -0.5, 1.5,
             "Tilt it like turning a door knob.", group="steer 1 hand"),
        Step("Right hand: turn RIGHT", ["Now tilt your RIGHT hand", "to the RIGHT."],
             lambda s, c: s.hands == 1 and s.steer > 0.5, 1.5,
             "Tilt it like turning a door knob.", group="steer 1 hand"),
        Step("Only LEFT hand", ["Now swap:", "put your RIGHT hand down.", "Keep only your LEFT hand up."],
             lambda s, c: s.hands == 1 and "Left" in s.gestures, 2.0,
             "Hide your right hand below the camera.", group="left / right"),
        Step("Left hand: turn LEFT", ["With your LEFT hand only:", "tilt your hand to the LEFT."],
             lambda s, c: s.hands == 1 and s.steer < -0.5, 1.5,
             "Tilt it like turning a door knob.", group="steer 1 hand"),
        Step("Left hand: turn RIGHT", ["Now tilt your LEFT hand", "to the RIGHT."],
             lambda s, c: s.hands == 1 and s.steer > 0.5, 1.5,
             "Tilt it like turning a door knob.", group="steer 1 hand"),

        # ---------------- pedals ----------------
        Step("GAS (go faster)", ["Both hands up again.", "Close BOTH hands into a tight FIST.",
                                 "Put your thumb OVER your fingers."],
             lambda s, c: s.hands == 2 and s.throttle > 0.7, 2.0,
             "Squeeze tight. Do not let the thumb stick out.", both("fist"), group="pedals"),
        Step("BRAKE (stop)", ["Open BOTH hands fully.", "Show your palms FLAT to the camera,", "like a STOP sign."],
             lambda s, c: s.hands == 2 and s.brake > 0.7, 2.0,
             "Palms flat to the camera, like pushing a wall.", both("palm"), group="pedals"),
        Step("COAST (no gas)", ["Open your hands,", "but turn them to the SIDE.", "Little fingers point to the floor."],
             lambda s, c: coasting(s), 2.0,
             "Like a karate chop. Your palms do not face the camera.", both("neutral"),
             group="pedals"),
        Step("GAS with one hand", ["Put your LEFT hand down.", "Make a FIST with your RIGHT hand."],
             lambda s, c: s.hands == 1 and s.throttle > 0.7, 2.0,
             "Squeeze tight, thumb over the fingers.", {"Right": "fist"}, group="pedals"),

        # ---------------- gearbox ----------------
        Step("DRIVE gear", ["Both hands up.", "Show THUMBS UP with BOTH hands.", "This puts the car in DRIVE."],
             lambda s, c: s.drive_count > c["drive0"] or all_hands(s, "thumb_up"), 0.0,
             "Make a fist, then push the thumb straight UP.", both("thumb_up"), group="gears"),
        Step("REVERSE gear", ["Show THUMBS DOWN with BOTH hands.", "This puts the car in REVERSE."],
             lambda s, c: s.reverse_count > c["reverse0"] or all_hands(s, "thumb_down"), 0.0,
             "Make a fist, then point the thumb straight DOWN.", both("thumb_down"), group="gears"),
        Step("DRIVE again", ["Back to DRIVE:", "THUMBS UP with BOTH hands."],
             lambda s, c: s.drive_count > c["drive0"] or all_hands(s, "thumb_up"), 0.0,
             "Thumb straight UP, other fingers closed.", both("thumb_up"), group="gears"),

        # ---------------- extras ----------------
        Step("HANDBRAKE", ["Show 2 FINGERS (peace sign)", "with ONE hand.", "This is the handbrake."],
             lambda s, c: s.handbrake, 1.5,
             "Index and middle finger up. Others closed.", group="extras"),
        Step("NITRO", ["Show 3 FINGERS", "with ONE hand.", "This is the nitro boost."],
             lambda s, c: s.nitro, 1.5,
             "Index, middle and ring finger up. Pinky and thumb closed.", group="extras"),
    ]


DRILL = [  # (title, lines, check, label)
    ("GAS", ["Make 2 FISTS"], lambda s, c: s.throttle > 0.7, {"Left": "fist", "Right": "fist"}),
    ("BRAKE", ["Palms FLAT to the camera"], lambda s, c: s.brake > 0.7, {"Left": "palm", "Right": "palm"}),
    ("COAST", ["Hands open, turned to the SIDE"], lambda s, c: coasting(s),
     {"Left": "neutral", "Right": "neutral"}),
    ("TURN LEFT", ["Turn the wheel LEFT"], lambda s, c: s.hands == 2 and s.steer < -0.5, {}),
    ("TURN RIGHT", ["Turn the wheel RIGHT"], lambda s, c: s.hands == 2 and s.steer > 0.5, {}),
    ("HANDBRAKE", ["Show 2 FINGERS"], lambda s, c: s.handbrake, {}),
    ("NITRO", ["Show 3 FINGERS"], lambda s, c: s.nitro, {}),
]


def build_drill(rounds: int, rng: random.Random) -> list[Step]:
    out, last = [], None
    for i in range(rounds):
        choice = rng.choice([d for d in DRILL if d[0] != last])
        last = choice[0]
        out.append(Step(f"Quick test {i + 1} of {rounds}: {choice[0]}", choice[1], choice[2], 1.0,
                        "", choice[3], group="quick test"))
    return out


# ============================================================================
def put(img, text, org, scale=1.0, col=WHITE, th=2, center=False):
    if center:
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
        org = (org[0] - tw // 2, org[1])
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


class Trainer:
    def __init__(self, engine, steps: list[Step], csv_path=None, clock=time.monotonic):
        self.eng, self.steps, self.clock = engine, steps, clock
        self.i = 0
        self.results: list[dict] = []
        self.csv_path = csv_path
        self._csv = None
        if csv_path:
            f = open(csv_path, "w", newline="")
            self._csv = (f, csv.writer(f))
            self._csv[1].writerow(["take_id", "label", "frame", "handedness", "source", "has_z"] +
                                  [f"{a}{k}" for k in range(21) for a in "xyz"])
        self.done = False
        self._start_step()

    # ------------------------------------------------------------ flow
    def _start_step(self):
        self.t0 = self.clock()
        self.phase = "read"           # read -> do -> good / skip
        self.hold_since = None
        self.phase_t = self.t0
        self.seen = Counter()
        self.frames_logged = 0
        self.last_frame = -1
        st = self.eng.get_state()
        self.ctx = {"drive0": st.drive_count, "reverse0": st.reverse_count}

    def _finish(self, ok: bool, reason: str):
        s = self.steps[self.i]
        self.results.append({"step": s.title, "group": s.group, "ok": ok, "reason": reason,
                             "time_s": round(self.clock() - self.phase_t, 1),
                             "seen": dict(self.seen.most_common(4))})
        self.phase, self.phase_t = ("good" if ok else "skip"), self.clock()

    def key(self, k: int):
        if k in (ord("q"), 27):
            self.done = True
        elif k == ord(" ") and self.phase in ("read", "do"):
            self._finish(False, "skipped by you")
        elif k == ord("r"):
            if self.phase in ("good", "skip") and self.results:
                self.results.pop()
            self._start_step()

    def tick(self):
        if self.done:
            return
        now = self.clock()
        st = self.eng.get_state()
        if self.i >= len(self.steps):
            return
        step = self.steps[self.i]
        if self.phase == "read":
            if now - self.phase_t >= READ_S:
                self.phase, self.phase_t, self.ctx = "do", now, {"drive0": st.drive_count, "reverse0": st.reverse_count}
        elif self.phase == "do":
            if st.frame_id != self.last_frame:
                self.last_frame = st.frame_id
                self.seen[self._describe(st)] += 1
                if now - self.phase_t >= LOG_AFTER_S:
                    self._log(st, step)
            if step.check(st, self.ctx):
                self.hold_since = self.hold_since or now
                if now - self.hold_since >= step.hold:
                    self._finish(True, "done")
            else:
                self.hold_since = None
            if self.phase == "do" and now - self.phase_t > step.timeout:
                self._finish(False, "time ran out")
        elif now - self.phase_t >= SUCCESS_S:
            self.i += 1
            if self.i < len(self.steps):
                self._start_step()

    @staticmethod
    def _describe(st) -> str:
        if st.hands == 0:
            return "no hands"
        return " + ".join(f"{s[0]}:{NAMES.get(g, g)}" for s, (g, _) in sorted(st.gestures.items()))

    def _log(self, st, step):
        if not self._csv or not step.label:
            return
        for side, lm in st.landmarks.items():
            lab = step.label.get(side)
            if lab is None:
                continue
            self._csv[1].writerow([f"practice_{self.i:02d}_{side}", lab, self.frames_logged, side, "practice", 1] +
                                  [f"{v:.5f}" for v in np.asarray(lm).reshape(-1)])
        self.frames_logged += 1

    def close(self):
        if self._csv:
            self._csv[0].close()

    # ------------------------------------------------------------ drawing
    def render(self, pip) -> np.ndarray:
        img = np.full((H, W, 3), 30, np.uint8)
        if self.i >= len(self.steps):
            return self._render_summary(img)
        if pip is not None:
            cam = cv2.resize(pip, (640, 480))
            img[120:600, 20:660] = cam
        else:
            put(img, "Starting camera...", (340, 360), 1.0, YELLOW, center=True)
        st = self.eng.get_state()
        x = 690
        if st.error:
            put(img, "Camera problem:", (x, 200), 1.0, RED)
            put(img, st.error[:45], (x, 250), 0.6, WHITE, 1)
            return img
        if self.i >= len(self.steps):
            return self._render_summary(img)
        step = self.steps[self.i]
        put(img, f"Step {self.i + 1} of {len(self.steps)}", (20, 50), 0.9, GREY)
        put(img, step.title, (20, 100), 1.4, YELLOW, 3)
        y = 180
        for line in step.lines:
            put(img, line, (x, y), 1.0, WHITE, 2)
            y += 50
        now = self.clock()
        if self.phase == "read":
            left = READ_S - (now - self.phase_t)
            put(img, f"Read slowly...  start in {int(left) + 1}", (x, y + 40), 0.9, BLUE)
        elif self.phase == "do":
            put(img, "Do it now and HOLD it.", (x, y + 40), 0.9, BLUE)
            held = (now - self.hold_since) if self.hold_since else 0.0
            frac = 1.0 if step.hold == 0 and self.hold_since else (min(held / step.hold, 1.0) if step.hold else 0.0)
            cv2.rectangle(img, (x, y + 70), (x + 540, y + 110), (70, 70, 70), -1)
            cv2.rectangle(img, (x, y + 70), (x + int(540 * frac), y + 110), GREEN, -1)
            put(img, "HOLD" if step.hold else "", (x + 230, y + 100), 0.8, WHITE)
            if now - self.phase_t > TIP_AFTER_S and step.tip:
                put(img, "Tip:", (x, y + 170), 0.8, YELLOW)
                for k, part in enumerate(_wrap(step.tip, 38)):
                    put(img, part, (x, y + 210 + 35 * k), 0.75, YELLOW)
        elif self.phase == "good":
            put(img, "GOOD JOB!", (x + 270, y + 90), 2.0, GREEN, 4, center=True)
        else:
            put(img, "That was hard.", (x, y + 60), 1.0, RED)
            put(img, "No problem, we move on.", (x, y + 105), 1.0, RED)
        # what the computer sees right now (big, under the camera)
        put(img, "I see:  " + self._describe(st), (20, 650), 0.9, GREEN if self.hold_since else WHITE)
        bar = f"wheel {st.steer:+.1f}   gas {st.throttle:.1f}   brake {st.brake:.1f}"
        put(img, bar, (20, 695), 0.7, GREY, 1)
        put(img, "SPACE skip   R repeat   Q quit", (x, 695), 0.7, GREY, 1)
        return img

    def _render_summary(self, img):
        ok = sum(r["ok"] for r in self.results)
        put(img, "All done! Well done.", (W // 2, 60), 1.5, GREEN, 3, center=True)
        put(img, f"{ok} of {len(self.results)} steps worked.", (W // 2, 110), 1.0, WHITE, 2, center=True)
        for k, r in enumerate(self.results[:40]):
            col = GREEN if r["ok"] else RED
            mark = "OK" if r["ok"] else "MISS"
            cx, cy = 40 + 620 * (k // 20), 160 + 25 * (k % 20)
            put(img, mark, (cx, cy), 0.6, col, 1)
            put(img, r["step"][:38], (cx + 70, cy), 0.6, col, 1)
            put(img, f"{r['time_s']:.0f} s", (cx + 500, cy), 0.6, col, 1)
        put(img, "Press Q to close.", (W // 2, 705), 0.8, GREY, 1, center=True)
        return img


def _wrap(text, n):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur] if cur else lines


def save_report(results, path):
    groups: dict[str, list] = {}
    for r in results:
        groups.setdefault(r["group"], []).append(r)
    summary = {g: f"{sum(x['ok'] for x in rs)}/{len(rs)}" for g, rs in groups.items()}
    path.write_text(json.dumps({"summary": summary, "steps": results}, indent=2))
    return summary


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default=CFG.camera.index, help="'auto', an index, or droidcam:<phone-ip>:<port>")
    ap.add_argument("--drill", type=int, default=10, help="number of quick-test rounds at the end")
    ap.add_argument("--only", default="", help="practise only steps whose group contains this word, e.g. pedals")
    args = ap.parse_args()

    from vision_engine import VisionEngine
    CFG.vision.pip_width, CFG.vision.pip_height = 640, 480
    eng = VisionEngine(camera_index=args.camera)
    eng.start()

    steps = build_steps() + build_drill(args.drill, random.Random())
    if args.only:
        steps = [s for s in steps if args.only.lower() in s.group.lower() or s.group == "setup"]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = DATA_DIR / f"practice_{stamp}.csv"
    report_path = RESULTS_DIR / f"practice_report_{stamp}.json"
    tr = Trainer(eng, steps, csv_path)
    win = "Practice the controls"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, W, H)
    try:
        while not tr.done:
            tr.tick()
            _, pip = eng.get_pip()
            cv2.imshow(win, tr.render(pip))
            tr.key(cv2.waitKey(15) & 0xFF)
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        tr.close()
        eng.stop()
        eng.join(timeout=3)
        cv2.destroyAllWindows()
    summary = save_report(tr.results, report_path)
    print("\n=== practice result ===")
    for r in tr.results:
        print(f"  {'OK  ' if r['ok'] else 'MISS'}  {r['step']:40s} {r['time_s']:5.1f}s  seen: {r['seen']}")
    print("by group:", summary)
    print("report :", report_path)
    print("data   :", csv_path)


if __name__ == "__main__":
    main()
