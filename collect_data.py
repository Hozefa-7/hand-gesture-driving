"""
collect_data.py - Interactive webcam recorder for labelled 3-D hand-landmark
sequences  ->  data/gestures.csv  (same schema as datasets.py).

Fast path (≈100 s):  press  A  -> guided auto-session: every class is prompted
twice (2.5 s get-ready + 6 s recording). Use BOTH hands, tilt them as if
steering, move closer / further - variety is what makes the model robust.

Keys
  A          start / stop guided auto-session
  0-5        select class manually        SPACE  start / stop manual recording
  D          delete the last take          Q/ESC  quit (data is saved continuously)
"""
from __future__ import annotations

import argparse
import time
from collections import Counter

import cv2
import numpy as np

from config import CFG, GESTURE_CLASSES, GESTURE_CSV
from datasets import LandmarkWriter, load_takes
from gesture_model import rule_based_gesture
from mp_utils import AutoOrienter, create_hand_landmarker, draw_hand, open_camera, parse_hands, to_mp_image

HINTS = {
    "neutral": "hold an air steering wheel, turn it, pinch thumb+index on/off",
    "fist": "CLOSED FIST - all fingers folded, thumb over them",
    "two_up": "PEACE SIGN - index + middle finger UP, others folded",
    "three": "3 FINGERS UP - index+middle+ring up, pinky+thumb folded",
    "thumb_down": "THUMB DOWN - thumb points to the FLOOR, fingers folded",
    "palm": "OPEN HAND - all 5 fingers spread, palm to camera",
}

# which fingers are raised in each reference icon: (thumb, index, middle, ring, pinky)
_ICON = {"fist": (0, 0, 0, 0, 0), "two_up": (0, 1, 1, 0, 0), "three": (0, 1, 1, 1, 0),
         "palm": (1, 1, 1, 1, 1), "thumb_down": (0, 0, 0, 0, 0)}


def draw_gesture_icon(img, cls: str, x0: int, y0: int, S: int = 150):
    """Simple reference drawing of the requested gesture ('LIKE THIS')."""
    cv2.rectangle(img, (x0, y0), (x0 + S, y0 + S + 22), (25, 25, 25), -1)
    cv2.rectangle(img, (x0, y0), (x0 + S, y0 + S + 22), (0, 200, 255), 2)
    cv2.putText(img, "LIKE THIS:", (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
    skin, th = (150, 190, 235), max(S // 11, 6)
    P = lambda fx, fy: (int(x0 + fx * S), int(y0 + 22 + fy * S))
    if cls == "neutral":
        cv2.circle(img, P(0.5, 0.5), int(0.36 * S), (200, 200, 200), 3)
        cv2.circle(img, P(0.14, 0.5), th, skin, -1)
        cv2.circle(img, P(0.86, 0.5), th, skin, -1)
        cv2.putText(img, "steer + pinch", P(0.12, 0.97), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return
    down = cls == "thumb_down"
    top, bot = (0.30, 0.62) if down else (0.50, 0.85)
    cv2.rectangle(img, P(0.27, top), P(0.73, bot), skin, -1)                      # palm
    raised = _ICON[cls]
    for k, fx in enumerate((0.32, 0.44, 0.56, 0.68)):                             # 4 fingers
        end = top - 0.40 if raised[k + 1] else top - 0.07
        cv2.line(img, P(fx, top), P(fx, end), skin, th)
    if down:                                                                      # thumb to the floor
        cv2.line(img, P(0.34, bot), P(0.34, 0.97), skin, th)
        cv2.arrowedLine(img, P(0.78, 0.55), P(0.78, 0.95), (0, 0, 255), 3, tipLength=0.3)
    elif raised[0]:
        cv2.line(img, P(0.27, 0.72), P(0.06, 0.50), skin, th)                     # thumb out
    else:
        cv2.line(img, P(0.27, 0.70), P(0.45, 0.62), (120, 160, 210), th)          # thumb folded
READY_S, RECORD_S, ROUNDS = 2.5, 6.0, 2
MIN_TAKE_FRAMES = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default=CFG.camera.index,
                    help="'auto' (default), an index, or droidcam:<phone-ip> / stream URL")
    ap.add_argument("--out", default=str(GESTURE_CSV))
    ap.add_argument("--auto-start", action="store_true",
                    help="hands-free: start the guided session by itself and close when done")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--classes", nargs="+", default=GESTURE_CLASSES, choices=GESTURE_CLASSES,
                    help="record only these gestures (e.g. to redo some)")
    ap.add_argument("--intro", type=float, default=15.0, help="seconds before the first prompt (auto-start)")
    ap.add_argument("--ready", type=float, default=5.0, help="seconds to get ready for each prompt")
    ap.add_argument("--record", type=float, default=8.0, help="seconds recorded per prompt")
    args = ap.parse_args()
    global READY_S, RECORD_S
    READY_S, RECORD_S = args.ready, args.record

    # existing counts for feedback
    counts = Counter()
    try:
        for t in load_takes([args.out]):
            counts[t["label"]] += len(t["frames"])
    except Exception:
        pass

    writer = LandmarkWriter(args.out, append=True)
    session = time.strftime("%Y%m%d_%H%M%S")
    try:
        cap = open_camera(args.camera, CFG.camera.width, CFG.camera.height, CFG.camera.fps)
    except RuntimeError as e:
        raise SystemExit(f"[collect] {e}")
    lmk, delegate = create_hand_landmarker(True, 2, try_gpu=CFG.vision.try_gpu_delegate)
    orienter = AutoOrienter(CFG.camera.rotation)
    print(f"[collect] HandLandmarker delegate: {delegate}; writing to {args.out}")

    WIN = "Invisible Cockpit - Gesture Data Collection"
    on_top = False
    cls_idx = 0
    recording = False
    buffers: dict[str, list] = {}
    take_no = 0
    last_takes: list[tuple[str, int]] = []   # (label, n_frames) for undo feedback
    auto = None                               # (schedule list, start time)
    last_ts = 0
    t_prev = time.perf_counter()
    fps = 0.0
    last_announced = None
    if args.auto_start:
        sched = [GESTURE_CLASSES.index(c) for _ in range(args.rounds) for c in args.classes]
        auto = (sched, time.perf_counter() + args.intro)
        total_s = args.intro + len(sched) * (READY_S + RECORD_S)
        print(f"[collect] hands-free session: {len(sched)} prompts, ~{total_s:.0f}s", flush=True)

    def flush(label: str):
        nonlocal take_no
        for side, frames in buffers.items():
            if len(frames) >= MIN_TAKE_FRAMES:
                take_no += 1
                tid = f"{session}_{take_no:04d}_{side}"
                writer.write_take(tid, label, np.stack(frames), side, "webcam", has_z=True)
                counts[label] += len(frames)
                last_takes.append((label, len(frames)))
        writer.f.flush()
        buffers.clear()

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        if max(frame.shape[:2]) > CFG.camera.width:   # phone streams are 1280x720 -> 640 px
            s = CFG.camera.width / max(frame.shape[:2])
            frame = cv2.resize(frame, (int(frame.shape[1] * s), int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
        orienter.update(frame, time.perf_counter())   # keeps the image upright if the phone is rotated
        frame = cv2.flip(orienter.apply(frame), 1)
        ts = max(int(time.perf_counter() * 1000), last_ts + 1)
        last_ts = ts
        res = lmk.detect_for_video(to_mp_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
        hands = parse_hands(res)

        # ---- auto-session state machine ----
        phase, remaining = None, 0.0
        if auto is not None:
            sched, t0 = auto
            el = time.perf_counter() - t0
            slot = int(el // (READY_S + RECORD_S))
            if el < 0:
                phase, remaining = "intro", -el
            elif slot >= len(sched):
                if recording:
                    flush(GESTURE_CLASSES[cls_idx])
                recording, auto = False, None
                print(f"[collect] auto-session complete: {dict(counts)}", flush=True)
                if args.auto_start:
                    break
            else:
                cls_idx = sched[slot]
                within = el - slot * (READY_S + RECORD_S)
                phase = "ready" if within < READY_S else "record"
                remaining = (READY_S - within) if phase == "ready" else (READY_S + RECORD_S - within)
                if phase == "record" and not recording:
                    recording = True
                elif phase == "ready" and recording:
                    flush(GESTURE_CLASSES[sched[slot - 1]])
                    recording = False

        if recording:
            for h in hands:
                buffers.setdefault(h["label"], []).append(h["lm"])

        # ---- drawing ----
        vis = frame.copy()
        target = GESTURE_CLASSES[cls_idx]
        for h in hands:
            col = (0, 0, 255) if recording else (0, 255, 180)
            pts = draw_hand(vis, h["lm"], col)
            # live feedback: what a simple finger-count rule sees (green = matches the prompt)
            seen, _ = rule_based_gesture(h["lm"], h["label"])
            good = seen == target or target == "neutral"
            txt = f"{h['label']}: {seen}" + (" OK" if seen == target else "")
            cv2.putText(vis, txt, (pts[0][0] - 40, pts[0][1] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 220, 0) if good else (0, 220, 255), 2, cv2.LINE_AA)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        H, W = vis.shape[:2]
        cv2.rectangle(vis, (0, 0), (W, 70), (20, 20, 20), -1)
        label = GESTURE_CLASSES[cls_idx]
        cv2.putText(vis, f"[{cls_idx}] {label.upper()}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(vis, HINTS[label], (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 220, 255), 1)
        if recording:
            cv2.circle(vis, (W - 25, 25), 10, (0, 0, 255), -1)
            cv2.putText(vis, "REC", (W - 80, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if phase in ("ready", "record"):
            total = READY_S if phase == "ready" else RECORD_S
            frac = 1 - remaining / total
            cv2.rectangle(vis, (0, 70), (int(W * frac), 78), (0, 200, 255) if phase == "ready" else (0, 0, 255), -1)

        def big(text, y, colour, scale=1.0, thick=2):
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            x = max((W - tw) // 2, 4)
            cv2.rectangle(vis, (x - 8, y - th - 10), (x + tw + 8, y + 10), (0, 0, 0), -1)
            cv2.putText(vis, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)

        if phase == "intro":
            big(f"STARTING IN {remaining:.0f}s", H // 2 - 30, (0, 200, 255), 1.2, 3)
            big("show your FACE + BOTH HANDS to the camera", H // 2 + 20, (255, 255, 255), 0.6, 1)
        elif phase == "ready":
            big(f"NEXT: {label.upper()}  ({remaining:.1f}s)", H // 2 - 30, (0, 200, 255), 1.1, 3)
            big(HINTS[label], H // 2 + 20, (255, 255, 255), 0.55, 1)
            draw_gesture_icon(vis, label, W - 160, 85)
        elif phase == "record":
            big(f"DO IT NOW: {label.upper()}", H // 2 - 30, (0, 0, 255), 1.1, 3)
            big(HINTS[label], H // 2 + 20, (255, 255, 255), 0.55, 1)
            big("both hands - keep moving & tilting them slowly", H // 2 + 55, (200, 200, 200), 0.5, 1)
            draw_gesture_icon(vis, label, W - 160, 85)
            if not hands:
                big("I CAN'T SEE YOUR HANDS!", H // 2 + 95, (0, 0, 255), 0.8, 2)
        if phase in ("ready", "record") and (label, phase) != last_announced:
            last_announced = (label, phase)
            print(f"[collect] {'GET READY for' if phase == 'ready' else 'RECORDING'} {label}", flush=True)
        y = 100
        for i, c in enumerate(GESTURE_CLASSES):
            cv2.putText(vis, f"{i} {c:<10s} {counts[c]:5d} fr", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255) if i == cls_idx else (220, 220, 220), 1)
            y += 20
        cv2.putText(vis, f"{fps:4.1f} FPS [{orienter.label}] | A auto SPACE rec 0-5 class O rotate D undo Q quit", (10, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(WIN, cv2.resize(vis, (int(W * 1.5), int(H * 1.5))))   # bigger window, easier to read
        if not on_top:   # bring the window in front of everything once
            cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
            on_top = True

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("o"):
            print("[collect]", orienter.cycle())
        if key == ord("a"):
            if auto is None:
                sched = [i for _ in range(ROUNDS) for i in range(len(GESTURE_CLASSES))]
                auto = (sched, time.perf_counter())
                buffers.clear()
                recording = False
                print(f"[collect] auto-session: {len(sched)} prompts, ~{len(sched) * (READY_S + RECORD_S):.0f}s")
            else:
                auto, recording = None, False
                buffers.clear()
        elif auto is None and ord("0") <= key < ord("0") + len(GESTURE_CLASSES):
            cls_idx = key - ord("0")
        elif auto is None and key == ord(" "):
            if recording:
                flush(GESTURE_CLASSES[cls_idx])
            recording = not recording
        elif key == ord("d") and last_takes:
            # Undo: rewrite the CSV without the newest take(s) of this session
            writer.close()
            takes = load_takes([args.out])
            ours = [t for t in takes if t["take_id"].split(":", 1)[1].startswith(session)]
            if ours:
                victim = max(ours, key=lambda t: t["take_id"])
                keep = [t for t in takes if t["take_id"] != victim["take_id"]]
                w2 = LandmarkWriter(args.out)
                for t in keep:
                    w2.write_take(t["take_id"].split(":", 1)[1], t["label"], t["frames"], t["handedness"], t["source"], t["has_z"])
                w2.close()
                counts[victim["label"]] -= len(victim["frames"])
                last_takes.pop()
                print(f"[collect] deleted take {victim['take_id']}")
            writer = LandmarkWriter(args.out, append=True)

    if recording:
        flush(GESTURE_CLASSES[cls_idx])
    writer.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"[collect] saved. frames per class: {dict(counts)}")


if __name__ == "__main__":
    main()
