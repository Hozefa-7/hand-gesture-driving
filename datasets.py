"""
datasets.py - Unified landmark dataset format + converters for public datasets.

All sources are converted into ONE long-format CSV schema so the trainer can
mix them freely:

    take_id, label, frame, handedness, source, has_z, x0, y0, z0, ..., x20, y20, z20

* `take_id`  - one continuous recording (a video clip, a webcam take, or a
               single HaGRID image -> 1 frame). Train/val are split BY TAKE.
* landmarks  - MediaPipe convention, image-normalised, in a MIRRORED (selfie)
               view so that every source matches the live webcam.

Converters
----------
  python datasets.py hagrid  --ann  <HaGRID annotations dir>   --out data/hagrid_landmarks.csv
  python datasets.py briareo --root <Briareo root>             --out data/briareo_landmarks.csv
  python datasets.py videos  --root <nvGesture/DriverMHG/...>  --map label_map.json --out data/videos.csv
  python datasets.py stats   data/*.csv

HaGRID (Kapitanov et al., WACV 2024) ships MediaPipe 21-point hand landmarks in
its JSON annotations, so no images need to be downloaded. Briareo (Manganaro et
al., ICIAP 2019), nvGesture (Molchanov et al., CVPR 2016) and DriverMHG
(Köpüklü et al., FG 2020) ship frames/videos; we run MediaPipe HandLandmarker
on them offline to obtain the same landmark representation.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from config import GESTURE_CLASSES

COORD_COLS = [f"{a}{i}" for i in range(21) for a in "xyz"]
HEADER = ["take_id", "label", "frame", "handedness", "source", "has_z"] + COORD_COLS

# ---------------------------------------------------------------------------
# Label maps from public datasets -> our driving vocabulary
# ---------------------------------------------------------------------------
HAGRID_MAP = {
    "fist": "fist",
    "two_up": "two_up", "peace": "two_up",
    "three": "three", "three2": "three",
    "dislike": "thumb_down",
    "palm": "palm", "stop": "palm",
    # hard negatives -> neutral (incl. pinch-like 'ok' and grip-like poses that
    # occur naturally while using the throttle / brake pinch)
    "no_gesture": "neutral", "ok": "neutral", "one": "neutral", "like": "neutral",
    "call": "neutral", "mute": "neutral", "rock": "neutral", "grabbing": "neutral",
    "grip": "neutral", "point": "neutral", "thumb_index": "neutral", "thumb_index2": "neutral",
    "four": "neutral", "little_finger": "neutral", "take_picture": "neutral",
}

# Briareo gesture ids (Manganaro et al. 2019): g00 fist, g01 pinch, g02 flip-over,
# g03 telephone call, g04 right swipe, g05 left swipe, g06 top-down swipe,
# g07 bottom-up swipe, g08 thumb up, g09 point, g10 clockwise rot., g11 ccw rot.
# Only the fist is a direct match; the in-car dynamic gestures are excellent
# hard negatives for 'neutral' (they must NOT shift gears).
BRIAREO_MAP = {"g00": "fist", **{f"g{i:02d}": "neutral" for i in range(1, 12)}}

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ---------------------------------------------------------------------------
# CSV I/O
# ---------------------------------------------------------------------------
class LandmarkWriter:
    def __init__(self, path: str | Path, append: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not (append and self.path.exists())
        self.f = open(self.path, "a" if append else "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(HEADER)
        self.counts = Counter()

    def write_take(self, take_id: str, label: str, frames: np.ndarray, handedness: str, source: str, has_z: bool):
        for t, lm in enumerate(frames):
            self.w.writerow([take_id, label, t, handedness, source, int(has_z)] +
                            [f"{v:.5f}" for v in np.asarray(lm, np.float32).reshape(-1)])
        self.counts[label] += 1

    def close(self):
        self.f.close()


def load_takes(paths: list[str | Path]) -> list[dict]:
    """Load one or more landmark CSVs -> list of takes {take_id,label,handedness,source,has_z,frames}."""
    takes: dict[str, dict] = {}
    for p in paths:
        p = Path(p)
        if not p.exists():
            print(f"[datasets] warning: {p} not found, skipped")
            continue
        with open(p, newline="", encoding="utf-8") as f:
            r = csv.reader(f)
            header = next(r, None)
            if header is None:      # empty file (e.g. recorder just started)
                continue
            col = {h: i for i, h in enumerate(header)}
            c0 = col["x0"]
            for row in r:
                key = f"{p.stem}:{row[col['take_id']]}"
                if row[col["label"]] not in GESTURE_CLASSES:
                    continue
                tk = takes.get(key)
                if tk is None:
                    tk = takes[key] = {"take_id": key, "label": row[col["label"]], "handedness": row[col["handedness"]],
                                       "source": row[col["source"]], "has_z": row[col["has_z"]] == "1", "rows": []}
                tk["rows"].append((int(row[col["frame"]]), np.array(row[c0:c0 + 63], np.float32).reshape(21, 3)))
    out = []
    for tk in takes.values():
        tk["rows"].sort(key=lambda x: x[0])
        tk["frames"] = np.stack([r[1] for r in tk.pop("rows")])
        out.append(tk)
    return out


# ---------------------------------------------------------------------------
# HaGRID (landmarks are already in the annotation JSON)
# ---------------------------------------------------------------------------
def convert_hagrid(ann_dir: str, out: str, max_per_class: int = 6000, seed: int = 0):
    files = sorted(Path(ann_dir).rglob("*.json"))
    if not files:
        sys.exit(f"[hagrid] no *.json annotation files under {ann_dir}")
    rng = np.random.default_rng(seed)
    pool: dict[str, list] = defaultdict(list)
    n_seen = 0
    for jp in files:
        with open(jp, encoding="utf-8") as f:
            data = json.load(f)
        for img_id, ann in data.items():
            labels = ann.get("labels", [])
            lms = ann.get("hand_landmarks") or ann.get("landmarks") or []
            leading = str(ann.get("leading_hand", "")).lower()
            for k, (lab, hand) in enumerate(zip(labels, lms)):
                cls = HAGRID_MAP.get(lab)
                if cls is None or not hand or len(hand) != 21:
                    continue
                arr = np.zeros((21, 3), np.float32)
                arr[:, :2] = np.asarray(hand, np.float32)[:, :2]
                arr[:, 0] = 1.0 - arr[:, 0]  # mirror -> selfie convention (matches webcam)
                hd = leading.capitalize() if (lab != "no_gesture" and leading in ("left", "right")) else "Unknown"
                pool[cls].append((f"{img_id}_{k}", arr, hd))
                n_seen += 1
        print(f"[hagrid] {jp.name}: total hands so far {n_seen}")
    w = LandmarkWriter(out)
    for cls, items in pool.items():
        idx = rng.permutation(len(items))[:max_per_class]
        for i in idx:
            tid, arr, hd = items[i]
            w.write_take(f"hagrid_{tid}", cls, arr[None], hd, "hagrid", has_z=False)
    w.close()
    print(f"[hagrid] wrote {out}: {dict(w.counts)}")


# ---------------------------------------------------------------------------
# Frame / video datasets -> run MediaPipe offline
# ---------------------------------------------------------------------------
def _extract_sequence(landmarker, frames_iter, ts0: int) -> tuple[list[np.ndarray], str, int]:
    import cv2
    from mp_utils import parse_hands, to_mp_image
    seq, sides, ts = [], Counter(), ts0
    for bgr in frames_iter:
        bgr = cv2.flip(bgr, 1)  # selfie convention
        ts += 33
        res = landmarker.detect_for_video(to_mp_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), ts)
        hands = parse_hands(res)
        if hands:
            best = max(hands, key=lambda h: h["score"])
            seq.append(best["lm"])
            sides[best["label"]] += 1
    side = sides.most_common(1)[0][0] if sides else "Unknown"
    return seq, side, ts + 1000


def convert_briareo(root: str, out: str, min_frames: int = 6):
    import cv2
    from mp_utils import create_hand_landmarker
    imgs = [p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT]
    rgb = [p for p in imgs if any("rgb" in part.lower() for part in p.parts)]
    imgs = rgb or imgs
    groups: dict[Path, list[Path]] = defaultdict(list)
    for p in imgs:
        groups[p.parent].append(p)
    lmk, _ = create_hand_landmarker(video_mode=True, max_hands=1, try_gpu=False)
    w = LandmarkWriter(out)
    ts = 0
    for gi, (d, files) in enumerate(sorted(groups.items())):
        gid = next((m.group(0) for part in reversed(d.parts) if (m := re.fullmatch(r"g\d{2}", part.lower()))), None)
        if gid is None:
            m = re.search(r"g\d{2}", str(d).lower())
            gid = m.group(0) if m else None
        cls = BRIAREO_MAP.get(gid or "")
        if cls is None:
            continue
        files.sort()
        seq, side, ts = _extract_sequence(lmk, (cv2.imread(str(f)) for f in files), ts)
        if len(seq) >= min_frames:
            w.write_take(f"briareo_{gi}", cls, np.stack(seq), side, "briareo", has_z=True)
        if gi % 20 == 0:
            print(f"[briareo] {gi}/{len(groups)} sequences, counts={dict(w.counts)}")
    w.close()
    print(f"[briareo] wrote {out}: {dict(w.counts)}")


def convert_videos(root: str, label_map: str, out: str, stride: int = 1, min_frames: int = 6):
    """Generic converter for video datasets (nvGesture, DriverMHG, own recordings).
    label_map JSON: {"<folder or file-name token>": "<one of GESTURE_CLASSES>"}; the
    deepest path component found in the map decides the label."""
    import cv2
    from mp_utils import create_hand_landmarker
    with open(label_map, encoding="utf-8") as f:
        lmap = {k.lower(): v for k, v in json.load(f).items()}
    bad = set(lmap.values()) - set(GESTURE_CLASSES)
    if bad:
        sys.exit(f"[videos] unknown target classes in map: {bad}")
    vids = [p for p in Path(root).rglob("*") if p.suffix.lower() in VID_EXT]
    lmk, _ = create_hand_landmarker(video_mode=True, max_hands=1, try_gpu=False)
    w = LandmarkWriter(out)
    ts = 0

    def frames(path):
        cap = cv2.VideoCapture(str(path))
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % stride == 0:
                yield fr
            i += 1
        cap.release()

    for vi, v in enumerate(sorted(vids)):
        tokens = [v.stem.lower()] + [p.lower() for p in reversed(v.parent.parts)]
        cls = next((lmap[t] for t in tokens if t in lmap), None)
        if cls is None:
            continue
        seq, side, ts = _extract_sequence(lmk, frames(v), ts)
        if len(seq) >= min_frames:
            w.write_take(f"video_{vi}", cls, np.stack(seq), side, f"video:{v.parent.name}", has_z=True)
        if vi % 10 == 0:
            print(f"[videos] {vi}/{len(vids)} videos, counts={dict(w.counts)}")
    w.close()
    print(f"[videos] wrote {out}: {dict(w.counts)}")


def stats(paths: list[str]):
    files = [f for p in paths for f in (glob.glob(p) or [p])]
    takes = load_takes(files)
    by = Counter((t["source"], t["label"]) for t in takes)
    frames = Counter(t["label"] for t in takes for _ in range(len(t["frames"])))
    print(f"{len(takes)} takes from {len(files)} file(s)")
    for (src, lab), n in sorted(by.items()):
        print(f"  {src:>12s} {lab:>11s}: {n:6d} takes")
    print("frames per class:", dict(frames))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("hagrid"); a.add_argument("--ann", required=True); a.add_argument("--out", default="data/hagrid_landmarks.csv"); a.add_argument("--max-per-class", type=int, default=6000)
    b = sub.add_parser("briareo"); b.add_argument("--root", required=True); b.add_argument("--out", default="data/briareo_landmarks.csv")
    c = sub.add_parser("videos"); c.add_argument("--root", required=True); c.add_argument("--map", required=True); c.add_argument("--out", default="data/video_landmarks.csv"); c.add_argument("--stride", type=int, default=1)
    s = sub.add_parser("stats"); s.add_argument("paths", nargs="+")
    args = ap.parse_args()
    if args.cmd == "hagrid":
        convert_hagrid(args.ann, args.out, args.max_per_class)
    elif args.cmd == "briareo":
        convert_briareo(args.root, args.out)
    elif args.cmd == "videos":
        convert_videos(args.root, args.map, args.out, args.stride)
    else:
        stats(args.paths)


if __name__ == "__main__":
    main()
