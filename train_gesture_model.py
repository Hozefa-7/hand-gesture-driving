"""
train_gesture_model.py - Train the temporal GestureNet on landmark windows (GPU).

Examples
  python train_gesture_model.py                                   # webcam data only
  python train_gesture_model.py --data data/gestures.csv data/hagrid_landmarks.csv data/briareo_landmarks.csv
  python train_gesture_model.py --epochs 80 --window 12 --batch 512

Outputs
  models/gesture_net.pth          PyTorch checkpoint (+ metadata used at inference)
  models/gesture_net.onnx         ONNX export (dynamic batch)
  results/confusion_matrix.png    row-normalised confusion matrix (validation)
  results/training_curves.png     loss / accuracy / macro-F1 per epoch
  results/metrics.json            accuracy, macro-F1, per-class report, per-source accuracy, latency
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from config import DEFAULT_GESTURE_MODEL, GESTURE_CLASSES, GESTURE_CSV, RESULTS_DIR
from datasets import load_takes
from gesture_model import GestureNet, augment_sequence, feature_dim, mirror_sequence, sequence_features


# ----------------------------------------------------------------------------
class WindowDataset(Dataset):
    """Sliding windows over takes; static (1-frame) samples are tiled to the window."""

    def __init__(self, takes, window, stride, use_z, train, seed=0):
        self.takes, self.window, self.use_z, self.train = takes, window, use_z, train
        self.rng = np.random.default_rng(seed)
        self.index = []
        for ti, t in enumerate(takes):
            n = len(t["frames"])
            starts = range(0, n - window + 1, stride) if n >= window else [0]
            self.index += [(ti, s) for s in starts]
        self.labels = np.array([GESTURE_CLASSES.index(takes[ti]["label"]) for ti, _ in self.index])
        self._cache = None
        if not train:  # deterministic -> precompute once
            self._cache = np.stack([self._features(i, aug=False) for i in range(len(self.index))])

    def _window(self, i):
        ti, s = self.index[i]
        fr = self.takes[ti]["frames"]
        w = fr[s:s + self.window]
        if len(w) < self.window:
            w = np.concatenate([np.repeat(w[:1], self.window - len(w), axis=0), w], axis=0)
        return w, self.takes[ti]

    def _features(self, i, aug):
        w, take = self._window(i)
        if aug:
            if self.rng.random() < 0.5:
                w = mirror_sequence(w)
            w = augment_sequence(w, self.rng, has_z=take["has_z"])
        return sequence_features(w, take["handedness"], self.use_z)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        x = self._cache[i] if self._cache is not None else self._features(i, aug=self.train)
        return torch.from_numpy(x), int(self.labels[i])


def group_of(take_id: str) -> str:
    """Left/Right takes from the same webcam recording share a group (no leakage)."""
    for suf in ("_Left", "_Right"):
        if take_id.endswith(suf):
            return take_id[: -len(suf)]
    return take_id


def evaluate(model, loader, device, loss_fn):
    model.eval()
    preds, ys, tot = [], [], 0.0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            tot += loss_fn(logits, y).item() * len(y)
            preds.append(logits.argmax(1).cpu().numpy())
            ys.append(y.cpu().numpy())
    p, y = np.concatenate(preds), np.concatenate(ys)
    return tot / len(y), p, y


def plot_confusion(y, p, path):
    n = len(GESTURE_CLASSES)
    cm = confusion_matrix(y, p, labels=list(range(n)))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), GESTURE_CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(n), GESTURE_CLASSES)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("GestureNet - validation confusion matrix (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return cm


def plot_curves(hist, path):
    ep = range(1, len(hist["train_loss"]) + 1)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].plot(ep, hist["train_loss"], label="train"); axs[0].plot(ep, hist["val_loss"], label="val"); axs[0].set_title("Loss")
    axs[1].plot(ep, hist["train_acc"], label="train"); axs[1].plot(ep, hist["val_acc"], label="val"); axs[1].set_title("Accuracy")
    axs[2].plot(ep, hist["val_f1"], color="tab:green"); axs[2].set_title("Validation macro-F1")
    for a in axs:
        a.set_xlabel("epoch"); a.grid(alpha=0.3); a.legend() if a.get_legend_handles_labels()[0] else None
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def benchmark(model, window, fdim, device, iters=300):
    x = torch.randn(2, window, fdim, device=device)  # 2 hands per frame, as in the game
    model.eval()
    with torch.inference_mode():
        for _ in range(30):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def export_onnx(model, window, fdim, path):
    model = model.cpu().eval()
    dummy = torch.randn(1, window, fdim)
    kw = dict(input_names=["landmarks"], output_names=["logits"],
              dynamic_axes={"landmarks": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)
    except TypeError:  # older torch without the `dynamo` kwarg
        torch.onnx.export(model, dummy, str(path), **kw)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=[str(GESTURE_CSV)])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--window", type=int, default=12)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--val-fold", type=int, default=5, help="1/k of groups go to validation")
    ap.add_argument("--force-z", action="store_true", help="use z even if some sources lack it")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(DEFAULT_GESTURE_MODEL))
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device: {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    takes = load_takes(args.data)
    if not takes:
        raise SystemExit("[train] no data. Run `python collect_data.py` (press A) or convert a dataset with datasets.py")
    use_z = args.force_z or all(t["has_z"] for t in takes)
    fdim = feature_dim(use_z)
    labels = np.array([GESTURE_CLASSES.index(t["label"]) for t in takes])
    groups = np.array([group_of(t["take_id"]) for t in takes])
    print(f"[train] {len(takes)} takes | use_z={use_z} | feature_dim={fdim} | per class: "
          f"{dict(Counter(t['label'] for t in takes))}")

    n_splits = max(2, min(args.val_fold, min(Counter(labels).values())))
    sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
    tr_idx, va_idx = next(sgk.split(np.zeros(len(takes)), labels, groups))
    tr_takes, va_takes = [takes[i] for i in tr_idx], [takes[i] for i in va_idx]

    ds_tr = WindowDataset(tr_takes, args.window, args.stride, use_z, train=True, seed=args.seed)
    ds_va = WindowDataset(va_takes, args.window, args.stride, use_z, train=False)
    print(f"[train] windows: train {len(ds_tr)}  val {len(ds_va)}")
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, drop_last=len(ds_tr) > args.batch,
                       pin_memory=device.type == "cuda")
    dl_va = DataLoader(ds_va, batch_size=1024, shuffle=False)

    # class-balanced loss (sqrt inverse frequency) + label smoothing
    freq = np.bincount(ds_tr.labels, minlength=len(GESTURE_CLASSES)).astype(np.float32)
    w = 1.0 / np.sqrt(np.maximum(freq, 1.0)); w = w / w.mean()
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, device=device), label_smoothing=0.05)
    eval_loss = nn.CrossEntropyLoss()

    model = GestureNet(fdim, len(GESTURE_CLASSES), args.hidden).to(device)
    print(f"[train] GestureNet params: {sum(p.numel() for p in model.parameters()) / 1e3:.1f}k")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=max(len(dl_tr), 1), pct_start=0.15)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "lr")}
    best_f1, best_state = -1.0, None
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(y); tc += (logits.argmax(1) == y).sum().item(); tn += len(y)
        vl, p, yv = evaluate(model, dl_va, device, eval_loss)
        va, vf = accuracy_score(yv, p), f1_score(yv, p, average="macro", zero_division=0)
        for k, v in zip(hist, (tl / tn, tc / tn, vl, va, vf, sched.get_last_lr()[0])):
            hist[k].append(float(v))
        flag = ""
        if vf > best_f1:
            best_f1, best_state = vf, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            flag = "  *best*"
        print(f"ep {ep:3d}/{args.epochs} | train loss {tl / tn:.4f} acc {tc / tn:.3f} | "
              f"val loss {vl:.4f} acc {va:.3f} F1 {vf:.3f} | lr {hist['lr'][-1]:.2e}{flag}")

    # ---------------- final evaluation with best weights ----------------
    model.load_state_dict(best_state)
    _, p, yv = evaluate(model, dl_va, device, eval_loss)
    report = classification_report(yv, p, labels=list(range(len(GESTURE_CLASSES))), target_names=GESTURE_CLASSES,
                                   zero_division=0, output_dict=True)
    print(classification_report(yv, p, labels=list(range(len(GESTURE_CLASSES))), target_names=GESTURE_CLASSES, zero_division=0))
    cm = plot_confusion(yv, p, RESULTS_DIR / "confusion_matrix.png")
    plot_curves(hist, RESULTS_DIR / "training_curves.png")

    # per-source accuracy (e.g. webcam vs HaGRID vs Briareo)
    src = np.array([ds_va.takes[ti]["source"].split(":")[0] for ti, _ in ds_va.index])
    per_source = {s: float((p[src == s] == yv[src == s]).mean()) for s in np.unique(src)}
    lat_gpu = benchmark(model, args.window, fdim, device)
    print(f"[train] inference latency (2 hands, window {args.window}) on {device.type}: {lat_gpu:.3f} ms")

    ckpt = {"state_dict": best_state, "classes": GESTURE_CLASSES, "use_z": use_z, "window": args.window,
            "feature_dim": fdim, "hidden": args.hidden, "val_macro_f1": best_f1}
    torch.save(ckpt, args.out)
    onnx_path = Path(args.out).with_suffix(".onnx")
    try:
        export_onnx(model, args.window, fdim, onnx_path)
        print(f"[train] ONNX exported -> {onnx_path}")
    except Exception as e:
        print(f"[train] ONNX export skipped: {e}")

    metrics = {
        "val_accuracy": float(accuracy_score(yv, p)), "val_macro_f1": float(f1_score(yv, p, average="macro", zero_division=0)),
        "per_class": report, "per_source_accuracy": per_source, "confusion_matrix": cm.tolist(),
        "inference_ms_2hands": lat_gpu, "device": str(device), "epochs": args.epochs, "window": args.window,
        "train_windows": len(ds_tr), "val_windows": len(ds_va), "use_z": use_z, "data": args.data,
        "train_time_s": time.time() - t_start,
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[train] best val macro-F1 {best_f1:.4f} | saved {args.out} | results in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
