#!/usr/bin/env python3
"""Evaluate a trained YOLO ball detector on OpenTTGames annotations (2D metrics).

Two input modes
---------------
1) Video mode (final test videos, no dataset extraction needed):
       python scripts/eval_2d.py --model best.pt --raw dataset/raw_test \
           --games test_1 test_2 test_3 --conf 0.25 --imgsz 960 --device 0 \
           --out outputs/eval_test.json
   Decodes only the frames listed in ball_markup.json (positives and explicit (-1,-1)
   negatives) and compares each prediction with the markup ball centre.

2) YOLO-dataset mode (fold validation split already on disk):
       python scripts/eval_2d.py --model best.pt --yolo-dir dataset/yolo \
           --splits dataset/yolo/splits/val_game_1.txt --out outputs/eval_val_game_1.json
       With --splits omitted it falls back to <yolo-dir>/splits/val.txt
       (the single-fold split written by build_dataset.py --holdout <game>).
   Reads images + labels of the split (label box centre == ball centre by construction).

Metrics per group
-----------------
    recall50      = hits / n_pos            hit := a detection whose centre is <= --hit-px from GT
    precision_hit = hits / (hits + wrong_localisation + fp_on_negative_frames)
    mean/median/p90 centre error over hits (px), fp_neg (detections on (-1,-1) frames)

Note on (-1,-1) frames
----------------------
On OpenTTGames, (-1,-1) means "ball position not annotated in this frame"; inspecting
game_5 showed most of these frames still contain the ball (short annotation gaps between
positives: 337/345 neg keys within 3 frames of a positive), so `fp_neg_frames` is NOT a
reliable false-positive count. Use `precision_pos = hits / (hits + wrong_localisation)`
for precision; `precision_hit` is kept unchanged so existing eval JSONs stay comparable.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------------------
# input helpers
# --------------------------------------------------------------------------------------
def parse_xy(v):
    if isinstance(v, dict):
        x, y = v.get("x", -1), v.get("y", -1)
    elif isinstance(v, (list, tuple)) and len(v) >= 2:
        x, y = v[0], v[1]
    else:
        return float("nan"), float("nan")
    try:
        return float(x), float(y)
    except (TypeError, ValueError):
        return float("nan"), float("nan")


def iter_raw_video(name: str, raw_dir: Path):
    """Yield (frame_index, frame_bgr, gt_x, gt_y or None) for every marked frame."""
    video_path = raw_dir / f"{name}.mp4"
    zip_path = raw_dir / f"{name}.zip"
    with zipfile.ZipFile(zip_path) as z:
        ball = json.loads(z.read("ball_markup.json"))
    frames = sorted(int(k) for k in ball)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    cur = -1
    for f in frames:
        ok = True
        while cur < f:
            if not cap.grab():
                ok = False
                break
            cur += 1
        if not ok:
            break
        ret, frame = cap.retrieve()
        if not ret or frame is None:
            continue
        x, y = parse_xy(ball.get(str(f), ball.get(f)))
        gt = (x, y) if (x >= 0 and y >= 0) else None
        yield f, frame, gt
    cap.release()


def iter_yolo_split(yolo_dir: Path, split_file: Path, games):
    """Yield (image_name, row_dict) as stored in the split txt (images + labels)."""
    lines = [ln.strip() for ln in split_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        if ln.startswith("./"):
            img = (split_file.parent / ln[2:]).resolve()
        elif Path(ln).is_absolute():
            img = Path(ln)
        else:
            img = (split_file.parent / ln).resolve()
        if games and not any(img.stem.startswith(g + "_") for g in games):
            continue
        yield img


def load_label_center(label_path: Path, width: int, height: int):
    """Return (gx, gy) or None for negative/empty labels."""
    if not label_path.exists():
        return None
    txt = label_path.read_text(encoding="utf-8").strip()
    if not txt:
        return None
    parts = txt.splitlines()[0].split()
    if len(parts) < 5:
        return None
    cx, cy = float(parts[1]), float(parts[2])
    return cx * width, cy * height


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
class Group:
    def __init__(self):
        self.n_pos = 0
        self.n_neg = 0
        self.hits = 0
        self.wrong_loc = 0
        self.fp_neg = 0
        self.det_pos = 0
        self.errs = []

    def update(self, gt, pred, hit_px):
        if gt is None:
            self.n_neg += 1
            if pred is not None:
                self.fp_neg += 1
            return
        self.n_pos += 1
        if pred is None:
            return
        self.det_pos += 1
        err = float(np.hypot(pred[0] - gt[0], pred[1] - gt[1]))
        if err <= hit_px:
            self.hits += 1
            self.errs.append(err)
        else:
            self.wrong_loc += 1

    def result(self):
        d = {"n_pos": self.n_pos, "n_neg": self.n_neg, "hits": self.hits,
             "wrong_localisation": self.wrong_loc, "fp_neg_frames": self.fp_neg,
             "det_on_pos": self.det_pos}
        d["recall50"] = round(self.hits / self.n_pos, 4) if self.n_pos else None
        denom = self.hits + self.wrong_loc + self.fp_neg
        d["precision_hit"] = round(self.hits / denom, 4) if denom else None
        if self.errs:
            arr = np.asarray(self.errs)
            d["mean_err_px"] = round(float(arr.mean()), 2)
            d["median_err_px"] = round(float(np.median(arr)), 2)
            d["p90_err_px"] = round(float(np.percentile(arr, 90)), 2)
        else:
            d["mean_err_px"] = d["median_err_px"] = d["p90_err_px"] = None
        return d


def summarize(groups: dict, pool: Group):
    micro = pool.result()
    rec = [g["recall50"] for g in groups.values() if g["recall50"] is not None]
    pre = [g["precision_hit"] for g in groups.values() if g["precision_hit"] is not None]
    err = [g["mean_err_px"] for g in groups.values() if g["mean_err_px"] is not None]

    def ms(vals):
        if not vals:
            return {"mean": None, "std": None}
        return {"mean": round(float(statistics.mean(vals)), 4),
                "std": round(float(statistics.pstdev(vals)), 4) if len(vals) > 1 else 0.0}

    return {"micro": micro, "macro": {"recall50": ms(rec), "precision_hit": ms(pre), "mean_err_px": ms(err)}}


# --------------------------------------------------------------------------------------
# prediction helper
# --------------------------------------------------------------------------------------
def predict_box(model, frame, conf, imgsz, device, verbose=False):
    """Return (cx, cy, conf) of the most confident box or None."""
    res = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=verbose, max_det=5)
    boxes = res[0].boxes
    if boxes is None or len(boxes) == 0:
        return None
    xyxy = boxes.xyxy.cpu().numpy()
    cf = boxes.conf.cpu().numpy()
    i = int(np.argmax(cf))
    x1, y1, x2, y2 = xyxy[i]
    return (float((x1 + x2) / 2.0), float((y1 + y2) / 2.0), float(cf[i]))


def group_name_from_stem(stem: str):
    m = re.match(r"^(.*)_\d+$", stem)
    return m.group(1) if m else stem


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--raw", default=None, help="dir with <game>.mp4 + <game>.zip (video mode)")
    ap.add_argument("--games", nargs="*", default=None, help="video names for --raw mode (default: all pairs found)")
    ap.add_argument("--yolo-dir", default=None, help="dataset/yolo dir (dataset mode)")
    ap.add_argument("--splits", nargs="*", default=None, help="split txt files (dataset mode)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="0")
    ap.add_argument("--hit-px", type=float, default=50.0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=None, help="json output path")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    if not args.raw and not args.yolo_dir:
        sys.exit("give either --raw (video mode) or --yolo-dir + --splits (dataset mode)")
    if args.yolo_dir and not args.splits:
        default_split = Path(args.yolo_dir) / "splits" / "val.txt"
        if not default_split.exists():
            sys.exit(f"no --splits given and default split not found: {default_split}")
        args.splits = [str(default_split)]
        print(f"[eval] using single-fold split: {default_split}")
    model = YOLO(args.model)

    groups: dict[str, Group] = {}
    pool = Group()
    t0 = time.time()

    def record(group, gt, pred):
        g = groups.setdefault(group, Group())
        g.update(gt, pred, args.hit_px)
        pool.update(gt, pred, args.hit_px)

    if args.raw:
        raw_dir = Path(args.raw)
        games = args.games or sorted([p.stem for p in raw_dir.glob("*.zip")
                                      if (raw_dir / f"{p.stem}.mp4").exists()])
        for game in games:
            n = 0
            for f, frame, gt in iter_raw_video(game, raw_dir):
                pred = predict_box(model, frame, args.conf, args.imgsz, args.device)
                record(game, gt, pred)
                n += 1
            print(f"[eval] {game}: {n} marked frames processed")

    if args.yolo_dir and args.splits:
        for sp in args.splits:
            sp_path = Path(sp)
            n = 0
            for img_path in iter_yolo_split(Path(args.yolo_dir), sp_path, args.games):
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue
                h, w = frame.shape[:2]
                label = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
                gt = load_label_center(label, w, h)
                pred = predict_box(model, frame, args.conf, args.imgsz, args.device)
                record(group_name_from_stem(img_path.stem), gt, pred)
                n += 1
            print(f"[eval] {sp_path.name}: {n} images processed")

    out = {
        "model": str(args.model),
        "conf": args.conf,
        "imgsz": args.imgsz,
        "hit_px": args.hit_px,
        "source": "raw" if args.raw else "yolo",
        "groups": {k: v.result() for k, v in groups.items()},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(time.time() - t0, 1),
    }
    out.update(summarize(out["groups"], pool))

    # ---- print ----
    def fmt(v, nd=2, w=8):
        if v is None:
            return "-".rjust(w)
        return (f"{v:.{nd}f}" if isinstance(v, float) else str(v)).rjust(w)

    def row(label, g):
        print(f"{label:14s} {g['n_pos']:6d} {g['n_neg']:5d} {g['hits']:5d} {fmt(g['recall50'], 4):>8s} "
              f"{fmt(g['precision_hit'], 4, 9):>9s} {fmt(g['mean_err_px']):>8s} "
              f"{fmt(g['median_err_px'], 2, 7):>7s} {fmt(g['p90_err_px'], 2, 6):>6s} {g['fp_neg_frames']:6d}")

    print("\n==== eval summary ====")
    print(f"{'group':14s} {'n_pos':>6s} {'n_neg':>5s} {'hits':>5s} {'recall50':>8s} "
          f"{'precision':>9s} {'mean_err':>8s} {'med_err':>7s} {'p90':>6s} {'fp_neg':>6s}")
    for k, g in out["groups"].items():
        row(k, g)
    row("MICRO", out["micro"])
    mac = out["macro"]
    print(f"MACRO recall50={mac['recall50']['mean']}±{mac['recall50']['std']}  "
          f"mean_err={mac['mean_err_px']['mean']}±{mac['mean_err_px']['std']}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved -> {p}")


if __name__ == "__main__":
    main()
