#!/usr/bin/env python3
"""Train / resume the YOLO ball detector (single class `ball`).

Key behaviours
--------------
* Resume safety: if <project>/<name>/weights/last.pt already exists (and --fresh is
  not given), training resumes from it with `train(resume=True)` -- epoch, lr
  schedule and optimizer state come from the checkpoint. Re-running the same command
  after a Colab disconnect therefore continues where it stopped.
* Output: everything is written under <project>/<name>/ (put --project on Google Drive
  so every epoch's last.pt / best.pt is persisted).
* After training finishes, best.pt / last.pt / results.csv / a small summary json are
  copied to --export-dir (default: <project>/exported) under '<name>_*' names.
* save_period=-1: no epochN.pt copies (keeps Drive usage small).

Usage (single fold: 4 train videos, 1 held-out val video):
    python scripts/train_yolo.py --data dataset/yolo/yaml/dataset_fold.yaml \
        --name single_fold --project /content/drive/MyDrive/ppv/runs \
        --model yolo26s.pt --epochs 20 --patience 4 --imgsz 960 --batch 8 --device 0

    # or pick the held-out video explicitly (per-video yaml built by build_dataset.py)
    python scripts/train_yolo.py --data dataset/yolo/yaml/dataset_game_5.yaml \
        --name fold_game_5 --project /content/drive/MyDrive/ppv/runs
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="yolo26s.pt", help="pretrained weights (ultralytics downloads it if missing)")
    p.add_argument("--data", required=True, help="ultralytics dataset yaml")
    p.add_argument("--project", default="runs/train", help="run root (use a Drive path on Colab)")
    p.add_argument("--name", default="single_fold",
                   help="run name (default: single_fold; e.g. fold_game_5)")
    # schedule
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=4,
                   help="early-stop patience (epochs w/o best improvement; default 4: this fine-tune peaks at epoch 1-5)")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="0", help="'0' for first GPU, 'cpu', or '0,1'")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--optimizer", default="AdamW")
    p.add_argument("--lr0", type=float, default=0.001)
    p.add_argument("--lrf", type=float, default=0.01)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--warmup-epochs", type=float, default=3.0)
    # augmentation (kept minimal: small ball -> no mosaic, only mild geo flips)
    p.add_argument("--mosaic", type=float, default=0.0)
    p.add_argument("--close-mosaic", type=int, default=0)
    p.add_argument("--scale", type=float, default=0.2)
    p.add_argument("--translate", type=float, default=0.1)
    p.add_argument("--fliplr", type=float, default=0.5)
    p.add_argument("--degrees", type=float, default=0.0)
    p.add_argument("--cache", default="false", help="'false' strongly recommended on Colab (RAM is 12 GB)")
    p.add_argument("--no-amp", action="store_true")
    # run control
    p.add_argument("--resume", action="store_true", help="force resume from last.pt (error if absent)")
    p.add_argument("--fresh", action="store_true", help="ignore existing last.pt and start a new run")
    p.add_argument("--export-dir", default=None,
                   help="where best/last/summary are copied after training (default: <project>/exported)")
    return p.parse_args(argv)


def read_results_csv(path: Path):
    """Return (rows, best_row) ; best_row chosen by mAP50-95 (fallback: mAP50 / fitness)."""
    if not path.exists():
        return [], None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def num(row, key):
        for k, v in row.items():
            if k and key in k:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None
        return None

    best, best_score = None, -1.0
    for r in rows:
        score = num(r, "mAP50-95")
        if score is None:
            score = num(r, "mAP50")
        if score is not None and score > best_score:
            best, best_score = r, score

    def pick(row):
        out = {}
        for k, v in row.items():
            out[(k or "").strip()] = v
        return out

    return [pick(r) for r in rows], (pick(best) if best else None)


def inspect_checkpoint(path: Path):
    """A checkpoint is resumable only if it still carries epoch>=0 and optimizer state.

    At the normal end of training ultralytics strips last.pt (optimizer removed, epoch=-1),
    so `train(resume=True)` on a finished run would silently start a *new* default run.
    We therefore check first and treat a stripped checkpoint as 'already finished'.
    """
    import torch
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    return {"epoch": int(ck.get("epoch", -1)), "has_optimizer": ck.get("optimizer") is not None}


def csv_epoch_count(path: Path):
    if not path.exists():
        return 0
    with open(path, newline="", encoding="utf-8") as f:
        return max(0, sum(1 for _ in csv.DictReader(f)))


def export_artifacts(save_dir: Path, name: str, export_dir: Path, data: str):
    export_dir.mkdir(parents=True, exist_ok=True)
    copied = {}
    for fname in ("best.pt", "last.pt"):
        src = save_dir / "weights" / fname
        if src.exists():
            dst = export_dir / f"{name}_{fname}"
            shutil.copy2(src, dst)
            copied[fname] = str(dst)
    res_src = save_dir / "results.csv"
    rows, best = [], None
    if res_src.exists():
        shutil.copy2(res_src, export_dir / f"{name}_results.csv")
        rows, best = read_results_csv(res_src)

    summary = {
        "name": name,
        "data": data,
        "save_dir": str(save_dir),
        "export_dir": str(export_dir),
        "copied": copied,
        "epochs_done": len(rows),
        "best_row": best,
        "last_row": rows[-1] if rows else None,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (export_dir / f"{name}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
    return summary


def main(argv=None):
    args = parse_args(argv)
    project = Path(args.project)
    run_dir = project / args.name
    last = run_dir / "weights" / "last.pt"

    from ultralytics import YOLO  # imported late so --help stays fast

    resumed = False
    model = None
    if not args.fresh and (args.resume or last.exists()):
        if not last.exists():
            sys.exit(f"--resume given but no checkpoint at {last}")
        info = inspect_checkpoint(last)
        resumable = info["epoch"] >= 0 and info["has_optimizer"]
        if resumable:
            print(f"[train] RESUME from {last} (checkpoint at epoch {info['epoch']})")
            model = YOLO(str(last))
            model.train(resume=True)      # all args come from the checkpoint
            resumed = True
        else:
            done = csv_epoch_count(run_dir / "results.csv")
            if args.resume:
                sys.exit(f"--resume given but {last} is a finished (stripped) checkpoint "
                         f"({done} epochs done); nothing to resume")
            print(f"[train] run already finished: {done} epochs in results.csv, "
                  f"checkpoint is stripped -> skip training, just re-export")
    else:
        if last.exists():
            print(f"[train] --fresh given, existing {last} will be kept and a new run dir will be created")
        cache = str(args.cache).lower() in ("1", "true", "yes")
        print(f"[train] FRESH model={args.model} data={args.data} name={args.name}")
        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            seed=args.seed,
            optimizer=args.optimizer,
            lr0=args.lr0,
            lrf=args.lrf,
            weight_decay=args.weight_decay,
            warmup_epochs=args.warmup_epochs,
            mosaic=args.mosaic,
            close_mosaic=args.close_mosaic,
            scale=args.scale,
            translate=args.translate,
            fliplr=args.fliplr,
            degrees=args.degrees,
            cache=cache,
            amp=not args.no_amp,
            single_cls=True,
            deterministic=True,
            save_period=-1,
            project=str(project),
            name=args.name,
            exist_ok=False,
            plots=True,
            val=True,
            verbose=True,
        )

    trainer = getattr(model, "trainer", None)
    save_dir = Path(trainer.save_dir) if trainer is not None else run_dir
    export_dir = Path(args.export_dir) if args.export_dir else project.parent / "exported"
    summary = export_artifacts(save_dir, args.name, export_dir, args.data)
    best = summary.get("best_row") or {}
    print("\n==== train summary ====")
    print(f"name={args.name} resumed={resumed} save_dir={save_dir}")
    print(f"epochs_done={summary['epochs_done']}")
    for k, v in best.items():
        if "metrics/" in k or k == "epoch":
            print(f"  best {k} = {v}")
    print(f"exported -> {export_dir}")


if __name__ == "__main__":
    main()
