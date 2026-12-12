"""Canonical checkpoint evaluation used by the native TPE trainer."""
from __future__ import annotations
import argparse
from pathlib import Path

def _value(row: dict[str, float], key: str) -> float:
    if key not in row:
        raise KeyError(f"Ultralytics results.csv is missing {key!r}")
    return row[key]

def _canonical_metrics(checkpoint: Path, args: argparse.Namespace, seed: int) -> dict[str, float]:
    if not args.dataset_root:
        raise ValueError("--dataset-root is required with --canonical-eval")
    from common.adapter import UltralyticsAdapter
    from common.canonical_eval import evaluate_adapter
    from common.data import get_pest_dataloader

    loader = get_pest_dataloader(
        args.dataset_root, split=getattr(args, "split", "val"), batch_size=args.batch, img_size=args.imgsz,
        num_workers=args.workers, shuffle=False, seed=seed,
    )
    device = f"cuda:{args.device}" if str(args.device).isdigit() else str(args.device)
    return evaluate_adapter(
        UltralyticsAdapter(str(checkpoint), device=device), loader, device=device,
    )

def _row_metrics(row: dict[str, float], epoch: int, elapsed: float, peak_vram: float) -> dict:
    # YOLO26 uses L1 regression instead of DFL. Require the recorded loss;
    # silently treating a missing component as zero would bias HPO rewards.
    regression = 'l1_loss' if 'train/l1_loss' in row else 'dfl_loss'
    return {
        "epoch": epoch,
        "train_loss": sum(_value(row, f'train/{k}') for k in ('box_loss', 'cls_loss', regression)),
        "val_loss": sum(_value(row, f'val/{k}') for k in ('box_loss', 'cls_loss', regression)),
        "precision": _value(row, "metrics/precision(B)"),
        "recall": _value(row, "metrics/recall(B)"),
        "map50": _value(row, "metrics/mAP50(B)"),
        "map50_95": _value(row, "metrics/mAP50-95(B)"),
        "ap_small": 0.0,
        "elapsed_seconds": elapsed,
        "peak_vram_mb": peak_vram,
    }
