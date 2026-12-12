"""Xuất kết quả nhận diện ra JSON (nút "Tải JSON"). Vẽ hộp lên ảnh do frontend làm bằng SVG."""
from __future__ import annotations

import json

import config
from ai.types import RunResult


def to_json(image_name: str, conf: float, iou: float, r: RunResult) -> str:
    out = {
        "image": image_name, "model": config.MODEL_NAME, "conf": conf, "nms_iou": iou,
        "imgsz": config.IMGSZ, "inference_ms": r.inference_ms,
        "metrics": None if r.tp is None else {
            "tp": r.tp, "fp": r.fp, "fn": r.fn, "precision": r.precision,
            "recall": r.recall, "f1": r.f1},
        "boxes": [{"class_id": b.cls, "class": config.CLASS_NAMES[b.cls], "conf": b.conf,
                   "xyxy": [round(b.x1, 1), round(b.y1, 1), round(b.x2, 1), round(b.y2, 1)],
                   "status": b.status} for b in r.boxes],
    }
    return json.dumps(out, ensure_ascii=False, indent=2)
