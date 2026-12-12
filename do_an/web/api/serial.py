"""Đổi dữ liệu nghiệp vụ (Box, RunResult, ORM) sang JSON cho frontend vẽ."""
from __future__ import annotations

import config
from ai.types import Box, RunResult
from services import diseases


def box(b: Box) -> dict:
    return {"id": b.db_id, "cls": b.cls, "name": config.CLASS_NAMES[b.cls], "name_vi": diseases.name_vi(b.cls),
            "conf": b.conf, "x1": round(b.x1, 1), "y1": round(b.y1, 1), "x2": round(b.x2, 1),
            "y2": round(b.y2, 1), "status": b.status, "iou": b.iou}


def metrics(r: RunResult) -> dict | None:
    if r.tp is None:
        return None
    return {"tp": r.tp, "fp": r.fp, "fn": r.fn, "precision": r.precision, "recall": r.recall, "f1": r.f1}


def run(r: RunResult, image_name: str, width: int, height: int, conf: float, iou: float,
        gt: list[Box] | None = None, session_id: int | None = None) -> dict:
    return {"image": {"name": image_name, "width": width, "height": height},
            "conf": conf, "iou": iou, "inference_ms": r.inference_ms, "session_id": session_id,
            "boxes": [box(b) for b in sorted(r.boxes, key=lambda x: -x.conf)],
            "gt_boxes": [box(g) for g in (r.gt_status or gt or [])],
            "has_ground_truth": gt is not None, "metrics": metrics(r)}


def session_row(s, garden_names: dict[int, str], fb_count: int) -> dict:
    return {"id": s.id, "created_at": s.created_at.isoformat(timespec="seconds"), "image_name": s.image_name,
            "garden_id": s.garden_id, "garden": garden_names.get(s.garden_id), "num_boxes": s.num_boxes,
            "num_diseased": s.num_diseased, "has_ground_truth": s.has_ground_truth,
            "tp": s.tp, "fp": s.fp, "fn": s.fn, "conf": s.conf_threshold, "iou": s.iou_threshold,
            "feedback_count": fb_count, "batch_id": s.batch_id}


def garden(g) -> dict:
    return {"id": g.id, "name": g.name, "location": g.location, "note": g.note}


def feedback(f) -> dict:
    return {"id": f.id, "verdict": f.verdict, "class_id": f.corrected_class_id, "box_id": f.detected_box_id,
            "x1": f.x1, "y1": f.y1, "x2": f.x2, "y2": f.y2}
