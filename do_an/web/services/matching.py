"""MatchingService: đọc nhãn YOLO và ghép dự đoán với nhãn thật (BR3, BR4)."""
from __future__ import annotations

from copy import copy

import config
from ai.types import Box, RunResult


class LabelError(ValueError):
    pass


def parse_labels(text: str, width: int, height: int) -> list[Box]:
    """Mỗi dòng: class cx cy w h (chuẩn hóa 0–1). Ném LabelError kèm số dòng nếu sai."""
    boxes = []
    for no, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise LabelError(f"Dòng {no}: cần 5 giá trị, có {len(parts)}")
        try:
            cls = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
        except ValueError as exc:
            raise LabelError(f"Dòng {no}: không phải số") from exc
        if not 0 <= cls < len(config.CLASS_NAMES):
            raise LabelError(f"Dòng {no}: lớp {cls} ngoài khoảng 0–{len(config.CLASS_NAMES) - 1}")
        if not all(0 <= v <= 1 for v in (cx, cy, bw, bh)):
            raise LabelError(f"Dòng {no}: tọa độ phải trong [0, 1]")
        boxes.append(Box(cls, 1.0, (cx - bw / 2) * width, (cy - bh / 2) * height,
                         (cx + bw / 2) * width, (cy + bh / 2) * height))
    return boxes


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def match(run: RunResult, gts: list[Box], iou_thr: float = config.MATCH_IOU) -> RunResult:
    """Ghép một-một, xét dự đoán theo conf giảm dần, chỉ ghép cùng lớp. Ghi kết quả vào run."""
    gt_state = [copy(g) for g in gts]
    used = [False] * len(gt_state)
    for p in sorted(run.boxes, key=lambda b: -b.conf):
        best_j, best_iou = -1, 0.0
        for j, g in enumerate(gt_state):
            if used[j] or g.cls != p.cls:
                continue
            v = iou(p, g)
            if v > best_iou:
                best_j, best_iou = j, v
        if best_j >= 0 and best_iou >= iou_thr:
            used[best_j] = True
            p.status, p.iou = "TP", round(best_iou, 3)
            gt_state[best_j].status, gt_state[best_j].iou = "TP", round(best_iou, 3)
        else:
            other = max((iou(p, g) for j, g in enumerate(gt_state) if g.cls != p.cls), default=0.0)
            p.status = "FP_WRONG_CLASS" if other >= iou_thr else "FP_BACKGROUND"
            p.iou = round(max(best_iou, other), 3) if (best_iou or other) else None
    for j, g in enumerate(gt_state):
        if not used[j]:
            g.status = "FN"
    tp = sum(used)
    fp = len(run.boxes) - tp
    fn = len(gt_state) - tp
    run.tp, run.fp, run.fn = tp, fp, fn
    run.precision = tp / (tp + fp) if tp + fp else None
    run.recall = tp / (tp + fn) if tp + fn else None
    run.f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    run.gt_status = gt_state
    return run
