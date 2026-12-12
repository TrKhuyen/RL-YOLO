"""Kiểu dữ liệu trao đổi giữa tầng AI, service và giao diện (không phụ thuộc CSDL)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Box:
    cls: int
    conf: float          # 1.0 với hộp nhãn thật
    x1: float
    y1: float
    x2: float
    y2: float
    status: str | None = None      # TP / FP_WRONG_CLASS / FP_BACKGROUND (dự đoán), TP / FN (nhãn)
    iou: float | None = None
    db_id: int | None = None       # id trong bảng detected_boxes (khi đọc lại từ lịch sử)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class RunResult:
    boxes: list[Box] = field(default_factory=list)
    inference_ms: float = 0.0
    error: str | None = None
    # có khi đối chiếu nhãn
    tp: int | None = None
    fp: int | None = None
    fn: int | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    gt_status: list[Box] = field(default_factory=list)   # bản sao nhãn kèm TP/FN cho model này

    @property
    def mean_conf(self) -> float | None:
        return sum(b.conf for b in self.boxes) / len(self.boxes) if self.boxes else None
