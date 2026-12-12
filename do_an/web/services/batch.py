"""BatchService: nhận diện hàng loạt nhiều ảnh hoặc một file zip (UC13, BR10)."""
from __future__ import annotations

import csv
import io
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import numpy as np
from PIL import Image

import config
from ai.types import RunResult
from db.models import Batch
from db.session import get_db
from services import diseases, history, inference

IMAGE_EXT = (".jpg", ".jpeg", ".png")


@dataclass
class BatchItem:
    name: str
    image: np.ndarray | None = None
    run: RunResult | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.run is not None and self.run.error is None

    @property
    def n_boxes(self) -> int:
        return len(self.run.boxes) if self.ok else 0

    @property
    def n_diseased(self) -> int:
        return diseases.count_diseased(self.run.boxes) if self.ok else 0

    @property
    def main_disease(self) -> str | None:
        return diseases.main_disease(self.run.boxes) if self.ok else None


@dataclass
class BatchSummary:
    n_images: int = 0
    n_failed: int = 0
    n_boxes: int = 0
    n_diseased: int = 0
    total_ms: float = 0.0
    by_class: Counter = field(default_factory=Counter)   # tên lớp bệnh → số lá

    @property
    def ratio(self) -> float | None:
        return self.n_diseased / self.n_boxes if self.n_boxes else None


def collect(files: list[tuple[str, bytes]]) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Gom ảnh từ danh sách (tên, dữ liệu); file .zip được giải nén.
    Trả về (ảnh hợp lệ, ghi chú) — tối đa config.MAX_BATCH ảnh (BR10)."""
    items, notes = [], []
    for name, data in files:
        if name.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    for info in zf.infolist():
                        p = PurePosixPath(info.filename)
                        if info.is_dir() or any(part.startswith((".", "__MACOSX")) for part in p.parts):
                            continue
                        if p.suffix.lower() in IMAGE_EXT:
                            items.append((p.name, zf.read(info)))
            except zipfile.BadZipFile:
                notes.append(f"{name}: không phải file zip hợp lệ")
        elif name.lower().endswith(IMAGE_EXT):
            items.append((name, data))
        else:
            notes.append(f"{name}: bỏ qua (chỉ nhận JPG, PNG hoặc ZIP)")
    if len(items) > config.MAX_BATCH:
        notes.append(f"Chỉ xử lý {config.MAX_BATCH} ảnh đầu tiên trong {len(items)} ảnh")
        items = items[:config.MAX_BATCH]
    return items, notes


def _shrink(image: np.ndarray) -> np.ndarray:
    """BR10: ảnh trong lô được thu về cạnh dài tối đa BATCH_MAX_SIDE để giữ bộ nhớ ổn định."""
    h, w = image.shape[:2]
    if max(h, w) <= config.BATCH_MAX_SIDE:
        return image
    s = config.BATCH_MAX_SIDE / max(h, w)
    return np.asarray(Image.fromarray(image).resize((round(w * s), round(h * s)), Image.BILINEAR))


def run_batch(items: list[tuple[str, bytes]], conf: float, iou: float,
              progress=None) -> tuple[list[BatchItem], BatchSummary]:
    out, summary = [], BatchSummary()
    for k, (name, data) in enumerate(items):
        it = BatchItem(name)
        try:
            it.image = _shrink(inference.read_image(data, name))
            it.run = inference.run(it.image, conf, iou)
            if it.run.error:
                it.error = it.run.error
        except inference.ImageError as exc:
            it.error = str(exc)
        out.append(it)
        if progress:
            progress((k + 1) / len(items), f"{k + 1}/{len(items)} · {name}")
    summary.n_images = len(out)
    for it in out:
        if not it.ok:
            summary.n_failed += 1
            continue
        summary.n_boxes += it.n_boxes
        summary.n_diseased += it.n_diseased
        summary.total_ms += it.run.inference_ms
        summary.by_class.update(diseases.name_vi(b.cls) for b in it.run.boxes
                                if not diseases.is_healthy(b.cls))
    return out, summary


def save_batch(user_id: int, garden_id: int | None, name: str | None, items: list[BatchItem],
               summary: BatchSummary, conf: float, iou: float) -> int:
    """Lưu cả lô trong một giao dịch: một bản ghi batches + một detection_sessions mỗi ảnh."""
    with get_db() as db:
        b = Batch(user_id=user_id, garden_id=garden_id, name=name or None,
                  num_images=summary.n_images - summary.n_failed, num_boxes=summary.n_boxes,
                  num_diseased=summary.n_diseased)
        db.add(b)
        db.flush()
        for it in items:
            if it.ok:
                history.save(user_id, it.image, it.name, conf, iou, it.run, None,
                             garden_id=garden_id, batch_id=b.id, db=db)
        return b.id


def to_csv(items: list[BatchItem]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["anh", "so_la", "so_la_benh", "ti_le_la_benh", "benh_chinh", "thoi_gian_ms", "loi"])
    for it in items:
        ratio = f"{it.n_diseased / it.n_boxes:.3f}" if it.ok and it.n_boxes else ""
        w.writerow([it.name, it.n_boxes, it.n_diseased, ratio, it.main_disease or "",
                    f"{it.run.inference_ms:.0f}" if it.ok else "", it.error or ""])
    return buf.getvalue().encode("utf-8-sig")   # BOM để Excel đọc đúng tiếng Việt
