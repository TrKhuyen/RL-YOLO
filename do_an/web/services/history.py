"""HistoryService: lưu, liệt kê, xem lại, xóa lần nhận diện (UC10, UC13, UC17, BR5, BR7)."""
from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
from PIL import Image
from sqlalchemy import delete, func, select
from sqlalchemy.orm import selectinload

import config
from ai.types import Box, RunResult
from db.models import DetectedBox, DetectionSession, GroundTruthBox
from db.session import get_db
from services import diseases


def save(user_id: int, image_rgb: np.ndarray, image_name: str, conf: float, iou: float,
         r: RunResult, gt: list[Box] | None, garden_id: int | None = None,
         batch_id: int | None = None, db=None) -> int:
    """Lưu một lần nhận diện. Truyền `db` để lưu trong cùng giao dịch với lô (UC13)."""
    if db is None:
        with get_db() as db:
            return save(user_id, image_rgb, image_name, conf, iou, r, gt, garden_id, batch_id, db)
    folder = config.UPLOAD_DIR / str(user_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}.png"
    Image.fromarray(image_rgb).save(path)
    h, w = image_rgb.shape[:2]
    stored = path.relative_to(config.WEB_DIR) if path.is_relative_to(config.WEB_DIR) else path
    s = DetectionSession(user_id=user_id, image_path=str(stored),
                         image_name=image_name, image_width=w, image_height=h,
                         conf_threshold=conf, iou_threshold=iou, has_ground_truth=gt is not None,
                         inference_ms=r.inference_ms, num_boxes=len(r.boxes), tp=r.tp, fp=r.fp,
                         fn=r.fn, precision=r.precision, recall=r.recall, f1=r.f1,
                         num_diseased=diseases.count_diseased(r.boxes), garden_id=garden_id,
                         batch_id=batch_id)
    s.boxes = [DetectedBox(class_id=b.cls, confidence=b.conf, x1=b.x1, y1=b.y1, x2=b.x2,
                           y2=b.y2, match_status=b.status, iou_with_gt=b.iou) for b in r.boxes]
    if gt:
        states = r.gt_status or [None] * len(gt)   # cùng thứ tự với gt (matching.match)
        s.gt_boxes = [GroundTruthBox(class_id=g.cls, x1=g.x1, y1=g.y1, x2=g.x2, y2=g.y2,
                                     is_matched=st is not None and st.status == "TP")
                      for g, st in zip(gt, states)]
    db.add(s)
    db.flush()
    return s.id


def list_by_user(user_id: int, limit: int = 10, offset: int = 0,
                 garden_id: int | None = None,
                 batch_id: int | None = None) -> tuple[list[DetectionSession], int]:
    with get_db() as db:
        q = select(DetectionSession).where(DetectionSession.user_id == user_id)
        if garden_id is not None:
            q = q.where(DetectionSession.garden_id == garden_id)
        if batch_id is not None:
            q = q.where(DetectionSession.batch_id == batch_id)
        total = db.scalar(select(func.count()).select_from(q.subquery()))
        rows = db.scalars(q.order_by(DetectionSession.created_at.desc()).limit(limit).offset(offset))
        return list(rows), total


def get_detail(session_id: int, user_id: int):
    """Trả về (session, ảnh RGB hoặc None, RunResult, gt) — không chạy lại model."""
    with get_db() as db:
        s = db.scalar(select(DetectionSession).where(DetectionSession.id == session_id)
                      .options(selectinload(DetectionSession.boxes),
                               selectinload(DetectionSession.gt_boxes)))
        if s is None or s.user_id != user_id:
            raise PermissionError("Không có quyền xem lần nhận diện này")
        gt = [Box(g.class_id, 1.0, g.x1, g.y1, g.x2, g.y2) for g in s.gt_boxes] or None
        r = RunResult(inference_ms=s.inference_ms, tp=s.tp, fp=s.fp, fn=s.fn,
                      precision=s.precision, recall=s.recall, f1=s.f1)
        r.boxes = [Box(b.class_id, b.confidence, b.x1, b.y1, b.x2, b.y2, b.match_status,
                       b.iou_with_gt, b.id) for b in sorted(s.boxes, key=lambda x: x.id)]
    path = config.WEB_DIR / s.image_path
    image = np.asarray(Image.open(path).convert("RGB")) if path.is_file() else None
    return s, image, r, gt


def delete_session(session_id: int, user_id: int) -> None:
    with get_db() as db:
        s = db.get(DetectionSession, session_id)
        if s is None or s.user_id != user_id:
            raise PermissionError("Không có quyền xóa")
        path = config.WEB_DIR / s.image_path
        db.execute(delete(DetectionSession).where(DetectionSession.id == session_id))
    Path(path).unlink(missing_ok=True)
