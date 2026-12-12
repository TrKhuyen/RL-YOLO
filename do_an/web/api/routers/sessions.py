"""UC10 Lịch sử · UC15 Phản hồi (BR7, BR11)."""
from __future__ import annotations

import config
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from api import serial
from api.deps import require_user
from services import feedback, gardens, history, matching

router = APIRouter(prefix="/api", tags=["history"])
PAGE = 10


def _own(session_id: int, user: dict):
    try:
        return history.get_detail(session_id, user["id"])
    except PermissionError as exc:
        raise HTTPException(404, "Không có lần nhận diện này") from exc


@router.get("/sessions")
def list_sessions(page: int = 0, garden_id: int | None = None, batch_id: int | None = None,
                  size: int = PAGE, user: dict = Depends(require_user)):
    size = min(max(size, 1), 100)   # lưới ảnh của vườn lấy nhiều hơn một trang lịch sử
    rows, total = history.list_by_user(user["id"], size, max(page, 0) * size, garden_id, batch_id)
    names = {g.id: g.name for g in gardens.list_by_user(user["id"])}
    counts = feedback.counts_by_session([s.id for s in rows])
    return {"total": total, "page": page, "page_size": size,
            "items": [serial.session_row(s, names, counts.get(s.id, 0)) for s in rows]}


@router.get("/sessions/{session_id}")
def session_detail(session_id: int, user: dict = Depends(require_user)):
    s, image, r, gt = _own(session_id, user)
    if gt is not None:
        matching.match(r, gt)        # dựng lại trạng thái TP/FN từ các hộp đã lưu
    by_box, missed = feedback.for_session(session_id, user["id"])
    out = serial.run(r, s.image_name or f"#{s.id}", s.image_width, s.image_height, s.conf_threshold,
                     s.iou_threshold, gt, s.id)
    out.update(created_at=s.created_at.isoformat(timespec="seconds"), image_missing=image is None,
               garden_id=s.garden_id, batch_id=s.batch_id,
               feedback={str(k): serial.feedback(v) for k, v in by_box.items()},
               missed=[serial.feedback(f) for f in missed])
    return out


@router.get("/sessions/{session_id}/image")
def session_image(session_id: int, user: dict = Depends(require_user)):
    s, image, *_ = _own(session_id, user)
    if image is None:
        raise HTTPException(404, "Không tìm thấy ảnh đã lưu")
    return FileResponse(config.WEB_DIR / s.image_path, headers={"Cache-Control": "private, max-age=3600"})


@router.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: int, user: dict = Depends(require_user)):
    try:
        history.delete_session(session_id, user["id"])
    except PermissionError as exc:
        raise HTTPException(404, "Không có lần nhận diện này") from exc


# ---------------- phản hồi ----------------
class VerdictIn(BaseModel):
    verdict: str | None = None          # correct | wrong | relabel | null (xóa phản hồi)
    class_id: int | None = None


class MissedIn(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int


def _fb(call, *args):
    try:
        return call(*args)
    except feedback.FeedbackError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.put("/sessions/{session_id}/boxes/{box_id}/feedback", status_code=204)
def put_verdict(session_id: int, box_id: int, body: VerdictIn, user: dict = Depends(require_user)):
    _fb(feedback.set_verdict, user["id"], session_id, box_id, body.verdict, body.class_id)


@router.post("/sessions/{session_id}/missed", status_code=201)
def add_missed(session_id: int, body: MissedIn, user: dict = Depends(require_user)):
    _fb(feedback.add_missed, user["id"], session_id, body.x1, body.y1, body.x2, body.y2, body.class_id)
    return {"missed": [serial.feedback(f) for f in feedback.for_session(session_id, user["id"])[1]]}


@router.delete("/feedback/{feedback_id}", status_code=204)
def remove_missed(feedback_id: int, user: dict = Depends(require_user)):
    _fb(feedback.remove_missed, user["id"], feedback_id)
