"""FeedbackService: phản hồi trên kết quả nhận diện (UC15, BR11) và xuất dữ liệu phản hồi (UC16).

Phản hồi có 4 loại:
- correct: hộp dự đoán đúng → nên GIỮ;
- wrong:   hộp dự đoán sai (nền, trùng, không phải lá) → nên BỎ;
- relabel: đúng chỗ có lá nhưng sai tên lớp → giữ hộp, đổi lớp;
- missed:  lá model bỏ sót, người dùng tự khoanh → nên THÊM.
"Giữ hộp này, bỏ hộp kia" chính là dạng dữ liệu ưu tiên mà KB2 (DPO) dùng để huấn luyện.
"""
from __future__ import annotations

import io
import json
import zipfile
from collections import Counter

from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

import config
from db.models import DetectedBox, DetectionSession, Feedback
from db.session import get_db
from services import diseases

VERDICT_VI = {"correct": "Đúng", "wrong": "Sai", "relabel": "Sửa lớp", "missed": "Bỏ sót (thêm)"}
ACTION = {"correct": "keep", "wrong": "drop", "relabel": "relabel", "missed": "add"}
KB2_HINT = {"correct": "preservation", "wrong": "background_or_duplicate",
            "relabel": "wrong_class", "missed": "recovery"}
MIN_SIDE = 4   # px: khung thêm tay nhỏ hơn thì coi là bấm nhầm


class FeedbackError(ValueError):
    pass


def _own_session(db, session_id: int, user_id: int) -> DetectionSession:
    s = db.get(DetectionSession, session_id)
    if s is None or s.user_id != user_id:          # BR11
        raise FeedbackError("Chỉ phản hồi được lần nhận diện của chính mình")
    return s


def for_session(session_id: int, user_id: int) -> tuple[dict[int, Feedback], list[Feedback]]:
    """(phản hồi theo id hộp dự đoán, danh sách lá bỏ sót đã thêm)."""
    with get_db() as db:
        _own_session(db, session_id, user_id)
        rows = list(db.scalars(select(Feedback).where(Feedback.session_id == session_id)
                               .order_by(Feedback.id)))
    by_box = {f.detected_box_id: f for f in rows if f.detected_box_id is not None}
    return by_box, [f for f in rows if f.verdict == "missed"]


def set_verdict(user_id: int, session_id: int, box_id: int, verdict: str | None,
                class_id: int | None = None) -> None:
    """Ghi (hoặc xóa khi verdict=None) phản hồi cho một hộp dự đoán."""
    if verdict not in (None, "correct", "wrong", "relabel"):
        raise FeedbackError("Loại phản hồi không hợp lệ")
    with get_db() as db:
        _own_session(db, session_id, user_id)
        box = db.get(DetectedBox, box_id)
        if box is None or box.session_id != session_id:
            raise FeedbackError("Hộp không thuộc lần nhận diện này")
        fb = db.scalar(select(Feedback).where(Feedback.detected_box_id == box_id))
        if verdict is None:
            if fb:
                db.delete(fb)
            return
        if verdict == "relabel":
            if class_id is None or not 0 <= class_id < len(config.CLASS_NAMES):
                raise FeedbackError("Chọn lớp đúng cho hộp")
            if class_id == box.class_id:
                verdict, class_id = "correct", None   # chọn lại đúng lớp cũ = xác nhận đúng
        else:
            class_id = None
        fb = fb or Feedback(session_id=session_id, user_id=user_id, detected_box_id=box_id)
        fb.verdict, fb.corrected_class_id = verdict, class_id
        db.add(fb)


def add_missed(user_id: int, session_id: int, x1: float, y1: float, x2: float, y2: float,
               class_id: int) -> None:
    with get_db() as db:
        s = _own_session(db, session_id, user_id)
        x1, x2 = sorted((max(0.0, x1), min(float(s.image_width), x2)))
        y1, y2 = sorted((max(0.0, y1), min(float(s.image_height), y2)))
        if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
            raise FeedbackError("Khung quá nhỏ: kéo khung bao quanh cả chiếc lá")
        if not 0 <= class_id < len(config.CLASS_NAMES):
            raise FeedbackError("Lớp không hợp lệ")
        db.add(Feedback(session_id=session_id, user_id=user_id, verdict="missed",
                        corrected_class_id=class_id, x1=x1, y1=y1, x2=x2, y2=y2))


def remove_missed(user_id: int, feedback_id: int) -> None:
    with get_db() as db:
        fb = db.get(Feedback, feedback_id)
        if fb is None or fb.user_id != user_id or fb.verdict != "missed":
            raise FeedbackError("Không xóa được")
        db.delete(fb)


def counts_by_session(session_ids: list[int]) -> dict[int, int]:
    if not session_ids:
        return {}
    with get_db() as db:
        rows = db.execute(select(Feedback.session_id, func.count()).where(
            Feedback.session_id.in_(session_ids)).group_by(Feedback.session_id))
        return dict(rows.all())


# ---------------- UC16: thống kê và xuất cho quản trị viên ----------------
def _sessions_with_feedback(db) -> list[DetectionSession]:
    ids = select(Feedback.session_id).distinct()
    return list(db.scalars(select(DetectionSession).where(DetectionSession.id.in_(ids))
                           .options(selectinload(DetectionSession.boxes),
                                    selectinload(DetectionSession.feedbacks))
                           .order_by(DetectionSession.id)))


def _is_complete(s: DetectionSession) -> bool:
    reviewed = {f.detected_box_id for f in s.feedbacks if f.detected_box_id is not None}
    return all(b.id in reviewed for b in s.boxes)


def summary() -> dict:
    with get_db() as db:
        rows = list(db.scalars(select(Feedback)))
        boxes = {b.id: b for b in db.scalars(select(DetectedBox).where(
            DetectedBox.id.in_([f.detected_box_id for f in rows if f.detected_box_id])))}
        sessions = _sessions_with_feedback(db)
    by_verdict = Counter(f.verdict for f in rows)
    by_class = Counter()
    for f in rows:
        cls = f.corrected_class_id if f.corrected_class_id is not None else boxes[f.detected_box_id].class_id
        by_class[diseases.name_vi(cls)] += 1
    return {"total": len(rows), "by_verdict": by_verdict, "by_class": by_class,
            "n_sessions": len(sessions), "n_complete": sum(_is_complete(s) for s in sessions),
            "n_users": len({f.user_id for f in rows}),
            "recent": sorted(rows, key=lambda f: f.created_at, reverse=True)[:20], "boxes": boxes}


def _labels(s: DetectionSession) -> list[tuple[int, float, float, float, float]]:
    """Nhãn đã sửa của một ảnh: giữ correct, đổi lớp relabel, bỏ wrong, thêm missed."""
    fb = {f.detected_box_id: f for f in s.feedbacks if f.detected_box_id is not None}
    out = []
    for b in s.boxes:
        f = fb.get(b.id)
        if f and f.verdict == "correct":
            out.append((b.class_id, b.x1, b.y1, b.x2, b.y2))
        elif f and f.verdict == "relabel":
            out.append((f.corrected_class_id, b.x1, b.y1, b.x2, b.y2))
    out += [(f.corrected_class_id, f.x1, f.y1, f.x2, f.y2) for f in s.feedbacks if f.verdict == "missed"]
    return out


def export_yolo_zip() -> tuple[bytes, int]:
    """Zip theo định dạng YOLO (images/, labels/, data.yaml). Chỉ gồm ảnh đã duyệt hết mọi hộp,
    để không đưa hộp chưa ai kiểm vào dữ liệu huấn luyện. Trả về (dữ liệu zip, số ảnh)."""
    buf, n = io.BytesIO(), 0
    with get_db() as db:
        sessions = [s for s in _sessions_with_feedback(db) if _is_complete(s)]
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for s in sessions:
            path = config.WEB_DIR / s.image_path
            if not path.is_file():
                continue
            stem = f"fb_{s.id:06d}"
            zf.write(path, f"images/{stem}{path.suffix}")
            w, h = s.image_width, s.image_height
            lines = [f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                     for c, x1, y1, x2, y2 in _labels(s)]
            zf.writestr(f"labels/{stem}.txt", "\n".join(lines) + ("\n" if lines else ""))
            n += 1
        names = "\n".join(f"  {i}: {nm}" for i, nm in enumerate(config.CLASS_NAMES))
        zf.writestr("data.yaml", f"path: .\ntrain: images\nval: images\nnc: {len(config.CLASS_NAMES)}\nnames:\n{names}\n")
        zf.writestr("README.txt",
                    "Dữ liệu phản hồi của người dùng web RL-YOLO (UC16).\n"
                    "Mỗi ảnh: hộp được xác nhận đúng giữ nguyên, hộp sửa lớp đổi sang lớp mới,\n"
                    "hộp bị đánh dấu sai bị bỏ, lá bỏ sót do người dùng khoanh được thêm vào.\n"
                    "Chỉ gồm ảnh mà mọi hộp dự đoán đều đã được phản hồi.\n"
                    "Nhãn do người dùng cung cấp, cần chuyên gia kiểm lại trước khi dùng để huấn luyện.\n")
    return buf.getvalue(), n


def export_pairs_jsonl() -> tuple[bytes, int]:
    """Mỗi phản hồi một dòng JSON: hộp, lớp, hành động giữ / bỏ / thêm / đổi lớp và loại cặp KB2 gợi ý.
    Đây là định dạng gợi ý cho vòng DPO sau; chưa nối thẳng vào trainer KB2."""
    lines = []
    with get_db() as db:
        for s in _sessions_with_feedback(db):
            boxes = {b.id: b for b in s.boxes}
            for f in sorted(s.feedbacks, key=lambda x: x.id):
                b = boxes.get(f.detected_box_id)
                xyxy = [b.x1, b.y1, b.x2, b.y2] if b else [f.x1, f.y1, f.x2, f.y2]
                cls = f.corrected_class_id if f.corrected_class_id is not None else b.class_id
                lines.append(json.dumps({
                    "session_id": s.id, "image": f"images/fb_{s.id:06d}{(config.WEB_DIR / s.image_path).suffix}",
                    "image_size": [s.image_width, s.image_height],
                    "xyxy": [round(v, 1) for v in xyxy], "class_id": cls,
                    "class": config.CLASS_NAMES[cls], "action": ACTION[f.verdict],
                    "kb2_type_hint": KB2_HINT[f.verdict],
                    "predicted_class_id": b.class_id if b else None,
                    "predicted_conf": round(b.confidence, 4) if b else None,
                    "conf_threshold": s.conf_threshold, "nms_iou": s.iou_threshold,
                    "user_id": f.user_id, "created_at": f.created_at.isoformat(timespec="seconds"),
                }, ensure_ascii=False))
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"), len(lines)
