"""AdminService: quản lí tài khoản và thống kê nhận diện theo tài khoản (UC11, BR8), lớp bệnh (UC12).
Hệ thống chỉ có một quản trị viên (tạo sẵn khi khởi tạo CSDL); mọi tài khoản đăng kí là người dùng.
Chỉ tầng API được gọi khi đã kiểm vai trò admin."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import bcrypt
from sqlalchemy import func, select

import config
from db.models import Batch, DetectedBox, DetectionSession, DiseaseClass, Feedback, Garden, User, plant_id
from db.session import get_db
from services import diseases


class AdminError(ValueError):
    pass


def _user_stats(db) -> dict[int, dict]:
    """Số liệu nhận diện của mọi tài khoản trong vài truy vấn gộp (không đếm từng người một)."""
    out: dict[int, dict] = {}
    def put(uid, **kw):
        out.setdefault(uid, {}).update(kw)
    for uid, n, boxes, dis, last in db.execute(
            select(DetectionSession.user_id, func.count(), func.coalesce(func.sum(DetectionSession.num_boxes), 0),
                   func.coalesce(func.sum(DetectionSession.num_diseased), 0), func.max(DetectionSession.created_at))
            .group_by(DetectionSession.user_id)):
        put(uid, n_sessions=n, n_boxes=int(boxes), n_diseased=int(dis), last_detect_at=last)
    for uid, n in db.execute(select(Batch.user_id, func.count()).group_by(Batch.user_id)):
        put(uid, n_batches=n)
    for uid, n in db.execute(select(Garden.user_id, func.count()).group_by(Garden.user_id)):
        put(uid, n_gardens=n)
    for uid, n in db.execute(select(Feedback.user_id, func.count()).group_by(Feedback.user_id)):
        put(uid, n_feedbacks=n)
    return out


EMPTY = {"n_sessions": 0, "n_batches": 0, "n_gardens": 0, "n_feedbacks": 0, "n_boxes": 0, "n_diseased": 0,
         "last_detect_at": None}


def list_users() -> list[dict]:
    """UC11: danh sách tài khoản kèm thống kê nhận diện của từng tài khoản."""
    with get_db() as db:
        stats = _user_stats(db)
        rows = []
        for u in db.scalars(select(User).order_by(User.id)):
            st = {**EMPTY, **stats.get(u.id, {})}
            st["ratio"] = st["n_diseased"] / st["n_boxes"] if st["n_boxes"] else None
            st["last_detect_at"] = st["last_detect_at"].isoformat(timespec="minutes") if st["last_detect_at"] else None
            rows.append({"id": u.id, "username": u.username, "email": u.email, "full_name": u.full_name,
                         "role": u.role, "is_active": u.is_active,
                         "created_at": u.created_at.isoformat(timespec="minutes"),
                         **st})
        return rows


def _target(db, actor_id: int, user_id: int) -> User:
    """Tài khoản bị tác động phải tồn tại và là người dùng thường: hệ thống chỉ có một quản trị viên (BR8)."""
    u = db.get(User, user_id)
    if u is None:
        raise AdminError("Không có tài khoản này")
    if u.id == actor_id or u.role == "admin":
        raise AdminError("Không thao tác được trên tài khoản quản trị viên")
    return u


def set_active(actor_id: int, user_id: int, active: bool) -> None:
    """Khóa / mở khóa. Tài khoản bị khóa không đăng nhập được, phiên đang mở hết hiệu lực ngay."""
    with get_db() as db:
        _target(db, actor_id, user_id).is_active = active


def reset_password(actor_id: int, user_id: int, password: str) -> None:
    """Quản trị viên đặt mật khẩu mới cho người dùng quên mật khẩu (BR6: tối thiểu 8 ký tự)."""
    if len(password or "") < 8:
        raise AdminError("Mật khẩu tối thiểu 8 ký tự")
    with get_db() as db:
        _target(db, actor_id, user_id).password_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def delete_user(actor_id: int, user_id: int) -> int:
    """Xóa tài khoản cùng vườn, lô, lần nhận diện, phản hồi (ON DELETE CASCADE) và các file ảnh đã lưu.
    Trả về số ảnh đã xóa."""
    with get_db() as db:
        u = _target(db, actor_id, user_id)
        paths = [config.WEB_DIR / p for p in db.scalars(select(DetectionSession.image_path)
                                                        .where(DetectionSession.user_id == user_id))]
        db.delete(u)
    for p in paths:
        Path(p).unlink(missing_ok=True)
    return len(paths)


def user_detail(user_id: int, days: int = 30) -> dict:
    """Thống kê nhận diện của một tài khoản: tổng, số lần theo ngày, bệnh gặp nhiều nhất, các vườn, lần gần đây."""
    since = datetime.now() - timedelta(days=days - 1)
    with get_db() as db:
        u = db.get(User, user_id)
        if u is None:
            raise AdminError("Không có tài khoản này")
        by_day = {str(k)[:10]: v for k, v in db.execute(select(func.date(DetectionSession.created_at), func.count())
                                 .where(DetectionSession.user_id == user_id, DetectionSession.created_at >= since.replace(hour=0, minute=0, second=0, microsecond=0))
                                 .group_by(func.date(DetectionSession.created_at))).all()}
        cls = db.execute(select(DetectedBox.class_id, func.count()).join(DetectionSession)
                         .where(DetectionSession.user_id == user_id).group_by(DetectedBox.class_id)).all()
        gardens_ = [{"id": g.id, "name": g.name, 
                     "n_sessions": db.scalar(select(func.count()).where(DetectionSession.garden_id == g.id))}
                    for g in db.scalars(select(Garden).where(Garden.user_id == user_id).order_by(Garden.name))]
        recent = [{"id": s.id, "created_at": s.created_at.isoformat(timespec="minutes"), "image_name": s.image_name,
                   "num_boxes": s.num_boxes, "num_diseased": s.num_diseased, "batch_id": s.batch_id,
                   "garden_id": s.garden_id}
                  for s in db.scalars(select(DetectionSession).where(DetectionSession.user_id == user_id)
                                      .order_by(DetectionSession.created_at.desc()).limit(10))]
    days_list = [(since + timedelta(days=i)).date().isoformat() for i in range(days)]
    top = sorted(((diseases.name_vi(c), n) for c, n in cls if not diseases.is_healthy(c)), key=lambda x: -x[1])[:8]
    return {"user": next(r for r in list_users() if r["id"] == user_id),
            "per_day": [{"day": d, "n": int(by_day.get(d, 0))} for d in days_list],
            "top_diseases": [{"name": n, "count": c} for n, c in top],
            "gardens": gardens_, "recent": recent}


def overview() -> dict:
    """Thẻ tổng quan cho trang quản trị: số tài khoản, số lần nhận diện, số lá, số phản hồi."""
    with get_db() as db:
        return {"n_users": db.scalar(select(func.count()).select_from(User).where(User.role == "user")),
                "n_active": db.scalar(select(func.count()).select_from(User).where(User.role == "user", User.is_active.is_(True))),
                "n_sessions": db.scalar(select(func.count()).select_from(DetectionSession)),
                "n_batches": db.scalar(select(func.count()).select_from(Batch)),
                "n_boxes": int(db.scalar(select(func.coalesce(func.sum(DetectionSession.num_boxes), 0)))),
                "n_diseased": int(db.scalar(select(func.coalesce(func.sum(DetectionSession.num_diseased), 0)))),
                "n_feedbacks": db.scalar(select(func.count()).select_from(Feedback))}


def list_classes() -> list[dict]:
    with get_db() as db:
        return [{"id": c.id, "name_vi": c.name_vi, "plant": c.plant,
                 "is_healthy": c.is_healthy, "description": c.description, "treatment": c.treatment}
                for c in db.scalars(select(DiseaseClass).order_by(DiseaseClass.id))]


def update_class(class_id: int, name_vi: str | None, plant: str, description: str | None,
                 treatment: str | None) -> None:
    """UC12: chỉ sửa chữ hiển thị; số lớp và chỉ số lớp cố định theo model đã train."""
    if not (name_vi or "").strip():
        raise AdminError("Tên bệnh không được để trống")
    if not (plant or "").strip():
        raise AdminError("Loại cây không được để trống")
    with get_db() as db:
        c = db.get(DiseaseClass, class_id)
        if c is None:
            raise AdminError("Không có lớp này")
        c.name_vi = name_vi.strip()
        c.plant_id = plant_id(db, plant.strip())
        c.description, c.treatment = (description or "").strip() or None, (treatment or "").strip() or None
    diseases.invalidate()
