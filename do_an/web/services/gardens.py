"""GardenService: quản lý vườn và diễn biến tỉ lệ lá bệnh theo thời gian (UC17, BR12, BR13)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select

import config
from db.models import Batch, DetectedBox, DetectionSession, Garden
from db.session import get_db
from services import diseases


class GardenError(ValueError):
    pass


@dataclass
class Point:
    """Một mốc trên biểu đồ: một lần nhận diện lẻ hoặc cả một lô."""
    when: datetime
    label: str
    n_images: int
    n_boxes: int
    n_diseased: int
    batch_id: int | None = None     # mốc là một lô
    session_id: int | None = None   # mốc là một lần nhận diện lẻ

    @property
    def ratio(self) -> float | None:
        return self.n_diseased / self.n_boxes if self.n_boxes else None


def _own(db, garden_id: int, user_id: int) -> Garden:
    g = db.get(Garden, garden_id)
    if g is None or g.user_id != user_id:          # BR12
        raise GardenError("Không có quyền với vườn này")
    return g


def list_by_user(user_id: int) -> list[Garden]:
    with get_db() as db:
        return list(db.scalars(select(Garden).where(Garden.user_id == user_id).order_by(Garden.name)))


def save(user_id: int, name: str, location: str | None, note: str | None,
         garden_id: int | None = None) -> int:
    name = (name or "").strip()
    if not 1 <= len(name) <= 100:
        raise GardenError("Tên vườn 1–100 ký tự")
    with get_db() as db:
        dup = db.scalar(select(Garden.id).where(Garden.user_id == user_id,
                                                func.lower(Garden.name) == name.lower()))
        if dup and dup != garden_id:
            raise GardenError("Bạn đã có vườn trùng tên")
        g = _own(db, garden_id, user_id) if garden_id else Garden(user_id=user_id)
        g.name = name
        g.location, g.note = (location or "").strip() or None, (note or "").strip() or None
        db.add(g)
        db.flush()
        return g.id


def delete(garden_id: int, user_id: int) -> None:
    """Xóa vườn; các lần nhận diện giữ lại, chỉ bỏ gắn vườn (ON DELETE SET NULL)."""
    with get_db() as db:
        db.delete(_own(db, garden_id, user_id))


def timeline(garden_id: int, user_id: int) -> list[Point]:
    """Các mốc theo thời gian: mỗi lô là một mốc, mỗi lần nhận diện lẻ là một mốc."""
    with get_db() as db:
        _own(db, garden_id, user_id)
        pts = [Point(b.created_at, b.name or f"Lô #{b.id}", b.num_images, b.num_boxes, b.num_diseased,
                     batch_id=b.id)
               for b in db.scalars(select(Batch).where(Batch.garden_id == garden_id))]
        singles = db.scalars(select(DetectionSession).where(DetectionSession.garden_id == garden_id,
                                                            DetectionSession.batch_id.is_(None)))
        pts += [Point(s.created_at, s.image_name or f"Lần #{s.id}", 1, s.num_boxes, s.num_diseased or 0,
                      session_id=s.id)
                for s in singles]
    return sorted(pts, key=lambda p: p.when)


def alert(points: list[Point]) -> str | None:
    """BR13: cảnh báo khi tỉ lệ lá bệnh của mốc mới nhất tăng ≥ ALERT_RISE so với mốc trước."""
    rated = [p for p in points if p.ratio is not None]
    if len(rated) < 2:
        return None
    prev, last = rated[-2], rated[-1]
    rise = last.ratio - prev.ratio
    if rise >= config.ALERT_RISE:
        return (f"Tỉ lệ lá bệnh tăng {rise * 100:.0f} điểm % "
                f"({prev.ratio * 100:.0f}% → {last.ratio * 100:.0f}%) so với lần trước")
    return None


def overview(user_id: int) -> list[dict]:
    """Thẻ tổng quan mỗi vườn: số mốc, tỉ lệ gần nhất, cảnh báo, bệnh chính."""
    out = []
    for g in list_by_user(user_id):
        pts = timeline(g.id, user_id)
        last = next((p for p in reversed(pts) if p.ratio is not None), None)
        out.append({"garden": g, "n_points": len(pts), "n_images": sum(p.n_images for p in pts),
                    "last_ratio": last.ratio if last else None,
                    "last_when": pts[-1].when if pts else None, "alert": alert(pts),
                    "main": main_diseases(g.id, user_id, 1), "plants": plants_seen(g.id)})
    return out


def plants_seen(garden_id: int) -> list[str]:
    """Loại cây của vườn: không lưu, suy ra từ các lá đã phát hiện trong vườn."""
    with get_db() as db:
        cls = db.scalars(select(DetectedBox.class_id).join(DetectionSession)
                         .where(DetectionSession.garden_id == garden_id).distinct())
        return sorted({diseases.plant(k) for k in cls})


def main_diseases(garden_id: int, user_id: int, top: int = 5) -> list[tuple[str, int]]:
    """Các bệnh gặp nhiều nhất trong vườn (đếm hộp dự đoán)."""
    with get_db() as db:
        _own(db, garden_id, user_id)
        cls = db.scalars(select(DetectedBox.class_id).join(DetectionSession)
                         .where(DetectionSession.garden_id == garden_id))
        c = Counter(diseases.name_vi(k) for k in cls if not diseases.is_healthy(k))
    return c.most_common(top)
