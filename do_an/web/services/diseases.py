"""Thông tin lớp bệnh dùng chung: lớp nào là lá khỏe, tên tiếng Việt (đọc từ CSDL, có cache)."""
from __future__ import annotations

from collections import Counter

import time

from sqlalchemy import select

import config
from ai.types import Box
from db.models import DiseaseClass
from db.session import get_db

_TTL = 60
_cache: tuple[float, dict[int, tuple[str, str, bool]]] | None = None


def invalidate() -> None:
    """Gọi sau khi quản trị viên sửa lớp bệnh để thấy ngay."""
    global _cache
    _cache = None


def _table() -> dict[int, tuple[str, str, bool]]:
    global _cache
    if _cache is None or time.time() - _cache[0] > _TTL:
        with get_db() as db:
            _cache = (time.time(), {c.id: (c.name_vi, c.plant, c.is_healthy)
                                    for c in db.scalars(select(DiseaseClass))})
    return _cache[1]


def name_vi(cls: int) -> str:
    return _table().get(cls, (config.CLASS_NAMES[cls], "", False))[0]


def plant(cls: int) -> str:
    return _table().get(cls, ("", "", False))[1]


def is_healthy(cls: int) -> bool:
    return _table().get(cls, ("", "", False))[2]


def count_diseased(boxes: list[Box]) -> int:
    """Số hộp thuộc lớp bệnh (theo dự đoán của model, không phải nhãn thật)."""
    return sum(1 for b in boxes if not is_healthy(b.cls))


def main_disease(boxes: list[Box]) -> str | None:
    """Lớp bệnh xuất hiện nhiều nhất trong các hộp; None nếu không có lá bệnh."""
    c = Counter(b.cls for b in boxes if not is_healthy(b.cls))
    return name_vi(c.most_common(1)[0][0]) if c else None
