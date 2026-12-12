"""Nạp dữ liệu ban đầu: 28 lớp bệnh và hai tài khoản thử."""
from __future__ import annotations

import bcrypt
from sqlalchemy import select

import config
from db.models import DiseaseClass, User, plant_id
from db.session import get_db

# (tên tiếng Việt, loại cây, khỏe?, mô tả ngắn)
CLASS_INFO = [
    ("Lá táo bị bệnh ghẻ", "Táo", False, "Bệnh ghẻ táo do nấm Venturia inaequalis: đốm màu ô-liu đến nâu đen trên lá."),
    ("Lá táo khỏe", "Táo", True, "Lá táo bình thường."),
    ("Lá táo bị bệnh gỉ sắt", "Táo", False, "Bệnh gỉ sắt táo: do nấm, mặt lá nổi đốm vàng cam, về sau có chấm đen ở giữa; gọi là gỉ sắt vì màu giống gỉ sắt."),
    ("Lá ớt chuông khỏe", "Ớt chuông", True, "Lá ớt chuông bình thường."),
    ("Lá ớt chuông bị đốm lá", "Ớt chuông", False, "Đốm lá vi khuẩn: đốm nhỏ sũng nước rồi chuyển nâu."),
    ("Lá việt quất khỏe", "Việt quất", True, "Lá việt quất bình thường."),
    ("Lá anh đào khỏe", "Anh đào", True, "Lá anh đào bình thường."),
    ("Lá ngô bị đốm xám", "Ngô", False, "Bệnh đốm xám lá ngô: vết dài màu xám nâu chạy dọc gân lá."),
    ("Lá ngô bị cháy lá", "Ngô", False, "Bệnh cháy lá ngô: vết bệnh hình thoi dài màu xám xanh đến nâu."),
    ("Lá ngô bị bệnh gỉ sắt", "Ngô", False, "Bệnh gỉ sắt ngô: do nấm, hai mặt lá nổi ổ bào tử nhỏ màu nâu đỏ như gỉ sắt."),
    ("Lá đào khỏe", "Đào", True, "Lá đào bình thường."),
    ("Lá khoai tây khỏe", "Khoai tây", True, "Lá khoai tây bình thường."),
    ("Lá khoai tây bị bệnh sớm", "Khoai tây", False, "Bệnh mốc sớm (Alternaria): đốm nâu có vòng đồng tâm."),
    ("Lá khoai tây bị mốc sương", "Khoai tây", False, "Bệnh mốc sương (Phytophthora infestans): mảng sũng nước lan nhanh."),
    ("Lá mâm xôi khỏe", "Mâm xôi", True, "Lá mâm xôi bình thường."),
    ("Lá đậu tương khỏe", "Đậu tương", True, "Lá đậu tương bình thường."),
    ("Lá bí bị phấn trắng", "Bí", False, "Bệnh phấn trắng: lớp bột trắng phủ trên mặt lá."),
    ("Lá dâu tây khỏe", "Dâu tây", True, "Lá dâu tây bình thường."),
    ("Lá cà chua bị bệnh sớm", "Cà chua", False, "Bệnh mốc sớm (Alternaria): đốm nâu có vòng đồng tâm, thường ở lá già."),
    ("Lá cà chua bị đốm Septoria", "Cà chua", False, "Đốm lá Septoria: nhiều đốm nhỏ tròn, tâm xám, viền sẫm."),
    ("Lá cà chua khỏe", "Cà chua", True, "Lá cà chua bình thường."),
    ("Lá cà chua bị đốm vi khuẩn", "Cà chua", False, "Đốm vi khuẩn: đốm nhỏ sẫm màu, có thể có quầng vàng."),
    ("Lá cà chua bị mốc sương", "Cà chua", False, "Bệnh mốc sương (Phytophthora infestans): mảng nâu sẫm lan rộng."),
    ("Lá cà chua bị virus khảm", "Cà chua", False, "Virus khảm: lá loang lổ xanh đậm xanh nhạt, có thể nhăn."),
    ("Lá cà chua bị virus vàng xoăn", "Cà chua", False, "Virus vàng xoăn lá: lá vàng, quăn lên, cây còi."),
    ("Lá cà chua bị nấm mốc lá", "Cà chua", False, "Bệnh nấm mốc lá: đốm vàng mặt trên, lớp mốc mặt dưới."),
    ("Lá nho khỏe", "Nho", True, "Lá nho bình thường."),
    ("Lá nho bị thối đen", "Nho", False, "Bệnh thối đen nho: đốm nâu đỏ có viền sẫm trên lá."),
]


def _hash(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()


def seed_if_empty() -> None:
    with get_db() as db:
        if db.scalar(select(DiseaseClass.id).limit(1)) is None:
            for i, (_, (vi, plant, healthy, desc)) in enumerate(zip(config.CLASS_NAMES, CLASS_INFO)):
                db.add(DiseaseClass(id=i, name_vi=vi, plant_id=plant_id(db, plant),
                                    is_healthy=healthy, description=desc))

        if db.scalar(select(User.id).limit(1)) is None:
            db.add(User(username="admin", email="admin@rlyolo.local", full_name="Quản trị viên",
                        password_hash=_hash("admin123"), role="admin"))
            db.add(User(username="demo", email="demo@rlyolo.local", full_name="Người dùng thử",
                        password_hash=_hash("demo1234"), role="user"))
