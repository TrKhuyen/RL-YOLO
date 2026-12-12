"""Lớp thực thể (SQLAlchemy). Tên bảng, tên cột trong CSDL theo PTTK/07_thiet_ke_csdl.md (Hình 7.1);
tên thuộc tính Python giữ như cũ để services và API không phải sửa."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (Boolean, CheckConstraint, DateTime, Float, ForeignKey, Integer,
                        String, Text, UniqueConstraint, select)
from sqlalchemy.dialects import mysql
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

# Thời điểm: MySQL lưu đến phần triệu giây; SQLite dùng kiểu thường.
TS = DateTime().with_variant(mysql.DATETIME(fsp=6), "mysql")


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "tblThanhVien"
    __table_args__ = (CheckConstraint("vaitro IN ('user','admin')", name="ck_vaitro"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column("tendangnhap", String(30), unique=True, nullable=False)
    email: Mapped[str] = mapped_column("email", String(100), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column("matkhau", String(100), nullable=False)
    full_name: Mapped[str] = mapped_column("hoten", String(100), nullable=False)
    role: Mapped[str] = mapped_column("vaitro", String(10), nullable=False, default="user")
    is_active: Mapped[bool] = mapped_column("trangthai", Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column("ngaytao", TS, nullable=False, default=datetime.now)

    sessions: Mapped[list["DetectionSession"]] = relationship(
        back_populates="user", cascade="all, delete-orphan")
    gardens: Mapped[list["Garden"]] = relationship(back_populates="user",
                                                   cascade="all, delete-orphan")

    def is_admin(self) -> bool:
        return self.role == "admin"


class Plant(Base):
    __tablename__ = "tblLoaiCay"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column("ten", String(50), unique=True, nullable=False)


def plant_id(db: Session, name: str) -> int:
    """Id của loại cây theo tên; chưa có thì tạo (người dùng gõ loại cây tự do khi tạo vườn)."""
    p = db.scalar(select(Plant).where(Plant.name == name))
    if p is None:
        p = Plant(name=name)
        db.add(p)
        db.flush()
    return p.id


class Garden(Base):
    __tablename__ = "tblVuon"
    __table_args__ = (UniqueConstraint("tblThanhVienid", "ten", name="uq_vuon_ten"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column("tblThanhVienid", ForeignKey("tblThanhVien.id", ondelete="CASCADE"),
                                         nullable=False, index=True)
    name: Mapped[str] = mapped_column("ten", String(100), nullable=False)
    location: Mapped[str | None] = mapped_column("vitri", String(200))
    note: Mapped[str | None] = mapped_column("ghichu", Text)
    created_at: Mapped[datetime] = mapped_column("ngaytao", TS, nullable=False, default=datetime.now)

    user: Mapped[User] = relationship(back_populates="gardens")


class Batch(Base):
    __tablename__ = "tblDotKiemTra"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column("tblThanhVienid", ForeignKey("tblThanhVien.id", ondelete="CASCADE"),
                                         nullable=False, index=True)
    garden_id: Mapped[int | None] = mapped_column("tblVuonid", ForeignKey("tblVuon.id", ondelete="SET NULL"))
    name: Mapped[str | None] = mapped_column("ten", String(200))
    num_images: Mapped[int] = mapped_column("soluonganh", Integer, nullable=False)
    num_boxes: Mapped[int] = mapped_column("sola", Integer, nullable=False)
    num_diseased: Mapped[int] = mapped_column("solabenh", Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column("thoidiem", TS, nullable=False, default=datetime.now,
                                                 index=True)


class DiseaseClass(Base):
    __tablename__ = "tblBenh"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    name_vi: Mapped[str] = mapped_column("ten", String(100), nullable=False)
    plant_id: Mapped[int] = mapped_column("tblLoaiCayid", ForeignKey("tblLoaiCay.id", ondelete="RESTRICT"),
                                          nullable=False)
    is_healthy: Mapped[bool] = mapped_column("khoe", Boolean, nullable=False)
    description: Mapped[str | None] = mapped_column("mota", Text)
    treatment: Mapped[str | None] = mapped_column("cachxuly", Text)

    plant_ref: Mapped[Plant] = relationship(lazy="joined")

    @property
    def plant(self) -> str:
        return self.plant_ref.name


class DetectionSession(Base):
    __tablename__ = "tblLanNhanDien"
    __table_args__ = (
        CheckConstraint("nguongtincay BETWEEN 0.01 AND 0.95 AND nguongiou BETWEEN 0.3 AND 0.9",
                        name="ck_nguong"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column("tblThanhVienid", ForeignKey("tblThanhVien.id", ondelete="CASCADE"),
                                         nullable=False, index=True)
    image_path: Mapped[str] = mapped_column("duongdananh", String(255), nullable=False)
    image_name: Mapped[str | None] = mapped_column("tenanh", String(255))
    image_width: Mapped[int] = mapped_column("chieurong", Integer, nullable=False)
    image_height: Mapped[int] = mapped_column("chieucao", Integer, nullable=False)
    conf_threshold: Mapped[float] = mapped_column("nguongtincay", Float, nullable=False)
    iou_threshold: Mapped[float] = mapped_column("nguongiou", Float, nullable=False)
    has_ground_truth: Mapped[bool] = mapped_column("conhanthat", Boolean, nullable=False, default=False)
    inference_ms: Mapped[float] = mapped_column("thoigianchay", Float, nullable=False)
    # Các cột lưu sẵn (dẫn xuất), xem CHUYEN_MYSQL.md mục 7
    num_boxes: Mapped[int] = mapped_column("sola", Integer, nullable=False)
    num_diseased: Mapped[int | None] = mapped_column("solabenh", Integer)
    tp: Mapped[int | None] = mapped_column("tp", Integer)
    fp: Mapped[int | None] = mapped_column("fp", Integer)
    fn: Mapped[int | None] = mapped_column("fn", Integer)
    precision: Mapped[float | None] = mapped_column("dochinhxac", Float)
    recall: Mapped[float | None] = mapped_column("dophu", Float)
    f1: Mapped[float | None] = mapped_column("f1", Float)
    garden_id: Mapped[int | None] = mapped_column("tblVuonid", ForeignKey("tblVuon.id", ondelete="SET NULL"),
                                                  index=True)
    batch_id: Mapped[int | None] = mapped_column("tblDotKiemTraid",
                                                 ForeignKey("tblDotKiemTra.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column("thoidiem", TS, nullable=False, default=datetime.now,
                                                 index=True)

    user: Mapped[User] = relationship(back_populates="sessions")
    feedbacks: Mapped[list["Feedback"]] = relationship(back_populates="session",
                                                       cascade="all, delete-orphan")
    boxes: Mapped[list["DetectedBox"]] = relationship(back_populates="session",
                                                      cascade="all, delete-orphan")
    gt_boxes: Mapped[list["GroundTruthBox"]] = relationship(back_populates="session",
                                                            cascade="all, delete-orphan")


class DetectedBox(Base):
    __tablename__ = "tblLaPhatHien"
    __table_args__ = (
        CheckConstraint("ketqua IS NULL OR ketqua IN ('TP','FP_WRONG_CLASS','FP_BACKGROUND')",
                        name="ck_ketqua"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        "tblLanNhanDienid", ForeignKey("tblLanNhanDien.id", ondelete="CASCADE"), nullable=False)
    class_id: Mapped[int] = mapped_column("tblBenhid", ForeignKey("tblBenh.id"), nullable=False)
    confidence: Mapped[float] = mapped_column("dotincay", Float, nullable=False)
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)
    match_status: Mapped[str | None] = mapped_column("ketqua", String(20))
    iou_with_gt: Mapped[float | None] = mapped_column("iou", Float)

    session: Mapped[DetectionSession] = relationship(back_populates="boxes")


class GroundTruthBox(Base):
    __tablename__ = "tblNhanThat"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        "tblLanNhanDienid", ForeignKey("tblLanNhanDien.id", ondelete="CASCADE"), nullable=False)
    class_id: Mapped[int] = mapped_column("tblBenhid", ForeignKey("tblBenh.id"), nullable=False)
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)
    is_matched: Mapped[bool] = mapped_column("daghep", Boolean, nullable=False, default=False)

    session: Mapped[DetectionSession] = relationship(back_populates="gt_boxes")


class Feedback(Base):
    """Phản hồi về một lá phát hiện, hoặc một lá bị bỏ sót (loai = missed)."""
    __tablename__ = "tblPhanHoi"
    __table_args__ = (
        CheckConstraint("loai IN ('correct','wrong','relabel','missed')", name="ck_loai"),
        UniqueConstraint("tblLaPhatHienid", name="uq_ph_la"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        "tblLanNhanDienid", ForeignKey("tblLanNhanDien.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id: Mapped[int] = mapped_column("tblThanhVienid", ForeignKey("tblThanhVien.id", ondelete="CASCADE"),
                                         nullable=False)
    detected_box_id: Mapped[int | None] = mapped_column(
        "tblLaPhatHienid", ForeignKey("tblLaPhatHien.id", ondelete="CASCADE"))
    verdict: Mapped[str] = mapped_column("loai", String(10), nullable=False)
    corrected_class_id: Mapped[int | None] = mapped_column("tblBenhid", ForeignKey("tblBenh.id"))
    x1: Mapped[float | None] = mapped_column(Float)
    y1: Mapped[float | None] = mapped_column(Float)
    x2: Mapped[float | None] = mapped_column(Float)
    y2: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column("thoidiem", TS, nullable=False, default=datetime.now)

    session: Mapped[DetectionSession] = relationship(back_populates="feedbacks")
