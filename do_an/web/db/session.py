"""Kết nối CSDL (MySQL hoặc SQLite, theo config.DB_URL) và tạo bảng."""
from __future__ import annotations

from contextlib import contextmanager

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

import config
from db.models import Base

config.DATA_DIR.mkdir(parents=True, exist_ok=True)
# pool_pre_ping / pool_recycle: MySQL tự cắt kết nối để lâu không dùng; kiểm tra và mở lại thay vì báo lỗi
engine = create_engine(config.DB_URL, future=True, pool_pre_ping=True, pool_recycle=3600)

if engine.dialect.name == "sqlite":
    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _):
        # SQLite mặc định tắt khóa ngoại; bật để ON DELETE CASCADE/RESTRICT có hiệu lực
        dbapi_conn.execute("PRAGMA foreign_keys = ON")


SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def get_db():
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    Base.metadata.create_all(engine)
    from db.seed import seed_if_empty
    seed_if_empty()
