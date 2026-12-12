"""Mọi test chạy trên CSDL + thư mục upload tạm, không đụng dữ liệu thật.
Phải đặt biến môi trường TRƯỚC khi import config / db."""
import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="rlyolo_test_"))
os.environ["RLYOLO_DB"] = str(_TMP / "test.db")
os.environ["RLYOLO_UPLOADS"] = str(_TMP / "uploads")
# Test xóa và tạo lại toàn bộ bảng: không bao giờ chạy trên CSDL thật trong RLYOLO_DB_URL.
# Muốn test trên MySQL thì đặt RLYOLO_TEST_DB_URL tới database riêng (vd. rlyolo_test).
os.environ.pop("RLYOLO_DB_URL", None)
if os.environ.get("RLYOLO_TEST_DB_URL"):
    os.environ["RLYOLO_DB_URL"] = os.environ["RLYOLO_TEST_DB_URL"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import functools  # noqa: E402

import bcrypt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

bcrypt.gensalt = functools.partial(bcrypt.gensalt, rounds=4)   # test nhanh; chạy thật vẫn 12 vòng

from ai.types import Box, RunResult  # noqa: E402
from db.models import Base  # noqa: E402
from db.session import engine, init_db  # noqa: E402
from services import auth, diseases  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_db():
    Base.metadata.drop_all(engine)
    init_db()                       # tạo bảng + seed 28 lớp + admin/demo
    auth.reset_lockouts()
    diseases.invalidate()
    yield


@pytest.fixture
def make_user():
    n = [0]

    def _make(role="user"):
        n[0] += 1
        name = f"user{n[0]:03d}"
        auth.register(name, f"{name}@x.vn", "Người thử", "matkhau123", "matkhau123")
        if role == "admin":
            from db.models import User
            from db.session import get_db
            with get_db() as db:
                db.query(User).filter_by(username=name).one().role = "admin"
        return auth.authenticate(name, "matkhau123")
    return _make


@pytest.fixture
def image():
    return np.zeros((200, 300, 3), dtype=np.uint8)


def run_with(*boxes: Box) -> RunResult:
    return RunResult(boxes=list(boxes), inference_ms=5.0)
