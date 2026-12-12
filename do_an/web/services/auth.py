"""AuthService: đăng ký, đăng nhập, phân quyền (UC08, UC09, BR6). Không phụ thuộc framework giao diện.

Phiên đăng nhập là JWT (cookie httpOnly do tầng API đặt), nên tải lại trang vẫn còn đăng nhập.
Bộ đếm sai mật khẩu đếm theo tài khoản, lưu trong bộ nhớ tiến trình (đủ cho một máy demo).
"""
from __future__ import annotations

import re
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from sqlalchemy import or_, select

import config
from db.models import User
from db.session import get_db

USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{4,30}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_FAILS, LOCK_SECONDS = 5, 60
TOKEN_HOURS = 12


class AuthError(ValueError):
    pass


# ---------------- khóa đăng nhập theo tài khoản ----------------
_lock = threading.Lock()
_fails: dict[str, int] = {}
_locked_until: dict[str, float] = {}


def _check_locked(username: str) -> None:
    with _lock:
        until = _locked_until.get(username)
        if until and time.time() < until:
            raise AuthError(f"Sai quá {MAX_FAILS} lần. Thử lại sau {int(until - time.time()) + 1} giây")


def _register_fail(username: str) -> None:
    with _lock:
        _fails[username] = _fails.get(username, 0) + 1
        if _fails[username] >= MAX_FAILS:   # khóa 1 phút rồi đếm lại từ đầu
            _locked_until[username] = time.time() + LOCK_SECONDS
            _fails[username] = 0
            raise AuthError(f"Sai quá {MAX_FAILS} lần. Thử lại sau {LOCK_SECONDS} giây")


def reset_lockouts() -> None:
    with _lock:
        _fails.clear()
        _locked_until.clear()


# ---------------- đăng ký / đăng nhập ----------------
def register(username: str, email: str, full_name: str, password: str, password2: str) -> None:
    if not USERNAME_RE.match(username):
        raise AuthError("Tên đăng nhập 4–30 ký tự, chỉ gồm chữ, số, dấu gạch dưới")
    if not EMAIL_RE.match(email):
        raise AuthError("Email không hợp lệ")
    full_name = (full_name or "").strip()
    if not 1 <= len(full_name) <= 100:
        raise AuthError("Nhập họ tên (tối đa 100 ký tự)")
    if len(password) < 8:
        raise AuthError("Mật khẩu tối thiểu 8 ký tự")
    if password != password2:
        raise AuthError("Hai lần nhập mật khẩu không khớp")
    with get_db() as db:
        if db.scalar(select(User.id).where(or_(User.username == username, User.email == email))):
            raise AuthError("Tên đăng nhập hoặc email đã được sử dụng")
        db.add(User(username=username, email=email, full_name=full_name,
                    password_hash=bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()))


def authenticate(username: str, password: str) -> dict:
    """Kiểm tra tên đăng nhập + mật khẩu, trả về thông tin người dùng. Ném AuthError nếu sai / bị khóa."""
    _check_locked(username)
    with get_db() as db:
        user = db.scalar(select(User).where(User.username == username))
        if user is None or not bcrypt.checkpw(password.encode(), user.password_hash.encode()):
            _register_fail(username)
            raise AuthError("Sai tên đăng nhập hoặc mật khẩu")
        if not user.is_active:
            raise AuthError("Tài khoản đã bị khóa")
        info = user_info(user)
    with _lock:
        _fails.pop(username, None)
    return info


def change_password(user_id: int, old: str, new: str, new2: str) -> None:
    """Thành viên tự đổi mật khẩu: phải nhập đúng mật khẩu cũ."""
    if len(new) < 8:
        raise AuthError("Mật khẩu mới tối thiểu 8 ký tự")
    if new != new2:
        raise AuthError("Hai lần nhập mật khẩu mới không khớp")
    if new == old:
        raise AuthError("Mật khẩu mới phải khác mật khẩu cũ")
    with get_db() as db:
        user = db.get(User, user_id)
        if user is None or not bcrypt.checkpw(old.encode(), user.password_hash.encode()):
            raise AuthError("Mật khẩu hiện tại không đúng")
        user.password_hash = bcrypt.hashpw(new.encode(), bcrypt.gensalt()).decode()


def user_info(user: User) -> dict:
    return {"id": user.id, "username": user.username, "full_name": user.full_name,
            "email": user.email, "role": user.role}


def get_user(user_id: int) -> dict | None:
    """Người dùng đang hoạt động theo id (None nếu không có hoặc bị khóa)."""
    with get_db() as db:
        u = db.get(User, user_id)
        return user_info(u) if u and u.is_active else None


# ---------------- JWT ----------------
def _secret() -> str:
    if config.SECRET_FILE.is_file():
        return config.SECRET_FILE.read_text().strip()
    config.SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_hex(32)
    config.SECRET_FILE.write_text(key)
    return key


def make_token(user: dict) -> str:
    exp = datetime.now(timezone.utc) + timedelta(hours=TOKEN_HOURS)
    return jwt.encode({"sub": str(user["id"]), "exp": exp}, _secret(), algorithm="HS256")


def user_from_token(token: str | None) -> dict | None:
    """Giải JWT rồi đọc lại người dùng từ CSDL (để khóa tài khoản / đổi quyền có hiệu lực ngay)."""
    if not token:
        return None
    try:
        data = jwt.decode(token, _secret(), algorithms=["HS256"])
        return get_user(int(data["sub"]))
    except (jwt.PyJWTError, ValueError, KeyError):
        return None
