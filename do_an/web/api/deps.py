"""Phụ thuộc dùng chung của các router: người dùng hiện tại từ cookie JWT."""
from __future__ import annotations

from fastapi import Cookie, HTTPException

from services import auth

COOKIE = "rlyolo_token"


def optional_user(rlyolo_token: str | None = Cookie(default=None)) -> dict | None:
    return auth.user_from_token(rlyolo_token)


def require_user(rlyolo_token: str | None = Cookie(default=None)) -> dict:
    user = auth.user_from_token(rlyolo_token)
    if user is None:
        raise HTTPException(401, "Bạn cần đăng nhập")
    return user


def require_admin(rlyolo_token: str | None = Cookie(default=None)) -> dict:
    user = require_user(rlyolo_token)
    if user["role"] != "admin":
        raise HTTPException(403, "Chỉ quản trị viên được thực hiện")
    return user
