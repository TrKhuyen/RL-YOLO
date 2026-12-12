"""Đăng ký · đăng nhập / đăng xuất · đổi mật khẩu. Phiên = cookie httpOnly chứa JWT."""
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel

from api.deps import COOKIE, optional_user, require_user
from services import auth

router = APIRouter(prefix="/api/auth", tags=["auth"])


class RegisterIn(BaseModel):
    username: str
    email: str
    full_name: str = ""
    password: str
    password2: str


class LoginIn(BaseModel):
    username: str
    password: str


@router.post("/register", status_code=201)
def register(body: RegisterIn):
    try:
        auth.register(body.username, body.email, body.full_name, body.password, body.password2)
    except auth.AuthError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"ok": True}


@router.post("/login")
def login(body: LoginIn, response: Response):
    try:
        user = auth.authenticate(body.username, body.password)
    except auth.AuthError as exc:
        raise HTTPException(401, str(exc)) from exc
    response.set_cookie(COOKIE, auth.make_token(user), httponly=True, samesite="lax",
                        max_age=auth.TOKEN_HOURS * 3600)
    return user


class PasswordIn(BaseModel):
    old_password: str
    new_password: str
    new_password2: str


@router.put("/password")
def change_password(body: PasswordIn, user: dict = Depends(require_user)):
    try:
        auth.change_password(user["id"], body.old_password, body.new_password, body.new_password2)
    except auth.AuthError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"ok": True}


@router.post("/logout")
def logout(response: Response):
    response.delete_cookie(COOKIE)
    return {"ok": True}


@router.get("/me")
def me(user: dict | None = Depends(optional_user)):
    return user      # null khi chưa đăng nhập: frontend dùng để quyết định hiện trang nào
