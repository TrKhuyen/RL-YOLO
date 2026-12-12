"""UC11 Quản lí tài khoản + thống kê nhận diện theo tài khoản · UC12 Quản lý lớp bệnh · UC16 Xuất dữ liệu phản hồi. Chỉ quản trị viên."""
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from api.deps import require_admin
from services import admin, diseases, feedback

router = APIRouter(prefix="/api/admin", tags=["admin"], dependencies=[Depends(require_admin)])


class UserPatch(BaseModel):
    is_active: bool


class PasswordIn(BaseModel):
    password: str


class ClassIn(BaseModel):
    name_vi: str | None = None
    plant: str
    description: str | None = None
    treatment: str | None = None


def _a(call, *args):
    try:
        return call(*args)
    except admin.AdminError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/overview")
def overview():
    return admin.overview()


@router.get("/users")
def users():
    return admin.list_users()


@router.get("/users/{user_id}")
def user_detail(user_id: int):
    try:
        return admin.user_detail(user_id)
    except admin.AdminError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.patch("/users/{user_id}")
def patch_user(user_id: int, body: UserPatch, me: dict = Depends(require_admin)):
    _a(admin.set_active, me["id"], user_id, body.is_active)
    return {"ok": True}


@router.post("/users/{user_id}/password")
def reset_password(user_id: int, body: PasswordIn, me: dict = Depends(require_admin)):
    _a(admin.reset_password, me["id"], user_id, body.password)
    return {"ok": True}


@router.delete("/users/{user_id}")
def delete_user(user_id: int, me: dict = Depends(require_admin)):
    return {"deleted_images": _a(admin.delete_user, me["id"], user_id)}


@router.get("/classes")
def classes():
    return admin.list_classes()


@router.put("/classes/{class_id}")
def put_class(class_id: int, body: ClassIn):
    _a(admin.update_class, class_id, body.name_vi, body.plant, body.description, body.treatment)
    return {"ok": True}


@router.get("/feedback/summary")
def summary():
    sm = feedback.summary()
    boxes = sm["boxes"]
    return {"total": sm["total"], "by_verdict": dict(sm["by_verdict"]), "by_class": sm["by_class"].most_common(),
            "n_sessions": sm["n_sessions"], "n_complete": sm["n_complete"], "n_users": sm["n_users"],
            "recent": [{"when": f.created_at.isoformat(timespec="minutes"), "session_id": f.session_id,
                        "verdict": f.verdict, "verdict_vi": feedback.VERDICT_VI[f.verdict],
                        "model_class": diseases.name_vi(boxes[f.detected_box_id].class_id) if f.detected_box_id else None,
                        "correct_class": diseases.name_vi(f.corrected_class_id)
                        if f.corrected_class_id is not None else None} for f in sm["recent"]],
            "export_images": feedback.export_yolo_zip()[1]}


@router.get("/feedback/export.zip")
def export_zip():
    data, _ = feedback.export_yolo_zip()
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="phan_hoi_yolo.zip"'})


@router.get("/feedback/export.jsonl")
def export_jsonl():
    data, _ = feedback.export_pairs_jsonl()
    return Response(data, media_type="application/json",
                    headers={"Content-Disposition": 'attachment; filename="cap_giu_bo.jsonl"'})
