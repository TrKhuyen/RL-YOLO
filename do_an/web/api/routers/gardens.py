"""UC17 Vườn và diễn biến tỉ lệ lá bệnh (BR12, BR13)."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

import config
from api import serial
from api.deps import require_user
from services import gardens

router = APIRouter(prefix="/api/gardens", tags=["gardens"])


class GardenIn(BaseModel):
    name: str
    location: str | None = None
    note: str | None = None


def _g(call, *args, **kw):
    try:
        return call(*args, **kw)
    except gardens.GardenError as exc:
        raise HTTPException(403 if "quyền" in str(exc) else 400, str(exc)) from exc


@router.get("")
def overview(user: dict = Depends(require_user)):
    return [{**serial.garden(c["garden"]), "n_points": c["n_points"], "n_images": c["n_images"],
             "last_ratio": c["last_ratio"], "last_when": c["last_when"].isoformat() if c["last_when"] else None,
             "alert": c["alert"], "plants": c["plants"], "main": c["main"][0][0] if c["main"] else None}
            for c in gardens.overview(user["id"])]


@router.post("", status_code=201)
def create(body: GardenIn, user: dict = Depends(require_user)):
    return {"id": _g(gardens.save, user["id"], body.name, body.location, body.note)}


@router.put("/{garden_id}")
def update(garden_id: int, body: GardenIn, user: dict = Depends(require_user)):
    _g(gardens.save, user["id"], body.name, body.location, body.note, garden_id)
    return {"id": garden_id}


@router.delete("/{garden_id}", status_code=204)
def remove(garden_id: int, user: dict = Depends(require_user)):
    _g(gardens.delete, garden_id, user["id"])


@router.get("/{garden_id}/timeline")
def timeline(garden_id: int, user: dict = Depends(require_user)):
    pts = _g(gardens.timeline, garden_id, user["id"])
    return {"alert": gardens.alert(pts), "alert_rise": config.ALERT_RISE,
            "top_diseases": [{"name": n, "count": c} for n, c in _g(gardens.main_diseases, garden_id, user["id"])],
            "points": [{"when": p.when.isoformat(timespec="seconds"), "label": p.label, "n_images": p.n_images,
                        "n_boxes": p.n_boxes, "n_diseased": p.n_diseased, "ratio": p.ratio,
                        "batch_id": p.batch_id, "session_id": p.session_id} for p in pts]}
