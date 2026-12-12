"""UC13 Nhận diện hàng loạt (BR10). Chạy nền trong một thread; frontend hỏi tiến độ mỗi ~1 giây."""
from __future__ import annotations

import io
import threading
import uuid
from collections import OrderedDict

import config
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image

from ai import model_registry
from api import serial
from api.deps import optional_user
from services import batch, gardens

router = APIRouter(prefix="/api/batches", tags=["batch"])

# shortcut: job nằm trong bộ nhớ tiến trình (mất khi khởi động lại), giữ 8 job gần nhất; cần Redis/DB nếu chạy nhiều worker.
_JOBS: "OrderedDict[str, dict]" = OrderedDict()
_KEEP = 8
_lock = threading.Lock()


def _work(job: dict, items, conf: float, iou: float, user: dict | None, garden_id: int | None, name: str | None):
    def progress(frac: float, text: str):
        job["progress"], job["message"] = frac, text
    try:
        results, summary = batch.run_batch(items, conf, iou, progress)
        job.update(results=results, summary=summary)
        if user and summary.n_images > summary.n_failed:        # BR5: khách không lưu
            job["saved_batch_id"] = batch.save_batch(user["id"], garden_id, name, results, summary, conf, iou)
        job["status"] = "done"
    except Exception as exc:  # noqa: BLE001 — báo lỗi cho frontend thay vì để thread chết im lặng
        job.update(status="error", message=f"{type(exc).__name__}: {exc}")


@router.post("", status_code=202)
def start(files: list[UploadFile] = File(...), conf: float = Form(config.DEFAULT_CONF),
          iou: float = Form(config.DEFAULT_IOU), garden_id: int | None = Form(None),
          name: str | None = Form(None), user: dict | None = Depends(optional_user)):
    if model_registry.weight_file() is None:
        raise HTTPException(503, "Chưa có file model (xem README)")
    if garden_id is not None:
        if not user:
            garden_id = None
        else:
            try:
                gardens.timeline(garden_id, user["id"])         # BR12
            except gardens.GardenError as exc:
                raise HTTPException(403, str(exc)) from exc
    items, notes = batch.collect([(f.filename or "", f.file.read()) for f in files])
    if not items:
        raise HTTPException(400, "Không có ảnh JPG / PNG nào để nhận diện")
    job = {"id": uuid.uuid4().hex, "status": "running", "progress": 0.0, "message": "Đang nạp model…",
           "notes": notes, "conf": conf, "iou": iou, "results": [], "summary": None, "saved_batch_id": None}
    with _lock:
        _JOBS[job["id"]] = job
        while len(_JOBS) > _KEEP:
            _JOBS.popitem(last=False)
    threading.Thread(target=_work, args=(job, items, conf, iou, user, garden_id, name), daemon=True).start()
    return {"job_id": job["id"]}


def _job(job_id: str) -> dict:
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Không có lô này (có thể đã hết hạn)")
    return job


@router.get("/jobs/{job_id}")
def status(job_id: str):
    job = _job(job_id)
    out = {"status": job["status"], "progress": job["progress"], "message": job["message"], "notes": job["notes"],
           "saved_batch_id": job["saved_batch_id"], "summary": None, "items": []}
    if job["status"] == "done":
        s = job["summary"]
        out["summary"] = {"n_images": s.n_images, "n_failed": s.n_failed, "n_boxes": s.n_boxes,
                          "n_diseased": s.n_diseased, "ratio": s.ratio, "total_ms": s.total_ms,
                          "by_class": s.by_class.most_common(8)}
        out["items"] = [{"index": k, "name": it.name, "ok": it.ok, "error": it.error, "n_boxes": it.n_boxes,
                         "n_diseased": it.n_diseased, "main_disease": it.main_disease,
                         "ms": it.run.inference_ms if it.ok else None,
                         "width": it.image.shape[1] if it.image is not None else None,
                         "height": it.image.shape[0] if it.image is not None else None,
                         "boxes": [serial.box(b) for b in it.run.boxes] if it.ok else []}
                        for k, it in enumerate(job["results"])]
    return out


@router.get("/jobs/{job_id}/items/{index}/image")
def item_image(job_id: str, index: int):
    job = _job(job_id)
    try:
        it = job["results"][index]
    except IndexError as exc:
        raise HTTPException(404, "Không có ảnh này") from exc
    if it.image is None:
        raise HTTPException(404, "Ảnh lỗi, không có hình")
    buf = io.BytesIO()
    Image.fromarray(it.image).save(buf, format="JPEG", quality=88)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"})


@router.get("/jobs/{job_id}/csv")
def csv_file(job_id: str):
    job = _job(job_id)
    if job["status"] != "done":
        raise HTTPException(409, "Lô chưa xong")
    return Response(batch.to_csv(job["results"]), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="nhan_dien_hang_loat.csv"'})
