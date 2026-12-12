"""UC02 Nhận diện · UC03 Đối chiếu nhãn · UC04 Tải kết quả · UC14 Camera (ảnh gửi lên như ảnh thường) ·
BR5 khách không lưu gì."""
from __future__ import annotations

import config
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from ai import model_registry
from api import serial
from api.deps import optional_user
from services import gardens, history, inference, matching, renderer

router = APIRouter(prefix="/api", tags=["detect"])


@router.get("/samples")
def samples():
    return [{"name": p.name, "has_label": p.with_suffix(".txt").is_file(), "url": f"/static/samples/{p.name}"}
            for p in sorted(config.SAMPLE_DIR.glob("*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]


@router.post("/detect")
def detect(image: UploadFile | None = File(None), sample: str | None = Form(None),
           label: UploadFile | None = File(None), use_sample_label: bool = Form(True),
           conf: float = Form(config.DEFAULT_CONF), iou: float = Form(config.DEFAULT_IOU),
           garden_id: int | None = Form(None), user: dict | None = Depends(optional_user)):
    if model_registry.weight_file() is None:
        raise HTTPException(503, "Chưa có file model (xem README)")
    if not (0.01 <= conf <= 0.95 and 0.3 <= iou <= 0.9):
        raise HTTPException(400, "Ngưỡng ngoài khoảng cho phép")

    label_text = None
    if sample:                                      # ảnh mẫu trong samples/ (chặn đường dẫn lạ)
        p = (config.SAMPLE_DIR / sample).resolve()
        if p.parent != config.SAMPLE_DIR.resolve() or not p.is_file():
            raise HTTPException(404, "Không có ảnh mẫu này")
        data, name = p.read_bytes(), p.name
        if use_sample_label and p.with_suffix(".txt").is_file():
            label_text = p.with_suffix(".txt").read_text(encoding="utf-8")
    elif image is not None:
        data, name = image.file.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1), image.filename or "anh.jpg"
    else:
        raise HTTPException(400, "Chưa chọn ảnh")
    try:
        arr = inference.read_image(data, name)
    except inference.ImageError as exc:
        raise HTTPException(400, str(exc)) from exc
    if label is not None:
        label_text = label.file.read().decode("utf-8", errors="replace")

    h, w = arr.shape[:2]
    gt, label_error = None, None
    if label_text is not None:
        try:
            gt = matching.parse_labels(label_text, w, h)
        except matching.LabelError as exc:           # nhãn sai: vẫn chạy, chỉ hiển thị dự đoán
            label_error = str(exc)

    r = inference.run(arr, conf, iou, gt)
    if r.error:
        raise HTTPException(500, f"Không chạy được model: {r.error}")

    session_id = None
    if user:                                         # BR5: chỉ người đăng nhập mới được lưu
        if garden_id is not None:                    # BR12: chỉ gắn vào vườn của mình
            try:
                gardens.timeline(garden_id, user["id"])
            except gardens.GardenError as exc:
                raise HTTPException(403, str(exc)) from exc
        session_id = history.save(user["id"], arr, name, conf, iou, r, gt, garden_id=garden_id)
    out = serial.run(r, name, w, h, conf, iou, gt, session_id)
    out["label_error"] = label_error
    out["export_json"] = renderer.to_json(name, conf, iou, r)
    return out
