"""UC01 Trang chủ · UC05 Kết quả thực nghiệm · UC06 Lớp bệnh · cấu hình công khai."""
import yaml
from fastapi import APIRouter

import config
from ai import model_registry
from services import admin

router = APIRouter(prefix="/api", tags=["info"])

HEADLINE = [{"value": "37,82", "label": "S0 · KB1 train thường (mốc so sánh)"},
            {"value": "38,51", "label": "TPE · trial 2 tốt nhất"},
            {"value": "38,71", "label": "Hybrid · TPE → DPO (model trên web)"}]


@router.get("/meta")
def meta():
    return {"model_name": config.MODEL_NAME, "model_val_map": config.MODEL_VAL_MAP, "imgsz": config.IMGSZ,
            "model_ready": model_registry.weight_file() is not None, "device": model_registry.device(),
            "default_conf": config.DEFAULT_CONF, "default_iou": config.DEFAULT_IOU,
            "max_upload_mb": config.MAX_UPLOAD_MB, "max_batch": config.MAX_BATCH,
            "batch_max_side": config.BATCH_MAX_SIDE, "alert_rise": config.ALERT_RISE,
            "match_iou": config.MATCH_IOU, "class_names": config.CLASS_NAMES}


@router.get("/classes")
def classes():
    return [{**c, "image": f"/static/classes/{c['id']:02d}.jpg"} for c in admin.list_classes()]


@router.get("/results")
def results():
    cap_file = config.FIGURE_DIR / "captions.yaml"
    captions = (yaml.safe_load(cap_file.read_text(encoding="utf-8")) if cap_file.is_file() else None) or {}
    files = sorted(p for p in config.FIGURE_DIR.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".svg"))
    return {"headline": HEADLINE, "note": "mAP50–95 (%) trên 479 ảnh validation, YOLOv8n, một seed.",
            "figures": [{"name": p.name, "url": f"/static/figures/{p.name}",
                         "title": captions.get(p.name, {}).get("title", p.stem),
                         "text": captions.get(p.name, {}).get("text")} for p in files]}
