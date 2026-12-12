"""Sinh frontend/src/homeData.json: hộp nhận diện thật (từ tests/baseline) để Trang chủ vẽ, không phải ảnh minh họa."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
import config
from ai.types import Box, RunResult
from db.seed import CLASS_INFO
from services import matching

base = json.loads((Path(__file__).parent / "baseline" / "samples.json").read_text())
out = {}
for name in ("tao_gi_sat.jpg", "ca_chua_kham.jpg"):
    p = config.SAMPLE_DIR / name
    w, h = Image.open(p).size
    gt = matching.parse_labels(p.with_suffix(".txt").read_text(), w, h)
    r = RunResult(boxes=[Box(c, cf, x1, y1, x2, y2) for c, cf, x1, y1, x2, y2 in base[name]["boxes"]])
    matching.match(r, gt)
    row = lambda b: {"cls": b.cls, "vi": CLASS_INFO[b.cls][0], "conf": b.conf, "x1": round(b.x1), "y1": round(b.y1), "x2": round(b.x2), "y2": round(b.y2), "status": b.status}
    out[name] = {"w": w, "h": h, "boxes": [row(b) for b in r.boxes], "fn": [row(g) for g in r.gt_status if g.status == "FN"],
                 "tp": r.tp, "fp": r.fp, "fn_n": r.fn, "n_diseased": sum(1 for b in r.boxes if not CLASS_INFO[b.cls][2])}
Path(__file__).resolve().parents[1].joinpath("frontend/src/homeData.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print({k: (v["w"], v["h"], len(v["boxes"]), len(v["fn"]), v["tp"], v["fp"], v["fn_n"]) for k, v in out.items()})
