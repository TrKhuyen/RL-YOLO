"""Chạy model trên samples/ và ghi số liệu nền để so với bản API (tests/baseline/samples.json)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from services import inference, matching

out = {}
for img in sorted(config.SAMPLE_DIR.glob("*.jpg")):
    arr = inference.read_image(img.read_bytes(), img.name)
    h, w = arr.shape[:2]
    gt = matching.parse_labels(img.with_suffix(".txt").read_text(), w, h)
    r = inference.run(arr, config.DEFAULT_CONF, config.DEFAULT_IOU, gt)
    out[img.name] = {"n": len(r.boxes), "tp": r.tp, "fp": r.fp, "fn": r.fn,
                     "p": r.precision, "r": r.recall, "f1": r.f1,
                     "boxes": [[b.cls, b.conf, round(b.x1, 1), round(b.y1, 1), round(b.x2, 1), round(b.y2, 1)] for b in r.boxes],
                     "err": r.error}
Path(__file__).with_name("baseline").joinpath("samples.json").write_text(json.dumps(out, indent=1))
for k, v in out.items(): print(k, v["n"], v["tp"], v["fp"], v["fn"], v["err"])
