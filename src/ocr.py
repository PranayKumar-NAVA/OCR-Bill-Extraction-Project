"""
ocr.py - run open-source OCR engines once per image on the CPU.

Each engine writes to its own subfolder:
    <output>/rapidocr/
    <output>/paddle/
    <output>/easyocr/

For every image it saves:
    <image>.jpg   image with detected boxes
    <image>.txt   recognized text grouped into lines
    <image>.json  raw boxes, text, confidence
    summary.json  timing and extraction metrics

Usage:
    python src/ocr.py data/preprocessed
    python src/ocr.py data/preprocessed -o outputs
    python src/ocr.py data/preprocessed --engines rapidocr paddle
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Every engine returns the same format:
#   list of {"box": [[x,y],[x,y],[x,y],[x,y]], "text": str, "conf": float}


# --------------------------------------------------------------------------- #
# Engine wrappers
# --------------------------------------------------------------------------- #
class RapidOCREngine:
    """PaddleOCR models exported to ONNX. Very light, CPU friendly."""
    name = "rapidocr"

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.engine = RapidOCR()

    def __call__(self, img_bgr):
        result, _ = self.engine(img_bgr)
        out = []
        for box, text, conf in (result or []):
            out.append({"box": [[float(x), float(y)] for x, y in box],
                        "text": str(text), "conf": float(conf)})
        return out

class PaddleEngine:
    """PaddleOCR (PP-OCR). Handles both the 2.x and 3.x API.
    enable_mkldnn=False works around the oneDNN/PIR crash on some CPU builds."""
    name = "paddle"

    def __init__(self, det_model: str | None = None, rec_model: str | None = None, label: str = "paddle"):
        import paddleocr
        self.name = label
        self.major = int(paddleocr.__version__.split(".")[0])
        if self.major >= 3:
            kwargs = dict(
                device="cpu",
                enable_mkldnn=False,          # <-- the fix
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
            if det_model:
                kwargs["text_detection_model_name"] = det_model
            if rec_model:
                kwargs["text_recognition_model_name"] = rec_model
            self.engine = paddleocr.PaddleOCR(**kwargs)
        else:
            self.engine = paddleocr.PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

    def __call__(self, img_bgr):
        out = []
        if self.major >= 3:
            for res in self.engine.predict(img_bgr):
                data = res.json["res"] if hasattr(res, "json") else res
                texts = data.get("rec_texts", [])
                scores = data.get("rec_scores", [])
                polys = data.get("rec_polys", data.get("dt_polys", []))
                for poly, text, conf in zip(polys, texts, scores):
                    out.append({"box": np.asarray(poly, dtype=float).tolist(),
                                "text": str(text), "conf": float(conf)})
        else:
            result = self.engine.ocr(img_bgr, cls=True)
            for line in (result[0] or []):
                box, (text, conf) = line
                out.append({"box": [[float(x), float(y)] for x, y in box],
                            "text": str(text), "conf": float(conf)})
        return out

class EasyOCREngine:
    """EasyOCR (PyTorch). Heavier, useful as a comparison point."""
    name = "easyocr"

    def __init__(self):
        import easyocr
        self.engine = easyocr.Reader(["en"], gpu=False, verbose=False)

    def __call__(self, img_bgr):
        out = []
        for box, text, conf in self.engine.readtext(img_bgr):
            out.append({"box": [[float(x), float(y)] for x, y in box],
                        "text": str(text), "conf": float(conf)})
        return out


ENGINES = {"rapidocr": RapidOCREngine, "paddle": PaddleEngine, "easyocr": EasyOCREngine}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1024 / 1024


def group_into_lines(items: list[dict]) -> list[list[dict]]:
    """Group boxes that sit on the same visual row (by y-centre), then sort left->right.
    Lets you eyeball whether row/column order is recovered correctly."""
    if not items:
        return []
    for it in items:
        ys = [p[1] for p in it["box"]]
        xs = [p[0] for p in it["box"]]
        it["_yc"], it["_h"], it["_x"] = float(np.mean(ys)), max(ys) - min(ys), min(xs)
    med_h = float(np.median([it["_h"] for it in items]))
    items = sorted(items, key=lambda it: it["_yc"])
    lines, cur = [], [items[0]]
    for it in items[1:]:
        if abs(it["_yc"] - np.mean([c["_yc"] for c in cur])) <= 0.5 * med_h:
            cur.append(it)
        else:
            lines.append(sorted(cur, key=lambda c: c["_x"]))
            cur = [it]
    lines.append(sorted(cur, key=lambda c: c["_x"]))
    return lines


def draw_boxes(img_bgr: np.ndarray, items: list[dict]) -> np.ndarray:
    vis = img_bgr.copy()
    for it in items:
        pts = np.array(it["box"], dtype=np.int32)
        conf = it["conf"]
        color = (0, 160, 0) if conf >= 0.9 else (0, 165, 255) if conf >= 0.7 else (0, 0, 255)
        cv2.polylines(vis, [pts], True, color, 2)
    return vis   # green >= 0.9, orange 0.7-0.9, red < 0.7


def clean(items: list[dict]) -> list[dict]:
    return [{k: v for k, v in it.items() if not k.startswith("_")} for it in items]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Run OCR engines once per image (CPU)")
    ap.add_argument("input", help="image file or folder")
    ap.add_argument("-o", "--output", default="outputs",
                    help="root output folder")
    ap.add_argument("--engines", nargs="+", default=list(ENGINES), choices=list(ENGINES))
    ap.add_argument("--runs", type=int, default=1,
                    help=argparse.SUPPRESS)
    args = ap.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        raise SystemExit(f"Input does not exist: {inp}")
    if inp.is_file():
        if inp.suffix.lower() not in IMAGE_EXTS:
            raise SystemExit(f"Unsupported image type: {inp.suffix}")
        files = [inp]
    else:
        files = sorted(
            p for p in inp.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    if not files:
        raise SystemExit(f"No images found in {inp}")
    root_dir = Path(args.output)
    root_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for eng_name in args.engines:
        print(f"\n=== {eng_name} ===")
        try:
            t0 = time.perf_counter()
            engine = ENGINES[eng_name]()
            load_s = time.perf_counter() - t0
        except Exception as e:                      # not installed / failed to init
            print(f"  skipped ({type(e).__name__}: {e})")
            continue
        print(f"  model load: {load_s:.2f} s")
        engine_dir = root_dir / eng_name
        engine_dir.mkdir(parents=True, exist_ok=True)
        engine_summary = []

        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                print(f"  cannot read {f.name}")
                continue

            t0 = time.perf_counter()
            items = engine(img)
            run_s = time.perf_counter() - t0

            lines = group_into_lines(items)
            relative_stem = f.stem if inp.is_file() else str(f.relative_to(inp).with_suffix(""))
            relative_stem = relative_stem.replace("/", "__").replace("\\", "__")
            cv2.imwrite(str(engine_dir / f"{relative_stem}.jpg"), draw_boxes(img, items))
            (engine_dir / f"{relative_stem}.txt").write_text(
                "\n".join("  |  ".join(c["text"] for c in line) for line in lines), encoding="utf-8")
            (engine_dir / f"{relative_stem}.json").write_text(
                json.dumps(clean(items), indent=2, ensure_ascii=False), encoding="utf-8")

            avg_conf = float(np.mean([it["conf"] for it in items])) if items else 0.0
            row = {"engine": eng_name, "image": f.name, "boxes": len(items), "lines": len(lines),
                   "avg_conf": round(avg_conf, 3), "model_load_s": round(load_s, 3),
                   "run_s": round(run_s, 3), "ram_mb": round(rss_mb())}
            summary.append(row)
            engine_summary.append(row)
            print(f"  {f.name:25s} boxes={row['boxes']:4d} lines={row['lines']:3d} "
                  f"conf={row['avg_conf']:.3f} run={row['run_s']:.3f}s "
                  f"ram={row['ram_mb']}MB")

        (engine_dir / "summary.json").write_text(
            json.dumps(engine_summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    (root_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nResults saved in {root_dir}/")


if __name__ == "__main__":
    main()
